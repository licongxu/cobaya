"""Several MCMC chains in one process, one batched posterior evaluation.

``mpirun -np 4 cobaya-run`` starts four processes. On one TPU or GPU each
process loads the model onto the same accelerator, so the run wastes memory
and often crashes. ``n_chains: 4`` keeps the four chains here instead.

Each step
---------
1. Draw one proposal per chain from that chain's blocked proposer. The
   proposers keep independent random directions. They share one covariance,
   re-estimated from all of the chains together.
2. Stack the trial points into an array of shape ``(n_chains, n_params)``.
3. Evaluate the log-posterior of that whole array with one jitted function,
   in float32, on the accelerator. See :mod:`cobaya.samplers.mcmc.jax_posterior`.
4. Accept or reject each chain with its own exponential draw. A rejection
   adds one to that chain's weight. An acceptance stores the previous point
   and moves the chain. This is the same Metropolis rule as
   :meth:`cobaya.samplers.mcmc.MCMC.metropolis_accept`.
5. When every chain has another ``learn_every`` saved samples, compute the
   Gelman-Rubin R-1 across these chains in this process and, when it is in
   range, replace the shared proposal covariance. There is no MPI barrier
   and no second process.

Dragging is not available: a drag step's later likelihood calls depend on
earlier accepts, so the four chains would not be one batch.
"""

from __future__ import annotations

import datetime
import time

import numpy as np
from numpy.random import SeedSequence, default_rng
from pandas import DataFrame

from cobaya import mpi
from cobaya.collection import (
    OneSamplePoint,
    SampleCollection,
    apply_temperature_cov,
)
from cobaya.conventions import OutPar
from cobaya.functions import inverse_cholesky
from cobaya.log import LoggedError
from cobaya.model import LogPosterior
from cobaya.samplers.mcmc.jax_posterior import JaxBatchPosterior
from cobaya.samplers.mcmc.proposal import BlockedProposer
from cobaya.tools import NumberWithUnits, choleskyL_corr, cov_to_std_and_corr


def metropolis_accept_batch(
    logp_trial: np.ndarray,
    logp_current: np.ndarray,
    exponential_draws: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Vector form of :meth:`MCMC.metropolis_accept`.

    ``exponential_draws`` are standard exponential samples, one per chain.
    A chain accepts when the trial log-posterior is finite and the draw
    exceeds ``(logp_current - logp_trial) / temperature``. A higher trial
    always accepts, because that difference is negative and an exponential
    draw is positive.
    """
    logp_trial = np.asarray(logp_trial, dtype=np.float64)
    logp_current = np.asarray(logp_current, dtype=np.float64)
    delta = (logp_current - logp_trial) / temperature
    return np.isfinite(logp_trial) & (
        (logp_trial > logp_current) | (np.asarray(exponential_draws) > delta)
    )


def reduce_periodic_batch(prior, points: np.ndarray) -> np.ndarray:
    """Wrap periodic parameters into the prior range, for a batch of points."""
    if not prior._periodic_bounds:
        return points
    points = np.array(points, copy=True)
    for i in prior._periodic_bounds:
        a, b = prior._bounds[i]
        width = b - a
        points[:, i] = np.mod(points[:, i] - a, width) + a
    return points


class _Chain:
    """One chain's state. The process owns a list of these."""

    def __init__(self, sampler, name: str, rng):
        self.rng = rng
        self.point = OneSamplePoint(sampler.model, temperature=sampler.temperature)
        self.collection = SampleCollection(
            sampler.model,
            sampler.output,
            name=name,
            resuming=False,
            temperature=sampler.temperature,
            sample_type="mcmc",
            is_batch=True,
        )
        self.proposer: BlockedProposer | None = None
        self.burn_in_left = 0
        self.prior_rejections = 0

    def n_accepted(self, sampler, burn_in: bool = False) -> int:
        """Same count :meth:`MCMC.n` would report for this chain."""
        if not burn_in or not sampler.burn_in:
            return len(self.collection)
        extra = sampler.burn_in.value - self.burn_in_left // self.point.output_thin + 1
        return len(self.collection) + extra


def initialize_batched(sampler) -> None:
    """Set up ``sampler.n_chains`` chains and one shared JAX posterior."""
    n_chains = int(sampler.n_chains or 1)
    if n_chains < 2:
        raise LoggedError(sampler.log, "Batched MCMC needs n_chains >= 2.")
    if mpi.size() > 1:
        raise LoggedError(
            sampler.log,
            "n_chains=%d runs every chain inside this process. "
            "Do not combine it with mpirun.",
            n_chains,
        )
    if sampler.drag:
        raise LoggedError(
            sampler.log,
            "n_chains>1 batches one proposal per chain. Dragging makes later "
            "evaluations depend on earlier accepts, so it cannot be a single "
            "batch. Set drag: false.",
        )
    if sampler.output and sampler.output.is_resuming():
        raise LoggedError(
            sampler.log,
            "Resuming a batched run is not supported. Start a new output prefix.",
        )

    sampler._batched_chains = True
    if sampler.callback_every is None:
        sampler.callback_every = sampler.learn_every
    sampler._quants_d_units = []
    for quant in ["max_tries", "learn_every", "callback_every", "burn_in"]:
        number = NumberWithUnits(getattr(sampler, quant), "d", dtype=int)
        sampler._quants_d_units.append(number)
        setattr(sampler, quant, number)
    sampler.output_every = NumberWithUnits(sampler.output_every, "s", dtype=int)
    if sampler.temperature is None:
        sampler.temperature = 1

    rngs = [
        default_rng(seed)
        for seed in SeedSequence(getattr(sampler, "seed", None)).spawn(n_chains)
    ]
    chains = [_Chain(sampler, str(i + 1), rng) for i, rng in enumerate(rngs)]
    sampler._chains = chains

    if sampler.measure_speeds and not sampler.blocking:
        n = None if sampler.measure_speeds is True else int(sampler.measure_speeds)
        sampler.model.measure_and_set_speeds(n=n, discard=0, random_state=rngs[0])
    elif sampler.measure_speeds and sampler.blocking:
        sampler.log.warning(
            "Parameter blocking is fixed, so speeds will not be measured."
        )

    if sampler.blocking:
        blocks, factors = sampler.model.check_blocking(sampler.blocking)
    else:
        blocks, factors = sampler.model.get_param_blocking_for_sampler(
            oversample_power=sampler.oversample_power, split_fast_slow=False
        )
    sampler.blocks = blocks
    sampler.oversampling_factors = factors
    sampled = list(sampler.model.parameterization.sampled_params())
    block_indices = [[sampled.index(p) for p in block] for block in blocks]
    output_thin = 1
    if np.any(np.array(factors) > 1) and sampler.oversample_thin:
        output_thin = int(
            np.round(
                sum(len(b) * o for b, o in zip(blocks, factors)) / sampler.model.prior.d()
            )
        )
    for chain in chains:
        chain.proposer = BlockedProposer(
            block_indices,
            chain.rng,
            oversampling_factors=factors,
            proposal_scale=sampler.proposal_scale,
        )
        chain.point.output_thin = output_thin
    sampler.proposer = chains[0].proposer
    sampler.cycle_length = sum(len(b) * o for b, o in zip(block_indices, factors))
    for number in sampler._quants_d_units:
        number.set_scale(sampler.cycle_length // output_thin)

    for chain in chains:
        initial, results = sampler.model.get_valid_point(
            max_tries=int(min(sampler.max_tries.value, 1e7)),
            random_state=chain.rng,
        )
        chain.point.add(initial, results)
        chain.burn_in_left = sampler.burn_in.value * output_thin + 1
    # The accept/reject test compares against the value the device will
    # return, not the host float64 value of the same point.
    _sync_logp_to_device(sampler, chains)

    covmat, where_nan = sampler._load_covmat(prefer_load_old=False)
    if np.any(where_nan) and sampler.learn_proposal:
        sampler.log.info(
            "Covariance matrix is incomplete. Proposal learning starts at R-1 = %g.",
            sampler.learn_proposal_Rminus1_max_early,
        )
        sampler.learn_proposal_Rminus1_max = sampler.learn_proposal_Rminus1_max_early
    tempered = apply_temperature_cov(covmat, sampler.temperature)
    for chain in chains:
        chain.proposer.set_covariance(tempered)

    sampler.collection = chains[0].collection
    sampler.current_point = chains[0].point
    sampler.burn_in_left = chains[0].burn_in_left
    sampler.converged = False
    sampler.Rminus1_last = np.inf
    sampler.i_learn = 1
    sampler._next_learn = (
        int(sampler.learn_every.value) if sampler.learn_every.value else None
    )
    sampler.progress = DataFrame(
        columns=["N", "timestamp", "acceptance_rate", "Rminus1", "Rminus1_cl"]
    )
    if sampler.output and not sampler.output.is_resuming():
        header_fmt = {"N": 6 * " " + "N", "timestamp": 17 * " " + "timestamp"}
        with open(sampler.progress_filename(), "w", encoding="utf-8") as progress_file:
            progress_file.write(
                "# "
                + " ".join(
                    [
                        header_fmt.get(col, ((7 + 8) - len(col)) * " " + col)
                        for col in sampler.progress.columns
                    ]
                )
                + "\n"
            )
    sampler._derived_names = list(sampler.model.parameterization.derived_params())
    sampler.log.info(
        "Batched MCMC: %d chains, one process. Posterior is one float32 batch on %s.",
        n_chains,
        sampler._jax_posterior.device,
    )
    sampler.write_checkpoint()


def _sync_logp_to_device(sampler, chains: list[_Chain]) -> None:
    posterior = JaxBatchPosterior(sampler.model)
    sampler._jax_posterior = posterior
    points = np.stack([chain.point.values for chain in chains])
    _logpost, logpriors, loglikes = posterior(points)
    for i, chain in enumerate(chains):
        derived = chain.point.results.derived
        if posterior.provides_derived:
            derived = posterior.last_derived[i]
        chain.point.add(
            chain.point.values,
            _row_to_logposterior(logpriors[i], loglikes[i], derived),
        )


def _row_to_logposterior(logpriors, loglikes, derived) -> LogPosterior:
    priors = [float(v) for v in np.atleast_1d(logpriors)]
    likes = [float(v) for v in np.atleast_1d(loglikes)]
    if not np.all(np.isfinite(priors)):
        return LogPosterior(logpriors=[-np.inf] * len(priors), loglikes=[], derived=[])
    if derived is None or len(derived) == 0:
        derived_out: list = []
    else:
        derived_out = [float(v) for v in derived]
    return LogPosterior(logpriors=priors, loglikes=likes, derived=derived_out)


def run_batched(sampler) -> None:
    """Run until every chain has ``max_samples`` or the chains have converged."""
    chains: list[_Chain] = sampler._chains
    posterior: JaxBatchPosterior = sampler._jax_posterior
    sampler.n_steps_raw = 0
    output_every_sec = (
        float(sampler.output_every.value) if sampler.output_every.unit else 0.0
    )
    last_output = time.monotonic() - output_every_sec
    sampler.log.info(
        "Sampling %d chains in this process.",
        len(chains),
    )
    while (
        not sampler.converged
        and min(c.n_accepted(sampler) for c in chains) < sampler.max_samples
    ):
        _step(sampler, chains, posterior)
        sampler.n_steps_raw += 1
        if output_every_sec:
            now = time.monotonic()
            if now >= last_output + output_every_sec:
                for chain in chains:
                    chain.collection.out_update()
                last_output = now
        saved = min(len(c.collection) for c in chains)
        if sampler._next_learn and saved >= sampler._next_learn and saved >= 2:
            _learn(sampler, chains)
            step = int(sampler.learn_every.value)
            sampler._next_learn = (saved // step + 1) * step
    for chain in chains:
        chain.collection.out_update()
    sampler.collection = chains[0].collection
    sampler.current_point = chains[0].point
    sampler.log.info(
        "Sampling complete. Saved samples per chain: %s.",
        [len(c.collection) for c in chains],
    )


def _step(sampler, chains: list[_Chain], posterior: JaxBatchPosterior) -> None:
    trials = []
    for chain in chains:
        trial = chain.point.values.copy()
        chain.proposer.get_proposal(trial)
        trials.append(trial)
    stacked = reduce_periodic_batch(sampler.model.prior, np.stack(trials))
    logpost, logpriors, loglikes = posterior(stacked)
    current = np.array([chain.point.logpost for chain in chains], dtype=np.float64)
    draws = np.array([chain.rng.standard_exponential() for chain in chains])
    accept = metropolis_accept_batch(logpost, current, draws, sampler.temperature)
    for i, chain in enumerate(chains):
        if accept[i]:
            derived = []
            if sampler._derived_names and np.isfinite(logpost[i]):
                if posterior.provides_derived:
                    derived = posterior.last_derived[i]
                else:
                    derived = sampler.model.logposterior(stacked[i]).derived
            results = _row_to_logposterior(logpriors[i], loglikes[i], derived)
            _accept_or_reject(sampler, chain, True, stacked[i], results)
        else:
            prior_rejected = not bool(np.all(np.isfinite(logpriors[i])))
            _reject(sampler, chain, prior_rejected)


def _reject(sampler, chain: _Chain, prior_rejected: bool) -> None:
    chain.point.weight += 1
    if prior_rejected:
        chain.prior_rejections += 1
    max_tries_now = sampler.max_tries.value * (1 + 9 * int(chain.burn_in_left > 0))
    if chain.point.weight - chain.prior_rejections > max_tries_now:
        chain.collection.out_update()
        raise LoggedError(
            sampler.log,
            "Chain %s stuck for %d attempts at %s. "
            "Widen the reference point or the proposal, or raise max_tries.",
            chain.collection.name,
            max_tries_now,
            chain.point,
        )


def _accept_or_reject(sampler, chain: _Chain, accept: bool, trial, results: LogPosterior):
    if accept:
        if chain.burn_in_left <= 0:
            chain.point.add_to_collection(chain.collection)
        else:
            chain.burn_in_left -= 1
            if chain.burn_in_left == 0 and sampler.burn_in:
                sampler.log.info(
                    "Chain %s finished burn-in (%d accepted steps discarded).",
                    chain.collection.name,
                    sampler.burn_in.value,
                )
        chain.point.add(trial, results)
        chain.prior_rejections = 0
        return
    chain.point.weight += 1
    if results.logprior == -np.inf:
        chain.prior_rejections += 1
    max_tries_now = sampler.max_tries.value * (1 + 9 * int(chain.burn_in_left > 0))
    if chain.point.weight - chain.prior_rejections > max_tries_now:
        chain.collection.out_update()
        raise LoggedError(
            sampler.log,
            "Chain %s stuck for %d attempts at %s. "
            "Widen the reference point or the proposal, or raise max_tries.",
            chain.collection.name,
            max_tries_now,
            chain.point,
        )


def _proposal_covariance(cov: np.ndarray):
    """Return a covariance ``BlockedProposer`` will accept, or None.

    Checks positive-definiteness in correlation units (scale-invariant), so
    parameters spanning many orders of magnitude (e.g. ``A_s ~ 1e-9`` alongside
    O(1) nuisance amplitudes) do not fail due to unnormalized eigenvalue roundoff.
    A matrix with a genuinely negative correlation eigenvalue is refused.
    """
    cov = np.asarray(0.5 * (cov + cov.T), dtype=np.float64)
    if not np.all(np.isfinite(cov)):
        return None
    diag = np.diag(cov)
    if not np.all(diag > 0):
        return None
    std, corr = cov_to_std_and_corr(cov)
    try:
        vals = np.linalg.eigvalsh(corr)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(vals)) or float(np.min(vals)) < -1e-6:
        return None
    min_val = float(np.min(vals))
    if min_val <= 1e-12:
        eps = max(1e-12, -2.0 * min_val)
        fixed = cov + np.diag(diag * eps)
    else:
        fixed = cov
    try:
        choleskyL_corr(fixed)
    except np.linalg.LinAlgError:
        return None
    return fixed


def _learn(sampler, chains: list[_Chain]) -> None:
    """Gelman-Rubin across the in-process chains, then one shared covariance."""
    means = []
    covs = []
    ns = []
    rates = []
    for chain in chains:
        n_saved = len(chain.collection)
        first = n_saved // 2
        if n_saved - first < 2:
            sampler.log.info("Not enough samples to update the proposal yet.")
            return
        try:
            means.append(chain.collection.mean(first=first, tempered=True))
            covs.append(chain.collection.cov(first=first, tempered=True))
        except Exception:
            sampler.log.info("Not enough samples to update the proposal yet.")
            return
        ns.append(n_saved - first)
        weights = chain.collection[OutPar.weight][first:]
        rates.append((n_saved - first) / np.sum(weights))
    ns_arr = np.asarray(ns, dtype=float)
    means_arr = np.asarray(means)
    covs_arr = np.asarray(covs)
    rates_arr = np.asarray(rates, dtype=float)
    acceptance = float(np.average(rates_arr, weights=ns_arr))
    mean_of_covs = np.average(covs_arr, weights=ns_arr, axis=0)
    cov_of_means = np.atleast_2d(np.cov(means_arr.T))
    sampler.progress.loc[sampler.i_learn, "N"] = float(np.sum(ns_arr))
    sampler.progress.loc[sampler.i_learn, "timestamp"] = (
        datetime.datetime.now().isoformat()
    )
    sampler.progress.loc[sampler.i_learn, "acceptance_rate"] = acceptance
    sampler.log.info(" - Acceptance rate: %.3f", acceptance)
    d = np.sqrt(np.diag(cov_of_means))
    if not np.all(d > 0):
        sampler.log.info("Proposal covariance not updated (a parameter has not moved).")
        sampler.i_learn += 1
        sampler.write_checkpoint()
        return
    corr_of_means = (cov_of_means / d).T / d
    norm_mean_of_covs = (mean_of_covs / d).T / d
    try:
        chol_inv = inverse_cholesky(norm_mean_of_covs)
        eigvals = np.linalg.eigvalsh(chol_inv.dot(corr_of_means).dot(chol_inv.T))
    except np.linalg.LinAlgError:
        sampler.log.info("Proposal covariance not updated (covariance not usable yet).")
        sampler.i_learn += 1
        sampler.write_checkpoint()
        return
    r_minus_1 = float(np.max(np.abs(eigvals)))
    sampler.progress.loc[sampler.i_learn, "Rminus1"] = r_minus_1
    sampler.log.info(
        " - Convergence of means: R-1 = %f after %d accepted steps across %d chains.",
        r_minus_1,
        int(np.sum(ns_arr)),
        len(chains),
    )
    converged_means = max(r_minus_1, sampler.Rminus1_last) < sampler.Rminus1_stop
    sampler.Rminus1_last = r_minus_1
    if converged_means:
        # Same bounds test as the MPI sampler, done on the chains we already hold.
        try:
            bounds = []
            for chain in chains:
                first = len(chain.collection) // 2
                samples = chain.collection._sampled_to_getdist(first=first, tempered=True)
                bounds.append(
                    np.array(
                        [
                            [
                                samples.confidence(
                                    i,
                                    limfrac=sampler.Rminus1_cl_level / 2.0,
                                    upper=which,
                                )
                                for i in range(sampler.model.prior.d())
                            ]
                            for which in (False, True)
                        ]
                    ).T
                )
            r_cl = np.std(bounds, axis=0).T / np.sqrt(np.diag(mean_of_covs))
            r_cl = float(np.max(r_cl))
            sampler.progress.loc[sampler.i_learn, "Rminus1_cl"] = r_cl
            sampler.log.info(" - Convergence of bounds: R-1 = %f", r_cl)
            if r_cl < sampler.Rminus1_cl_stop:
                sampler.converged = True
                sampler.log.info("The run has converged.")
        except Exception:
            sampler.log.info("Bounds convergence check skipped this round.")
    if sampler.learn_proposal and not sampler.converged:
        if sampler.Rminus1_last > sampler.learn_proposal_Rminus1_max:
            sampler.log.info("R-1 too large to update the proposal covariance.")
        elif sampler.Rminus1_last < sampler.learn_proposal_Rminus1_min:
            sampler.log.info("R-1 already better than learn_proposal_Rminus1_min.")
        else:
            proposal = _proposal_covariance(mean_of_covs)
            updated = False
            if proposal is not None:
                try:
                    for chain in chains:
                        chain.proposer.set_covariance(proposal)
                    updated = True
                except LoggedError:
                    updated = False
            if updated:
                sampler.proposer = chains[0].proposer
                sampler.log.info("Updated the shared proposal covariance.")
            else:
                sampler.log.info(
                    "Proposal covariance update rejected (not positive definite)."
                )
    sampler.burn_in_left = chains[0].burn_in_left
    sampler.i_learn += 1
    sampler.write_checkpoint()


def batched_samples(sampler, combined: bool, skip_samples: float, to_getdist: bool):
    """Concatenate the in-process chains. There is nothing to gather over MPI."""
    collections = [
        chain.collection.skip_samples(skip_samples, inplace=False)
        for chain in sampler._chains
    ]
    if not (to_getdist or combined):
        return collections[0]
    if not skip_samples:
        sampler.log.warning(
            "When combining chains, it is recommended to remove some "
            "initial fraction, e.g. 'skip_samples=0.3'."
        )
    if to_getdist:
        return collections[0].to_getdist(combine_with=collections[1:])
    for extra in collections[1:]:
        collections[0]._append(extra)
    return collections[0]
