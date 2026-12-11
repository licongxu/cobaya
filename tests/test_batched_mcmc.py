"""Four MCMC chains in one process, posterior evaluated in float32."""

import numpy as np

from cobaya import run
from cobaya.model import get_model
from cobaya.samplers.mcmc.batch_chains import metropolis_accept_batch
from cobaya.samplers.mcmc.jax_posterior import JaxBatchPosterior


def _gaussian_info():
    return {
        "likelihood": {"gaussian": {"mean": [0.0, 0.0], "cov": [[1.0, 0.0], [0.0, 1.0]]}},
        "params": {
            "a": {
                "prior": {"min": -8, "max": 8},
                "proposal": 0.5,
                "ref": {"dist": "norm", "loc": 0, "scale": 0.3},
            },
            "b": {
                "prior": {"min": -8, "max": 8},
                "proposal": 0.5,
                "ref": {"dist": "norm", "loc": 0, "scale": 0.3},
            },
        },
    }


def test_float32_logposterior_matches_reference():
    """Single precision must not move the log-posterior by a meaningful amount."""
    model = get_model(_gaussian_info())
    posterior = JaxBatchPosterior(model)
    rng = np.random.default_rng(0)
    points = rng.normal(scale=1.5, size=(400, 2))
    # A point outside the uniform prior is -inf on both sides.
    points[-1] = np.array([9.0, 0.0])
    reference = np.array([model.logposterior(p).logpost for p in points])
    batched, _priors, _likes = posterior(points)

    assert posterior.last_dtype == np.dtype(np.float32)
    assert posterior.last_platforms == (posterior.device.platform,)
    assert posterior.last_batch_shape == (400, 2)
    assert reference[-1] == -np.inf
    assert batched[-1] == -np.inf

    inside = np.isfinite(reference)
    err = np.max(np.abs(batched[inside] - reference[inside]))
    # Float32 on values of order 1. An error below 1e-4 does not change a
    # Metropolis decision except when the draw lands on the threshold itself.
    assert err < 1e-4, f"float32 log-posterior abs error is {err:.3e}"

    current = points[inside][:150]
    trial = points[inside][150:300]
    logp_ref_c = np.array([model.logposterior(p).logpost for p in current])
    logp_ref_t = np.array([model.logposterior(p).logpost for p in trial])
    logp32_c, _, _ = posterior(current)
    logp32_t, _, _ = posterior(trial)
    draws = rng.standard_exponential(len(current))
    accept_ref = metropolis_accept_batch(logp_ref_t, logp_ref_c, draws, 1.0)
    accept_32 = metropolis_accept_batch(logp32_t, logp32_c, draws, 1.0)
    delta = logp_ref_c - logp_ref_t
    far_from_threshold = np.abs(draws - delta) > 1e-3
    flipped = accept_ref != accept_32
    assert not np.any(flipped & far_from_threshold), (
        f"{np.sum(flipped & far_from_threshold)} accept/reject decisions flipped "
        f"away from the threshold (max |logp32-logp64|={err:.3e})"
    )


def test_mixture_float32_matches_reference():
    info = {
        "likelihood": {
            "gaussian_mixture": {
                "means": [[0.0, 0.0], [1.0, -0.5]],
                "covs": [[[1.0, 0.2], [0.2, 0.5]], [[0.4, 0.0], [0.0, 0.8]]],
            }
        },
        "params": {
            "a": {"prior": {"min": -6, "max": 6}, "ref": 0},
            "b": {"prior": {"min": -6, "max": 6}, "ref": 0},
        },
    }
    model = get_model(info)
    posterior = JaxBatchPosterior(model)
    rng = np.random.default_rng(2)
    points = rng.normal(loc=[0.3, -0.1], scale=1.0, size=(80, 2))
    reference = np.array([model.logposterior(p).logpost for p in points])
    batched, _, _ = posterior(points)
    err = np.max(np.abs(batched - reference))
    assert posterior.last_platforms == (posterior.device.platform,)
    assert err < 1e-4, f"mixture float32 abs error is {err:.3e}"


def test_metropolis_batch_matches_scalar_rule():
    rng = np.random.default_rng(1)
    current = rng.normal(size=20)
    trial = rng.normal(size=20)
    trial[0] = -np.inf
    trial[1] = current[1] + 2
    draws = rng.standard_exponential(20)
    got = metropolis_accept_batch(trial, current, draws, temperature=2.0)

    def scalar(logp_trial, logp_current, draw):
        if not np.isfinite(logp_trial):
            return False
        if logp_trial > logp_current:
            return True
        return draw > (logp_current - logp_trial) / 2.0

    expected = np.array([scalar(t, c, d) for t, c, d in zip(trial, current, draws)])
    assert np.array_equal(got, expected)


def test_four_chains_one_process_recovers_gaussian():
    info = _gaussian_info()
    info["sampler"] = {
        "mcmc": {
            "n_chains": 4,
            "max_samples": 1200,
            "burn_in": 0,
            "learn_every": 600,
            "learn_proposal": True,
            "Rminus1_stop": 0,
            "Rminus1_cl_stop": 0,
            "measure_speeds": False,
            "oversample_power": 0,
            "proposal_scale": 1.6,
            "covmat": np.eye(2),
            "covmat_params": ["a", "b"],
            "seed": 3,
            "max_tries": 5000,
            "drag": False,
        }
    }
    _updated, sampler = run(info, output=False)
    posterior = sampler._jax_posterior
    assert sampler._batched_chains
    assert len(sampler._chains) == 4
    assert posterior.last_platforms == (posterior.device.platform,)
    assert posterior.last_dtype == np.dtype(np.float32)
    # Every evaluation was a batch of all four chains, not four processes.
    assert posterior.n_evaluations > 10
    assert posterior.points_evaluated == posterior.n_evaluations * 4
    assert posterior.last_batch_shape[0] == 4

    samples = sampler.samples(combined=True, skip_samples=0.3, to_getdist=True)
    mean_a, mean_b = samples.mean("a"), samples.mean("b")
    std_a, std_b = samples.std("a"), samples.std("b")
    assert abs(mean_a) < 0.12, mean_a
    assert abs(mean_b) < 0.12, mean_b
    assert abs(std_a - 1) < 0.12, std_a
    assert abs(std_b - 1) < 0.12, std_b


def test_n_chains_one_stays_on_the_original_sampler():
    info = _gaussian_info()
    info["sampler"] = {
        "mcmc": {
            "max_samples": 5,
            "burn_in": 0,
            "learn_proposal": False,
            "Rminus1_stop": 0,
            "measure_speeds": False,
            "oversample_power": 0,
            "seed": 1,
            "max_tries": 1000,
        }
    }
    _updated, sampler = run(info, output=False)
    assert not sampler._batched_chains
    assert len(sampler.collection) == 5


def test_truncnorm_and_norm_priors_match_reference():
    info = {
        "likelihood": {"gaussian": {"mean": [0.0, 0.0, 0.0], "cov": np.eye(3).tolist()}},
        "params": {
            "a": {"prior": {"min": -4.0, "max": 4.0}, "ref": 0.0},
            "b": {"prior": {"dist": "norm", "loc": 0.2, "scale": 1.3}, "ref": 0.2},
            "c": {
                "prior": {
                    "dist": "truncnorm",
                    "loc": -0.009,
                    "scale": 0.007,
                    "a": (-0.05 - (-0.009)) / 0.007,
                    "b": (0.05 - (-0.009)) / 0.007,
                },
                "ref": -0.009,
            },
        },
    }
    import cobaya.typing

    prev = cobaya.typing.enforce_type_checking
    cobaya.typing.enforce_type_checking = False
    try:
        model = get_model(info)
    finally:
        cobaya.typing.enforce_type_checking = prev
    posterior = JaxBatchPosterior(model)
    rng = np.random.default_rng(7)
    points = np.column_stack(
        [
            rng.uniform(-3.5, 3.5, size=60),
            rng.normal(0.2, 1.3, size=60),
            rng.uniform(-0.045, 0.045, size=60),
        ]
    )
    points[-1] = np.array([0.0, 0.2, 0.06])  # outside truncnorm max
    reference = np.array([model.logposterior(p).logpost for p in points])
    batched, _priors, _likes = posterior(points)
    assert reference[-1] == -np.inf
    assert batched[-1] == -np.inf
    err = np.max(np.abs(batched[:-1] - reference[:-1]))
    assert err < 1e-4, f"truncnorm/norm prior abs error is {err:.3e}"


def test_mixed_likelihood_ordering_and_derived():
    import jax.numpy as jnp
    from cobaya.likelihood import Likelihood

    class CustomDerivedLike(Likelihood):
        params = {"a": None, "b": None, "sum_ab": {"derived": True}}

        def logp(self, **p):
            self.provider.model.log.debug("host logp")
            val = -0.5 * ((p["a"] - 1.0) ** 2 + (p["b"] + 0.5) ** 2)
            p["_derived"]["sum_ab"] = p["a"] + p["b"]
            return val

        def logp_and_derived_sampled(self, x):
            ll = jnp.float32(-0.5) * ((x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2)
            return ll, jnp.stack([x[0] + x[1]])

    info = {
        "likelihood": {
            "gaussian": {
                "mean": [0.0, 0.0],
                "cov": [[2.0, 0.0], [0.0, 2.0]],
            },
            "custom_second": {"external": CustomDerivedLike},
        },
        "params": {
            "a": {"prior": {"min": -5, "max": 5}, "ref": 0.0},
            "b": {"prior": {"min": -5, "max": 5}, "ref": 0.0},
            "sum_ab": None,
        },
    }
    model = get_model(info)
    posterior = JaxBatchPosterior(model)
    pts = np.array([[0.5, -0.25], [-1.0, 2.0]], dtype=np.float64)
    _lp, _priors, loglikes = posterior(pts)
    for i, p in enumerate(pts):
        ref = model.logposterior(p)
        np.testing.assert_allclose(loglikes[i], ref.loglikes, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            posterior.last_derived[i], [p[0] + p[1]], rtol=1e-5, atol=1e-5
        )


def test_extreme_scale_covariance_learning():
    """Parameters spanning 1e-9 to O(1) must not trigger false non-PD rejections."""
    from cobaya.samplers.mcmc.batch_chains import _proposal_covariance
    from cobaya.samplers.mcmc.proposal import BlockedProposer

    # A_s-like (std ~ 1e-10) correlated with O(1) nuisance parameter (std ~ 0.3)
    s0, s1, rho = 1e-10, 0.3, 0.7
    cov = np.array([[s0 * s0, rho * s0 * s1], [rho * s0 * s1, s1 * s1]])
    fixed = _proposal_covariance(cov)
    assert fixed is not None
    proposer = BlockedProposer([[0, 1]], np.random.default_rng(0), oversampling_factors=[1])
    proposer.set_covariance(fixed)
    assert proposer.get_covariance().shape == (2, 2)


def test_burn_in_and_max_samples_batched():
    info = _gaussian_info()
    info["sampler"] = {
        "mcmc": {
            "n_chains": 4,
            "max_samples": 40,
            "burn_in": 20,
            "learn_every": 20,
            "learn_proposal": True,
            "Rminus1_stop": 0.001,
            "Rminus1_cl_stop": 0.2,
            "measure_speeds": False,
            "oversample_power": 0,
            "covmat": np.eye(2),
            "covmat_params": ["a", "b"],
            "seed": 5,
            "max_tries": 5000,
            "drag": False,
        }
    }
    _updated, sampler = run(info, output=False)
    assert min(len(c.collection) for c in sampler._chains) >= 40
    for c in sampler._chains:
        assert c.burn_in_left == 0
