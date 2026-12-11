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
    assert posterior.last_platforms == ("tpu",)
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
    assert posterior.last_platforms == ("tpu",)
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
    assert posterior.last_platforms == ("tpu",)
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
