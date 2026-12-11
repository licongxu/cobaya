"""Float32 batched log-posterior for one accelerator.

TPU float64 arithmetic is slow and overflows inside the float64 range, so the
batched sampler never asks the device for float64. The posterior is computed
in float32. Matrix products use full float32 precision: the device default is
bfloat16, which is a real loss, whereas float32 is enough for a Metropolis
accept/reject decision.

A likelihood takes part by defining ``logp_jax(self, x)``, where ``x`` is a
1-d vector of that likelihood's input parameters in ``input_params`` order.
``gaussian`` and ``gaussian_mixture`` are built in. Anything else (a theory
code, an external prior) needs that method; this module does not trace
arbitrary Python.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from cobaya.likelihoods.gaussian.gaussian import Gaussian
from cobaya.likelihoods.gaussian_mixture.gaussian_mixture import GaussianMixture
from cobaya.log import LoggedError

COMPUTE_DTYPE = np.float32


def configure_compute_precision(devices) -> None:
    """Keep the accelerator on float32, with full-precision matmuls.

    On TPU, ``jax_enable_x64`` is forced off. Float64 there is not a faster
    version of the same result.
    """
    import jax

    if any(device.platform == "tpu" for device in devices):
        jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "highest")


def accelerator_device(devices):
    """Prefer a TPU, then a GPU, then whatever device JAX lists first."""
    for platform in ("tpu", "gpu"):
        for device in devices:
            if device.platform == platform:
                return device
    return devices[0]


class JaxBatchPosterior:
    """Jitted ``vmap`` of the model's log-posterior.

    ``__call__`` takes a host array of shape ``(n_points, n_params)`` and
    returns ``(logpost, logpriors, loglikes)`` as float64 numpy arrays.
    The values themselves were computed in float32; the cast back only
    changes the container so the rest of cobaya can store them.
    """

    def __init__(self, model):
        import jax
        import jax.numpy as jnp

        self.model = model
        devices = jax.devices()
        configure_compute_precision(devices)
        self.device = accelerator_device(devices)
        sampled = list(model.parameterization.sampled_params())
        like_fns = [
            _bind_likelihood(model, like, sampled) for like in model.likelihood.values()
        ]
        prior_logp = _prior_logp(model)
        n_like = len(like_fns)

        def one(x):
            logprior = prior_logp(x)
            if n_like:
                loglikes = jnp.stack([fn(x) for fn in like_fns])
                loglike = jnp.sum(loglikes)
            else:
                loglikes = jnp.zeros((0,), dtype=jnp.float32)
                loglike = jnp.float32(0.0)
            finite = jnp.isfinite(logprior) & jnp.isfinite(loglike)
            logpost = jnp.where(finite, logprior + loglike, jnp.float32(-jnp.inf))
            return logpost, logprior, loglikes

        self._fn = jax.jit(jax.vmap(one))
        self.n_evaluations = 0
        self.points_evaluated = 0
        self.last_batch_shape: tuple[int, ...] = ()
        self.last_dtype: np.dtype = np.dtype(COMPUTE_DTYPE)
        self.last_platforms: tuple[str, ...] = ()

    def __call__(self, points: np.ndarray):
        import jax
        import jax.numpy as jnp

        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise LoggedError(
                self.model.log,
                "Batched log-posterior expects an array of shape (n_points, n_params). "
                "Got shape %s.",
                points.shape,
            )
        x = jax.device_put(jnp.asarray(points, dtype=jnp.float32), self.device)
        logpost, logprior, loglikes = self._fn(x)
        self.n_evaluations += 1
        self.points_evaluated += int(points.shape[0])
        self.last_batch_shape = tuple(int(n) for n in points.shape)
        self.last_dtype = np.dtype(logpost.dtype)
        self.last_platforms = tuple(
            sorted({device.platform for device in logpost.devices()})
        )
        logpost_np = np.asarray(logpost, dtype=np.float64)
        logpriors_np = np.asarray(logprior, dtype=np.float64)[:, None]
        loglikes_np = np.asarray(loglikes, dtype=np.float64)
        if loglikes_np.ndim == 1:
            loglikes_np = loglikes_np[:, None]
        return logpost_np, logpriors_np, loglikes_np


def _prior_logp(model) -> Callable:
    """1-d cobaya priors (uniform and normal) as a float32 JAX function."""
    import jax.numpy as jnp

    prior = model.prior
    if prior.external:
        raise LoggedError(
            model.log,
            "Batched JAX sampling does not evaluate external priors. "
            "Move that density into a likelihood that defines logp_jax.",
        )
    indices: list[int] = []
    locs: list[float] = []
    scales: list[float] = []
    for i in prior._non_uniform_indices:
        pdf = prior.pdf[int(i)]
        if pdf.dist.name != "norm":
            raise LoggedError(
                model.log,
                "Batched JAX sampling supports uniform and normal 1-d priors. "
                "Parameter '%s' has prior '%s'.",
                prior.params[int(i)],
                pdf.dist.name,
            )
        indices.append(int(i))
        locs.append(float(pdf.mean()))
        scales.append(float(pdf.std()))
    lower = jnp.asarray(prior._lower_limits, dtype=jnp.float32)
    upper = jnp.asarray(prior._upper_limits, dtype=jnp.float32)
    uniform_logp = jnp.asarray(prior._uniform_logp, dtype=jnp.float32)
    nu_idx = tuple(indices)
    nu_loc = jnp.asarray(locs, dtype=jnp.float32)
    nu_scale = jnp.asarray(scales, dtype=jnp.float32)
    half_log_2pi = jnp.float32(0.5) * jnp.log(jnp.float32(2.0 * np.pi))

    def prior_logp(x):
        inside = jnp.all((x >= lower) & (x <= upper))
        extra = jnp.float32(0.0)
        if nu_idx:
            z = (x[jnp.asarray(nu_idx, dtype=jnp.int32)] - nu_loc) / nu_scale
            extra = -jnp.float32(0.5) * jnp.sum(z * z) - jnp.sum(jnp.log(nu_scale))
            extra = extra - jnp.float32(len(nu_idx)) * half_log_2pi
        logp = uniform_logp + extra
        return jnp.where(inside, logp, jnp.float32(-jnp.inf))

    return prior_logp


def _bind_likelihood(model, like, sampled: list[str]) -> Callable:
    """Map the sampled-parameter vector onto one likelihood and call it."""
    import jax.numpy as jnp

    fn = _likelihood_function(model, like)
    names = list(like.input_params)
    constants = model.parameterization.constant_params()
    slots: list[int] = []
    src: list[int] = []
    base = np.zeros(len(names), dtype=np.float32)
    for j, name in enumerate(names):
        if name in sampled:
            slots.append(j)
            src.append(sampled.index(name))
        elif name in constants:
            base[j] = np.float32(constants[name])
        else:
            raise LoggedError(
                model.log,
                "Likelihood '%s' input '%s' is neither sampled nor constant, "
                "so it cannot be evaluated as a JAX function of the sampled vector.",
                like.get_name(),
                name,
            )
    base_j = jnp.asarray(base, dtype=jnp.float32)
    slots_j = jnp.asarray(slots, dtype=jnp.int32)
    src_j = jnp.asarray(src, dtype=jnp.int32)

    def wrapped(x, _fn=fn, _base=base_j, _slots=slots_j, _src=src_j):
        return _fn(_base.at[_slots].set(x[_src]))

    return wrapped


def _likelihood_function(model, like) -> Callable:
    custom = getattr(like, "logp_jax", None)
    if custom is not None:
        return custom
    if isinstance(like, Gaussian):
        return _gaussian_function(like)
    if isinstance(like, GaussianMixture):
        return _mixture_function(like)
    raise LoggedError(
        model.log,
        "Likelihood '%s' has no logp_jax. The batched sampler evaluates the "
        "posterior as one float32 JAX function. Define logp_jax(self, x) on "
        "the likelihood, with x the input parameters in input_params order.",
        like.get_name(),
    )


def _gaussian_function(like: Gaussian) -> Callable:
    import jax.numpy as jnp

    mean = jnp.asarray(np.asarray(like.mean, dtype=np.float64), dtype=jnp.float32)
    inv = jnp.asarray(np.asarray(like.inv_cov, dtype=np.float64), dtype=jnp.float32)
    log_norm = jnp.asarray(like.log_norm, dtype=jnp.float32)

    def logp(x, _mean=mean, _inv=inv, _log_norm=log_norm):
        delta = x - _mean
        return jnp.float32(-0.5) * (delta @ _inv @ delta) + _log_norm

    return logp


def _mixture_function(like: GaussianMixture) -> Callable:
    import jax
    import jax.numpy as jnp

    means = jnp.asarray(np.asarray(like.means, dtype=np.float64), dtype=jnp.float32)
    covs = jnp.asarray(np.asarray(like.covs, dtype=np.float64), dtype=jnp.float32)
    weights = jnp.asarray(np.asarray(like.weights, dtype=np.float64), dtype=jnp.float32)
    n_modes = int(means.shape[0])

    def logpdf(x, mean, cov):
        diff = x - mean
        chol = jnp.linalg.cholesky(cov)
        solved = jax.scipy.linalg.solve_triangular(chol, diff, lower=True)
        maha = jnp.dot(solved, solved)
        _sign, logdet = jnp.linalg.slogdet(cov)
        dim = jnp.float32(mean.shape[0])
        return jnp.float32(-0.5) * (
            dim * jnp.log(jnp.float32(2.0 * np.pi)) + logdet + maha
        )

    def logp(x, _means=means, _covs=covs, _weights=weights):
        pieces = jnp.stack([logpdf(x, _means[i], _covs[i]) for i in range(n_modes)])
        return jax.scipy.special.logsumexp(pieces, b=_weights)

    return logp
