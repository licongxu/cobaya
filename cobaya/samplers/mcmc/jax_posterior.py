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
        like_entries: list[tuple[bool, Callable]] = []
        for like in model.likelihood.values():
            full = getattr(like, "logp_and_derived_sampled", None)
            if full is not None:
                # Full sampled vector, including parameters owned by a theory.
                # Returns (log-likelihood, derived values in derived_params order).
                like_entries.append((True, full))
            else:
                like_entries.append((False, _bind_likelihood(model, like, sampled)))
        prior_logp = _prior_logp(model)
        self.provides_derived = any(is_full for is_full, _ in like_entries)
        self._n_likes = len(like_entries)
        self._expected_derived = len(list(model.parameterization.derived_params()))
        self._device_put = jax.device_put
        self._device_get = jax.device_get

        def one(x):
            logprior = prior_logp(x)
            parts = []
            derived_parts = []
            for is_full, fn in like_entries:
                if is_full:
                    loglike_i, derived_i = fn(x)
                    parts.append(loglike_i)
                    derived_parts.append(
                        jnp.atleast_1d(jnp.asarray(derived_i, dtype=jnp.float32))
                    )
                else:
                    parts.append(fn(x))
            if derived_parts:
                derived = (
                    derived_parts[0]
                    if len(derived_parts) == 1
                    else jnp.concatenate(derived_parts)
                )
            else:
                derived = jnp.zeros((0,), dtype=jnp.float32)
            if parts:
                loglikes = jnp.stack(parts)
                loglike = jnp.sum(loglikes)
            else:
                loglikes = jnp.zeros((0,), dtype=jnp.float32)
                loglike = jnp.float32(0.0)
            finite = jnp.isfinite(logprior) & jnp.isfinite(loglike)
            logpost = jnp.where(finite, logprior + loglike, jnp.float32(-jnp.inf))
            # Pack outputs into a single contiguous array so each step issues one
            # device-to-host transfer instead of four.
            return jnp.concatenate(
                [logpost[None], logprior[None], loglikes, derived]
            )

        self._fn = jax.jit(jax.vmap(one))
        self.last_derived = None
        self.n_evaluations = 0
        self.points_evaluated = 0
        self.last_batch_shape: tuple[int, ...] = ()
        self.last_dtype: np.dtype = np.dtype(COMPUTE_DTYPE)
        self.last_platforms: tuple[str, ...] = ()

    def __call__(self, points: np.ndarray):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2:
            raise LoggedError(
                self.model.log,
                "Batched log-posterior expects an array of shape (n_points, n_params). "
                "Got shape %s.",
                points.shape,
            )
        x = self._device_put(points, self.device)
        packed = self._fn(x)
        self.n_evaluations += 1
        self.points_evaluated += int(points.shape[0])
        self.last_batch_shape = tuple(int(n) for n in points.shape)
        self.last_dtype = np.dtype(packed.dtype)
        if not self.last_platforms:
            self.last_platforms = tuple(
                sorted({device.platform for device in packed.devices()})
            )
        packed_np = np.asarray(self._device_get(packed), dtype=np.float64)
        like_end = 2 + self._n_likes
        logpost_np = packed_np[:, 0]
        logpriors_np = packed_np[:, 1:2]
        loglikes_np = packed_np[:, 2:like_end]
        if self.provides_derived:
            derived_np = packed_np[:, like_end:]
            if derived_np.shape[-1] != self._expected_derived:
                raise LoggedError(
                    self.model.log,
                    "logp_and_derived_sampled returned %d derived values, expected %d.",
                    derived_np.shape[-1],
                    self._expected_derived,
                )
            self.last_derived = derived_np
        else:
            self.last_derived = None
        return logpost_np, logpriors_np, loglikes_np


def _prior_logp(model) -> Callable:
    """1-d cobaya priors (uniform, norm, truncnorm) as a float32 JAX function."""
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
    base_logp_f64 = float(prior._uniform_logp)
    for i in prior._non_uniform_indices:
        pdf = prior.pdf[int(i)]
        dist_name = pdf.dist.name
        if dist_name not in ("norm", "truncnorm"):
            raise LoggedError(
                model.log,
                "Batched JAX sampling supports uniform, norm, and truncnorm 1-d priors. "
                "Parameter '%s' has prior '%s'.",
                prior.params[int(i)],
                dist_name,
            )
        _shapes, loc, scale = pdf.dist._parse_args(*pdf.args, **pdf.kwds)
        loc_f = float(loc)
        scale_f = float(scale)
        x_ref = float(pdf.median())
        z_ref = (x_ref - loc_f) / scale_f
        base_logp_f64 += float(pdf.logpdf(x_ref)) + 0.5 * z_ref * z_ref
        indices.append(int(i))
        locs.append(loc_f)
        scales.append(scale_f)
    lower = jnp.asarray(prior._lower_limits, dtype=jnp.float32)
    upper = jnp.asarray(prior._upper_limits, dtype=jnp.float32)
    base_logp = jnp.asarray(base_logp_f64, dtype=jnp.float32)
    nu_idx = jnp.asarray(indices, dtype=jnp.int32) if indices else None
    nu_loc = jnp.asarray(locs, dtype=jnp.float32)
    nu_scale = jnp.asarray(scales, dtype=jnp.float32)

    def prior_logp(x):
        inside = jnp.all((x >= lower) & (x <= upper))
        extra = jnp.float32(0.0)
        if nu_idx is not None:
            z = (x[nu_idx] - nu_loc) / nu_scale
            extra = -jnp.float32(0.5) * jnp.sum(z * z)
        return jnp.where(inside, base_logp + extra, jnp.float32(-jnp.inf))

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
