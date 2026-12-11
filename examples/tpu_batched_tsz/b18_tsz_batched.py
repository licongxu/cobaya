"""Bolliet et al. 2018 tSZ likelihood, four Cobaya chains in one TPU process.

The data tables and the halo-model settings are the ones in
``replicate_bolliet2018_tsz_fixedT 1.ipynb``. Cosmology is the hmfast
``ede:v2`` emulator. ``n_chains: 4`` evaluates the four trial cosmologies
as one float32 batch.
"""

import os
import time

os.environ.setdefault(
    "HMFAST_DATA_PATH",
    os.path.join(os.path.expanduser("~"), ".cache", "hmfast"),
)

import jax
import jax.numpy as jnp
import numpy as np
from cobaya.likelihood import Likelihood
from cobaya.run import run as cobaya_run
from cobaya.theory import Theory

from hmfast.cosmology import CosmoPowerCosmology
from hmfast.halos import HaloModel
from hmfast.halos.massdef import MassDefinition
from hmfast.halos.massfunc import T08HaloMassFunction
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.stats import Pk, Tk, cl, cov_cng
from hmfast.tracers import tSZTracer

# Table 3 of B18. Columns: ell, 1e12 D^y2, sigma, D^RC, sigma^RC, CIB, RS, IR, CN.
T_B18 = np.array(
    [
        [10.0, 0.00508, 0.00629, 0.000421, 0.000160, 0.000000, 0.000043, 0.000007, 0.000001],
        [13.5, 0.00881, 0.00615, 0.000710, 0.000192, 0.000000, 0.000142, 0.000024, 0.000001],
        [18.0, 0.01363, 0.00579, 0.001251, 0.000254, 0.000000, 0.000296, 0.000048, 0.000002],
        [23.5, 0.02961, 0.00805, 0.002837, 0.000446, 0.000000, 0.000400, 0.000073, 0.000004],
        [30.5, 0.02241, 0.00521, 0.003933, 0.000460, 0.000902, 0.000541, 0.000111, 0.000006],
        [40.0, 0.02849, 0.00464, 0.005969, 0.000510, 0.002010, 0.001056, 0.000224, 0.000010],
        [52.5, 0.04276, 0.00468, 0.010318, 0.000672, 0.003119, 0.001647, 0.000449, 0.000018],
        [68.5, 0.04580, 0.00429, 0.014045, 0.000699, 0.006278, 0.002787, 0.000837, 0.000030],
        [89.5, 0.07104, 0.00454, 0.024061, 0.000896, 0.012242, 0.004306, 0.001400, 0.000052],
        [117.0, 0.11914, 0.00562, 0.032976, 0.000936, 0.021584, 0.006842, 0.002701, 0.000089],
        [152.5, 0.15150, 0.00594, 0.047100, 0.001020, 0.045915, 0.011264, 0.004721, 0.000153],
        [198.0, 0.19390, 0.00611, 0.062380, 0.001040, 0.070582, 0.016744, 0.008115, 0.000262],
        [257.5, 0.28175, 0.00687, 0.081730, 0.001030, 0.119786, 0.027345, 0.014618, 0.000456],
        [335.5, 0.39837, 0.00824, 0.101911, 0.000978, 0.211686, 0.043275, 0.024893, 0.000815],
        [436.5, 0.56743, 0.00958, 0.117412, 0.000860, 0.332863, 0.070587, 0.051570, 0.001503],
        [567.5, 0.76866, 0.01242, 0.132234, 0.000769, 0.434931, 0.115356, 0.107293, 0.002934],
        [738.0, 1.11010, 0.01650, 0.143214, 0.000642, 0.602030, 0.154926, 0.197053, 0.006334],
        [959.5, 1.66140, 0.02400, 0.156202, 0.000544, 0.754733, 0.207200, 0.361713, 0.016171],
        [1247.5, 2.52170, 0.04170, 0.175341, 0.000492, 1.029014, 0.287652, 0.681036, 0.054883],
        [1622.0, 4.58510, 0.09870, 0.283969, 0.000900, 1.357567, 0.410274, 1.295272, 0.301480],
        [2109.0, 12.26900, 0.40100, 1.363680, 0.003650, 1.850146, 0.657659, 2.534448, 3.738250],
        [2742.0, 165.6000, 23.60000, 54.69000, 2.310000, 2.629002, 1.117189, 4.545315, 183.2673],
    ]
)
ELL, DY2, SY2, DRC, _SRC, DCIB, DRS, DIR, DCN = T_B18.T
NFIT = 18
FSKY = 0.47
ACN = 0.903
N_M, N_Z, N_X = 50, 50, 100
M_NCDM = 0.06
SAMPLED = (
    "A_s",
    "n_s",
    "omega_b",
    "omega_cdm",
    "theta_s_100",
    "tau_reio",
    "B",
    "A_CIB",
    "A_IR",
    "A_RS",
)
DERIVED = ("H0", "sigma8", "Omega_m", "F")
COSMO_KEYS = SAMPLED[:7]

ell_fit = jnp.asarray(ELL[:NFIT], dtype=jnp.float32)
lf = ELL[:NFIT]
# Scale P0 inside the trispectrum call (T scales as P0^4 = 1e8) and divide PREF by 1e8.
# Without this, raw cov_cng(..., f_sky=1.0) drops to ~3.5e-39 at ell=959.5, below float32
# minimum normal (1.175e-38), which TPU hardware flushes to zero (FTZ) and biases F.
TRISP_P0_SCALE = 1e2
PREF = jnp.asarray(
    np.outer(lf * (lf + 1), lf * (lf + 1))
    / (4 * np.pi**2)
    / (4 * np.pi * FSKY)
    * (1e24 / TRISP_P0_SCALE**4),
    dtype=jnp.float32,
)
M_GAUSS = jnp.diag(jnp.asarray(SY2[:NFIT] ** 2, dtype=jnp.float32))
X_FG = jnp.asarray(np.column_stack([DCIB[:NFIT], DIR[:NFIT], DRS[:NFIT]]), dtype=jnp.float32)
D_OBS = jnp.asarray(DY2[:NFIT] - ACN * DCN[:NFIT], dtype=jnp.float32)
BND = slice(12, 19)
X_BND = jnp.asarray(np.column_stack([DCIB[BND], DIR[BND], DRS[BND]]), dtype=jnp.float32)
RHS_BND = jnp.asarray(DY2[BND] - DRC[BND] - ACN * DCN[BND], dtype=jnp.float32)

COSMO0 = CosmoPowerCosmology("ede:v2", f_ede=1e-3, m_ncdm=M_NCDM / 3)
MDEF = MassDefinition(delta=500, reference="critical")
P13 = dict(P0=6.41, c500=1.81, gamma=0.31, alpha=1.33, beta=4.13, P0_hexp=-1.0)
PROF0 = GNFWPressureProfile(x_range=(1e-6, 10.0), n_x=N_X, x_out=jnp.inf, **P13)
TRACER = tSZTracer(profile=PROF0, z_range=(0.0, 6.0))
pk_calc = Pk(include_2h=False, k_damp=0.0)
tk_calc = Tk(include_2h=False, include_3h=False, include_4h=False)


def theta_s_of(H0, c):
    return c.update(H0=H0).derived_parameters()["100*theta_s"]


def cosmo_of(A_s, n_s, omega_b, omega_cdm, theta_s_100, tau):
    """Four Newton steps on H0. The notebook uses the same solver."""
    c = COSMO0.update(A_s=A_s, n_s=n_s, omega_b=omega_b, omega_cdm=omega_cdm, tau=tau)

    def step(_, H0):
        return H0 - (theta_s_of(H0, c) - theta_s_100) / jax.grad(theta_s_of)(H0, c)

    return c.update(
        H0=jax.lax.fori_loop(0, 4, step, jnp.asarray(68.0, dtype=jnp.asarray(theta_s_100).dtype))
    )


def make_hm(cosmo):
    h = cosmo.H0 / 100.0
    return HaloModel(
        cosmology=cosmo,
        mass_def=MDEF,
        halo_mass_function=T08HaloMassFunction(),
        hm_consistency=False,
        m_range=(1e11 / h, 5e15 / h),
        n_m=N_M,
    )


def dl_tsz(halo_model, profile, ell):
    c_ell = cl(pk_calc, halo_model, ell, TRACER.update(profile=profile), n_z=N_Z)
    return ell * (ell + 1) / (2 * jnp.pi) * c_ell * jnp.float32(1e12)


def trispectrum(halo_model, profile, ell):
    scaled = profile.update(P0=profile.P0 * TRISP_P0_SCALE)
    raw = cov_cng(
        tk_calc, halo_model, ell, ell, TRACER.update(profile=scaled), n_z=N_Z, f_sky=1.0
    )
    return 4 * jnp.pi * raw


def tsz_model(theta):
    """Slow parameters -> (1e12 D_ell, trispectrum covariance piece, H0, sigma8)."""
    c = cosmo_of(*theta[:6])
    hm, prof = make_hm(c), PROF0.update(B=theta[6])
    spectrum = dl_tsz(hm, prof, ell_fit)
    cov = PREF * trispectrum(hm, prof, ell_fit)
    return spectrum, cov, c.H0, c.derived_parameters()["sigma8"]


# If set, the 1-halo trispectrum covariance is frozen (Carron 2013) and only
# the tSZ spectrum is recomputed. None means the Section-4 recomputed case.
FIXED_COV = None


def tsz_spectrum(theta):
    """Same as tsz_model, without rebuilding the trispectrum."""
    c = cosmo_of(*theta[:6])
    hm, prof = make_hm(c), PROF0.update(B=theta[6])
    return dl_tsz(hm, prof, ell_fit), c.H0, c.derived_parameters()["sigma8"]


def loglike_and_derived(x):
    """Full sampled vector -> (log-likelihood, derived [H0, sigma8, Omega_m, F])."""
    if FIXED_COV is None:
        spectrum, cov, H0, sigma8 = tsz_model(x[:7])
    else:
        spectrum, H0, sigma8 = tsz_spectrum(x[:7])
        cov = FIXED_COV
    amplitudes = x[7:10]
    finite = (
        jnp.all(jnp.isfinite(spectrum))
        & jnp.all(jnp.isfinite(cov))
        & jnp.isfinite(H0)
        & jnp.isfinite(sigma8)
    )
    # B18 Eq. (14): foregrounds plus correlated noise stay below the data minus clusters.
    violated = jnp.any(X_BND @ amplitudes >= RHS_BND)
    matrix = M_GAUSS + cov
    chol = jnp.linalg.cholesky(matrix)
    residual = D_OBS - spectrum - X_FG @ amplitudes
    solved = jax.scipy.linalg.solve_triangular(chol, residual, lower=True)
    loglike = jnp.float32(-0.5) * jnp.dot(solved, solved) - jnp.sum(jnp.log(jnp.diag(chol)))
    h = H0 / jnp.float32(100.0)
    omega_m = (x[2] + x[3] + jnp.float32(M_NCDM / 93.14)) / h**2
    F = sigma8 * (omega_m / x[6]) ** jnp.float32(0.40) * h ** jnp.float32(-0.21)
    derived = jnp.stack([H0, sigma8, omega_m, F])
    bad = violated | ~finite | ~jnp.all(jnp.isfinite(derived)) | ~jnp.isfinite(loglike)
    return jnp.where(bad, jnp.float32(-jnp.inf), loglike), jnp.where(bad, jnp.nan, derived)


tsz_model_jit = jax.jit(tsz_model)
loglike_batch = jax.jit(jax.vmap(loglike_and_derived))


class HMFastTSZ(Theory):
    """Host theory used to find the initial points. The chain itself uses the batch."""

    params = {**{k: None for k in COSMO_KEYS}, **{k: {"derived": True} for k in DERIVED}}

    def get_can_provide(self):
        return ["Dl_tsz", "M_trisp"]

    def calculate(self, state, want_derived=True, **p):
        theta = jnp.asarray([p[k] for k in COSMO_KEYS], dtype=jnp.float32)
        spectrum, cov, H0, sigma8 = (np.asarray(v) for v in tsz_model_jit(theta))
        if FIXED_COV is not None:
            cov = np.asarray(FIXED_COV)
        if not (
            np.all(np.isfinite(spectrum)) and np.all(np.isfinite(cov)) and np.isfinite(H0)
        ):
            return False
        h = float(H0) / 100.0
        omega_m = (p["omega_b"] + p["omega_cdm"] + M_NCDM / 93.14) / h**2
        state["Dl_tsz"] = spectrum
        state["M_trisp"] = cov
        state["derived"] = {
            "H0": float(H0),
            "sigma8": float(sigma8),
            "Omega_m": float(omega_m),
            "F": float(sigma8) * (omega_m / p["B"]) ** 0.40 * h**-0.21,
        }

    def get_Dl_tsz(self):
        return self.current_state["Dl_tsz"]

    def get_M_trisp(self):
        return self.current_state["M_trisp"]


class B18tSZ(Likelihood):
    params = {"A_CIB": None, "A_IR": None, "A_RS": None}
    speed = 1e6  # foreground algebra; the theory owns the slow evaluation

    def get_requirements(self):
        return {"Dl_tsz": None, "M_trisp": None}

    def logp(self, **p):
        amplitudes = np.array([p["A_CIB"], p["A_IR"], p["A_RS"]], dtype=np.float64)
        if np.any(np.asarray(X_BND) @ amplitudes >= np.asarray(RHS_BND)):
            return -np.inf
        matrix = np.asarray(M_GAUSS) + self.provider.get_M_trisp()
        chol = np.linalg.cholesky(matrix)
        residual = np.asarray(D_OBS) - self.provider.get_Dl_tsz() - np.asarray(X_FG) @ amplitudes
        solved = np.linalg.solve(chol, residual)
        return -0.5 * float(solved @ solved) - float(np.sum(np.log(np.diag(chol))))

    def logp_and_derived_sampled(self, x):
        """Called inside the batched sampler, on the full sampled vector."""
        return loglike_and_derived(x)


def uniform(lo, hi, loc, scale, proposal):
    return {
        "prior": {"min": lo, "max": hi},
        "proposal": proposal,
        "ref": {"dist": "norm", "loc": loc, "scale": scale},
    }


def cobaya_info():
    """Stop when the mean Gelman–Rubin statistic has been below 0.01 twice.

    The interval check uses 0.2, the same pair of thresholds as the notebook.
    """
    names = list(SAMPLED)
    return {
        "theory": {"hmfast_tsz": {"external": HMFastTSZ, "speed": 1.0}},
        "likelihood": {"b18_tsz": {"external": B18tSZ}},
        "params": {
            "A_s": uniform(1.8e-9, 2.7e-9, 2.1e-9, 0.05e-9, 0.05e-9),
            "n_s": uniform(0.8, 1.0, 0.96, 0.01, 0.02),
            "omega_b": uniform(0.0199, 0.0245, 0.0224, 0.0003, 0.0005),
            "omega_cdm": uniform(0.09, 0.15, 0.12, 0.004, 0.008),
            "theta_s_100": uniform(1.03, 1.05, 1.0418, 0.001, 0.002),
            "tau_reio": uniform(0.04, 0.12, 0.06, 0.008, 0.015),
            "B": uniform(1.11, 1.67, 1.41, 0.04, 0.08),
            "A_CIB": uniform(0, 10, 0.53, 0.05, 0.1),
            "A_IR": uniform(0, 10, 2.05, 0.05, 0.12),
            "A_RS": uniform(0, 10, 0.34, 0.05, 0.15),
            "H0": None,
            "sigma8": None,
            "Omega_m": None,
            "F": None,
        },
        "sampler": {
            "mcmc": {
                "n_chains": 4,
                "max_samples": float("inf"),
                "burn_in": 0,
                "learn_every": 100,
                "learn_proposal": True,
                # An incomplete starting covariance lowers the learn threshold to
                # learn_proposal_Rminus1_max_early. Keep that high so the proposal
                # is updated while R-1 is still large, then tightened to 0.01.
                "learn_proposal_Rminus1_max": 500,
                "learn_proposal_Rminus1_max_early": 500,
                "Rminus1_stop": 0.01,
                "Rminus1_cl_stop": 0.2,
                "output_every": 20,
                "measure_speeds": False,
                "oversample_power": 0,
                "drag": False,
                "seed": 11,
                "max_tries": 10000,
                # One block: every step varies the cosmology, so the step time
                # is the batched varying-cosmology evaluation.
                "blocking": [[1, names]],
            }
        },
    }


def time_cosmology(repeats=30):
    """Wall time of one cosmology versus a batch of four, after compilation."""
    theta = jnp.asarray(
        [2.1e-9, 0.96, 0.0224, 0.12, 1.0418, 0.06, 1.41], dtype=jnp.float32
    )
    batch = theta + jnp.asarray(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0.05e-9, 0.01, 0.0002, 0.002, 0.001, 0.005, 0.05],
            [-0.04e-9, -0.01, -0.0002, -0.002, -0.001, -0.004, -0.04],
            [0.02e-9, 0.005, 0.0001, -0.001, 0.0005, 0.002, 0.02],
        ],
        dtype=jnp.float32,
    )
    # Compilation.
    jax.block_until_ready(tsz_model_jit(theta))
    compiled_batch = jax.jit(jax.vmap(tsz_model))
    jax.block_until_ready(compiled_batch(batch))

    def elapsed(fn):
        jax.block_until_ready(fn())
        t0 = time.perf_counter()
        for _ in range(repeats):
            jax.block_until_ready(fn())
        return (time.perf_counter() - t0) / repeats

    one = elapsed(lambda: tsz_model_jit(theta))
    four = elapsed(lambda: compiled_batch(batch))
    return one, four


def best_theta_from_recomputed_chain(recomputed_dir="/home/ext_andyxlcnb_gmail_com/b18_batched_v2"):
    """Cosmology at the highest posterior sample of the recomputed-T run."""
    import glob

    files = sorted(glob.glob(os.path.join(recomputed_dir, "b18.[0-9].txt")))
    names = (
        "A_s",
        "n_s",
        "omega_b",
        "omega_cdm",
        "theta_s_100",
        "tau_reio",
        "B",
    )
    best = None
    for path in files:
        header = open(path).readline().lstrip("#").split()
        idx = {n: i for i, n in enumerate(header)}
        for line in open(path):
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != len(header):
                continue
            score = float(parts[idx["minuslogpost"]])
            if best is None or score < best[0]:
                best = (score, [float(parts[idx[n]]) for n in names])
    if best is None:
        raise RuntimeError("No recomputed-trispectrum chain to freeze the covariance at.")
    return best[0], jnp.asarray(best[1], dtype=jnp.float32)


def freeze_trispectrum(recomputed_dir, fixed_dir):
    """Evaluate T_ll' once, at the recomputed-run best fit, and hold it fixed."""
    global FIXED_COV
    score, theta = best_theta_from_recomputed_chain(recomputed_dir)
    _spectrum, cov, _h0, _s8 = tsz_model_jit(theta)
    jax.block_until_ready(cov)
    FIXED_COV = cov
    print(
        f"fixed trispectrum at -logpost {score:.3f}, theta {np.asarray(theta)}",
        flush=True,
    )
    np.save(os.path.join(fixed_dir, "fixed_trispectrum.npy"), np.asarray(cov))


def main():
    print("device", jax.devices(), flush=True)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-trispectrum", action="store_true")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--freeze-from", default="/home/ext_andyxlcnb_gmail_com/b18_batched_v2")
    args = parser.parse_args()

    fixed = args.fixed_trispectrum
    if fixed:
        outdir = args.outdir or "/home/ext_andyxlcnb_gmail_com/b18_fixedT_v2"
        os.makedirs(outdir, exist_ok=True)
        freeze_trispectrum(args.freeze_from, outdir)
        print("trispectrum covariance is fixed; only D_ell is recomputed", flush=True)
        print("stopping at R-1 = 0.01 (bounds R-1 = 0.2)", flush=True)
        info = cobaya_info()
        t0 = time.perf_counter()
        updated, sampler = cobaya_run(
            info,
            output=os.path.join(outdir, "b18"),
            force=True,
        )
        elapsed = time.perf_counter() - t0
        posterior = sampler._jax_posterior
        steps = posterior.n_evaluations
        print(f"cobaya wall: {elapsed:.1f} s for {steps} batched evaluations")
        print(f"per batched step: {elapsed / max(steps, 1) * 1e3:.3f} ms")
        print("R-1", float(sampler.Rminus1_last))
        samples = sampler.samples(combined=True, skip_samples=0.3, to_getdist=True)
        f_mean = float(samples.mean("F"))
        f_std = float(samples.std("F"))
        g_planck, sig_g = 0.568, 0.015
        b_rec = (g_planck / f_mean) ** (1 / 0.40)
        sig_b = b_rec * 2.5 * float(np.hypot(sig_g / g_planck, f_std / f_mean))
        print(f"F: {f_mean:.4f} +/- {f_std:.4f}   (B18 0.460 +/- 0.012)")
        print(f"B from F: {b_rec:.3f} +/- {sig_b:.3f}   (B18 1.71 +/- 0.17)")
        for name in ("A_CIB", "A_IR", "A_RS", "sigma8"):
            print(f"{name}: {float(samples.mean(name)):.4f} +/- {float(samples.std(name)):.4f}")
        del updated
        return
    outdir = args.outdir or "/home/ext_andyxlcnb_gmail_com/b18_batched_v2"
    os.makedirs(outdir, exist_ok=True)
    one, four = time_cosmology()
    print(f"one cosmology: {one * 1e3:.3f} ms", flush=True)
    print(f"four cosmologies, one batch: {four * 1e3:.3f} ms", flush=True)
    print(f"batch/one: {four / one:.2f}", flush=True)
    print("stopping at R-1 = 0.01 (bounds R-1 = 0.2)", flush=True)
    info = cobaya_info()
    t0 = time.perf_counter()
    updated, sampler = cobaya_run(
        info,
        output=os.path.join(outdir, "b18"),
        force=True,
    )
    elapsed = time.perf_counter() - t0
    posterior = sampler._jax_posterior
    steps = posterior.n_evaluations
    print(f"cobaya wall: {elapsed:.1f} s for {steps} batched evaluations")
    print(f"per batched step: {elapsed / max(steps, 1) * 1e3:.3f} ms")
    print(f"points/evaluation: {posterior.points_evaluated / max(steps, 1):.1f}")
    print("platforms", posterior.last_platforms, "dtype", posterior.last_dtype)
    print("R-1", float(sampler.Rminus1_last))
    samples = sampler.samples(combined=True, skip_samples=0.3, to_getdist=True)
    # B18 quotes B inferred from F and the Planck amplitude, not the sampled B prior.
    f_mean = float(samples.mean("F"))
    f_std = float(samples.std("F"))
    g_planck, sig_g = 0.568, 0.015
    b_rec = (g_planck / f_mean) ** (1 / 0.40)
    sig_b = b_rec * 2.5 * float(np.hypot(sig_g / g_planck, f_std / f_mean))
    print(f"F: {f_mean:.4f} +/- {f_std:.4f}   (B18 0.460 +/- 0.012)")
    print(f"B from F: {b_rec:.3f} +/- {sig_b:.3f}   (B18 1.71 +/- 0.17)")
    for name in ("A_CIB", "A_IR", "A_RS", "sigma8"):
        print(f"{name}: {float(samples.mean(name)):.4f} +/- {float(samples.std(name)):.4f}")
    del updated


if __name__ == "__main__":
    main()
