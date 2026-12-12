"""DES Y3 3x2pt (MagLim, NLA) + shear-ratio, four Cobaya chains in one TPU process.

Matches the exact cosmology, Takahashi halofit, full-sky bin-averaged 3x2pt +
shear-ratio likelihood, 28 priors (12 uniform + 16 truncated normal), and -4 ln(h)
Jacobian of des_y3_nuts.ipynb, using Batched Cobaya (n_chains=4, float32 on TPU).
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault(
    "HMFAST_DATA_PATH",
    os.path.join(os.path.expanduser("~"), ".cache", "hmfast"),
)
sys.path.insert(0, "/home/ext_andyxlcnb_gmail_com/cobaya")

import jax
import jax.numpy as jnp
import numpy as np
from cobaya.likelihood import Likelihood
from cobaya.run import run as cobaya_run
from cobaya.theory import Theory

jax.config.update("jax_default_matmul_precision", "highest")
os.chdir("/home/ext_andyxlcnb_gmail_com")

# Load exact halofit, des_cosmology, theory, loglike from des_y3_nuts.ipynb
_nb = json.load(open("/home/ext_andyxlcnb_gmail_com/des_y3_nuts.ipynb"))
_ns = {}
for _idx in (1, 3, 5, 7):
    _src = "".join(line for line in _nb["cells"][_idx]["source"] if not line.strip().startswith("!"))
    exec(_src, _ns)

BOX = _ns["BOX"]
des_cosmology = _ns["des_cosmology"]
_loglike_dict = _ns["loglike"]

FLAT = dict(
    omb=BOX["omega_b"],
    omc=BOX["omega_cdm"],
    h=(0.55, 0.91),
    ns=(0.87, 1.07),
    As9=(0.5, 5.0),
    mnu=(0.06, 0.6),
    A1=(-5.0, 5.0),
    alpha1=(-5.0, 5.0),
    b1=(0.8, 3.0),
    b2=(0.8, 3.0),
    b3=(0.8, 3.0),
    b4=(0.8, 3.0),
)
GAUSS = dict(  # mean, sigma, lower, upper
    dzl1=(-0.009, 0.007, -0.05, 0.05),
    dzl2=(-0.035, 0.011, -0.05, 0.05),
    dzl3=(-0.005, 0.006, -0.05, 0.05),
    dzl4=(-0.007, 0.006, -0.05, 0.05),
    wl1=(0.975, 0.062, 0.1, 1.9),
    wl2=(1.306, 0.093, 0.1, 1.9),
    wl3=(0.87, 0.054, 0.1, 1.9),
    wl4=(0.918, 0.051, 0.1, 1.9),
    dzs1=(0.0, 0.018, -0.1, 0.1),
    dzs2=(0.0, 0.015, -0.1, 0.1),
    dzs3=(0.0, 0.011, -0.1, 0.1),
    dzs4=(0.0, 0.017, -0.1, 0.1),
    m1=(-0.0063, 0.0091, -0.1, 0.1),
    m2=(-0.0198, 0.0078, -0.1, 0.1),
    m3=(-0.0241, 0.0076, -0.1, 0.1),
    m4=(-0.0369, 0.0076, -0.1, 0.1),
)
SAMPLED = tuple(FLAT.keys()) + tuple(GAUSS.keys())
DERIVED = ("Om", "Ob", "sigma8", "S8")


def loglike_and_derived(x):
    """Full 28-param sampled vector -> (loglike - 4 ln h, [Om, Ob, sigma8, S8])."""
    p = {name: x[i] for i, name in enumerate(SAMPLED)}
    h = p["h"]
    Om = (p["omc"] + p["omb"] + p["mnu"] / jnp.float32(93.14)) / (h * h)
    Ob = p["omb"] / (h * h)
    p["Om"] = Om
    p["Ob"] = Ob
    inside = (Om >= jnp.float32(0.1)) & (Om <= jnp.float32(0.9)) & (Ob >= jnp.float32(0.03)) & (Ob <= jnp.float32(0.07))
    ll = _loglike_dict(p) - jnp.float32(4.0) * jnp.log(h)
    s8 = des_cosmology(p).sigma8(jnp.float32(0.0))
    S8 = s8 * jnp.sqrt(Om / jnp.float32(0.3))
    derived = jnp.stack([Om, Ob, s8, S8])
    ok = inside & jnp.isfinite(ll) & jnp.all(jnp.isfinite(derived))
    return jnp.where(ok, ll, jnp.float32(-jnp.inf)), jnp.where(ok, derived, jnp.nan)


_ll_single_jit = jax.jit(loglike_and_derived)
_ll_batch_jit = jax.jit(jax.vmap(loglike_and_derived))


class DESY3Like(Likelihood):
    params = {**{k: None for k in SAMPLED}, **{k: {"derived": True} for k in DERIVED}}

    def logp(self, _derived=None, **p):
        x = jnp.asarray([p[k] for k in SAMPLED], dtype=jnp.float32)
        ll, der = _ll_single_jit(x)
        ll_f = float(np.asarray(ll))
        der_np = np.asarray(der, dtype=np.float64)
        if _derived is not None:
            for i, name in enumerate(DERIVED):
                _derived[name] = float(der_np[i])
        return ll_f

    def logp_and_derived_sampled(self, x):
        return loglike_and_derived(x)


def cobaya_info(n_chains=4, r_stop=0.03, r_cl_stop=0.2, seed=11, max_samples=50000):
    params = {}
    # Reasonable initial reference & proposal widths around DES Y3 MagLim posterior
    flat_ref = dict(
        omb=(0.0225, 0.0005, 0.0010),
        omc=(0.1350, 0.0060, 0.0100),
        h=(0.690, 0.020, 0.030),
        ns=(0.965, 0.015, 0.025),
        As9=(1.60, 0.12, 0.18),
        mnu=(0.12, 0.03, 0.06),
        A1=(0.20, 0.15, 0.25),
        alpha1=(-1.0, 0.6, 1.0),
        b1=(1.45, 0.06, 0.08),
        b2=(1.75, 0.07, 0.10),
        b3=(1.80, 0.07, 0.10),
        b4=(1.90, 0.07, 0.10),
    )
    for k, (lo, hi) in FLAT.items():
        loc, ref_s, prop_s = flat_ref[k]
        params[k] = {
            "prior": {"min": float(lo), "max": float(hi)},
            "ref": {"dist": "norm", "loc": loc, "scale": ref_s},
            "proposal": prop_s,
        }
    for k, (mu, sig, lo, hi) in GAUSS.items():
        a, b = (lo - mu) / sig, (hi - mu) / sig
        params[k] = {
            "prior": {"dist": "truncnorm", "a": a, "b": b, "loc": mu, "scale": sig},
            "ref": {"dist": "norm", "loc": mu, "scale": 0.4 * sig},
            "proposal": 0.8 * sig,
        }
    for k in DERIVED:
        params[k] = None

    return {
        "likelihood": {"des_y3": {"external": DESY3Like}},
        "params": params,
        "sampler": {
            "mcmc": {
                "n_chains": n_chains,
                "max_samples": max_samples,
                "burn_in": 0,
                "learn_every": 150,
                "learn_proposal": True,
                "learn_proposal_Rminus1_max": 500,
                "learn_proposal_Rminus1_max_early": 500,
                "Rminus1_stop": r_stop,
                "Rminus1_cl_stop": r_cl_stop,
                "output_every": 20,
                "measure_speeds": False,
                "oversample_power": 0,
                "drag": False,
                "seed": seed,
                "max_tries": 10000,
                "blocking": [[1, list(SAMPLED)]],
            }
        },
    }


def benchmark_1_vs_n(n_chains=4, repeats=20):
    x0 = jnp.asarray([
        0.0225, 0.1350, 0.69, 0.965, 1.60, 0.12, 0.20, -1.0, 1.45, 1.75, 1.80, 1.90,
        *[v[0] for v in GAUSS.values()],
    ], dtype=jnp.float32)
    xb = jnp.tile(x0[None, :], (n_chains, 1))
    jax.block_until_ready(_ll_single_jit(x0))
    jax.block_until_ready(_ll_batch_jit(xb))
    t0 = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(_ll_single_jit(x0))
    one_ms = (time.perf_counter() - t0) / repeats * 1e3
    t1 = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(_ll_batch_jit(xb))
    n_ms = (time.perf_counter() - t1) / repeats * 1e3
    ll0, der0 = _ll_single_jit(x0)
    print(f"one cosmology: {one_ms:.3f} ms", flush=True)
    print(f"{n_chains} cosmologies, one batch: {n_ms:.3f} ms (ratio {n_ms / one_ms:.2f}x)", flush=True)
    print(f"init point loglike-4lnh = {float(ll0):.2f}, [Om, Ob, s8, S8] = {np.round(np.asarray(der0), 4)}", flush=True)


def summarize(outdir):
    files = sorted(glob.glob(os.path.join(outdir, "des.[0-9]*.txt")))
    if not files:
        return
    cols = open(files[0]).readline().lstrip("#").split()
    rows = []
    for f in files:
        arr = np.loadtxt(f)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows.append(arr[len(arr) // 3 :])
    ch = np.vstack(rows)
    w = ch[:, 0]
    w = w / w.sum()
    print(f"=== DES Y3 Posterior Summary ({len(ch)} unique post-burn-in rows) ===", flush=True)
    for k in ("Om", "sigma8", "S8", "h", "A1", "b1", "b2", "b3", "b4"):
        v = ch[:, cols.index(k)]
        m = float(np.sum(w * v))
        s = float(np.sqrt(np.sum(w * (v - m) ** 2)))
        print(f"  {k:7s}: {m:.4f} +/- {s:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="/home/ext_andyxlcnb_gmail_com/des_y3_cobaya")
    p.add_argument("--n-chains", type=int, default=4)
    p.add_argument("--r-stop", type=float, default=0.02)
    p.add_argument("--max-samples", type=int, default=40000)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()

    print("device", jax.devices(), flush=True)
    benchmark_1_vs_n(args.n_chains)
    os.makedirs(args.outdir, exist_ok=True)
    info = cobaya_info(
        n_chains=args.n_chains,
        r_stop=args.r_stop,
        seed=args.seed,
        max_samples=args.max_samples,
    )
    info["output"] = os.path.join(args.outdir, "des")
    info["force"] = True

    t0 = time.perf_counter()
    _upd, sampler = cobaya_run(info)
    wall = time.perf_counter() - t0
    post = sampler._jax_posterior
    print(f"cobaya wall: {wall:.1f} s for {post.n_evaluations} batched evaluations", flush=True)
    print(f"per batched step: {wall / max(post.n_evaluations, 1) * 1e3:.3f} ms", flush=True)
    print(f"points/evaluation: {post.points_evaluated / max(post.n_evaluations, 1):.1f}", flush=True)
    print(f"R-1 {sampler.Rminus1_last}", flush=True)
    summarize(args.outdir)


if __name__ == "__main__":
    main()
