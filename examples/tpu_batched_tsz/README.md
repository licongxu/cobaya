# Batched 4-Chain Cobaya MCMC on TPU (Bolliet et al. 2018 tSZ)

`b18_tsz_batched.py` runs 4 independent Cobaya MCMC chains in a single Python process using `n_chains: 4` on one TPU/GPU accelerator via `hmfast` (`ede:v2`, float32 with `jax_default_matmul_precision="highest"`).

## Usage

```bash
# Recomputed 1-halo trispectrum covariance at every step:
python b18_tsz_batched.py --outdir b18_batched_v2

# Fixed trispectrum covariance (Carron 2013), frozen at the recomputed-T best fit:
python b18_tsz_batched.py --fixed-trispectrum --freeze-from b18_batched_v2 --outdir b18_fixedT_v2
```

Includes the `TRISP_P0_SCALE = 1e2` rescaling inside `trispectrum()` to prevent TPU float32 flush-to-zero (FTZ) underflow at high multipoles (`ell = 567.5-959.5`).
