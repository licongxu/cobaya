"""Build des_y3_data.npz from official DES Y3 MagLim FITS + shear ratio pkl + CosmoSIS configs."""
import os
import pickle
import numpy as np
from astropy.io import fits
import astropy.units as u
import astropy.constants as const
from scipy.integrate import quad, simpson
from scipy.interpolate import InterpolatedUnivariateSpline

RAW = "/home/ext_andyxlcnb_gmail_com/des_y3_raw"
OUT = "/home/ext_andyxlcnb_gmail_com/des_y3_data.npz"


def parse_scale_cuts(path):
    cuts = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";") or line.startswith("["):
                continue
            k, v = [s.strip() for s in line.split("=", 1)]
            if k.startswith("angle_range_"):
                parts = k.split("_")
                stat = parts[2]
                b1, b2 = int(parts[3]), int(parts[4])
                lo, hi = [float(x) for x in v.split()]
                cuts[(stat, b1, b2)] = (lo, hi)
    return cuts


def compute_sigcrit_inv_fid(z_lens, nz_lens, z_source, nz_source, omega_m=0.3, H0=69.0):
    """Exact match to CosmoSIS add_gammat_point_mass.py (use_fiducial=True)."""
    sigcrit_inv_fac = ((4 * np.pi * const.G) / (const.c**2)).to(u.Mpc / u.M_sun).value
    c_kms = 299792.458
    omega_l = 1.0 - omega_m
    z_grid = np.linspace(0.0, 6.2, 1000)
    chi_grid = np.array([
        quad(lambda z: (c_kms / H0) / np.sqrt(omega_l + omega_m * (1 + z) ** 3), 0.0, zf)[0]
        for zf in z_grid
    ])
    chi_of_z = InterpolatedUnivariateSpline(z_grid, chi_grid * (H0 / 100.0))

    # CosmoSIS add_gammat_point_mass.py drops index 0 (z=0) to avoid 1/chi(0)^2
    zl = z_lens[1:] if z_lens[0] == 0.0 else z_lens
    zs = z_source[1:] if z_source[0] == 0.0 else z_source
    chi_l = chi_of_z(zl)
    chi_s = chi_of_z(zs)
    num = np.maximum(chi_s[None, :] - chi_l[:, None], 0.0)

    out = {}
    for l in range(4):
        nzl = nz_lens[l][1:] if z_lens[0] == 0.0 else nz_lens[l]
        for s in range(4):
            nzs = nz_source[s][1:] if z_source[0] == 0.0 else nz_source[s]
            int_s = simpson(nzs[None, :] * (num / chi_s[None, :]), x=zs, axis=1)
            Is = sigcrit_inv_fac * chi_l * (1.0 + zl) * int_s
            beta = simpson(nzl * Is / (chi_l**2), x=zl)
            out[(l + 1, s + 1)] = 1e13 * float(beta)
    return out


def main():
    cuts = parse_scale_cuts(os.path.join(RAW, "des-y3-maglim-scale-cuts.ini"))
    with fits.open(os.path.join(RAW, "2pt_maglim.fits")) as hdul:
        cov_full = np.asarray(hdul["COVMAT"].data, dtype=np.float64)
        starts = {}
        for i in range(4):
            starts[hdul["COVMAT"].header[f"NAME_{i}"]] = int(hdul["COVMAT"].header[f"STRT_{i}"])

        # theta edges from xip (arcmin -> degrees)
        xip_tab = hdul["xip"].data
        theta_edges_deg = np.append(xip_tab["ANGLEMIN"][:20], xip_tab["ANGLEMAX"][19]) / 60.0

        # n(z): prepend z=0 with nz=0 like CosmoSIS load_nz_fits, normalize with trapezoid
        nzl_tab = hdul["nz_lens"].data
        nzs_tab = hdul["nz_source"].data
        z_lens = np.concatenate([[0.0], np.asarray(nzl_tab["Z_MID"], dtype=np.float64)])
        z_source = np.concatenate([[0.0], np.asarray(nzs_tab["Z_MID"], dtype=np.float64)])
        nz_lens = np.stack([
            np.concatenate([[0.0], np.asarray(nzl_tab[f"BIN{i}"], dtype=np.float64)])
            for i in range(1, 5)
        ])
        nz_source = np.stack([
            np.concatenate([[0.0], np.asarray(nzs_tab[f"BIN{i}"], dtype=np.float64)])
            for i in range(1, 5)
        ])
        for arr, z in [(nz_lens, z_lens), (nz_source, z_source)]:
            for i in range(4):
                arr[i] /= np.trapezoid(arr[i], z)

        # Column index maps matching des_y3_nuts.ipynb
        xi_pairs = [(i, j) for i in range(4) for j in range(i + 1)]
        xi_col = {(min(i, j) + 1, max(i, j) + 1): idx for idx, (i, j) in enumerate(xi_pairs)}

        keep_cov_idx = []
        data_vals = []
        stat_list = []
        tbin_list = []
        col_list = []
        ang_rad_list = []
        b1_list = []
        b2_list = []

        for stat in ("xip", "xim", "gammat", "wtheta"):
            tab = hdul[stat].data
            st = starts[stat]
            for row_i, row in enumerate(tab):
                b1, b2 = int(row["BIN1"]), int(row["BIN2"])
                ang = float(row["ANG"])  # arcmin
                ab = int(row["ANGBIN"])
                val = float(row["VALUE"])
                lo, hi = cuts.get((stat, b1, b2), (0.0, 999.0))
                if not (ang > lo and ang < hi):
                    continue
                if stat in ("xip", "xim"):
                    c = xi_col[(min(b1, b2), max(b1, b2))]
                elif stat == "gammat":
                    if b1 > 4 or b2 > 4:
                        continue
                    c = 4 * (b1 - 1) + (b2 - 1)
                elif stat == "wtheta":
                    if b1 != b2 or b1 > 4:
                        continue
                    c = b1 - 1
                keep_cov_idx.append(st + row_i)
                data_vals.append(val)
                stat_list.append(stat)
                tbin_list.append(ab)
                col_list.append(c)
                ang_rad_list.append(np.radians(ang / 60.0))
                b1_list.append(b1)
                b2_list.append(b2)

    keep_cov_idx = np.asarray(keep_cov_idx, dtype=int)
    data_vec = np.asarray(data_vals, dtype=np.float64)
    stat_arr = np.asarray(stat_list)
    tbin_arr = np.asarray(tbin_list, dtype=int)
    col_arr = np.asarray(col_list, dtype=int)
    ang_rad = np.asarray(ang_rad_list, dtype=np.float64)
    b1_arr = np.asarray(b1_list, dtype=int)
    b2_arr = np.asarray(b2_list, dtype=int)

    cov_cut = cov_full[np.ix_(keep_cov_idx, keep_cov_idx)]
    icov_orig = np.linalg.inv(cov_cut)

    # Point-mass marginalization (exact match to 2pt_point_mass.py, sigma_a = 10000.0)
    sigcrit = compute_sigcrit_inv_fid(z_lens, nz_lens, z_source, nz_source, omega_m=0.3, H0=69.0)
    U = np.zeros((len(data_vec), 4), dtype=np.float64)
    for l in range(1, 5):
        for s in range(1, 5):
            sel = (stat_arr == "gammat") & (b1_arr == l) & (b2_arr == s)
            U[sel, l - 1] = (ang_rad[sel] ** -2) * sigcrit[(l, s)]
    V = U.T
    sigma_a = 10000.0
    X = (sigma_a**-2) * np.eye(4) + V @ icov_orig @ U
    icov_pm = icov_orig - icov_orig @ U @ np.linalg.inv(X) @ V @ icov_orig
    icov_pm = 0.5 * (icov_pm + icov_pm.T)

    # Shear ratio likelihood (exact match to shear_ratio_likelihood.py & des-y3-maglim.ini)
    with open(os.path.join(RAW, "maglim_sr.pkl"), "rb") as f:
        sr = pickle.load(f)
    theta_sr = np.asarray(sr["theta_data"], dtype=np.float64)
    theta_min = [
        [8.47, 6.07, 4.34],
        [8.47, 6.07, 4.34],
        [2.5, 2.5, 4.34],
    ]
    theta_max = [25.4, 18.26, 13.03]
    sr_num, sr_den, sr_weights = [], [], []
    n = 0
    for l in range(3):
        for s in range(3):
            mask = (theta_sr > theta_min[s][l]) & (theta_sr <= theta_max[l])
            P = np.asarray(sr["inv_cov_individual_ratios"][n], dtype=np.float64)[mask][:, mask]
            ones = np.ones(P.shape[0], dtype=np.float64)
            w_sub = (P @ ones) / float(ones @ P @ ones)
            w_full = np.zeros(len(theta_sr), dtype=np.float64)
            w_full[mask] = w_sub
            sr_num.append(4 * l + s)
            sr_den.append(4 * l + 3)
            sr_weights.append(w_full)
            n += 1

    sr_data = np.asarray(sr["measured_ratios"], dtype=np.float64)
    sr_icov = np.linalg.inv(np.asarray(sr["ratio_cov"], dtype=np.float64))
    sr_icov = 0.5 * (sr_icov + sr_icov.T)

    np.savez(
        OUT,
        theta_edges_xip=theta_edges_deg,
        alpha_mag=np.array([1.21, 1.15, 1.88, 1.97], dtype=np.float64),
        z_piv=np.float64(0.62),
        z_lens=z_lens,
        nz_lens=nz_lens,
        z_source=z_source,
        nz_source=nz_source,
        data=data_vec,
        icov=icov_pm,
        stat=stat_arr,
        tbin=tbin_arr,
        col=col_arr,
        sr_num=np.asarray(sr_num, dtype=int),
        sr_den=np.asarray(sr_den, dtype=int),
        sr_weights=np.asarray(sr_weights, dtype=np.float64),
        sr_data=sr_data,
        sr_icov=sr_icov,
    )
    counts = {k: int((stat_arr == k).sum()) for k in ("xip", "xim", "gammat", "wtheta")}
    print(f"Wrote {OUT}: total={len(data_vec)} points {counts}, sr={len(sr_data)}")
    eigs = np.linalg.eigvalsh(icov_pm)
    print(f"icov_pm min eig={eigs.min():.3e}, max eig={eigs.max():.3e}")
    print(f"sr_icov min eig={np.linalg.eigvalsh(sr_icov).min():.3e}")


if __name__ == "__main__":
    main()
