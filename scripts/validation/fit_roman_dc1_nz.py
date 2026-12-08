"""Fit the Roman HLIS DC1 tomographic n(z) with the built-in cosmicjellyfish model.

The DC1 tables (``challenge1.nz``: columns ``z n1..n8``) are reproduced with the same
analytic ingredients the library uses for photometric surveys: a Smail-type
``dN/dz = (z/z0)^2 exp[-(z/z0)^ngamma]`` (``z0 = zm/sqrt(2)``), top-hat bins with FREE
edges and the two-Gaussian photo-z kernel of
``cosmicjellyfish.LSSsurvey.photo_window.GalaxyPhotoDist.ngal_photoz``.

Usage
-----
    uv run python scripts/validation/fit_roman_dc1_nz.py PATH/TO/challenge1.nz \
        [--plot OUT.png] [--zmax 4.0]

The best-fit values are printed in a form that can be pasted into
``Roman-Photometric-HLIS-Medium-DC1.yaml``. For the shipped DC1 table the fit is exact
(z0 = 0.166, ngamma = 0.721, sigma = 0.05(1+z), edges 0, .43, .64, .84, 1.06, 1.31, 1.64,
2.17, 4.0); ``fout`` is degenerate there because sigma_o = sigma_b and zo = zb.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

DEFAULT_NZ = os.path.join(
    "NancyGraceRoman",
    "roman_cpip_data_challenge",
    "data_challenge1_fourier_medium",
    "challenge1.nz",
)
N_BINS = 8
FLOOR = 0.01  # relative floor on the residual weights (fraction of the peak)


def smail(z: np.ndarray, zm: float, ngamma: float) -> np.ndarray:
    z0 = zm / np.sqrt(2.0)
    return (z / z0) ** 2 * np.exp(-((z / z0) ** ngamma))


def binned_photoz(z, zm, ngamma, sigma_b, sigma_o, fout, edges, zo=0.0, zb=0.0, co=1.0, cb=1.0):
    """Unit-area n_i(z) for each bin, mirroring ``GalaxyPhotoDist.ngal_photoz``."""
    dndz = smail(z, zm, ngamma)
    out = []
    for i in range(1, len(edges)):
        lo, hi = edges[i - 1], edges[i]
        s = np.sqrt(0.5) / (1.0 + z)
        t1 = cb * fout * erf(s * (z - zo - co * lo) / sigma_o)
        t2 = -cb * fout * erf(s * (z - zo - co * hi) / sigma_o)
        t3 = co * (1 - fout) * erf(s * (z - zb - cb * lo) / sigma_b)
        t4 = -co * (1 - fout) * erf(s * (z - zb - cb * hi) / sigma_b)
        n = dndz * (t1 + t2 + t3 + t4) / (2 * co * cb)
        out.append(n / np.trapezoid(n, z))
    return np.array(out)


def unpack(p, zmax):
    zm, ng, sb, fout = p[:4]
    edges = np.concatenate([[0.0], p[4:], [zmax]])
    return zm, ng, sb, fout, edges


def fit(z, y, zmax):
    peak = y.max()

    def resid(p):
        zm, ng, sb, fout, edges = unpack(p, zmax)
        m = binned_photoz(z, zm, ng, sb, sb, fout, edges)
        return ((m - y) / (y + FLOOR * peak)).ravel()

    p0 = np.array([0.6, 1.0, 0.05, 0.05, 0.42, 0.63, 0.84, 1.06, 1.31, 1.64, 2.18])
    lo = [0.2, 0.5, 0.01, 0.0] + [0.02] * 7
    hi = [1.0, 3.0, 0.15, 0.6] + [3.9] * 7
    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale=0.1)
    return sol, unpack(sol.x, zmax), resid(sol.x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nz_file", nargs="?", default=DEFAULT_NZ)
    ap.add_argument("--zmax", type=float, default=4.0, help="upper edge of the last bin")
    ap.add_argument("--plot", default=None, help="optional output PNG")
    args = ap.parse_args()

    data = np.loadtxt(args.nz_file)
    z, y = data[:, 0], data[:, 1 : 1 + N_BINS].T
    y = y / np.trapezoid(y, z, axis=1)[:, None]

    sol, (zm, ng, sb, fout, edges), r = fit(z, y, args.zmax)
    model = binned_photoz(z, zm, ng, sb, sb, fout, edges)
    print(f"weighted rms residual : {np.sqrt(np.mean(r**2)):.4f}")
    print(f"zm={zm:.4f} ngamma={ng:.4f} sigma_b=sigma_o={sb:.4f} fout={fout:.4f}")
    print("z_bins:", [round(float(e), 3) for e in edges])
    for i in range(N_BINS):
        sel = y[i] > 0.05 * y[i].max()
        frac = np.sqrt(np.mean(((model[i] - y[i])[sel] / y[i][sel]) ** 2))
        med = z[np.searchsorted(np.cumsum(y[i]) / np.sum(y[i]), 0.5)]
        print(f"bin {i + 1}: frac rms (>5% of peak) = {frac:.3f}, DC1 median z ~ {med:.3f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for i in range(N_BINS):
            c = f"C{i}"
            ax[0].plot(z, y[i], c=c, lw=2, alpha=0.5)
            ax[0].plot(z, model[i], c=c, ls="--")
            ax[1].plot(z, model[i] / np.maximum(y[i], 1e-12) - 1, c=c)
        ax[0].set(xlabel="z", ylabel="n_i(z)", xlim=(0, 3.5), title="DC1 (solid) vs fit (dashed)")
        ax[1].set(xlabel="z", ylabel="fit/DC1 - 1", xlim=(0, 3.5), ylim=(-0.5, 0.5))
        ax[1].axhline(0, c="k", lw=0.5)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print("saved", args.plot)


if __name__ == "__main__":
    main()
