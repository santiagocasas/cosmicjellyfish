"""Plot the tomographic n(z) of the shipped Roman HLIS DC1 photometric specification.

The curves are built with the library's own ``GalaxyPhotoDist`` from the survey YAML, so the
figure shows exactly what a ``surveyName="Roman"`` forecast uses.

Usage
-----
    uv run python scripts/validation/plot_roman_nz.py [OUT.png]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cosmicjellyfish.fishermatrix.cosmicfish import FisherMatrix  # noqa: E402
from cosmicjellyfish.LSSsurvey.photo_window import GalaxyPhotoDist  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "docs" / "source" / "_static" / "roman" / "roman_hlis_nz.png"


def main(out: Path) -> None:
    fisher = FisherMatrix(
        options={
            "code": "symbolic",
            "feedback": 0,
            "survey_name_photo": "Roman-Photometric-HLIS-Medium-DC1",
            "survey_name_spectro": False,
        },
        observables=["GCph", "WL"],
        surveyName="Roman",
    )
    window = GalaxyPhotoDist(fisher.photopars, specifications=fisher.specs)
    edges = fisher.specs["z_bins_WL"]
    z = np.linspace(0.001, 3.5, 700)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i in range(1, len(edges)):
        n = np.asarray(window.norm_ngal_photoz(z, i, "WL"))
        ax.plot(z, n, label=f"bin {i}")
    ax.set_xlim(0, 3.5)
    ax.set_xlabel("z")
    ax.set_ylabel(r"$n_i(z)$ (unit area)")
    ax.set_title("Roman HLIS Medium DC1: 8 equal-number tomographic bins")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
