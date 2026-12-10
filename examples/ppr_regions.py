"""Paired-pulse facilitation in two brain regions, from the same deposit.

Paired-pulse ratio (response 2 / response 1) is an inverse readout of
presynaptic release probability: a terminal that released little on the first
pulse has vesicles left and residual calcium to use them, so it facilitates.

This script runs the same measurement over the hippocampal and perirhinal
paired-pulse files of the Keith et al. 2025 deposit and plots them together.
Nothing in the code is region-specific - any difference in the output is a
difference in the synapses.

    python examples/ppr_regions.py --data <unzipped Dryad folder>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plasticity_analyzer.core.io_curve import curve_by_group  # noqa: E402
from plasticity_analyzer.io.wide_table import load_wide_conditions  # noqa: E402

REGIONS = {
    "hippocampus (SC-CA1)": ("PPR_-_Slope_-_Hipp.txt", "#1F6FB2"),
    "perirhinal cortex (L2/3)": ("PPR_-_Slope_-_PRC.txt", "#E07A3F"),
}


def region_curve(path: Path):
    """Pool every slice in the file, regardless of genotype, into one curve.

    Genotype is a separate question; here the comparison is between regions,
    so each region's slices are pooled and treated as one sample.
    """
    table = load_wide_conditions(path, value_name="ppr")
    table["group"] = "all"
    curve = curve_by_group(table, value_col="ppr").sort_values("condition")
    return curve, int(table["slice"].nunique())


def build(data_dir: Path, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    notes = []

    for label, (fname, colour) in REGIONS.items():
        curve, n_slices = region_curve(data_dir / fname)
        x, y, e = curve["condition"].to_numpy(), curve["mean"].to_numpy(), \
            curve["sem"].to_numpy()
        ax.errorbar(x, y, yerr=e, color=colour, lw=2.2, marker="o", ms=5.5,
                    capsize=3, label=f"{label}   n = {n_slices}")
        peak = int(x[np.argmax(y)])
        ax.annotate(f"peak {peak} ms\n{y.max():.2f}",
                    xy=(peak, y.max()), xytext=(peak + 18, y.max() + 0.07),
                    color=colour, fontsize=9, ha="left",
                    arrowprops=dict(arrowstyle="-", color=colour, lw=1.0, alpha=0.6))
        notes.append(f"{label}: peak {peak} ms, ratio {y.max():.2f}, n = {n_slices}")

    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.02, hi + 0.14)   # headroom so the peak labels clear the title
    ax.axhline(1.0, color="0.75", lw=0.9, ls="--", zorder=0)
    ax.text(ax.get_xlim()[1], 1.0, " no change ", va="center", ha="right",
            fontsize=8, color="0.55")
    ax.set_xlabel("interstimulus interval (ms)")
    ax.set_ylabel("paired-pulse ratio\n(pulse 2 / pulse 1)")
    ax.set_title("Same code, two regions, different synapses", fontsize=11.5, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(0.012, 0.012,
             "Keith et al. 2025, Dryad doi:10.5061/dryad.6djh9w1c8 (CC0). "
             "Facilitation is an inverse readout of release probability.",
             fontsize=7, color="0.5")
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    for line in notes:
        print(line)
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path,
                    help="unzipped Dryad folder")
    ap.add_argument("-o", "--out", default="docs/images/ppr_regions.png", type=Path)
    args = ap.parse_args()
    build(args.data, args.out)


if __name__ == "__main__":
    main()
