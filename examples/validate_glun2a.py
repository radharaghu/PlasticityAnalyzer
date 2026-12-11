"""Second-lab validation: GluN2A knockout LTP in organotypic hippocampal slices.

An independent test of the pipeline. Everything about this dataset differs
from the Keith et al. deposit the package was first validated on:

    different lab          different mouse line (GluN2A KO, not Scn2a/Fmr1/Cdkl5)
    different preparation  organotypic slice culture, not acute slices
    different file format  one Excel workbook, not tab-separated text
    different binning      2 min bins over -26..+60 min

Nothing in the analysis was changed to accommodate it; the only new code is
the Excel reader, because the file format is genuinely different. If the
pipeline recovers the published difference without the analysis being touched,
that is evidence the analysis is not tuned to one deposit.

Data: figshare.com/articles/dataset/LTP/6941474 (doi:10.6084/m9.figshare.6941474)

    python examples/validate_glun2a.py --data <folder holding LTP_and_IO.xlsx>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

from plasticity_analyzer.analyze import analyze_recording, summarise_groups  # noqa: E402
from plasticity_analyzer.core.io_curve import curve_by_group  # noqa: E402
from plasticity_analyzer.core.timecourse import group_timecourse  # noqa: E402
from plasticity_analyzer.io.excel import (read_grouped_sheet,  # noqa: E402
                                          recordings_from_sheet)

WORKBOOK = "LTP_and_IO.xlsx"
BASELINE_LEN = 26.0            # the deposit's baseline runs -26 .. 0 min
EARLY, LATE = (2.0, 12.0), (50.0, 60.0)
WT, KO = "Wild-type", "GluN2A ko"
COLOURS = {WT: "#1F6FB2", KO: "#D1495B"}


def _ttest(table: pd.DataFrame, column: str):
    a = table.loc[table["group"] == WT, column].to_numpy()
    b = table.loc[table["group"] == KO, column].to_numpy()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return a, b, float(t), float(p)


def _fmt(values) -> str:
    return f"{np.mean(values):.0f} +/- {stats.sem(values):.0f}%  (n = {len(values)})"


def analyse(data_dir: Path):
    path = data_dir / WORKBOOK
    recs = recordings_from_sheet(path, sheet="LTP", measure="slope", units="%",
                                 region="CA1", protocol="theta_burst")
    rows = [analyze_recording(r, baseline_len=BASELINE_LEN, windows=(EARLY, LATE))
            for r in recs]
    table = pd.DataFrame(rows)
    return recs, table, path


def report(recs, table: pd.DataFrame, data_dir: Path, out_path: Path) -> None:
    early_lbl = f"{EARLY[0]:g}-{EARLY[1]:g} min"
    late_lbl = f"{LATE[0]:g}-{LATE[1]:g} min"

    print("=" * 72)
    print("GluN2A KO vs wild-type, organotypic hippocampal slices (figshare 6941474)")
    print("=" * 72)
    print(f"{len(recs)} slices: "
          + ", ".join(f"{g} n={n}" for g, n in table['group'].value_counts().items()))
    unstable = int((~table["baseline_stable"]).sum())
    print(f"baseline quality: {len(table) - unstable}/{len(table)} stable "
          f"(<10% drift, or drift not significant)")
    print()
    print(summarise_groups(table, late_lbl).to_string())
    print()

    for label in (early_lbl, late_lbl):
        wt, ko, t, p = _ttest(table, label)
        print(f"{label:>12}:  wild-type {_fmt(wt)}   vs   GluN2A KO {_fmt(ko)}")
        print(f"{'':>12}   Welch t = {t:.2f}, p = {p:.4f}"
              f"   {'<-- difference' if p < 0.05 else '<-- not significant'}")

    # Does the conclusion survive dropping the unstable baselines?
    stable = table[table["baseline_stable"]]
    if unstable and (stable["group"].nunique() == 2):
        wt, ko, t, p = _ttest(stable, late_lbl)
        print(f"\nstable baselines only ({len(stable)} slices): "
              f"wild-type {_fmt(wt)} vs KO {_fmt(ko)}, p = {p:.4f}")

    # Input-output: response vs stimulus current. This is the weaker of the two
    # I-O measures (current, not fibre volley), so it is reported as context.
    io = read_grouped_sheet(data_dir / WORKBOOK, sheet="IO", value_name="value")
    io_curve = curve_by_group(io.rename(columns={"x": "condition"}))
    print("\nbasal transmission (response vs stimulus current, uA):")
    print(io_curve.pivot(index="condition", columns="group", values="mean")
          .round(2).to_string())

    _figure(recs, table, io_curve, out_path, early_lbl, late_lbl)


def _figure(recs, table, io_curve, out_path: Path, early_lbl, late_lbl) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), dpi=130,
                             gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})
    ax_tc, ax_pt, ax_io = axes

    for grp in (WT, KO):
        sel = [r for r in recs if r.group == grp]
        t, mean, sem, _ = group_timecourse(sel, width=2.0, baseline_len=BASELINE_LEN)
        ax_tc.plot(t, mean, color=COLOURS[grp], lw=1.8,
                   label=f"{grp}  n = {len(sel)}")
        ax_tc.fill_between(t, mean - sem, mean + sem, color=COLOURS[grp],
                           alpha=0.22, lw=0)
    ax_tc.axhline(100, color="0.75", lw=0.8)
    ax_tc.axvline(0, color="0.4", lw=0.9, ls="--")
    ax_tc.annotate("TBS", xy=(0, ax_tc.get_ylim()[1]), xytext=(2, -12),
                   textcoords="offset points", fontsize=9, color="0.35", va="top")
    ax_tc.axvspan(*LATE, color="0.85", alpha=0.5, zorder=0)
    ax_tc.set_xlabel("time from induction (min)")
    ax_tc.set_ylabel("fEPSP slope (% of baseline)")
    ax_tc.set_title("LTP time course", fontsize=11)
    ax_tc.legend(frameon=False, fontsize=9, loc="upper right")

    for i, grp in enumerate((WT, KO)):
        v = table.loc[table["group"] == grp, late_lbl].to_numpy()
        x = np.full(v.size, i) + np.linspace(-0.1, 0.1, v.size)
        ax_pt.plot(x, v, "o", color=COLOURS[grp], ms=5, alpha=0.75)
        ax_pt.errorbar(i, v.mean(), yerr=stats.sem(v), color="0.2", lw=1.6,
                       marker="_", ms=22, capsize=5, zorder=3)
    _, _, _, p = _ttest(table, late_lbl)
    ax_pt.set_xticks([0, 1], ["wild-type", "GluN2A KO"])
    ax_pt.set_xlim(-0.5, 1.5)
    ax_pt.axhline(100, color="0.75", lw=0.8)
    ax_pt.set_ylabel(f"% of baseline at {late_lbl}")
    ax_pt.set_title(f"late LTP   p = {p:.3f}", fontsize=11)

    for grp in (WT, KO):
        g = io_curve[io_curve["group"] == grp].sort_values("condition")
        ax_io.errorbar(g["condition"], g["mean"], yerr=g["sem"], color=COLOURS[grp],
                       lw=1.8, marker="o", ms=4.5, capsize=3)
    ax_io.set_xlabel("stimulus current (µA)")
    ax_io.set_ylabel("fEPSP slope (mV/ms)")
    ax_io.set_title("basal transmission", fontsize=11)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nwrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path,
                    help="folder holding LTP_and_IO.xlsx")
    ap.add_argument("-o", "--out", type=Path,
                    default=Path("docs/images/validation_glun2a.png"))
    args = ap.parse_args()
    recs, table, _ = analyse(args.data)
    report(recs, table, args.data, args.out)


if __name__ == "__main__":
    main()
