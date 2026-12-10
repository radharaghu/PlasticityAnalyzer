"""Validation: re-analyse Keith et al. 2025 (Sci Adv) from their deposited data.

Dataset: https://doi.org/10.5061/dryad.6djh9w1c8  (CC0)
Paper:   https://doi.org/10.1126/sciadv.adt0780

The point of this script is not to redraw their figures. It is to run *our*
pipeline on *their* raw per-slice numbers and check that the biological
conclusions come out the same, with every analysis choice written down.

Their stated methods (Methods, "Field potential recording electrophysiology"):
  - SC-CA1, fEPSP slope, baseline every 30 s for 15 min, then TBS,
    then every 30 s for 60 min.
  - LTP quantified at baseline, 20-30 min and 50-60 min after TBS (Fig. 3F).
  - I-O curves: fibre volley and fEPSP at 25-300 uA.
  - PPR: amplitude of response 2 / response 1 at 15, 25, 50, 100, 200 ms.

Run:  python examples/validate_keith2025.py --data <dryad folder> --out docs/images
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plasticity_analyzer.core.io_curve import io_summary, ppr_by_group  # noqa: E402
from plasticity_analyzer.core.timecourse import baseline_stability, window_mean  # noqa: E402
from plasticity_analyzer.io.wide_table import (load_wide_conditions,  # noqa: E402
                                               load_wide_timecourses)
from plasticity_analyzer.utils.stats import compare_groups, mean_sem  # noqa: E402
from plasticity_analyzer.viz.figures import (plot_curve, plot_group_points,  # noqa: E402
                                             plot_timecourse)

LATE = (50.0, 60.01)
EARLY = (20.0, 30.01)
BASELINE = (-15.0, 0.0)

# The comparisons the paper's conclusions rest on.
RESCUES = [
    ("Scn2a", "hM3Dqfx/+;Scn2a+/-Cre in PRh +CNO", "hM3Dqfx/+;Scn2a+/-Cre in PRh No CNO"),
    ("Fmr1", "Fmr1KO + hM3Dq-mCherry in PRC (CNO)", "Fmr1KO + hM3Dq-mCherry in PRC (No CNO)"),
    ("Cdkl5", "Cdkl5KO + hM3Dq-mCherry in PRC (CNO)", "Cdkl5KO + hM3Dq-mCherry in PRC (No CNO)"),
]
KNOCKDOWN = ("Scn2a knockdown in PRC", "Drd3Cre;Scn2afx/+ w Cre-GFP in PRC",
             "Drd3Cre;Scn2afx/+ w GFP in PRC")
HIPPOCAMPAL = ("Scn2a reduced in hippocampus", "Drd3Cre;Scn2afx/+", "Scn2afx/+")


def by_group(recs):
    out = defaultdict(list)
    for r in recs:
        out[r.group].append(r)
    return out


def late_values(recs, window=LATE):
    return [window_mean(r.times_min, r.values, window) for r in recs]


def report(name, a_recs, b_recs, a_label, b_label, window=LATE):
    a, b = late_values(a_recs, window), late_values(b_recs, window)
    ma, sa, na = mean_sem(a)
    mb, sb, nb = mean_sem(b)
    p = compare_groups(a, b)[1]
    print(f"  {name:28s} {ma:6.1f} +/- {sa:4.1f} (n={na:2d})  vs "
          f"{mb:6.1f} +/- {sb:4.1f} (n={nb:2d})   p = {p:.2e}")
    return {"name": name, "a": a, "b": b, "a_label": a_label, "b_label": b_label, "p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="unzipped Dryad folder")
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recs = load_wide_timecourses(args.data / "LTP_Slope_-_Raw_-_Hippocampus.txt",
                                 interval_min=0.5, region="CA1", protocol="theta_burst")
    groups = by_group(recs)
    print(f"Loaded {len(recs)} hippocampal slices in {len(groups)} groups\n")

    print("Quality control")
    unstable = [r for r in recs
                if not baseline_stability(r.times_min, r.values, BASELINE).stable]
    print(f"  baseline drift >10% and significant: {len(unstable)} of {len(recs)} slices\n")

    print("LTP at 50-60 min after TBS (% of baseline)")
    results = [report(f"{n} rescue (CNO vs none)", groups[a], groups[b], "CNO", "no CNO")
               for n, a, b in RESCUES]
    for n, a, b in (KNOCKDOWN, HIPPOCAMPAL):
        results.append(report(n, groups[a], groups[b], "knockdown", "control"))

    print("\nSensitivity: same comparisons using only stable-baseline slices")
    drifting = {id(r) for r in unstable}

    def keep(rs):
        return [r for r in rs if id(r) not in drifting]

    for n, a, b in (*RESCUES, KNOCKDOWN, HIPPOCAMPAL):
        report(f"{n} (stable only)", keep(groups[a]), keep(groups[b]), "a", "b")

    print("\nWindow sensitivity for the hippocampal-knockdown claim "
          "(paper: 'largely intact TBS-LTP')")
    for label, win in (("20-30 min", EARLY), ("50-60 min", LATE), ("whole hour", (0.0, 60.01))):
        report(f"  {label}", groups[HIPPOCAMPAL[1]], groups[HIPPOCAMPAL[2]], "a", "b", win)

    # ---- figure ---------------------------------------------------------
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.32)
    colours = {"CNO": "tab:red", "no CNO": "0.35"}

    for i, (name, a, b) in enumerate(RESCUES):
        ax = fig.add_subplot(gs[0, i])
        plot_timecourse({"CNO": groups[a], "no CNO": groups[b]}, ax=ax, width=2.0,
                        colours=colours)
        ax.set_title(f"{name} KO/het: PRC activation", fontsize=10)
        if i:
            ax.set_ylabel("")

    ax = fig.add_subplot(gs[1, 0])
    vals = {}
    for name, a, b in RESCUES:
        vals[f"{name}\nCNO"] = late_values(groups[a])
        vals[f"{name}\nno CNO"] = late_values(groups[b])
    plot_group_points(vals, ax=ax,
                      colours={k: ("tab:red" if "no" not in k else "0.35") for k in vals})
    ax.set_title("LTP at 50-60 min", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    ppr = load_wide_conditions(args.data / "PPR_-_Slope_-_Hipp.txt", "ppr")
    keep = [KNOCKDOWN[1], KNOCKDOWN[2]]
    plot_curve(ppr_by_group(ppr[ppr["group"].isin(keep)]), ax=ax,
               xlabel="interstimulus interval (ms)", ylabel="paired-pulse ratio")
    ax.axhline(1.0, color="0.45", ls=":", lw=1)
    ax.set_title("Paired-pulse facilitation", fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    fv = load_wide_conditions(args.data / "I-O_Curve_-_Raw_FVs_-_Hippocampus.txt", "value")
    sl = load_wide_conditions(args.data / "I-O_Curve_-_Raw_EPSP_Slope_-_Hipp.txt", "value")
    gains = io_summary(fv, sl)
    sel = {k: gains[gains["group"] == g]["gain"].tolist()
           for k, g in (("knockdown", KNOCKDOWN[1]), ("control", KNOCKDOWN[2]))}
    plot_group_points(sel, ax=ax, ylabel="fEPSP slope per fibre volley", hline=None)
    ax.set_title("Synaptic gain (Scn2a in PRC)", fontsize=10)

    fig.suptitle("PlasticityAnalyzer re-analysis of Keith et al. 2025 (Dryad doi:10.5061/"
                 "dryad.6djh9w1c8)", fontsize=11)
    path = args.out / "validation_keith2025.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"\nFigure written to {path}")

    pg = gains[gains["group"].isin([KNOCKDOWN[1], KNOCKDOWN[2]])]
    poor = int((pg["r2"] < 0.5).sum())
    print(f"I-O fits with r2 < 0.5: {poor} of {len(pg)} in the knockdown comparison; "
          f"groups that could not be paired: {gains.attrs['unpaired']}")
    print(f"PPR peaks at {ppr.groupby('condition')['ppr'].mean().idxmax():.0f} ms "
          "(expected ~50 ms for SC-CA1)")
    assert np.isfinite(np.mean(late_values(groups[RESCUES[0][1]])))


if __name__ == "__main__":
    main()
