"""Hero figure: synaptic tagging and capture, and when it fails.

IMPORTANT: every panel here is a SIMULATION, not a recording. No public
dataset of two-pathway tagging experiments with raw sweeps exists, so the
time courses come from `plasticity_analyzer.core.capture_model`, whose
parameters were chosen to reproduce published behaviour (Frey & Morris 1997;
Sajikumar & Frey 2004; Huang & Kandel 1994). The figure's purpose is to show
what the analysis answers, and to make a prediction that an experiment could
test. Panel D is the prediction.

For validation against real recordings see `validate_keith2025.py`.

Run:  python examples/hero_figure_stc.py --out docs/images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plasticity_analyzer.core.capture_model import CaptureParams, capture_window  # noqa: E402
from plasticity_analyzer.core.stc import analyze_stc  # noqa: E402
from plasticity_analyzer.core.timecourse import normalize  # noqa: E402
from plasticity_analyzer.utils.synthetic import make_stc_experiment  # noqa: E402
from plasticity_analyzer.viz.figures import plot_capture_window  # noqa: E402

WEAK, STRONG = "tab:blue", "tab:red"


def panel_experiment(ax, interval, blocker=None, title="", seed=0, show_legend=False):
    weak, strong = make_stc_experiment(interval, blocker=blocker, rng=seed)
    res = analyze_stc(weak, strong)
    t0 = min(weak.own_induction().time_min, strong.own_induction().time_min)
    base = (t0 - 30.0, t0)
    for rec, colour, name in ((weak, WEAK, "S1 weak (WTET)"), (strong, STRONG, "S2 strong (STET)")):
        ax.plot(rec.times_min / 60.0, normalize(rec.times_min, rec.values, base),
                "o-", ms=2.5, lw=1.1, color=colour, label=name)
    for rec, colour in ((weak, WEAK), (strong, STRONG)):
        ax.axvline(rec.own_induction().time_min / 60.0, color=colour, ls=":", lw=1)
    if blocker:
        ax.axvspan(blocker[0] / 60.0, blocker[1] / 60.0, color="0.88", lw=0, zorder=0)
        ax.annotate("anisomycin", (np.mean(blocker) / 60.0, 196), ha="center",
                    fontsize=7.5, color="0.3")
    ax.axhline(100, color="0.45", ls="--", lw=1)
    ax.set(xlabel="time (h)", ylabel="fEPSP slope (% baseline)", ylim=(70, 205))
    ax.set_title(title, fontsize=9.5)
    verdict = "CAPTURED" if res.captured else "NOT captured"
    ax.annotate(f"{verdict}\nweak pathway: {res.weak.late_pct:.0f}% at 4 h",
                (0.97, 0.04), xycoords="axes fraction", ha="right", fontsize=8,
                color=("tab:green" if res.captured else "0.25"))
    if show_legend:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    fig.subplots_adjust(hspace=0.42, wspace=0.26)

    panel_experiment(axes[0, 0], 30,
                     title="A  Weak 30 min before strong: the weak input is rescued",
                     show_legend=True)
    panel_experiment(axes[0, 1], 150,
                     title="B  Weak 2.5 h before strong: too late, the tag has decayed")
    panel_experiment(axes[1, 0], 30, blocker=(60.0, 180.0),
                     title="C  Same as A, protein synthesis blocked: no proteins to capture")

    ax = axes[1, 1]
    intervals = np.arange(-240, 181, 10)
    plot_capture_window(intervals, capture_window(intervals), ax=ax,
                        blocked=capture_window(intervals, blocker=(-30, 90)))
    ax.set_title("D  Prediction: the capture window", fontsize=9.5)

    fig.suptitle("Synaptic tagging and capture, simulated: a weak input is stabilised by a "
                 "strong one nearby", fontsize=12)
    fig.text(0.5, 0.005, "Simulated data from a tag-and-protein model with published "
             "parameters — not recordings. Validation on real data: "
             "docs/images/validation_keith2025.png",
             ha="center", fontsize=8, color="0.35")
    path = args.out / "hero_stc.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Figure written to {path}")

    print("\nPrediction read off panel D (weak-to-strong interval at which capture "
          "falls to half):")
    for label, params in (("default", CaptureParams()),
                          ("shorter tag (tau 30 min)", CaptureParams(tau_tag=30.0)),
                          ("longer tag (tau 70 min)", CaptureParams(tau_tag=70.0))):
        fine = np.arange(0, 241, 2.0)
        frac = capture_window(fine, params=params)
        below = np.flatnonzero(frac < 0.5)
        half = fine[below[0]] if below.size else np.nan
        print(f"  {label:26s} capture drops below 50% at +{half:.0f} min")


if __name__ == "__main__":
    main()
