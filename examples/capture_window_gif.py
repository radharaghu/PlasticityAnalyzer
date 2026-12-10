"""Animate the synaptic tagging and capture window.

Sweeps the interval between a weak tetanus (pathway S1) and a strong tetanus
on an independent pathway (S2), and shows three things at once:

  top left     what the experimenter measures - potentiation of each pathway
  bottom left  what the model says is happening - the weak pathway's tag, the
               cell-wide proteins, and the overlap between them
  right        the resulting capture window, with the current interval marked

The point of the animation is the bottom left panel: as the strong input moves
away in time, the shaded overlap shrinks, and the weak pathway's late
potentiation collapses once that overlap drops below threshold.

    python examples/capture_window_gif.py -o docs/images/capture_window.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import PillowWriter  # noqa: E402

from plasticity_analyzer.core.capture_model import (  # noqa: E402
    CaptureParams, Induction, capture_window, simulate)

T_START, T_END = -140.0, 300.0
INTERVALS = np.round(np.arange(-120.0, 181.0, 7.5), 1)
CURVE_X = np.arange(-150.0, 191.0, 5.0)

WEAK_C, STRONG_C = "#D1495B", "#1F6FB2"
TAG_C, PRP_C, OVERLAP_C = "#D1495B", "#2A9D8F", "#8E7CC3"


def _frame_text(interval: float, captured: bool) -> str:
    if interval > 0:
        order = f"weak {abs(interval):.0f} min before strong"
    elif interval < 0:
        order = f"weak {abs(interval):.0f} min after strong"
    else:
        order = "weak and strong together"
    return f"{order}  —  {'captured' if captured else 'not captured'}"


def build(out_path: Path, params: CaptureParams = CaptureParams(), fps: int = 10) -> None:
    curve = capture_window(CURVE_X, params=params)

    fig = plt.figure(figsize=(10.4, 4.35), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 0.72],
                          hspace=0.22, wspace=0.28,
                          left=0.07, right=0.975, top=0.86, bottom=0.14)
    ax_pot, ax_mech, ax_win = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), \
        fig.add_subplot(gs[:, 1])

    # --- static styling -------------------------------------------------
    for ax in (ax_pot, ax_mech, ax_win):
        ax.spines[["top", "right"]].set_visible(False)

    ax_pot.set_xlim(T_START, T_END)
    ax_pot.set_ylim(90, 185)
    ax_pot.axhline(100, color="0.75", lw=0.8, zorder=0)
    ax_pot.set_ylabel("fEPSP slope\n(% of baseline)")
    ax_pot.tick_params(labelbottom=False)

    ax_mech.set_xlim(T_START, T_END)
    ax_mech.set_ylim(0, 1.12)
    ax_mech.set_xlabel("time relative to the weak tetanus (min)")
    ax_mech.set_ylabel("tag / proteins\n(a.u.)")

    ax_win.plot(CURVE_X, 100 * curve, color="0.25", lw=2.0, zorder=2)
    ax_win.axhline(50, color="0.8", lw=0.8, ls=":", zorder=0)
    ax_win.axvline(0, color="0.85", lw=0.8, zorder=0)
    ax_win.set_xlim(CURVE_X[0], CURVE_X[-1])
    ax_win.set_ylim(-4, 108)
    ax_win.set_xlabel("weak-to-strong interval (min)\npositive = weak first")
    ax_win.set_ylabel("late LTP captured (%)")
    ax_win.set_title("the capture window", fontsize=10, color="0.3", pad=8)
    ax_win.text(0.03, 0.08, "weak after strong", transform=ax_win.transAxes,
                fontsize=7.5, color="0.55")
    ax_win.text(0.97, 0.08, "weak before strong", transform=ax_win.transAxes,
                fontsize=7.5, color="0.55", ha="right")

    # --- artists updated per frame --------------------------------------
    (l_weak,) = ax_pot.plot([], [], color=WEAK_C, lw=2.2, label="weak pathway (S1)")
    (l_strong,) = ax_pot.plot([], [], color=STRONG_C, lw=2.2, label="strong pathway (S2)")
    v_weak = ax_pot.axvline(0.0, color=WEAK_C, lw=1.0, ls="--", alpha=0.55)
    v_strong = ax_pot.axvline(0.0, color=STRONG_C, lw=1.0, ls="--", alpha=0.55)
    ax_pot.legend(loc="upper right", frameon=False, fontsize=8.5)

    (l_tag,) = ax_mech.plot([], [], color=TAG_C, lw=1.8, label="tag (weak pathway)")
    (l_prp,) = ax_mech.plot([], [], color=PRP_C, lw=1.8, label="proteins (cell-wide)")
    fill = [ax_mech.fill_between([], [], color=OVERLAP_C, alpha=0.0)]
    ax_mech.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2)

    (dot,) = ax_win.plot([], [], "o", color="#D1495B", ms=9, zorder=3)
    title = fig.suptitle("", fontsize=12.5, y=0.965)

    def draw(interval: float):
        t, out = simulate(
            [Induction(0.0, "weak", "weak"), Induction(float(interval), "strong", "strong")],
            t_end=T_END, params=params, t_start=T_START)
        weak, strong, prp = out["weak"], out["strong"], out["_prp"]

        # Only the time after each induction is a measured potentiation.
        mask_w, mask_s = t >= 0.0, t >= interval
        l_weak.set_data(t[mask_w], weak["percent"][mask_w])
        l_strong.set_data(t[mask_s], strong["percent"][mask_s])
        v_weak.set_xdata([0.0, 0.0])
        v_strong.set_xdata([interval, interval])

        prp_norm = prp / max(prp.max(), 1e-9)
        l_tag.set_data(t, weak["tag"])
        l_prp.set_data(t, prp_norm)
        fill[0].remove()
        overlap = np.minimum(weak["tag"], prp_norm)
        fill[0] = ax_mech.fill_between(t, 0, overlap, color=OVERLAP_C, alpha=0.45,
                                       lw=0, zorder=0)

        captured_now = float(capture_window([interval], params=params)[0])
        dot.set_data([interval], [100 * captured_now])
        title.set_text(_frame_text(float(interval), captured_now >= 0.5))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Hold at each end so a looping GIF is readable, and sweep back for a
    # seamless loop rather than a jump.
    order = ([INTERVALS[-1]] * 4 + list(INTERVALS[::-1]) + [INTERVALS[0]] * 4
             + list(INTERVALS))
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(out_path), dpi=100):
        for interval in order:
            draw(interval)
            writer.grab_frame()
    plt.close(fig)
    print(f"wrote {out_path}  ({len(order)} frames, {fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out", default="docs/images/capture_window.gif", type=Path)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--tau-tag", type=float, default=CaptureParams.tau_tag,
                    help="tag lifetime in minutes; widens or narrows the window")
    args = ap.parse_args()
    build(args.out, params=CaptureParams(tau_tag=args.tau_tag), fps=args.fps)


if __name__ == "__main__":
    main()
