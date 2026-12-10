"""Figures. Each function takes analysed data and returns a matplotlib Figure.

Kept separate from the analysis so that figures can be restyled without
touching any number, and so the analysis can run headless in CI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..core.timecourse import group_timecourse

GREY = "0.45"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)
    return ax


def plot_timecourse(groups: dict, ax=None, width: float = 1.0, colours=None,
                    induction_label: str = "TBS", ylim=(60, 230)):
    """Mean +/- SEM normalised fEPSP slope vs time for each group.

    ``groups`` maps a label to a list of ``Recording``s.
    """
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    colours = colours or {}
    for label, recs in groups.items():
        t, m, sem, n = group_timecourse(recs, width=width)
        colour = colours.get(label)
        sem = np.nan_to_num(sem)
        ax.fill_between(t, m - sem, m + sem, alpha=0.2, color=colour, lw=0)
        ax.plot(t, m, lw=1.4, color=colour, label=f"{label} (n={int(np.max(n))})")
    ax.axhline(100, color=GREY, ls="--", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.annotate(induction_label, (0, ax.get_ylim()[1]), xytext=(2, -4),
                textcoords="offset points", va="top", fontsize=8)
    ax.set(xlabel="time from induction (min)", ylabel="fEPSP slope (% baseline)", ylim=ylim)
    ax.legend(frameon=False, fontsize=8)
    return _style(ax)


def plot_group_points(values: dict, ax=None, ylabel="fEPSP slope (% baseline)",
                      colours=None, hline=100.0):
    """Per-slice points with mean +/- SEM bars, one column per group."""
    ax = ax or plt.subplots(figsize=(4, 4))[1]
    colours = colours or {}
    rng = np.random.default_rng(0)
    for i, (label, vals) in enumerate(values.items()):
        v = np.asarray([x for x in vals if np.isfinite(x)], float)
        colour = colours.get(label)
        ax.scatter(i + rng.uniform(-0.12, 0.12, v.size), v, s=14, alpha=0.65,
                   color=colour, lw=0)
        m = v.mean()
        sem = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0
        ax.plot([i - 0.25, i + 0.25], [m, m], color="k", lw=1.6)
        ax.plot([i, i], [m - sem, m + sem], color="k", lw=1.2)
    if hline is not None:
        ax.axhline(hline, color=GREY, ls="--", lw=1)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(list(values), fontsize=8)
    ax.set_ylabel(ylabel)
    return _style(ax)


def plot_curve(curve_df, ax=None, xlabel="stimulus current (uA)",
               ylabel="response", colours=None, logx=False):
    """Mean +/- SEM vs condition, one line per group (I-O or PPR curves)."""
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    colours = colours or {}
    for label, g in curve_df.groupby("group"):
        g = g.sort_values("condition")
        ax.errorbar(g["condition"], g["mean"], yerr=g["sem"], marker="o", ms=4,
                    lw=1.3, capsize=2, color=colours.get(label),
                    label=f"{label} (n={int(g['n'].max())})")
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(frameon=False, fontsize=7)
    return _style(ax)


def plot_capture_window(intervals, fractions, ax=None, blocked=None):
    """Late-LTP capture vs weak-strong interval (the capture-window explorer)."""
    ax = ax or plt.subplots(figsize=(5, 3.5))[1]
    ax.plot(intervals, 100 * np.asarray(fractions), lw=1.8, color="tab:purple",
            label="control")
    if blocked is not None:
        ax.plot(intervals, 100 * np.asarray(blocked), lw=1.8, ls="--",
                color=GREY, label="protein synthesis blocked")
    ax.axvline(0, color="k", lw=1)
    ax.axhline(50, color=GREY, ls=":", lw=1)
    ax.set(xlabel="interval: strong minus weak (min)",
           ylabel="late LTP captured (%)", ylim=(-5, 105))
    ax.annotate("strong first", (0, 103), xytext=(-6, 0), textcoords="offset points",
                ha="right", fontsize=8, color=GREY)
    ax.annotate("weak first", (0, 103), xytext=(6, 0), textcoords="offset points",
                ha="left", fontsize=8, color=GREY)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.42))
    return _style(ax)
