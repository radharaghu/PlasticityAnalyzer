"""From many sweeps to the plasticity story.

The same steps apply to every protocol (LTP, LTD, tagging and capture):

1. **Normalise** each value to the baseline mean, so baseline sits at 100%.
2. **Bin** (e.g. 1-min or 5-min means) to tame sweep-to-sweep noise.
3. **Check the baseline**: a drifting baseline makes any later change suspect.
4. **Compare windows**: e.g. 50–60 min after induction vs baseline.
5. **Call it**: potentiation (LTP), depression (LTD) or no change.

All functions work on plain arrays (times in minutes) so they are easy to test;
``summarize`` wraps them for a ``Recording``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .recording import Recording


def _in(times, window):
    return (times >= window[0]) & (times < window[1])


def window_mean(times, values, window) -> float:
    """Mean of ``values`` with ``window[0] <= time < window[1]`` (NaN if empty)."""
    times, values = np.asarray(times, float), np.asarray(values, float)
    sel = _in(times, window) & np.isfinite(values)
    return float(values[sel].mean()) if sel.any() else np.nan


def normalize(times, values, baseline) -> np.ndarray:
    """Express ``values`` as % of the mean within the ``baseline`` window.

    Works for negative measures too (a slope of -0.8 → -1.2 mV/ms is 150%).
    """
    ref = window_mean(times, values, baseline)
    if not np.isfinite(ref) or ref == 0:
        raise ValueError(f"baseline window {baseline} has no usable values")
    return 100.0 * np.asarray(values, float) / ref


def bin_timecourse(times, values, width: float = 1.0, origin: float = 0.0):
    """Average values into bins of ``width`` minutes aligned to ``origin``.

    Returns (bin_centres, means, counts); empty bins are dropped.
    """
    times, values = np.asarray(times, float), np.asarray(values, float)
    ok = np.isfinite(values)
    times, values = times[ok], values[ok]
    if times.size == 0:
        return np.array([]), np.array([]), np.array([], dtype=int)
    idx = np.floor((times - origin) / width).astype(int)
    keys = np.unique(idx)
    means = np.array([values[idx == k].mean() for k in keys])
    counts = np.array([(idx == k).sum() for k in keys])
    centres = origin + (keys + 0.5) * width
    return centres, means, counts


@dataclass(frozen=True)
class BaselineCheck:
    drift_pct: float   # fitted change across the baseline, as % of its mean
    cv_pct: float      # coefficient of variation
    stable: bool


def baseline_stability(times, values, baseline, max_drift_pct: float = 10.0,
                       alpha: float = 0.05) -> BaselineCheck:
    """Fit a line through the baseline; flag a drift that is both large and real.

    Unstable = the fitted change exceeds ``max_drift_pct`` **and** the trend is
    statistically significant (p < ``alpha``). Requiring both stops sweep-to-sweep
    noise in single-sweep data from being mistaken for drift.
    """
    times, values = np.asarray(times, float), np.asarray(values, float)
    sel = _in(times, baseline) & np.isfinite(values)
    if sel.sum() < 3:
        return BaselineCheck(np.nan, np.nan, False)
    t, v = times[sel], values[sel]
    mean = v.mean()
    fit = stats.linregress(t, v)
    drift = 100.0 * fit.slope * (t.max() - t.min()) / abs(mean)
    cv = 100.0 * v.std(ddof=1) / abs(mean)
    unstable = abs(drift) > max_drift_pct and fit.pvalue < alpha
    return BaselineCheck(float(drift), float(cv), not unstable)


def classify_change(percent: float, margin: float = 10.0) -> str:
    """'LTP' above 100+margin %, 'LTD' below 100-margin %, else 'no change'."""
    if not np.isfinite(percent):
        return "undetermined"
    if percent > 100.0 + margin:
        return "LTP"
    if percent < 100.0 - margin:
        return "LTD"
    return "no change"


@dataclass(frozen=True)
class Summary:
    slice_id: str
    pathway: str
    group: str
    baseline: BaselineCheck
    windows: dict           # window label -> mean %
    call: str               # classification of the last window


def summarize(rec: Recording, windows=((20, 30), (50, 60)), baseline_len: float = 15.0,
              margin: float = 10.0) -> Summary:
    """Normalise a recording and report window means relative to its induction.

    Baseline = the ``baseline_len`` minutes before the *first* induction in the
    slice (so a second pathway's induction never leaks into the baseline).
    Window times are relative to this pathway's own induction.
    """
    t_rel = rec.relative_times()
    first = rec.first_induction_time() - rec.own_induction().time_min
    base = (first - baseline_len, first)
    pct = rec.values if rec.units == "%" else normalize(t_rel, rec.values, base)
    check = baseline_stability(t_rel, pct, base)
    means = {f"{w[0]:g}-{w[1]:g} min": window_mean(t_rel, pct, w) for w in windows}
    call = classify_change(means[f"{windows[-1][0]:g}-{windows[-1][1]:g} min"], margin)
    return Summary(rec.slice_id, rec.pathway, rec.group, check, means, call)


def group_timecourse(recordings, width: float = 1.0, baseline_len: float = 15.0):
    """Mean ± SEM across slices on a common binned grid (times relative to induction).

    Returns (bin_centres, mean, sem, n).
    """
    rows = {}
    for rec in recordings:
        t_rel = rec.relative_times()
        first = rec.first_induction_time() - rec.own_induction().time_min
        pct = rec.values if rec.units == "%" else normalize(
            t_rel, rec.values, (first - baseline_len, first))
        c, m, _ = bin_timecourse(t_rel, pct, width)
        for ci, mi in zip(np.round(c, 6), m):
            rows.setdefault(ci, []).append(mi)
    centres = np.array(sorted(rows))
    mean = np.array([np.mean(rows[c]) for c in centres])
    n = np.array([len(rows[c]) for c in centres])
    sem = np.array([np.std(rows[c], ddof=1) / np.sqrt(len(rows[c])) if len(rows[c]) > 1
                    else np.nan for c in centres])
    return centres, mean, sem, n
