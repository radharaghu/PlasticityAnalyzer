"""Small statistics helpers used across the pipeline."""

from __future__ import annotations

import numpy as np
from scipy import stats


def mean_sem(values):
    """(mean, SEM, n) ignoring NaNs."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, 0
    sem = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
    return float(v.mean()), float(sem), int(v.size)


def vs_baseline(percents, baseline: float = 100.0):
    """One-sample t-test of normalised values against 100% (t, p)."""
    v = np.asarray(percents, float)
    v = v[np.isfinite(v)]
    res = stats.ttest_1samp(v, baseline)
    return float(res.statistic), float(res.pvalue)


def compare_groups(a, b):
    """Welch's t-test between two groups (t, p)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    res = stats.ttest_ind(a[np.isfinite(a)], b[np.isfinite(b)], equal_var=False)
    return float(res.statistic), float(res.pvalue)
