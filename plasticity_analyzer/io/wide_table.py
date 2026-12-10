"""Load "wide" tables: one column per slice, the group label on the first row.

This is how normalised time courses and per-slice measures are often
deposited (e.g. exported from Prism or Excel). Two flavours:

- **Time courses** (``load_wide_timecourses``): rows are sweeps at a fixed
  interval; a run of blank rows marks the induction gap. Rows before the gap
  are baseline, rows after it are post-induction, starting at t = 0.
- **Per-condition tables** (``load_wide_conditions``): the first column labels
  each row (e.g. stimulus intensity "25 µA" or interstimulus interval "50");
  every other column is one slice. Returned as a tidy (long) DataFrame.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..core.recording import Event, Recording


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, dtype=str, encoding="utf-8-sig")


def load_wide_timecourses(path, interval_min: float = 0.5, header_rows: int = 2,
                          measure: str = "slope", region: str = "", protocol: str = "",
                          units: str = "%") -> list[Recording]:
    """One ``Recording`` per non-empty column, times relative to induction (t = 0)."""
    raw = _read(path)
    labels = raw.iloc[0].fillna("").str.strip().to_numpy()
    vals = raw.iloc[header_rows:].apply(pd.to_numeric, errors="coerce").to_numpy()
    blank = np.isnan(vals).all(axis=1)

    # The induction gap = the first run of fully blank rows after some data.
    first_data = int(np.argmax(~blank))
    gap = np.flatnonzero(blank[first_data:]) + first_data
    if gap.size == 0:
        raise ValueError("no blank rows found to mark the induction gap")
    gap_start = int(gap[0])
    gap_end = gap_start
    while gap_end < blank.size and blank[gap_end]:
        gap_end += 1

    n_pre = gap_start - first_data
    # Last pre-gap sweep at t = 0; so a [-15, 0) baseline window holds the
    # 30 sweeps before it, as in common practice.
    t_pre = interval_min * (np.arange(n_pre) - (n_pre - 1))
    n_post = vals.shape[0] - gap_end
    t_post = interval_min * np.arange(n_post)
    rows = np.r_[np.arange(first_data, gap_start), np.arange(gap_end, vals.shape[0])]
    times = np.r_[t_pre, t_post]

    recs = []
    for j in range(vals.shape[1]):
        col = vals[rows, j]
        ok = np.isfinite(col)
        if not ok.any():
            continue
        recs.append(Recording(times[ok], col[ok], measure=measure, units=units,
                              slice_id=f"{j:03d}", group=labels[j], region=region,
                              events=[Event("induction", 0.0, protocol, pathway="S1")]))
    return recs


def _parse_condition(label: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+", label or "")
    return float(m.group()) if m else np.nan


def load_wide_conditions(path, value_name: str = "value") -> pd.DataFrame:
    """Tidy table with columns slice, group, condition, ``value_name``."""
    raw = _read(path)
    labels = raw.iloc[0, 1:].fillna("").str.strip().to_numpy()
    body = raw.iloc[1:]
    body = body[body.iloc[:, 0].notna()]
    conds = body.iloc[:, 0].map(_parse_condition).to_numpy()
    vals = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy()
    out = []
    for j in range(vals.shape[1]):
        for c, v in zip(conds, vals[:, j]):
            if np.isfinite(v):
                out.append((f"{j:03d}", labels[j], c, v))
    return pd.DataFrame(out, columns=["slice", "group", "condition", value_name])
