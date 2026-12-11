"""Analyse a folder of recordings end to end.

Accepts either raw sweeps (``.abf``) or a slope table (``.csv``), measures
what it can, runs the quality checks, and returns one row per recording.
This is the function behind ``plasticity-analyzer analyze``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core.field import FieldWindows
from .core.timecourse import baseline_stability, classify_change, normalize, window_mean
from .io.abf import quality_flags, recording_from_abf
from .io.slope_table import load_slope_table


def _windows_from(baseline_len, windows):
    return tuple(tuple(float(x) for x in w) for w in windows), float(baseline_len)


def analyze_recording(rec, baseline_len: float = 15.0, windows=((20, 30), (50, 60)),
                      margin: float = 10.0, flags: dict | None = None) -> dict:
    """One recording -> one row of results, relative to its own induction."""
    ind = rec.own_induction()
    if ind is None:
        raise ValueError(f"{rec.slice_id}: no induction event, so there is no baseline "
                         "to normalise to. Pass --induction-min.")
    first = rec.first_induction_time()
    base = (first - baseline_len, first)
    pct = rec.values if rec.units == "%" else normalize(rec.times_min, rec.values, base)
    check = baseline_stability(rec.times_min, pct, base)

    row = {"slice_id": rec.slice_id, "pathway": rec.pathway, "group": rec.group,
           "n_points": int(rec.values.size), "measure": rec.measure,
           "induction": ind.name or "", "induction_min": ind.time_min,
           "baseline_drift_pct": check.drift_pct, "baseline_cv_pct": check.cv_pct,
           "baseline_stable": check.stable}
    last = None
    for w in windows:
        label = f"{w[0]:g}-{w[1]:g} min"
        value = window_mean(rec.times_min, pct, (ind.time_min + w[0], ind.time_min + w[1]))
        row[label] = value
        last = value
    row["call"] = classify_change(last, margin)
    if flags:
        row.update({k: v for k, v in flags.items() if k != "n_sweeps"})
    return row


def collect_recordings(folder, stim_ms: float = 0.0, induction_min: float | None = None,
                       protocol: str = "",
                       field_windows: FieldWindows = FieldWindows()):
    """Load every ``.abf`` and ``.csv`` in ``folder`` (not recursive).

    Returns ``(items, problems, sources)`` where each item is
    ``(Recording, quality_flags | None)``, problems are human-readable strings
    for files that could not be read, and sources are the files that were.
    A bad file never stops the others.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a directory")
    items, problems, sources = [], [], []

    for path in sorted(folder.glob("*.abf")):
        try:
            rec, measures = recording_from_abf(
                path, stim_ms=stim_ms, induction_min=induction_min, protocol=protocol,
                windows=field_windows, slice_id=path.stem)
            items.append((rec, quality_flags(measures)))
            sources.append(path)
        except Exception as exc:  # keep going; report at the end
            problems.append(f"{path.name}: {exc}")

    for path in sorted(folder.glob("*.csv")):
        if path.stem.endswith("_events"):
            continue  # companion file for the table of the same name
        events = path.with_name(path.stem + "_events.csv")
        try:
            for rec in load_slope_table(path, events if events.exists() else None):
                items.append((rec, None))
            sources.append(path)
        except Exception as exc:
            problems.append(f"{path.name}: {exc}")

    return items, problems, sources


def analyze_folder(folder, baseline_len: float = 15.0, windows=((20, 30), (50, 60)),
                   stim_ms: float = 0.0, induction_min: float | None = None,
                   protocol: str = "", margin: float = 10.0,
                   field_windows: FieldWindows = FieldWindows()) -> pd.DataFrame:
    """Analyse every ``.abf`` and ``.csv`` in ``folder`` (not recursive)."""
    items, problems, _ = collect_recordings(folder, stim_ms, induction_min,
                                            protocol, field_windows)
    rows = []
    for rec, flags in items:
        try:
            rows.append(analyze_recording(rec, baseline_len, windows, margin, flags))
        except Exception as exc:
            problems.append(f"{rec.slice_id}: {exc}")

    df = pd.DataFrame(rows)
    df.attrs["problems"] = problems
    return df


def summarise_groups(df: pd.DataFrame, window_label: str) -> pd.DataFrame:
    """Mean +/- SEM per group for one window, with the counts that matter."""
    if df.empty or window_label not in df:
        return pd.DataFrame()
    g = df.groupby(df["group"].replace("", "(ungrouped)"))
    out = g.agg(n=(window_label, "size"),
                mean=(window_label, "mean"),
                sd=(window_label, "std"),
                stable=("baseline_stable", "sum"))
    out["sem"] = out["sd"] / np.sqrt(out["n"].clip(lower=1))
    out["call"] = [classify_change(m) for m in out["mean"]]
    return out[["n", "mean", "sem", "stable", "call"]].round(2)
