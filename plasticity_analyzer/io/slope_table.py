"""Load ready-made slope tables (what Clampfit, WinLTP and similar tools export).

Expected long format, one row per sweep::

    slice_id, pathway, time_min, value[, group]

plus events passed separately (or as a second table with columns
``slice_id, kind, time_min, name, end_min, pathway``).
"""

from __future__ import annotations

import pandas as pd

from ..core.recording import Event, Recording


def recordings_from_table(df: pd.DataFrame, events: pd.DataFrame | None = None,
                          measure: str = "slope", units: str = "mV/ms") -> list[Recording]:
    need = {"slice_id", "time_min", "value"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"slope table is missing columns: {sorted(missing)}")
    df = df.copy()
    if "pathway" not in df:
        df["pathway"] = "S1"
    recs = []
    for (sid, pw), g in df.groupby(["slice_id", "pathway"], sort=True):
        g = g.sort_values("time_min")
        evs = []
        if events is not None:
            for _, e in events[events["slice_id"] == sid].iterrows():
                end = e.get("end_min")
                evs.append(Event(e["kind"], float(e["time_min"]), str(e.get("name", "") or ""),
                                 None if pd.isna(end) else float(end),
                                 None if pd.isna(e.get("pathway")) else str(e["pathway"])))
        group = str(g["group"].iloc[0]) if "group" in g else ""
        recs.append(Recording(g["time_min"].to_numpy(), g["value"].to_numpy(), measure, units,
                              str(pw), str(sid), group, events=evs))
    return recs


def load_slope_table(path, events_path=None, **kwargs) -> list[Recording]:
    """Read CSV slope table (and optional events CSV) into Recordings."""
    df = pd.read_csv(path)
    ev = pd.read_csv(events_path) if events_path else None
    return recordings_from_table(df, ev, **kwargs)
