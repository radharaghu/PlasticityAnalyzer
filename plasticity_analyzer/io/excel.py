"""Load wide tables deposited as Excel sheets.

A very common deposit layout, written straight out of Prism or Excel:

    |        | Wild-type |          |     | GluN2A ko |          |
    | time   | EL2715-1  | EL2715-3 | ... | EL2719-1  | EL2719-2 |
    | -26    | 99.7      | 97.3     | ... | 103.3     | 97.1     |

Row 1 names each *group*, written once above the first column of the block
(usually a merged cell, so the rest of the block is blank). Row 2 names each
*slice*. The first column is the x axis - minutes for a time course, microamps
or milliseconds for a curve. Everything else is one slice's values.

``read_grouped_sheet`` turns that into a tidy table; ``recordings_from_sheet``
turns a time-course sheet into ``Recording`` objects the rest of the package
already understands.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.recording import Event, Recording


def read_grouped_sheet(path, sheet=0, group_row: int = 0, header_row: int = 1,
                       value_name: str = "value") -> pd.DataFrame:
    """Tidy table with columns ``slice``, ``group``, ``x``, ``value_name``.

    Group labels are carried across the blank cells of a merged header, so a
    label written once above a block applies to the whole block. Columns with
    no slice name, and cells that are not numbers, are dropped.
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    if raw.shape[0] <= header_row + 1 or raw.shape[1] < 2:
        raise ValueError(f"{path}: sheet {sheet!r} is too small to be a wide table")

    groups = (raw.iloc[group_row, 1:].astype(object).where(lambda s: s.notna())
              .ffill().fillna("").astype(str).str.strip().to_numpy())
    names = raw.iloc[header_row, 1:].astype(object).fillna("").astype(str).str.strip()
    names = names.to_numpy()

    body = raw.iloc[header_row + 1:]
    x = pd.to_numeric(body.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    vals = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep_rows = np.isfinite(x)
    x, vals = x[keep_rows], vals[keep_rows]

    rows = []
    for j, (name, grp) in enumerate(zip(names, groups)):
        if not name:
            continue  # spacer column between blocks
        col = vals[:, j]
        ok = np.isfinite(col)
        rows += [(name, grp, xi, vi) for xi, vi in zip(x[ok], col[ok])]
    out = pd.DataFrame(rows, columns=["slice", "group", "x", value_name])
    if out.empty:
        raise ValueError(f"{path}: sheet {sheet!r} held no numeric data")
    return out


def recordings_from_sheet(path, sheet=0, induction_min: float = 0.0,
                          measure: str = "slope", units: str = "%",
                          region: str = "", protocol: str = "",
                          group_row: int = 0, header_row: int = 1) -> list[Recording]:
    """One ``Recording`` per slice column of a time-course sheet.

    ``induction_min`` is the x value at which the induction protocol was given;
    times are returned relative to it, so t = 0 is the induction.
    """
    tidy = read_grouped_sheet(path, sheet=sheet, group_row=group_row,
                              header_row=header_row, value_name="value")
    recs = []
    for sid, g in tidy.groupby("slice", sort=False):
        g = g.sort_values("x")
        recs.append(Recording(
            g["x"].to_numpy() - induction_min, g["value"].to_numpy(),
            measure=measure, units=units, slice_id=str(sid),
            group=str(g["group"].iloc[0]), region=region,
            events=[Event("induction", 0.0, protocol, pathway="S1")]))
    return recs
