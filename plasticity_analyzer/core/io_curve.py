"""Input-output (I-O) curves: how hard you stimulate vs how big the response.

Measured before any plasticity protocol, by stepping the stimulus current
(e.g. 25-300 microamps) and recording two things per step:

- the **fibre volley (FV)**: how many presynaptic axons fired. This is the
  real "input".
- the **fEPSP slope or amplitude**: the synaptic response, the "output".

Two different questions, often confused:

1. *Response vs current* answers "did I stimulate the same way in both
   groups?" It is contaminated by electrode placement and slice health.
2. *Response vs fibre volley* answers "for the same number of axons recruited,
   is the synapse stronger or weaker?" That is the biologically meaningful
   one, because it divides out how many axons the electrode happened to catch.

``io_summary`` reports both, plus the initial slope of the fEPSP-vs-FV
relation, a single number for synaptic strength per slice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils.stats import mean_sem


@dataclass(frozen=True)
class IOFit:
    slice_id: str
    group: str
    gain: float        # fEPSP response per unit fibre volley (the "synaptic gain")
    r2: float
    n_points: int
    max_response: float


def io_fit(fibre_volley, response, slice_id: str = "", group: str = "") -> IOFit:
    """Fit response = gain x fibre volley (through the origin).

    Forcing the line through the origin is deliberate: no axons fired means no
    synaptic response, so the intercept is not free to absorb a baseline shift.
    Both inputs may be negative (downward deflections); the sign cancels.
    """
    fv = np.abs(np.asarray(fibre_volley, float))
    rs = np.abs(np.asarray(response, float))
    ok = np.isfinite(fv) & np.isfinite(rs)
    fv, rs = fv[ok], rs[ok]
    if fv.size < 2 or not np.any(fv > 0):
        return IOFit(slice_id, group, np.nan, np.nan, int(fv.size), np.nan)
    gain = float(np.sum(fv * rs) / np.sum(fv * fv))
    resid = rs - gain * fv
    ss_tot = float(np.sum((rs - rs.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan
    return IOFit(slice_id, group, gain, r2, int(fv.size), float(rs.max()))


def _rank_within_group(table: pd.DataFrame) -> pd.DataFrame:
    """Number the slices 0, 1, 2... inside each group, in column order."""
    out = table.copy()
    order = out.drop_duplicates(["group", "slice"]).copy()
    order["rank"] = order.groupby("group").cumcount()
    return out.merge(order[["group", "slice", "rank"]], on=["group", "slice"])


def io_summary(fv_table: pd.DataFrame, resp_table: pd.DataFrame,
               strict: bool = True) -> pd.DataFrame:
    """Per-slice I-O fits from two tidy tables (slice, group, condition, value).

    The fibre volley and the response are usually deposited as two separate
    files with their own column numbering, so slices are paired by **position
    within each group**. A group holding a different number of slices in the
    two files cannot be paired safely: with ``strict`` it is dropped and listed
    in the returned frame's ``.attrs["unpaired"]``.
    """
    fv = _rank_within_group(fv_table.rename(columns={fv_table.columns[-1]: "fv"}))
    rp = _rank_within_group(resp_table.rename(columns={resp_table.columns[-1]: "resp"}))
    n_fv = fv.groupby("group")["rank"].max()
    n_rp = rp.groupby("group")["rank"].max()
    unpaired = sorted(set(n_fv.index) ^ set(n_rp.index))
    shared = sorted(set(n_fv.index) & set(n_rp.index))
    if strict:
        mismatch = [g for g in shared if n_fv[g] != n_rp[g]]
        unpaired += mismatch
        shared = [g for g in shared if g not in mismatch]

    merged = fv.merge(rp, on=["group", "rank", "condition"], how="inner")
    merged = merged[merged["group"].isin(shared)]
    rows = []
    for (grp, rank), g in merged.groupby(["group", "rank"], sort=True):
        sid = f"{grp}#{rank}"
        f = io_fit(g["fv"], g["resp"], sid, grp)
        rows.append({"slice": sid, "group": grp, "gain": f.gain, "r2": f.r2,
                     "n_points": f.n_points, "max_response": f.max_response})
    out = pd.DataFrame(rows)
    out.attrs["unpaired"] = sorted(set(unpaired))
    return out


def curve_by_group(table: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
    """Mean +/- SEM per group at each condition (stimulus current or ISI)."""
    rows = []
    for (grp, cond), g in table.groupby(["group", "condition"], sort=True):
        m, s, n = mean_sem(g[value_col])
        rows.append({"group": grp, "condition": cond, "mean": m, "sem": s, "n": n})
    return pd.DataFrame(rows)


def ppr_by_group(table: pd.DataFrame, value_col: str = "ppr") -> pd.DataFrame:
    """Mean +/- SEM paired-pulse ratio per group at each interstimulus interval.

    A ratio above 1 is facilitation (low release probability); below 1 is
    depression (high release probability). A group difference here points to a
    presynaptic change.
    """
    out = curve_by_group(table, value_col)
    out["direction"] = np.where(out["mean"] > 1, "facilitation",
                                np.where(out["mean"] < 1, "depression", "flat"))
    return out
