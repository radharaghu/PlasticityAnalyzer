"""Two-pathway synaptic tagging and capture (STC) analysis.

Design of the classic experiment: two independent input pathways (S1, S2) onto
the same CA1 population in one slice. One gets a weak induction (early LTP
only, on its own), the other a strong one (late LTP), some minutes apart.

The question: **is the weak pathway's potentiation still there hours later?**
If yes, it captured plasticity-related proteins made by the strong input.

This module reads each pathway's time course and answers that question with
explicit numbers, so the conclusion is reproducible rather than eyeballed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recording import Recording
from .timecourse import baseline_stability, classify_change, normalize, window_mean


@dataclass(frozen=True)
class PathwayResult:
    pathway: str
    induction_min: float       # on the experiment clock
    early_pct: float           # mean in the early window after its own induction
    late_pct: float            # mean in the late window (shared clock)
    early_call: str
    late_call: str
    baseline_stable: bool

    @property
    def phase(self) -> str:
        """'late LTP' if maintained, 'early LTP only' if it decayed, else 'none'."""
        if self.late_call == "LTP":
            return "late LTP"
        if self.early_call == "LTP":
            return "early LTP only"
        if self.late_call == "LTD":
            return "late LTD"
        if self.early_call == "LTD":
            return "early LTD only"
        return "none"


@dataclass(frozen=True)
class STCResult:
    weak: PathwayResult
    strong: PathwayResult
    interval_min: float        # t_strong - t_weak (positive = weak before strong)
    captured: bool
    interpretation: str


def _pathway_result(rec: Recording, baseline, early_window, late_window, margin):
    ind = rec.own_induction()
    if ind is None:
        raise ValueError(f"pathway {rec.pathway} has no induction event")
    t = rec.times_min
    pct = rec.values if rec.units == "%" else normalize(t, rec.values, baseline)
    early = window_mean(t, pct, (ind.time_min + early_window[0], ind.time_min + early_window[1]))
    late = window_mean(t, pct, late_window)
    stable = baseline_stability(t, pct, baseline).stable
    return PathwayResult(rec.pathway, ind.time_min, early, late,
                         classify_change(early, margin), classify_change(late, margin), stable)


def analyze_stc(weak: Recording, strong: Recording, late_window=None,
                early_window=(5.0, 20.0), baseline_len: float = 30.0,
                margin: float = 10.0) -> STCResult:
    """Decide whether the weak pathway's LTP was captured.

    - Baseline: the ``baseline_len`` min before the first induction in the slice.
    - Early window: relative to each pathway's own induction.
    - Late window: on the shared clock; default = the last 30 min recorded.
    """
    first = min(weak.own_induction().time_min, strong.own_induction().time_min)
    baseline = (first - baseline_len, first)
    if late_window is None:
        end = min(weak.times_min.max(), strong.times_min.max())
        late_window = (end - 30.0, end + 1e-9)

    w = _pathway_result(weak, baseline, early_window, late_window, margin)
    s = _pathway_result(strong, baseline, early_window, late_window, margin)
    interval = s.induction_min - w.induction_min
    order = "weak before strong" if interval > 0 else "strong before weak"

    captured = w.phase == "late LTP" and s.phase == "late LTP"
    if s.phase != "late LTP":
        text = (f"No late LTP in the strong pathway ({s.late_pct:.0f}%), so there were no "
                f"plasticity proteins to capture; weak pathway: {w.phase} "
                f"({w.late_pct:.0f}% late).")
    elif captured:
        text = (f"Captured: weak-pathway LTP was maintained ({w.late_pct:.0f}% late) "
                f"with the strong input {abs(interval):.0f} min away ({order}).")
    elif w.phase == "early LTP only":
        text = (f"Not captured: weak-pathway LTP decayed ({w.early_pct:.0f}% early → "
                f"{w.late_pct:.0f}% late) despite late LTP in the strong pathway "
                f"{abs(interval):.0f} min away ({order}).")
    else:
        text = f"Weak pathway showed no LTP ({w.early_pct:.0f}% early); nothing to tag."
    if not (w.baseline_stable and s.baseline_stable):
        text += " Warning: unstable baseline."
    drugs = sorted({e.name for e in (*weak.drugs(), *strong.drugs()) if e.name})
    if drugs:
        text += f" Drug(s) present: {', '.join(drugs)}."
    return STCResult(w, s, float(interval), bool(captured), text)


def late_retention(result: STCResult) -> float:
    """Weak pathway's late potentiation as a fraction of its early potentiation."""
    e, lt = result.weak.early_pct - 100.0, result.weak.late_pct - 100.0
    return float(lt / e) if e > 0 else np.nan
