"""The data model: one pathway in one slice, measured over time.

A plasticity experiment is a *time course*: one number per sweep (usually the
fEPSP slope) plus a timeline of events (induction, drug wash-in). Everything
that makes experiments differ (protocol, drug, region, preparation) is stored
here as metadata, so the analysis code stays the same for all of them.

Times are in minutes on the experiment clock. Two pathways recorded in the
same slice share that clock, which is what the two-pathway (tagging and
capture) analysis needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Event:
    """Something that happens at a point (or over a span) of the timeline."""

    kind: str                    # "induction" or "drug"
    time_min: float              # start
    name: str = ""               # protocol name ("weak_tetanus") or drug ("anisomycin")
    end_min: float | None = None  # drug wash-out; None for point events
    pathway: str | None = None   # which pathway an induction was delivered to

    def __post_init__(self):
        if self.kind not in ("induction", "drug"):
            raise ValueError(f"unknown event kind {self.kind!r}; use 'induction' or 'drug'")
        if self.end_min is not None and self.end_min < self.time_min:
            raise ValueError("event ends before it starts")


@dataclass
class Recording:
    """One pathway's response over time.

    ``values`` are raw measures (e.g. slope in mV/ms) or already normalised
    percentages; ``measure`` and ``units`` say which.
    """

    times_min: np.ndarray
    values: np.ndarray
    measure: str = "slope"       # "slope", "amplitude", ...
    units: str = "mV/ms"         # "%" when already normalised to baseline
    pathway: str = "S1"
    slice_id: str = ""
    group: str = ""              # genotype / condition label
    region: str = "CA1"
    prep: str = "acute slice"
    events: list[Event] = field(default_factory=list)

    def __post_init__(self):
        self.times_min = np.asarray(self.times_min, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.times_min.shape != self.values.shape or self.times_min.ndim != 1:
            raise ValueError("times_min and values must be 1-D arrays of equal length")
        if np.any(np.diff(self.times_min) < 0):
            raise ValueError("times_min must be sorted")

    # --- timeline helpers -------------------------------------------------
    def inductions(self, pathway: str | None = None) -> list[Event]:
        """Induction events, optionally only those delivered to ``pathway``."""
        out = [e for e in self.events if e.kind == "induction"]
        if pathway is not None:
            out = [e for e in out if e.pathway in (None, pathway)]
        return sorted(out, key=lambda e: e.time_min)

    def own_induction(self) -> Event | None:
        """The first induction delivered to this recording's pathway."""
        own = self.inductions(self.pathway)
        return own[0] if own else None

    def first_induction_time(self) -> float | None:
        """Earliest induction in the slice (any pathway): where baseline must end."""
        ind = self.inductions()
        return ind[0].time_min if ind else None

    def drugs(self) -> list[Event]:
        return [e for e in self.events if e.kind == "drug"]

    def relative_times(self, t0: float | None = None) -> np.ndarray:
        """Times relative to ``t0`` (default: this pathway's own induction)."""
        if t0 is None:
            ev = self.own_induction()
            if ev is None:
                raise ValueError("recording has no induction for its pathway; pass t0")
            t0 = ev.time_min
        return self.times_min - t0
