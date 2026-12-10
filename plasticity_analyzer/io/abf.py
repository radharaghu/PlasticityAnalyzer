"""Load raw sweeps from Axon Binary Format (.abf) files.

`.abf` is what pClamp/Clampex writes, and it is the usual raw format for
field and patch recordings. One file normally holds many sweeps; each sweep is
one stimulus and its response.

``pyabf`` is an optional dependency (``pip install plasticity-analyzer[abf]``)
because the rest of the package works on slope tables without it.

Two levels of use:

- ``read_abf_sweeps`` gives the raw sweeps, for measuring slope yourself.
- ``recording_from_abf`` measures every sweep and returns a ``Recording``
  ready for the time-course analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.field import FieldWindows, measure_sweeps
from ..core.recording import Event, Recording


@dataclass(frozen=True)
class ABFSweeps:
    time_ms: np.ndarray          # within-sweep time axis, ms, starting at 0
    sweeps: np.ndarray           # (n_sweeps, n_samples), in mV
    start_times_min: np.ndarray  # when each sweep began, in minutes
    sample_rate_hz: float
    units: str
    path: str


def _import_pyabf():
    try:
        import pyabf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "Reading .abf files needs pyabf. Install it with:\n"
            "    pip install 'plasticity-analyzer[abf]'"
        ) from exc
    return pyabf


def read_abf_sweeps(path, channel: int = 0) -> ABFSweeps:
    """Read every sweep of an .abf file into one array."""
    pyabf = _import_pyabf()
    abf = pyabf.ABF(str(path))
    sweeps = []
    for i in abf.sweepList:
        abf.setSweep(i, channel=channel)
        sweeps.append(np.asarray(abf.sweepY, dtype=float))
    data = np.vstack(sweeps)

    # When each sweep began, on the file's clock. pyabf exposes this as
    # sweepTimesSec; older files may not have it, and abf.sweepX can be either
    # absolute or sweep-relative, so fall back to a fixed sweep period.
    times_sec = getattr(abf, "sweepTimesSec", None)
    if times_sec is not None and len(times_sec) == len(sweeps):
        starts = np.asarray(times_sec, dtype=float) / 60.0
    else:  # pragma: no cover - depends on the file
        period_min = data.shape[1] / float(abf.dataRate) / 60.0
        starts = period_min * np.arange(data.shape[0], dtype=float)
    abf.setSweep(abf.sweepList[0], channel=channel)
    time_ms = (np.asarray(abf.sweepX, dtype=float) - abf.sweepX[0]) * 1000.0
    units = getattr(abf, "sweepUnitsY", "mV")
    if units.lower() in ("v", "volt", "volts"):
        data *= 1000.0
        units = "mV"
    return ABFSweeps(time_ms, data, np.asarray(starts, float),
                     float(abf.dataRate), units, str(path))


def recording_from_abf(path, stim_ms: float = 0.0, channel: int = 0,
                       windows: FieldWindows = FieldWindows(),
                       induction_min: float | None = None,
                       protocol: str = "", pathway: str = "S1",
                       slice_id: str = "", group: str = "",
                       measure: str = "slope") -> tuple[Recording, list]:
    """Measure every sweep of an .abf file and return (Recording, per-sweep measures).

    ``stim_ms`` is when the stimulus artifact occurs within each sweep.
    ``induction_min`` is when the induction protocol was delivered, on the
    file's own clock; without it the Recording carries no induction event and
    the time-course helpers need an explicit baseline.
    """
    raw = read_abf_sweeps(path, channel=channel)
    measures = measure_sweeps(raw.time_ms, raw.sweeps, stim_ms=stim_ms, windows=windows)
    values = np.array([getattr(m, measure) for m in measures], float)
    events = []
    if induction_min is not None:
        events.append(Event("induction", float(induction_min), protocol, pathway=pathway))
    units = "mV/ms" if measure == "slope" else "mV"
    rec = Recording(raw.start_times_min, values, measure=measure, units=units,
                    pathway=pathway, slice_id=slice_id or str(path), group=group,
                    events=events)
    return rec, measures


def quality_flags(measures, max_popspike_fraction: float = 0.1,
                  max_fv_drift_pct: float = 20.0) -> dict:
    """Summarise per-sweep quality: population spikes and fibre-volley stability.

    A drifting fibre volley means the *stimulation* changed, so any change in
    the fEPSP cannot be attributed to the synapse.
    """
    popspikes = np.array([m.popspike for m in measures], bool)
    fv = np.array([m.fibre_volley for m in measures], float)
    ok = np.isfinite(fv)
    drift = np.nan
    if ok.sum() >= 4:
        n = ok.sum() // 4
        first, last = fv[ok][:n].mean(), fv[ok][-n:].mean()
        drift = 100.0 * (last - first) / abs(first) if first else np.nan
    frac = float(popspikes.mean()) if popspikes.size else 0.0
    return {
        "n_sweeps": int(len(measures)),
        "popspike_fraction": frac,
        "fibre_volley_drift_pct": float(drift),
        "popspike_ok": frac <= max_popspike_fraction,
        "fibre_volley_ok": bool(np.isfinite(drift) and abs(drift) <= max_fv_drift_pct),
    }
