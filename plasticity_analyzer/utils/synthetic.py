"""Synthetic data with a known answer: for tests, demos and teaching.

- ``make_sweep``: one fEPSP sweep (artifact, fibre volley, fEPSP, optional pop
  spike, noise) whose noiseless 20–80% slope equals the requested value.
- ``make_paired_sweep``: two responses for paired-pulse ratio.
- ``sweeps_from_timecourse``: a whole experiment of raw sweeps whose slope
  follows a given time course, to test the pipeline end to end.
- ``make_stc_experiment``: a two-pathway tagging experiment as ``Recording``s,
  driven by the capture model.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core.capture_model import CaptureParams, Induction, simulate
from ..core.field import measure_sweep
from ..core.recording import Event, Recording

FS_KHZ = 20.0
PRE_MS, POST_MS = 5.0, 30.0
ONSET_MS, TAU_RISE, TAU_DECAY = 2.0, 1.5, 6.0


def time_axis(fs_khz: float = FS_KHZ, pre_ms: float = PRE_MS, post_ms: float = POST_MS):
    return np.arange(-pre_ms, post_ms, 1.0 / fs_khz)


def _fepsp_shape(t, onset=ONSET_MS):
    """Unit negative fEPSP (difference of exponentials, trough = -1)."""
    s = np.clip(t - onset, 0, None)
    w = np.exp(-s / TAU_DECAY) - np.exp(-s / TAU_RISE)
    return -w / w.max()


@lru_cache(maxsize=8)
def _unit_slope(fs_khz: float) -> float:
    t = time_axis(fs_khz)
    return measure_sweep(t, _fepsp_shape(t)).slope


def make_sweep(slope: float = -0.8, fibre_volley: float = 0.3, popspike: float = 0.0,
               noise_sd: float = 0.02, artifact: float = 4.0, fs_khz: float = FS_KHZ,
               rng=None, t_shift: float = 0.0):
    """One sweep (t in ms, v in mV). ``popspike`` is the notch height as a fraction of fEPSP size."""
    rng = np.random.default_rng(rng)
    t = time_axis(fs_khz)
    v = _sweep_components(t - t_shift, slope, fibre_volley, popspike, artifact, fs_khz)
    v = v + rng.normal(0.0, noise_sd, t.size) if noise_sd > 0 else v
    return t, v


def _sweep_components(t, slope, fibre_volley, popspike, artifact, fs_khz):
    amp = slope / _unit_slope(fs_khz)               # trough depth in mV (positive)
    v = amp * _fepsp_shape(t)
    v -= fibre_volley * np.exp(-0.5 * ((t - 1.2) / 0.2) ** 2)
    v += artifact * (-(t - 0.1) / 0.04) * np.exp(-0.5 * ((t - 0.1) / 0.04) ** 2)
    if popspike:
        v += popspike * amp * np.exp(-0.5 * ((t - (ONSET_MS + 1.6)) / 0.3) ** 2)
    return v


def make_paired_sweep(slope: float = -0.8, ppr: float = 1.5, isi_ms: float = 50.0,
                      noise_sd: float = 0.02, fs_khz: float = FS_KHZ, rng=None):
    """Two stimuli ``isi_ms`` apart; the second response is ``ppr`` × the first."""
    rng = np.random.default_rng(rng)
    t = np.arange(-PRE_MS, isi_ms + POST_MS, 1.0 / fs_khz)
    v = _sweep_components(t, slope, 0.3, 0.0, 4.0, fs_khz)
    v += _sweep_components(t - isi_ms, slope * ppr, 0.3, 0.0, 4.0, fs_khz)
    if noise_sd > 0:
        v += rng.normal(0.0, noise_sd, t.size)
    return t, v


def sweeps_from_timecourse(percent, baseline_slope: float = -0.8, fibre_volley: float = 0.3,
                           noise_sd: float = 0.02, rng=None):
    """Raw sweeps (n_sweeps × n_samples) whose slope is ``percent`` % of baseline."""
    rng = np.random.default_rng(rng)
    t = time_axis()
    sweeps = np.array([make_sweep(baseline_slope * p / 100.0, fibre_volley, noise_sd=noise_sd,
                                  rng=rng)[1] for p in np.asarray(percent, float)])
    return t, sweeps


def make_stc_experiment(interval_min: float = 30.0, sample_every_min: float = 5.0,
                        baseline_min: float = 30.0, follow_min: float = 240.0,
                        blocker=None, jitter_pct: float = 3.0, baseline_slope: float = -0.8,
                        params: CaptureParams = CaptureParams(), slice_id: str = "synthetic",
                        rng=None):
    """Two-pathway experiment. S1 gets the weak tetanus, S2 the strong one.

    ``interval_min = t_strong - t_weak`` (positive: weak first). ``blocker`` is a
    (start, end) protein-synthesis inhibitor window on the experiment clock;
    it is recorded as an 'anisomycin' drug event. Returns (weak, strong) Recordings
    with raw slopes in mV/ms.
    """
    rng = np.random.default_rng(rng)
    t_weak = baseline_min + max(0.0, -interval_min)
    t_strong = t_weak + interval_min
    t_end = max(t_weak, t_strong) + follow_min
    t, out = simulate([Induction(t_weak, "S1", "weak"), Induction(t_strong, "S2", "strong")],
                      t_end=t_end, blockers=[blocker] if blocker else [], params=params)
    sample_t = np.arange(0.0, t_end + 1e-9, sample_every_min)

    events = [Event("induction", t_weak, "weak_tetanus", pathway="S1"),
              Event("induction", t_strong, "strong_tetanus", pathway="S2")]
    if blocker:
        events.append(Event("drug", blocker[0], "anisomycin", end_min=blocker[1]))

    recs = []
    for pw in ("S1", "S2"):
        pct = np.interp(sample_t, t, out[pw]["percent"])
        pct = pct * (1 + rng.normal(0, jitter_pct / 100.0, pct.size))
        recs.append(Recording(sample_t, baseline_slope * pct / 100.0, pathway=pw,
                              slice_id=slice_id, group="synthetic", events=list(events)))
    return recs[0], recs[1]
