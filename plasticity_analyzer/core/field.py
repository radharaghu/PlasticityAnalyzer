"""Per-sweep measurements for extracellular field recordings (fEPSP).

One sweep = one voltage trace around one stimulus. In order of appearance:

1. **Stimulus artifact** at t = 0: blanked, never measured.
2. **Fibre volley** (~1 ms): presynaptic axons firing. Should stay constant
   through an experiment, so it is a built-in check that stimulation was stable.
3. **fEPSP** (from ~2 ms): the synaptic response. We measure its *initial
   slope*, a straight-line fit between 20% and 80% of the way down to the
   trough, because the early slope reflects synaptic current while the trough
   can be contaminated by a population spike.
4. **Population spike**: postsynaptic cells firing together, seen as a
   positive-going notch on the falling phase. Sweeps with one are flagged.

Units: time in ms, voltage in mV, slope in mV/ms (negative for a normal
dendritic fEPSP).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldWindows:
    """Where to look, in ms relative to the stimulus."""

    baseline: tuple[float, float] = (-3.0, -0.3)
    fibre_volley: tuple[float, float] = (0.6, 1.8)
    fepsp: tuple[float, float] = (1.8, 15.0)
    slope_fraction: tuple[float, float] = (0.2, 0.8)


@dataclass(frozen=True)
class SweepMeasures:
    slope: float            # mV/ms
    amplitude: float        # mV at the fEPSP trough, relative to baseline
    fibre_volley: float     # mV, magnitude of the negative deflection
    popspike: bool          # a population spike reaches the falling phase
    noise_sd: float         # mV, from the pre-stimulus baseline
    n_fit_points: int


def _mask(t, window):
    return (t >= window[0]) & (t <= window[1])


def _smooth(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def measure_sweep(t_ms, v_mV, stim_ms: float = 0.0,
                  windows: FieldWindows = FieldWindows()) -> SweepMeasures:
    """Measure fibre volley, fEPSP slope and amplitude, and flag pop spikes."""
    t = np.asarray(t_ms, dtype=float) - stim_ms
    v = np.asarray(v_mV, dtype=float)
    if t.shape != v.shape:
        raise ValueError("t_ms and v_mV must have the same shape")

    base_mask = _mask(t, windows.baseline)
    if base_mask.sum() < 3:
        raise ValueError("not enough samples in the baseline window")
    v0 = v - np.median(v[base_mask])
    noise_sd = float(np.std(v0[base_mask]))

    fv_mask = _mask(t, windows.fibre_volley)
    fibre_volley = float(-v0[fv_mask].min()) if fv_mask.any() else np.nan

    ep_idx = np.flatnonzero(_mask(t, windows.fepsp))
    if ep_idx.size < 3:
        raise ValueError("not enough samples in the fEPSP window")
    seg = v0[ep_idx]
    # Light smoothing (~0.25 ms) makes the trough and crossings robust to noise.
    dt = float(np.median(np.diff(t)))
    seg_s = _smooth(seg, max(1, int(round(0.25 / dt))))
    trough = int(np.argmin(seg_s[1:-1])) + 1
    amplitude = float(seg_s[trough])

    lo, hi = windows.slope_fraction
    falling = seg_s[: trough + 1]
    i_lo = np.flatnonzero(falling <= lo * amplitude)
    i_hi = np.flatnonzero(falling <= hi * amplitude)
    if amplitude >= 0 or i_lo.size == 0 or i_hi.size == 0:
        return SweepMeasures(np.nan, amplitude, fibre_volley, False, noise_sd, 0)
    a, b = int(i_lo[0]), int(i_hi[0])
    fit = slice(a, b + 1)
    n_fit = b - a + 1
    if n_fit < 3:
        slope = np.nan
    else:
        slope = float(np.polyfit(t[ep_idx][fit], seg[fit], 1)[0])

    # Pop spike: the falling phase stops falling and bounces back up before the
    # trough. Measure the largest rebound above the running minimum.
    fall = seg_s[a: trough + 1]
    rebound = float(np.max(fall - np.minimum.accumulate(fall))) if fall.size else 0.0
    popspike = rebound > max(4 * noise_sd, 0.05 * abs(amplitude))

    return SweepMeasures(slope, amplitude, fibre_volley, bool(popspike), noise_sd, n_fit)


def measure_sweeps(t_ms, sweeps, stim_ms: float = 0.0,
                   windows: FieldWindows = FieldWindows()) -> list[SweepMeasures]:
    """Measure every row of a (n_sweeps, n_samples) array."""
    return [measure_sweep(t_ms, s, stim_ms, windows) for s in np.atleast_2d(sweeps)]
