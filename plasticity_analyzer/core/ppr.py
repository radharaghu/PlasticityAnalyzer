"""Paired-pulse ratio (PPR).

Two stimuli a short interval apart (typically 20–100 ms). PPR = response 2 /
response 1. It reflects presynaptic release probability: a low-probability
synapse has vesicles left over and facilitates (PPR > 1); a high-probability
synapse depresses (PPR < 1). If a drug or plasticity changes PPR, part of the
change is probably presynaptic.
"""

from __future__ import annotations

import numpy as np

from .field import FieldWindows, measure_sweep


def paired_pulse_ratio(t_ms, v_mV, stim1_ms: float, stim2_ms: float,
                       measure: str = "slope",
                       windows: FieldWindows = FieldWindows()) -> float:
    """PPR from one sweep containing two stimuli.

    Each response is measured against its own pre-stimulus baseline, so the
    tail of the first response does not inflate the second.
    """
    if stim2_ms <= stim1_ms:
        raise ValueError("stim2_ms must come after stim1_ms")
    isi = stim2_ms - stim1_ms
    if windows.fepsp[1] > isi:
        windows = FieldWindows(windows.baseline, windows.fibre_volley,
                               (windows.fepsp[0], isi - 0.5), windows.slope_fraction)
    r1 = measure_sweep(t_ms, v_mV, stim1_ms, windows)
    r2 = measure_sweep(t_ms, v_mV, stim2_ms, windows)
    a, b = getattr(r1, measure), getattr(r2, measure)
    if not np.isfinite(a) or not np.isfinite(b) or a == 0:
        return np.nan
    return float(b / a)
