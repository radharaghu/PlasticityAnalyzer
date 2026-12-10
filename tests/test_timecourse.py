import numpy as np
import pandas as pd
import pytest

from plasticity_analyzer.core import protocols
from plasticity_analyzer.core.field import measure_sweeps
from plasticity_analyzer.core.recording import Event, Recording
from plasticity_analyzer.core.timecourse import (baseline_stability, bin_timecourse,
                                                 classify_change, group_timecourse, normalize,
                                                 summarize, window_mean)
from plasticity_analyzer.io.slope_table import recordings_from_table
from plasticity_analyzer.utils.synthetic import sweeps_from_timecourse


def _step(level, t=np.arange(-15, 60, 0.5)):
    return t, np.where(t < 0, 100.0, level)


def test_normalize_negative_slopes():
    t = np.array([-2, -1, 1, 2.0])
    v = np.array([-0.8, -0.8, -1.2, -1.2])
    assert normalize(t, v, (-5, 0)).tolist() == pytest.approx([100, 100, 150, 150])


def test_normalize_rejects_empty_baseline():
    with pytest.raises(ValueError):
        normalize([1, 2], [1, 1], (-5, 0))


def test_bin_timecourse_means():
    t = np.array([0.0, 0.2, 0.4, 1.1, 1.5])
    c, m, n = bin_timecourse(t, [1, 2, 3, 10, 20], width=1.0)
    assert c.tolist() == [0.5, 1.5]
    assert m.tolist() == [2, 15]
    assert n.tolist() == [3, 2]


def test_baseline_stability_flags_drift():
    t = np.arange(-15, 0, 0.5)
    assert baseline_stability(t, np.full_like(t, 100.0), (-15, 0)).stable
    drifting = 100 + 1.5 * (t + 15)  # +22% over 15 min
    check = baseline_stability(t, drifting, (-15, 0))
    assert not check.stable and check.drift_pct > 10


@pytest.mark.parametrize("level,call", [(150, "LTP"), (70, "LTD"), (103, "no change")])
def test_classify(level, call):
    t, v = _step(level)
    assert classify_change(window_mean(t, v, (50, 60))) == call


def test_end_to_end_raw_sweeps_to_ltp_call():
    # 15 min baseline + 60 min at 150%, one sweep every 30 s, raw voltage traces.
    times = np.arange(-15, 60, 0.5)
    pct = np.where(times < 0, 100.0, 150.0)
    t, sweeps = sweeps_from_timecourse(pct, noise_sd=0.03, rng=1)
    slopes = np.array([m.slope for m in measure_sweeps(t, sweeps)])
    rec = Recording(times, slopes, events=[Event("induction", 0.0, "theta_burst", pathway="S1")])
    s = summarize(rec)
    assert s.call == "LTP"
    assert s.windows["50-60 min"] == pytest.approx(150, rel=0.02)
    assert s.baseline.stable


def test_group_timecourse_mean_sem():
    recs = []
    for i, level in enumerate([140, 160]):
        t, v = _step(level)
        recs.append(Recording(t, v, units="%", slice_id=str(i),
                              events=[Event("induction", 0.0, pathway="S1")]))
    c, mean, sem, n = group_timecourse(recs, width=5)
    assert mean[-1] == pytest.approx(150)
    assert sem[-1] == pytest.approx(10)
    assert n[-1] == 2


def test_slope_table_loader():
    df = pd.DataFrame({"slice_id": ["a"] * 4, "pathway": ["S1"] * 4,
                       "time_min": [-1, -0.5, 0.5, 1], "value": [-1, -1, -1.5, -1.5]})
    ev = pd.DataFrame({"slice_id": ["a"], "kind": ["induction"], "time_min": [0.0],
                       "name": ["weak_tetanus"], "end_min": [np.nan], "pathway": ["S1"]})
    (rec,) = recordings_from_table(df, ev)
    assert rec.own_induction().name == "weak_tetanus"
    assert summarize(rec, windows=((0, 2),), baseline_len=1).windows["0-2 min"] == pytest.approx(150)


def test_protocol_registry():
    assert protocols.get("strong_tetanus").total_pulses == 300
    assert protocols.get("theta_burst").total_pulses == 40
    assert protocols.get("lfs").expected == "LTD"
    with pytest.raises(KeyError):
        protocols.get("nope")
    with pytest.raises(KeyError):
        protocols.register(protocols.get("lfs"))


def test_recording_validation():
    with pytest.raises(ValueError):
        Recording([0, 1], [1])
    with pytest.raises(ValueError):
        Event("stimulus", 0.0)
