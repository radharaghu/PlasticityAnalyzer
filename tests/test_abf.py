import numpy as np
import pytest

from plasticity_analyzer.core.timecourse import summarize
from plasticity_analyzer.utils.synthetic import sweeps_from_timecourse

pyabf = pytest.importorskip("pyabf", reason="pyabf is an optional dependency")
from pyabf.abfWriter import writeABF1  # noqa: E402

from plasticity_analyzer.io.abf import (quality_flags, read_abf_sweeps,  # noqa: E402
                                        recording_from_abf)

N_BASE, N_POST, LEVEL = 30, 30, 150.0


@pytest.fixture(scope="module")
def abf_file(tmp_path_factory):
    """A real .abf file holding sweeps whose slope steps to a known 150%."""
    pct = np.r_[np.full(N_BASE, 100.0), np.full(N_POST, LEVEL)]
    t, sweeps = sweeps_from_timecourse(pct, baseline_slope=-0.8, noise_sd=0.02, rng=0)
    rate = int(round(1000.0 / np.median(np.diff(t))))
    path = tmp_path_factory.mktemp("abf") / "step.abf"
    writeABF1(sweeps, str(path), sampleRateHz=rate, units="mV")
    return path, rate


def test_read_abf_roundtrip(abf_file):
    path, rate = abf_file
    raw = read_abf_sweeps(path)
    assert raw.sweeps.shape[0] == N_BASE + N_POST
    assert raw.sample_rate_hz == pytest.approx(rate)
    assert raw.units == "mV"
    assert raw.time_ms[0] == pytest.approx(0.0)
    assert np.all(np.diff(raw.start_times_min) > 0)


def test_recording_from_abf_recovers_the_step(abf_file):
    path, _ = abf_file
    raw = read_abf_sweeps(path)
    induction = float(raw.start_times_min[N_BASE])
    rec, measures = recording_from_abf(path, stim_ms=5.0, induction_min=induction,
                                       protocol="theta_burst")
    assert len(measures) == N_BASE + N_POST
    assert rec.units == "mV/ms"
    base = np.mean([m.slope for m in measures[:N_BASE]])
    post = np.mean([m.slope for m in measures[N_BASE:]])
    assert base == pytest.approx(-0.8, rel=0.03)
    assert post / base == pytest.approx(LEVEL / 100.0, rel=0.03)

    end = float(raw.start_times_min[-1] - induction) + 1e-6
    summary = summarize(rec, windows=((0.0, end),), baseline_len=induction)
    assert summary.call == "LTP"
    assert summary.windows[f"0-{end:g} min"] == pytest.approx(LEVEL, rel=0.04)


def test_quality_flags_pass_on_clean_data(abf_file):
    path, _ = abf_file
    _, measures = recording_from_abf(path, stim_ms=5.0)
    flags = quality_flags(measures)
    assert flags["n_sweeps"] == N_BASE + N_POST
    assert flags["popspike_ok"] and flags["fibre_volley_ok"]
    assert flags["popspike_fraction"] == pytest.approx(0.0)


def test_quality_flags_catch_popspikes_and_drift():
    from plasticity_analyzer.core.field import measure_sweep
    from plasticity_analyzer.utils.synthetic import make_sweep

    spiky = [measure_sweep(*make_sweep(-1.0, popspike=0.4, noise_sd=0.02, rng=i))
             for i in range(10)]
    assert not quality_flags(spiky)["popspike_ok"]

    drifting = [measure_sweep(*make_sweep(-1.0, fibre_volley=0.3 * (1 - 0.06 * i),
                                          noise_sd=0.0)) for i in range(12)]
    flags = quality_flags(drifting)
    assert not flags["fibre_volley_ok"]
    assert flags["fibre_volley_drift_pct"] < -20
