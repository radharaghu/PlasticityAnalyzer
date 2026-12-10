import numpy as np
import pytest

from plasticity_analyzer.core.field import measure_sweep
from plasticity_analyzer.core.ppr import paired_pulse_ratio
from plasticity_analyzer.utils.synthetic import make_paired_sweep, make_sweep, time_axis


def test_exact_slope_on_linear_ramp():
    # Piecewise-linear fEPSP: flat, then falls at exactly -0.8 mV/ms to -2 mV, then recovers.
    t = time_axis()
    v = np.zeros_like(t)
    fall = (t >= 2.0) & (t < 4.5)
    v[fall] = -0.8 * (t[fall] - 2.0)
    rec = t >= 4.5
    v[rec] = -2.0 + 0.2 * (t[rec] - 4.5)
    v = np.minimum(v, 0)
    m = measure_sweep(t, v)
    assert m.slope == pytest.approx(-0.8, rel=1e-6)
    assert m.amplitude == pytest.approx(-2.0, abs=0.05)


@pytest.mark.parametrize("target", [-0.4, -0.8, -1.5])
def test_noisy_sweep_recovers_slope(target):
    slopes = [measure_sweep(*make_sweep(target, noise_sd=0.03, rng=i)).slope for i in range(20)]
    assert np.mean(slopes) == pytest.approx(target, rel=0.03)


def test_slope_scales_with_potentiation():
    base = measure_sweep(*make_sweep(-0.8, noise_sd=0.0)).slope
    ltp = measure_sweep(*make_sweep(-0.8 * 1.5, noise_sd=0.0)).slope
    assert ltp / base == pytest.approx(1.5, rel=1e-3)


def test_fibre_volley_is_independent_of_fepsp():
    fv1 = measure_sweep(*make_sweep(-0.5, fibre_volley=0.3, noise_sd=0.0)).fibre_volley
    fv2 = measure_sweep(*make_sweep(-1.5, fibre_volley=0.3, noise_sd=0.0)).fibre_volley
    assert fv1 == pytest.approx(0.3, abs=0.03)
    assert fv2 == pytest.approx(0.3, abs=0.03)


def test_stimulus_artifact_does_not_change_slope():
    a = measure_sweep(*make_sweep(-0.8, artifact=0.0, noise_sd=0.0)).slope
    b = measure_sweep(*make_sweep(-0.8, artifact=20.0, noise_sd=0.0)).slope
    assert a == pytest.approx(b, rel=1e-6)


def test_popspike_flag():
    clean = [measure_sweep(*make_sweep(-1.0, noise_sd=0.03, rng=i)).popspike for i in range(20)]
    spiky = [measure_sweep(*make_sweep(-1.0, popspike=0.4, noise_sd=0.03, rng=i)).popspike
             for i in range(20)]
    assert not any(clean)
    assert all(spiky)


def test_stimulus_offset():
    t, v = make_sweep(-0.8, noise_sd=0.0, t_shift=2.0)
    assert measure_sweep(t, v, stim_ms=2.0).slope == pytest.approx(-0.8, rel=1e-3)


def test_inverted_response_returns_nan():
    t = time_axis()
    m = measure_sweep(t, np.where(t > 2, 0.5, 0.0) + 0.0)
    assert np.isnan(m.slope)


@pytest.mark.parametrize("ppr", [0.7, 1.0, 1.6])
def test_paired_pulse_ratio(ppr):
    t, v = make_paired_sweep(-0.8, ppr=ppr, isi_ms=50, noise_sd=0.0)
    assert paired_pulse_ratio(t, v, 0.0, 50.0) == pytest.approx(ppr, rel=0.01)


def test_ppr_short_interval():
    t, v = make_paired_sweep(-0.8, ppr=1.5, isi_ms=20, noise_sd=0.0)
    assert paired_pulse_ratio(t, v, 0.0, 20.0) == pytest.approx(1.5, rel=0.05)
