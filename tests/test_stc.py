import numpy as np
import pytest

from plasticity_analyzer.core.capture_model import Induction, capture_window, simulate
from plasticity_analyzer.core.stc import analyze_stc, late_retention
from plasticity_analyzer.utils.synthetic import make_stc_experiment


def test_weak_alone_decays_strong_alone_persists():
    t, out = simulate([Induction(0, "W", "weak"), Induction(0, "S", "strong")][:1], 240)
    assert out["W"]["percent"][-1] < 105
    t, out = simulate([Induction(0, "S", "strong")], 240)
    assert out["S"]["percent"][-1] > 150


def test_capture_window_shape():
    f = dict(zip([-180, -60, 0, 30, 120], capture_window([-180, -60, 0, 30, 120])))
    assert f[-60] > 0.8 and f[0] > 0.8 and f[30] > 0.8   # inside the window
    assert f[-180] < 0.1 and f[120] < 0.1                # outside it
    assert f[-60] > f[30]  # strong-before-weak window is wider


def test_protein_synthesis_inhibitor_blocks_capture():
    assert capture_window([30], blocker=(-30, 90))[0] < 0.05


@pytest.mark.parametrize("interval,captured", [(30, True), (-60, True), (120, False), (-180, False)])
def test_analyze_stc(interval, captured):
    weak, strong = make_stc_experiment(interval, rng=0)
    res = analyze_stc(weak, strong)
    assert res.captured is captured
    assert res.strong.phase == "late LTP"
    assert res.weak.early_call == "LTP"
    assert res.interval_min == pytest.approx(interval)


def test_analyze_stc_with_anisomycin():
    weak, strong = make_stc_experiment(30, blocker=(30.0, 150.0), rng=0)
    res = analyze_stc(weak, strong)
    assert not res.captured
    assert res.strong.phase == "early LTP only"
    assert "anisomycin" in res.interpretation


def test_late_retention():
    res = analyze_stc(*make_stc_experiment(30, rng=0))
    assert 0.6 < late_retention(res) < 1.3
    res = analyze_stc(*make_stc_experiment(150, rng=0))
    assert late_retention(res) < 0.3


def test_baseline_excludes_other_pathway_induction():
    # Strong first: the weak pathway's baseline must end at the strong induction.
    weak, strong = make_stc_experiment(-60, rng=0)
    assert weak.first_induction_time() == strong.own_induction().time_min
    res = analyze_stc(weak, strong)
    assert res.weak.baseline_stable and np.isfinite(res.weak.late_pct)
