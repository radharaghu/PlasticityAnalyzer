import numpy as np
import pandas as pd
import pytest

from plasticity_analyzer.core.io_curve import curve_by_group, io_fit, io_summary, ppr_by_group


def _tidy(values, group="WT", n_slices=2, conds=(25, 50, 100)):
    rows = []
    for s in range(n_slices):
        for c, v in zip(conds, values[s]):
            rows.append((f"{s:03d}", group, float(c), v))
    return pd.DataFrame(rows, columns=["slice", "group", "condition", "value"])


def test_io_fit_recovers_known_gain():
    fv = np.array([-0.05, -0.10, -0.20])
    fit = io_fit(fv, 2.5 * fv)
    assert fit.gain == pytest.approx(2.5)
    assert fit.r2 == pytest.approx(1.0)


def test_io_fit_sign_insensitive():
    fv = np.array([0.05, 0.10, 0.20])
    assert io_fit(fv, 2.0 * fv).gain == pytest.approx(io_fit(-fv, -2.0 * fv).gain)


def test_io_fit_handles_too_few_points():
    fit = io_fit([0.1], [0.2])
    assert np.isnan(fit.gain)


def test_io_summary_pairs_by_position_within_group():
    fv = _tidy([[-0.05, -0.10, -0.20], [-0.04, -0.08, -0.16]])
    # slice 0 gain 2, slice 1 gain 3
    resp = _tidy([[-0.10, -0.20, -0.40], [-0.12, -0.24, -0.48]])
    out = io_summary(fv, resp)
    assert sorted(out["gain"].round(3)) == [2.0, 3.0]
    assert out.attrs["unpaired"] == []


def test_io_summary_drops_groups_with_mismatched_counts():
    fv = _tidy([[-0.05, -0.1, -0.2], [-0.04, -0.08, -0.16]], n_slices=2)
    resp = _tidy([[-0.10, -0.2, -0.4]], n_slices=1)
    out = io_summary(fv, resp)
    assert out.empty
    assert out.attrs["unpaired"] == ["WT"]


def test_curve_by_group_mean_sem():
    t = _tidy([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    c = curve_by_group(t)
    row = c[c["condition"] == 25].iloc[0]
    assert row["mean"] == pytest.approx(2.0)
    assert row["sem"] == pytest.approx(1.0)
    assert row["n"] == 2


def test_ppr_direction_labels():
    t = _tidy([[1.5, 1.4, 0.8], [1.5, 1.4, 0.8]]).rename(columns={"value": "ppr"})
    out = ppr_by_group(t).set_index("condition")
    assert out.loc[25.0, "direction"] == "facilitation"
    assert out.loc[100.0, "direction"] == "depression"
