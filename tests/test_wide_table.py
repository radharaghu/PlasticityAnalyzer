import pytest

from plasticity_analyzer.io.wide_table import load_wide_conditions, load_wide_timecourses


def _write(tmp_path, rows):
    p = tmp_path / "t.txt"
    p.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_wide_timecourses(tmp_path):
    # 3 baseline sweeps, 2 blank gap rows, 3 post sweeps; two slices, one empty column.
    rows = [["WT", "KO", ""], ["", "", ""],
            ["100", "99", ""], ["98", "101", ""], ["102", "100", ""],
            ["", "", ""], ["", "", ""],
            ["150", "110", ""], ["148", "112", ""], ["152", ""]]
    recs = load_wide_timecourses(_write(tmp_path, rows), interval_min=0.5)
    assert [r.group for r in recs] == ["WT", "KO"]
    wt = recs[0]
    assert wt.times_min.tolist() == [-1.0, -0.5, 0.0, 0.0, 0.5, 1.0]
    assert wt.units == "%" and wt.own_induction().time_min == 0.0
    assert len(recs[1].values) == 5  # missing last value dropped


def test_wide_conditions(tmp_path):
    rows = [["", "WT", "WT"], ["25 µA", "-0.04", "-0.10"], ["50 µA", "-0.09", ""]]
    df = load_wide_conditions(_write(tmp_path, rows), "slope")
    assert len(df) == 3
    assert sorted(df["condition"].unique()) == [25.0, 50.0]
    assert df["slope"].iloc[0] == pytest.approx(-0.04)


def test_wide_timecourses_requires_gap(tmp_path):
    with pytest.raises(ValueError):
        load_wide_timecourses(_write(tmp_path, [["WT"], [""], ["100"], ["101"]]))
