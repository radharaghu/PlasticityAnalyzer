import numpy as np
import pandas as pd
import pytest

from plasticity_analyzer.core.timecourse import summarize
from plasticity_analyzer.io.excel import read_grouped_sheet, recordings_from_sheet

openpyxl = pytest.importorskip("openpyxl")


def _write_sheet(path, x, columns, groups, sheet_name="LTP"):
    """Write the deposit layout: a group row, a header row, then the data."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.append([None] + groups)              # row 1: group label above each block
    ws.append(["time"] + list(columns))     # row 2: slice names
    for i, xi in enumerate(x):
        ws.append([xi] + [float(col[i]) for col in columns.values()])
    wb.save(path)


@pytest.fixture
def workbook(tmp_path):
    x = np.arange(-10.0, 30.5, 2.0)
    cols = {
        "wt1": np.where(x <= 0, 100.0, 160.0),
        "wt2": np.where(x <= 0, 100.0, 150.0),
        "ko1": np.where(x <= 0, 100.0, 120.0),
    }
    # "Wild-type" is written once above its block, as a merged cell would be.
    _write_sheet(tmp_path / "d.xlsx", x, cols, ["Wild-type", None, "KO"])
    return tmp_path / "d.xlsx", x


def test_group_labels_carry_across_a_merged_header(workbook):
    path, _ = workbook
    tidy = read_grouped_sheet(path, sheet="LTP")
    assert dict(tidy.groupby("slice")["group"].first()) == {
        "wt1": "Wild-type", "wt2": "Wild-type", "ko1": "KO"}


def test_read_grouped_sheet_is_tidy_and_numeric(workbook):
    path, x = workbook
    tidy = read_grouped_sheet(path, sheet="LTP", value_name="pct")
    assert list(tidy.columns) == ["slice", "group", "x", "pct"]
    assert len(tidy) == 3 * len(x)
    assert tidy["x"].min() == -10.0 and tidy["x"].max() == 30.0
    assert tidy["pct"].dtype.kind == "f"


def test_recordings_carry_the_induction_and_measure_the_step(workbook):
    path, _ = workbook
    recs = recordings_from_sheet(path, sheet="LTP")
    assert {r.slice_id for r in recs} == {"wt1", "wt2", "ko1"}

    by_id = {r.slice_id: r for r in recs}
    assert by_id["wt1"].own_induction().time_min == 0.0
    summary = summarize(by_id["wt1"], windows=((20, 30),), baseline_len=10.0)
    assert summary.windows["20-30 min"] == pytest.approx(160.0)
    assert summary.call == "LTP"


def test_induction_offset_shifts_the_time_axis(workbook):
    path, _ = workbook
    recs = recordings_from_sheet(path, sheet="LTP", induction_min=10.0)
    assert recs[0].times_min.min() == pytest.approx(-20.0)


def test_blank_and_non_numeric_cells_are_dropped(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "S"
    ws.append([None, "G", None])
    ws.append(["time", "a", ""])      # third column has no slice name
    ws.append([0, 1.0, 9.0])
    ws.append(["note", 2.0, 9.0])     # a stray text row
    ws.append([2, "n/a", 9.0])        # a non-numeric value
    wb.save(tmp_path / "m.xlsx")

    tidy = read_grouped_sheet(tmp_path / "m.xlsx", sheet="S")
    assert tidy["slice"].unique().tolist() == ["a"]        # unnamed column dropped
    assert tidy["x"].tolist() == [0.0]                     # text row and n/a dropped


def test_an_empty_sheet_says_so(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.append(["only", "a", "header"])
    wb.save(tmp_path / "e.xlsx")
    with pytest.raises(ValueError, match="too small|no numeric data"):
        read_grouped_sheet(tmp_path / "e.xlsx")


def test_matches_pandas_on_a_plain_block(tmp_path):
    """Sanity check against pandas reading the same file directly."""
    x = np.arange(0.0, 10.0)
    cols = {"s1": x * 2, "s2": x * 3}
    _write_sheet(tmp_path / "p.xlsx", x, cols, ["G", None])
    tidy = read_grouped_sheet(tmp_path / "p.xlsx")
    direct = pd.read_excel(tmp_path / "p.xlsx", header=1)
    assert np.allclose(tidy.loc[tidy["slice"] == "s2", "value"], direct["s2"])
