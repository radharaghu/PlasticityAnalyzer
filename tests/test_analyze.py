import numpy as np
import pandas as pd
import pytest

from plasticity_analyzer.analyze import analyze_folder, analyze_recording, summarise_groups
from plasticity_analyzer.core.recording import Event, Recording


def _write_experiment(folder, levels, with_events=True):
    rows, events = [], []
    for sid, level, group in levels:
        t = np.arange(-15, 60, 0.5)
        pct = np.where(t < 0, 100.0, float(level))
        rows += [(sid, "S1", ti, -0.8 * p / 100, group) for ti, p in zip(t, pct)]
        events.append((sid, "induction", 0.0, "theta_burst", np.nan, "S1"))
    pd.DataFrame(rows, columns=["slice_id", "pathway", "time_min", "value", "group"]
                 ).to_csv(folder / "experiment.csv", index=False)
    if with_events:
        pd.DataFrame(events, columns=["slice_id", "kind", "time_min", "name",
                                      "end_min", "pathway"]
                     ).to_csv(folder / "experiment_events.csv", index=False)


def test_analyze_folder_calls_each_slice(tmp_path):
    _write_experiment(tmp_path, [("s1", 155, "control"), ("s2", 72, "drug"),
                                 ("s3", 101, "drug")])
    df = analyze_folder(tmp_path)
    assert df.attrs["problems"] == []          # the _events file is not treated as data
    assert len(df) == 3
    calls = dict(zip(df["slice_id"], df["call"]))
    assert calls == {"s1": "LTP", "s2": "LTD", "s3": "no change"}
    assert df["50-60 min"].iloc[0] == pytest.approx(155, rel=0.01)
    assert df["baseline_stable"].all()


def test_analyze_folder_custom_windows(tmp_path):
    _write_experiment(tmp_path, [("s1", 140, "")])
    df = analyze_folder(tmp_path, windows=((0, 10), (40, 50)))
    assert "40-50 min" in df and "50-60 min" not in df
    assert df["40-50 min"].iloc[0] == pytest.approx(140, rel=0.01)


def test_analyze_folder_reports_problems_without_stopping(tmp_path):
    _write_experiment(tmp_path, [("s1", 150, "")], with_events=False)
    (tmp_path / "broken.csv").write_text("not,a,slope,table\n1,2,3,4\n")
    df = analyze_folder(tmp_path)
    assert df.empty            # no events -> no induction -> nothing analysable
    assert len(df.attrs["problems"]) == 2


def test_analyze_recording_requires_an_induction():
    rec = Recording(np.arange(-5, 5, 0.5), np.full(20, -0.8))
    with pytest.raises(ValueError, match="no induction"):
        analyze_recording(rec)


def test_analyze_recording_accepts_normalised_input():
    t = np.arange(-15, 60, 0.5)
    rec = Recording(t, np.where(t < 0, 100.0, 160.0), units="%",
                    events=[Event("induction", 0.0, "lfs", pathway="S1")])
    row = analyze_recording(rec)
    assert row["50-60 min"] == pytest.approx(160)
    assert row["call"] == "LTP"


def test_summarise_groups(tmp_path):
    _write_experiment(tmp_path, [("s1", 150, "control"), ("s2", 160, "control"),
                                 ("s3", 90, "drug")])
    out = summarise_groups(analyze_folder(tmp_path), "50-60 min")
    assert out.loc["control", "n"] == 2
    assert out.loc["control", "mean"] == pytest.approx(155, rel=0.01)
    assert out.loc["control", "call"] == "LTP"
    assert out.loc["drug", "call"] == "LTD"


def test_summarise_groups_handles_empty():
    assert summarise_groups(pd.DataFrame(), "50-60 min").empty
