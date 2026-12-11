import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from plasticity_analyzer.report import file_digest, gather, render, write_report


def _write_experiment(folder, levels):
    rows, events = [], []
    for sid, level, group in levels:
        t = np.arange(-15, 60, 0.5)
        pct = np.where(t < 0, 100.0, float(level))
        rows += [(sid, "S1", ti, -0.8 * p / 100, group) for ti, p in zip(t, pct)]
        events.append((sid, "induction", 0.0, "theta_burst", np.nan, "S1"))
    pd.DataFrame(rows, columns=["slice_id", "pathway", "time_min", "value", "group"]
                 ).to_csv(folder / "experiment.csv", index=False)
    pd.DataFrame(events, columns=["slice_id", "kind", "time_min", "name",
                                  "end_min", "pathway"]
                 ).to_csv(folder / "experiment_events.csv", index=False)


@pytest.fixture
def experiment(tmp_path):
    _write_experiment(tmp_path, [("s1", 150, "control"), ("s2", 158, "control"),
                                 ("s3", 88, "drug")])
    return tmp_path


def test_file_digest_matches_hashlib(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"some bytes")
    assert file_digest(p) == hashlib.sha256(b"some bytes").hexdigest()


def test_gather_records_inputs_and_parameters(experiment):
    data = gather(experiment, baseline_len=15.0, windows=((20, 30), (50, 60)))
    assert len(data.table) == 3
    assert data.problems == []

    # Every file that was read is listed with its real checksum.
    names = {n for n, _, _ in data.sources}
    assert names == {"experiment.csv"}
    for name, size, digest in data.sources:
        assert digest == file_digest(experiment / name)
        assert size == (experiment / name).stat().st_size

    assert data.params["windows_min"] == "20-30; 50-60"
    assert data.params["baseline_len_min"] == 15.0
    assert data.params["plasticity_analyzer"]


def test_report_is_reproducible(experiment, tmp_path):
    """The same inputs and parameters must give a byte-identical report.

    This is the property the report claims, so it is the one worth testing:
    only the generation timestamp may differ between two runs.
    """
    a = render(gather(experiment))
    b = render(gather(experiment))
    strip = lambda s: re.sub(r"generated [^<]+", "", s)  # noqa: E731
    assert strip(a) == strip(b)


def test_report_changes_when_the_data_changes(experiment):
    before = gather(experiment)
    _write_experiment(experiment, [("s1", 150, "control"), ("s2", 158, "control"),
                                   ("s3", 120, "drug")])   # one slice edited
    after = gather(experiment)
    assert before.sources[0][2] != after.sources[0][2]      # checksum moved
    assert before.table["50-60 min"].tolist() != after.table["50-60 min"].tolist()


def test_write_report_makes_a_self_contained_file(experiment, tmp_path):
    out = tmp_path / "nested" / "report.html"
    data = write_report(experiment, out, title="Session 4")
    text = out.read_text(encoding="utf-8")

    assert text.startswith("<!doctype html>") and text.rstrip().endswith("</html>")
    assert "Session 4" in text
    assert "data:image/png;base64," in text     # the figure travels with the file
    assert "src=\"http" not in text and "href=\"http" not in text   # no outside assets
    for _, _, digest in data.sources:
        assert digest in text


def test_report_warns_about_unstable_baselines(tmp_path):
    t = np.arange(-15, 60, 0.5)
    drift = np.where(t < 0, 100.0 + 2.0 * t, 150.0)   # a 30% baseline climb
    rows = [("s1", "S1", ti, -0.8 * p / 100, "") for ti, p in zip(t, drift)]
    pd.DataFrame(rows, columns=["slice_id", "pathway", "time_min", "value", "group"]
                 ).to_csv(tmp_path / "e.csv", index=False)
    pd.DataFrame([("s1", "induction", 0.0, "tbs", np.nan, "S1")],
                 columns=["slice_id", "kind", "time_min", "name", "end_min", "pathway"]
                 ).to_csv(tmp_path / "e_events.csv", index=False)

    data = gather(tmp_path)
    assert not data.table["baseline_stable"].all()
    assert "DRIFTING" in render(data)


def test_report_lists_files_it_could_not_read(tmp_path):
    _write_experiment(tmp_path, [("s1", 150, "")])
    (tmp_path / "broken.csv").write_text("not,a,slope,table\n1,2,3,4\n")
    data = gather(tmp_path)
    assert any("broken.csv" in p for p in data.problems)
    assert "broken.csv" in render(data)
