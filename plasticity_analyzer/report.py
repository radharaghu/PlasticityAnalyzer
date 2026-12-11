"""Build a self-contained, reproducible HTML report for one experiment.

The point of the report is not that it is pretty. It is that it records
*everything needed to get the same numbers again*:

- the exact analysis parameters, including the windows and the baseline length
- the package version and the Python version that produced it
- a SHA-256 checksum of every input file that was read

Two reports with the same input checksums and the same parameter block must
contain the same numbers. If they do not, something is wrong with the code,
and that is a question you can actually ask. Checksums also mean a reviewer can
tell whether a reanalysis used the same data, which a figure never shows.

The figure is embedded as base64, so the file is one artefact with no
accompanying folder to lose.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import __version__
from .analyze import analyze_recording, collect_recordings, summarise_groups
from .core.timecourse import group_timecourse

CHUNK = 1 << 20


def file_digest(path: Path) -> str:
    """SHA-256 of a file, read in chunks so large recordings are fine."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ReportData:
    table: pd.DataFrame
    groups: pd.DataFrame
    recordings: list
    problems: list[str]
    sources: list[tuple[str, int, str]]   # (name, bytes, sha256)
    params: dict
    generated_utc: str


def gather(folder, baseline_len: float = 15.0, windows=((20, 30), (50, 60)),
           stim_ms: float = 0.0, induction_min: float | None = None,
           protocol: str = "", margin: float = 10.0) -> ReportData:
    """Run the analysis and collect everything the report needs to be checkable."""
    items, problems, source_paths = collect_recordings(
        folder, stim_ms=stim_ms, induction_min=induction_min, protocol=protocol)

    rows, recordings = [], []
    for rec, flags in items:
        try:
            rows.append(analyze_recording(rec, baseline_len, windows, margin, flags))
            recordings.append(rec)
        except Exception as exc:
            problems.append(f"{rec.slice_id}: {exc}")

    table = pd.DataFrame(rows)
    last_label = f"{windows[-1][0]:g}-{windows[-1][1]:g} min"
    groups = summarise_groups(table, last_label) if not table.empty else pd.DataFrame()

    sources = [(p.name, p.stat().st_size, file_digest(p)) for p in source_paths]
    params = {
        "folder": str(Path(folder).resolve().name),
        "baseline_len_min": baseline_len,
        "windows_min": "; ".join(f"{a:g}-{b:g}" for a, b in windows),
        "ltp_ltd_margin_pct": margin,
        "stim_ms": stim_ms,
        "induction_min": "from events file" if induction_min is None else induction_min,
        "protocol": protocol or "(not specified)",
        "plasticity_analyzer": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    return ReportData(table, groups, recordings, problems, sources, params,
                      datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))


def _figure_b64(recordings, baseline_len: float) -> str:
    """Group mean +/- SEM time course, as a base64 PNG, or '' if nothing to plot."""
    import matplotlib.pyplot as plt

    by_group: dict[str, list] = {}
    for rec in recordings:
        by_group.setdefault(rec.group or "(ungrouped)", []).append(rec)
    if not by_group:
        return ""

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=130)
    palette = ["#1F6FB2", "#D1495B", "#2A9D8F", "#E07A3F", "#8E7CC3", "#6B705C"]
    for colour, (name, recs) in zip(palette * 4, sorted(by_group.items())):
        try:
            t, mean, sem, _ = group_timecourse(recs, baseline_len=baseline_len)
        except Exception:
            continue
        ax.plot(t, mean, color=colour, lw=1.8, label=f"{name}  n = {len(recs)}")
        ax.fill_between(t, mean - sem, mean + sem, color=colour, alpha=0.2, lw=0)
    ax.axhline(100, color="0.75", lw=0.8)
    ax.axvline(0, color="0.4", lw=0.9, ls="--")
    ax.set_xlabel("time from induction (min)")
    ax.set_ylabel("% of baseline")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    # Drop matplotlib's software and creation-time tags, so two runs over the
    # same data produce byte-identical images and the whole report can be
    # diffed or checksummed, not just read.
    fig.savefig(buf, format="png", metadata={"Software": None, "Creation Time": None})
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


CSS = """
:root { color-scheme: light dark; }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui,
       sans-serif; margin: 0 auto; max-width: 56rem; padding: 2.5rem 1.5rem 4rem;
       color: #1a1a1a; background: #fff; }
h1 { font-size: 1.6rem; margin: 0 0 .2rem; }
h2 { font-size: 1.05rem; margin: 2.2rem 0 .7rem; padding-bottom: .3rem;
     border-bottom: 1px solid #e3e3e3; font-weight: 600; }
.sub { color: #666; margin: 0 0 1.2rem; font-size: .92rem; }
table { border-collapse: collapse; width: 100%; font-size: .86rem;
        font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: .34rem .55rem; border-bottom: 1px solid #ededed; }
th:first-child, td:first-child { text-align: left; }
th { font-weight: 600; color: #444; border-bottom: 1.5px solid #ccc; }
tr:hover td { background: #fafafa; }
img { max-width: 100%; margin: .5rem 0; }
.flag { color: #b03030; font-weight: 600; }
.ok { color: #2a7a4a; }
.note { background: #f7f7f5; border-left: 3px solid #bbb; padding: .7rem 1rem;
        font-size: .88rem; color: #444; margin: .8rem 0; }
.prov td:first-child { color: #555; width: 16rem; }
code { font: .82rem ui-monospace, SFMono-Regular, Menlo, monospace;
       word-break: break-all; }
@media (prefers-color-scheme: dark) {
  body { color: #e8e8e8; background: #161616; }
  h2 { border-color: #333; } th { color: #bbb; border-color: #444; }
  th, td { border-color: #2a2a2a; } tr:hover td { background: #1e1e1e; }
  .note { background: #1e1e1c; border-color: #555; color: #bbb; }
  .prov td:first-child { color: #999; }
}
"""


def _table_html(df: pd.DataFrame, flag_col: str | None = None) -> str:
    if df.empty:
        return "<p class='sub'>nothing to show</p>"
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, row in df.iterrows():
        cells = []
        for col, val in row.items():
            text = f"{val:.2f}" if isinstance(val, float) else html.escape(str(val))
            cls = ""
            if flag_col and col == flag_col:
                cls = " class='ok'" if bool(val) else " class='flag'"
                text = "stable" if val else "DRIFTING"
            cells.append(f"<td{cls}>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f"<table><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


def render(data: ReportData, title: str = "Plasticity analysis report") -> str:
    """Return the complete HTML document as a string."""
    fig = _figure_b64(data.recordings, float(data.params["baseline_len_min"]))
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"]
    parts.append(f"<h1>{html.escape(title)}</h1>")
    n_slices = len(data.table)
    unstable = int((~data.table["baseline_stable"]).sum()) if n_slices else 0
    parts.append(f"<p class='sub'>{n_slices} recordings from "
                 f"<code>{html.escape(str(data.params['folder']))}</code> &middot; "
                 f"generated {data.generated_utc}</p>")

    if unstable:
        parts.append(f"<div class='note'><strong>{unstable} of {n_slices}</strong> "
                     "recordings have a baseline that drifts more than 10% with a "
                     "statistically significant trend. A change measured against an "
                     "unstable baseline may not be a change in the synapse. Check "
                     "whether the conclusion survives excluding them.</div>")

    if fig:
        parts.append("<h2>Group time courses</h2>")
        parts.append(f"<img alt='group time courses' src='data:image/png;base64,{fig}'>")

    if not data.groups.empty:
        parts.append("<h2>Group summary</h2>")
        parts.append(_table_html(data.groups.reset_index()))

    parts.append("<h2>Per recording</h2>")
    parts.append(_table_html(data.table, flag_col="baseline_stable"))

    if data.problems:
        parts.append("<h2>Files that could not be analysed</h2><ul>")
        parts += [f"<li><code>{html.escape(p)}</code></li>" for p in data.problems]
        parts.append("</ul>")

    parts.append("<h2>Provenance</h2>")
    parts.append("<div class='note'>Everything needed to reproduce these numbers. "
                 "The same inputs and the same parameters must give the same "
                 "results; the checksums are what let anyone verify the inputs "
                 "really were the same.</div>")
    prov = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
                   for k, v in data.params.items())
    parts.append(f"<table class='prov'><tbody>{prov}</tbody></table>")

    parts.append("<h2>Input files</h2>")
    rows = "".join(
        # The whole digest, not an abbreviation: a shortened hash cannot be
        # checked against a file, which is the only thing it is here for.
        f"<tr><td><code>{html.escape(n)}</code></td><td>{size:,}</td>"
        f"<td><code>{d}</code></td></tr>"
        for n, size, d in data.sources)
    parts.append("<table><thead><tr><th>file</th><th>bytes</th>"
                 f"<th>sha256</th></tr></thead><tbody>{rows}</tbody></table>")
    parts.append("</body></html>")
    return "".join(parts)


def write_report(folder, out_path, title: str = "Plasticity analysis report",
                 **kwargs) -> ReportData:
    """Analyse ``folder`` and write a self-contained HTML report to ``out_path``."""
    data = gather(folder, **kwargs)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data, title=title), encoding="utf-8")
    return data
