# PlasticityAnalyzer

[![tests](https://github.com/radharaghu/PlasticityAnalyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/radharaghu/PlasticityAnalyzer/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Synaptic plasticity analysis for hippocampal field recordings** — from raw `.abf` sweeps to an LTP/LTD call, with the quality checks that decide whether the call means anything.

Most LTP tools assume one pathway and one hour. This one also handles **two pathways over four hours**, which is what synaptic tagging and capture experiments need.

---

## The science

A synapse that is used strongly gets stronger, and stays that way. That persistence is the cellular model of memory. Measuring it means answering three questions in order, and each one is a place where an analysis can quietly go wrong:

1. **How big is a single synaptic response?** The fEPSP's *initial slope*, not its peak — the peak can be contaminated by a population spike, while the early slope reflects synaptic current.
2. **Did the stimulation stay constant?** The **fibre volley** (the presynaptic axons firing) must not change. If it drifts, a change in the fEPSP tells you about your electrode, not the synapse.
3. **Did the synapse change, and for how long?** Normalise to baseline, bin, compare windows. Early LTP decays within 1–3 h; late LTP does not, and requires new protein synthesis.

**Synaptic tagging and capture** is the phenomenon that makes question 3 interesting. A *weak* stimulus sets a short-lived molecular "tag" but makes no new proteins, so its potentiation fades. A *strong* stimulus to a **different** pathway in the same neurons triggers cell-wide protein synthesis. If the two happen close enough in time, the weak pathway captures those proteins and its potentiation becomes permanent — a cellular model of how a trivial event is remembered when something important happens nearby.

![The capture window](docs/images/capture_window.gif)

*Sweeping the interval between the two inductions. **Top** what the experimenter measures. **Bottom** what the model says is underneath: the weak pathway's tag (red) and the cell-wide proteins (teal), shaded where they overlap. **Right** the resulting window. As the strong input moves away in time the overlap shrinks, and late potentiation collapses once it falls below threshold — sharply, not gradually, which is what the experiments show. The window is asymmetric: a tag set* after *the proteins exist can still use them.*

```bash
python examples/capture_window_gif.py        # --tau-tag 30 narrows the window
```

![Synaptic tagging and capture](docs/images/hero_stc.png)

*Simulated with the package's tag-and-protein model (published parameters, not recordings). **A** Weak input 30 min before strong: rescued. **B** 2.5 h apart: the tag has decayed, no rescue. **C** Protein synthesis blocked: nothing to capture. **D** The prediction — capture should fail beyond about +60 min, and the window is asymmetric, because a tag set *after* the proteins exist can still use them.*

## Validation on published data

A simulation can be made to show anything. The real test is whether the pipeline reproduces an independent lab's conclusions from their raw numbers.

Re-analysing **107 hippocampal slices** from [Keith et al. 2025, *Science Advances*](https://doi.org/10.1126/sciadv.adt0780) ([data, CC0](https://doi.org/10.5061/dryad.6djh9w1c8)) — mouse models of autism in which activating the perirhinal cortex is reported to rescue hippocampal LTP:

![Validation](docs/images/validation_keith2025.png)

| Their finding | PlasticityAnalyzer, 50–60 min after TBS | |
|---|---|---|
| Perirhinal activation rescues LTP in *Scn2a* mice | 199 ± 19% vs 111 ± 11%, p = 0.002 | reproduced |
| …in *Fmr1* mice | 157 ± 12% vs 68 ± 10%, p = 0.0002 | reproduced |
| …in *Cdkl5* mice | 201 ± 13% vs 90 ± 2%, p = 0.0002 | reproduced |
| *Scn2a* knockdown in perirhinal cortex impairs hippocampal LTP | 114 ± 11% vs 182 ± 15%, p = 0.006 | reproduced |

Two things the re-analysis added, both only possible because the authors deposited per-slice data:

- **A quality check nobody reported.** 35 of 107 slices drift more than 10% during baseline with a significant trend. The conclusions survive excluding them (*Scn2a* 185 vs 119%, p = 0.016; *Fmr1* 149 vs 64%, p < 0.001), which is worth knowing.
- **An independent sanity check that passed.** Paired-pulse facilitation peaks at 50 ms, the textbook value for this synapse. Nothing in the code expects that.

### The check I trust most

The same deposit holds **perirhinal cortex** recordings — a different region, a different layer, different electrodes. Running the identical measurement over both:

![Paired-pulse facilitation in two regions](docs/images/ppr_regions.png)

Paired-pulse ratio is an inverse readout of presynaptic **release probability**: a terminal that released little on the first pulse still has vesicles, plus residual calcium to use them, so it facilitates. The two regions differ on both axes:

- **Height** — Schaffer collaterals facilitate to 1.67, perirhinal terminals to 1.15. SC–CA1 is the classic low-release-probability, highly modifiable synapse; perirhinal terminals release more reliably on the first pulse and have less room left.
- **Peak position** — 50 ms vs 25 ms. Residual calcium is cleared about twice as fast in the perirhinal terminal. By 200 ms perirhinal synapses have crossed into outright depression while hippocampal ones are still facilitating.

Nothing in the code knows what a brain region is. It recovered the textbook hippocampal value and a different, internally consistent perirhinal one from the same five lines of analysis — which is the strongest evidence available that the pipeline measures biology rather than reproducing my assumptions.

```bash
python examples/ppr_regions.py --data <unzipped Dryad folder>
```

### A second lab, a second preparation

Reproducing one deposit could mean the analysis was tuned to that deposit. So the pipeline was run against an unrelated dataset — [GluN2A knockout LTP in **organotypic** hippocampal slices](https://doi.org/10.6084/m9.figshare.6941474) (19 slices, 8 wild-type and 11 knockout). Different lab, different mouse line, different preparation, different file format, different binning. *(GluN2A is an NMDA-receptor subunit; NMDA receptors are the coincidence detector that triggers LTP, and GluN2A-containing ones carry the faster, briefer calcium signal.)*

Nothing in the analysis was changed. The only new code was an Excel reader, because the file format is genuinely different.

![GluN2A validation](docs/images/validation_glun2a.png)

| | wild-type | GluN2A KO | |
|---|---|---|---|
| early LTP, 2–12 min | 190 ± 8% | 164 ± 7% | p = 0.031 |
| late LTP, 50–60 min | 155 ± 4% | 147 ± 7% | p = 0.32 |
| basal transmission, 70 µA | 1.75 mV/ms | 1.14 mV/ms | — |

The knockouts induce less LTP and have markedly weaker basal transmission, but the two groups converge by an hour — the deficit is in induction and early maintenance rather than in late maintenance. Two further things are worth noting:

- **The quality check discriminates.** It flagged 35 of 107 slices in the acute-slice deposit and **0 of 19** here. A check that flagged everything would be useless; this one separates a noisy dataset from a clean one.
- **It is a different kind of conclusion.** Here the pipeline reports a *dissociation* between early and late LTP, which the Keith dataset never required it to express. The analysis was not shaped around either answer.

```bash
python examples/validate_glun2a.py --data <folder holding LTP_and_IO.xlsx>
```

Reproduce it:

```bash
python examples/validate_keith2025.py --data <unzipped Dryad folder>
```

## Install

```bash
pip install -e ".[abf]"     # drop [abf] if you only have slope tables
```

## Use

**Analyse a folder** of `.abf` sweeps or `.csv` slope tables:

```bash
plasticity-analyzer analyze recordings/ --induction-min 15 --protocol theta_burst
```

```
slice_id  group    induction    baseline_drift_pct  baseline_stable  20-30 min  50-60 min  call
slice01   control  theta_burst               -5.38             True     152.99     151.41  LTP
slice03   drug     theta_burst                1.54             True      72.54      71.22  LTD
```

**Write a reproducible report** — one self-contained HTML file per experiment:

```bash
plasticity-analyzer report recordings/ -o report.html
```

Alongside the figure and the tables it records the analysis parameters, the package and library versions, and a **SHA-256 of every input file**. Two reports built from the same inputs with the same parameters are byte-identical apart from their timestamp, which is enforced by a test — so a disagreement between two reports is always traceable to either the data or the settings, never to ambiguity about what was run.

**See the tagging analysis** on simulated data, with no files needed:

```bash
plasticity-analyzer stc-demo --interval 30      # try also 120, -60, --anisomycin
```

**In Python:**

```python
from plasticity_analyzer.io.abf import recording_from_abf, quality_flags
from plasticity_analyzer.core.timecourse import summarize

rec, sweeps = recording_from_abf("slice01.abf", stim_ms=5.0, induction_min=15.0)
print(quality_flags(sweeps))   # population spikes? fibre volley stable?
print(summarize(rec))          # LTP/LTD call with window means
```

## What it does

| | |
|---|---|
| **Per sweep** | fEPSP slope (20–80% fit), amplitude, fibre volley, population-spike flag |
| **Per recording** | normalise to baseline, bin, baseline-drift test, window means, LTP/LTD call |
| **Across slices** | mean ± SEM time courses, group comparisons |
| **Presynaptic** | paired-pulse ratio at any interval |
| **Input–output** | fEPSP per unit fibre volley — synaptic gain, independent of electrode placement |
| **Two pathways** | tagging and capture: captured or not, with the numbers behind the verdict |
| **Protocols** | WTET, STET, TBS, LFS, weak/strong LFS — a registry, so adding one is one entry |
| **Formats** | `.abf` (pyABF), tidy CSV slope tables, wide per-slice deposits, Excel workbooks |
| **Reporting** | self-contained HTML with the parameters, versions and input checksums |

## Design

```
plasticity_analyzer/
├── io/          abf.py, slope_table.py, wide_table.py, excel.py
├── core/        recording.py  the data model: values over time + events
│                field.py      per-sweep measures
│                timecourse.py normalise, bin, QC, window comparison
│                protocols.py  induction protocols as data
│                ppr.py  io_curve.py  stc.py  capture_model.py
├── utils/       synthetic.py (data with known answers), stats.py
├── viz/         figures.py
├── analyze.py   folder -> results table
└── report.py    folder -> self-contained, checksummed HTML report
```

Two decisions shape everything else:

- **Split by stage, not by protocol.** LTP, LTD and tagging differ in *induction*, not in analysis. One time-course module serves all of them; protocols are registry entries. Five near-identical modules would mean fixing every bug five times.
- **Experimental conditions are metadata, not code.** A drug is an event on the timeline; a recording without one simply has no drug event.

## Tests

```bash
pytest -q      # 71 tests
```

The tests use **synthetic data with exactly known answers** — a sweep built to have a slope of exactly −0.8 mV/ms must measure −0.8; sweeps built at 150% of baseline must be called LTP at 150%. This is the only way to test measurement code, since real recordings never come with ground truth attached. It is a test of correctness, not evidence about biology; that is what the validation section is for.

## Limitations

- **Field recordings only.** Whole-cell measures (EPSC amplitude, series resistance, AMPA/NMDA ratio) and the STDP curve need patch-clamp data and are not implemented.
- **The capture model is a phenomenological sketch**, with parameters chosen to match published behaviour, not fitted to a dataset. It generates predictions; it is not evidence.
- **No public raw-sweep tagging dataset exists**, so the two-pathway analysis is validated against simulations rather than recordings. If you have such data, I would like to hear from you.
- **The second-lab validation is of the analysis, not of the measurement.** Both published datasets deposit normalised slope values, not raw sweeps, so they test the time-course and statistics layers. The per-sweep measurement layer is tested against synthetic sweeps with known answers.
- Statistics are deliberately simple (t-tests, mean ± SEM). Repeated-measures designs need a proper mixed model.

## References

- Frey & Morris (1997) *Nature* **385**:533 — synaptic tagging and capture
- Sajikumar & Frey (2004) *Neurobiol Learn Mem* **82**:12 — tagging with weak and strong tetanus
- Huang & Kandel (1994) *Learn Mem* **1**:74 — repeated tetani give protein-synthesis-dependent late LTP
- Bi & Poo (1998) *J Neurosci* **18**:10464 — spike-timing-dependent plasticity
- Keith et al. (2025) *Sci Adv* **11**:eadt0780 — the validation dataset

## License

MIT
