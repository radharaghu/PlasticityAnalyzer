"""Command-line interface.

    plasticity-analyzer analyze DIR      analyse a folder of .abf sweeps or .csv slope tables
    plasticity-analyzer report DIR       the same analysis as a self-contained HTML report,
                                         stamped with the parameters and input checksums
    plasticity-analyzer protocols        list registered induction protocols
    plasticity-analyzer stc-demo         simulate a two-pathway tagging experiment (synthetic
                                         data) and explain the result; a teaching/demo tool
"""

from __future__ import annotations

import argparse

from . import __version__
from .analyze import analyze_folder, summarise_groups
from .core import protocols
from .core.stc import analyze_stc
from .report import write_report
from .utils.synthetic import make_stc_experiment


def _analyze(args):
    windows = tuple(tuple(float(x) for x in w.split("-")) for w in args.windows)
    df = analyze_folder(args.folder, baseline_len=args.baseline, windows=windows,
                        stim_ms=args.stim_ms, induction_min=args.induction_min,
                        protocol=args.protocol, margin=args.margin)
    for problem in df.attrs.get("problems", []):
        print(f"  skipped {problem}")
    if df.empty:
        print(f"No .abf or .csv recordings analysed in {args.folder}")
        return

    label = f"{windows[-1][0]:g}-{windows[-1][1]:g} min"
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    unstable = int((~df["baseline_stable"]).sum())
    print(f"\n{len(df)} recordings; {unstable} with an unstable baseline"
          f"{' (excluded from nothing: inspect them)' if unstable else ''}")
    groups = summarise_groups(df, label)
    if not groups.empty:
        print(f"\nBy group, {label} (% of baseline):")
        print(groups.to_string())
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nPer-recording results written to {args.csv}")


def _report(args):
    windows = tuple(tuple(float(x) for x in w.split("-")) for w in args.windows)
    data = write_report(args.folder, args.out, title=args.title,
                        baseline_len=args.baseline, windows=windows,
                        stim_ms=args.stim_ms, induction_min=args.induction_min,
                        protocol=args.protocol, margin=args.margin)
    for problem in data.problems:
        print(f"  skipped {problem}")
    unstable = int((~data.table["baseline_stable"]).sum()) if len(data.table) else 0
    print(f"{len(data.table)} recordings from {len(data.sources)} file(s); "
          f"{unstable} with an unstable baseline")
    print(f"Report written to {args.out}")
    print("It records the parameters, the package version and a SHA-256 of every "
          "input file, so the numbers can be checked against the same data later.")


def _protocols(_args):
    for name in protocols.available():
        p = protocols.get(name)
        print(f"{name:16s} {p.expected:3s} ({p.expected_phase})  {p.description}")


def _stc_demo(args):
    t_weak = 30.0 + max(0.0, -args.interval)
    t_strong = t_weak + args.interval
    blocker = (t_strong - 30.0, t_strong + 90.0) if args.anisomycin else None
    weak, strong = make_stc_experiment(args.interval, blocker=blocker, rng=args.seed)
    res = analyze_stc(weak, strong)

    order = "weak first" if args.interval > 0 else "strong first"
    print("DEMO on SYNTHETIC data (no real recording involved)")
    print("Simulated slice: two independent pathways onto the same CA1 neurons, "
          "one sweep every 5 min, 30 min baseline, followed 4 h.")
    print(f"  S1 weak tetanus   (WTET, 1 x 21 pulses @ 100 Hz)  at {t_weak:5.0f} min")
    print(f"  S2 strong tetanus (STET, 3 x 100 pulses @ 100 Hz) at {t_strong:5.0f} min"
          f"   -> {abs(args.interval):.0f} min apart, {order}")
    if blocker:
        print(f"  anisomycin (protein-synthesis inhibitor) {blocker[0]:.0f}-{blocker[1]:.0f} min")
    print()
    print("fEPSP slope, % of baseline   early (5-20 min after own tetanus)   late (last 30 min)")
    for r, label in ((res.weak, "S1 weak  "), (res.strong, "S2 strong")):
        print(f"  {label}                   {r.early_pct:6.0f}%"
              f"                             {r.late_pct:6.0f}%   -> {r.phase}")
    print()
    print("Verdict:", res.interpretation)
    print("Try: --interval 120 (too far apart), --interval -60 (strong first), --anisomycin")

    if args.plot:
        import matplotlib.pyplot as plt
        from .core.timecourse import normalize
        base = (min(t_weak, t_strong) - 30.0, min(t_weak, t_strong))
        fig, ax = plt.subplots(figsize=(7, 4))
        for rec, colour, name in ((weak, "tab:blue", "S1 weak"), (strong, "tab:red", "S2 strong")):
            ax.plot(rec.times_min, normalize(rec.times_min, rec.values, base), "o-", ms=3,
                    color=colour, label=name)
        ax.axvline(t_weak, color="tab:blue", ls=":")
        ax.axvline(t_strong, color="tab:red", ls=":")
        if blocker:
            ax.axvspan(*blocker, color="0.85", label="anisomycin")
        ax.axhline(100, color="0.5", ls="--", lw=1)
        ax.set(xlabel="time (min)", ylabel="fEPSP slope (% baseline)",
               title=f"Synthetic STC demo: {res.interpretation.split(':')[0]}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Figure saved to {args.plot}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="plasticity-analyzer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse a folder of recordings")
    a.add_argument("folder", help="folder holding .abf files and/or .csv slope tables")
    a.add_argument("--induction-min", type=float, default=None,
                   help="when the induction protocol was delivered (min); .abf files need this")
    a.add_argument("--protocol", default="", help="protocol name, e.g. theta_burst")
    a.add_argument("--baseline", type=float, default=15.0,
                   help="baseline length in min before induction (default 15)")
    a.add_argument("--windows", nargs="+", default=["20-30", "50-60"],
                   metavar="A-B", help="windows after induction, in min")
    a.add_argument("--stim-ms", type=float, default=0.0,
                   help="when the stimulus artifact falls within each sweep (ms)")
    a.add_argument("--margin", type=float, default=10.0,
                   help="percent away from 100 needed to call LTP/LTD (default 10)")
    a.add_argument("--csv", help="also write the per-recording table here")
    a.set_defaults(func=_analyze)

    r = sub.add_parser("report", help="write a self-contained HTML analysis report")
    r.add_argument("folder", help="folder holding .abf files and/or .csv slope tables")
    r.add_argument("-o", "--out", default="report.html", help="output .html path")
    r.add_argument("--title", default="Plasticity analysis report")
    r.add_argument("--induction-min", type=float, default=None,
                   help="when induction was given, if there is no events file")
    r.add_argument("--protocol", default="", help="protocol name, e.g. theta_burst")
    r.add_argument("--baseline", type=float, default=15.0,
                   help="baseline length in minutes before induction")
    r.add_argument("--windows", nargs="+", default=["20-30", "50-60"],
                   help="windows after induction, in minutes, e.g. 20-30 50-60")
    r.add_argument("--stim-ms", type=float, default=0.0,
                   help="stimulus time within each sweep, for .abf files")
    r.add_argument("--margin", type=float, default=10.0,
                   help="percent change needed to call LTP or LTD")
    r.set_defaults(func=_report)

    sub.add_parser("protocols", help="list induction protocols").set_defaults(func=_protocols)
    d = sub.add_parser("stc-demo", help="synthetic two-pathway tagging experiment")
    d.add_argument("--interval", type=float, default=30.0,
                   help="t_strong - t_weak in min (positive: weak first)")
    d.add_argument("--anisomycin", action="store_true", help="block protein synthesis around the strong tetanus")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--plot", metavar="FILE.png", help="also save the time course as a figure")
    d.set_defaults(func=_stc_demo)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
