"""analysis/replot.py -- draw figures R-1 to R-4 (PNG + SVG + PDF) from the tables written by run_analysis.py.
Metrics are not recomputed.

    python analysis/replot.py                                   # output/analysis -> output/analysis/figures
    python analysis/replot.py --figures R4 --rule logsnr_0
    python analysis/replot.py --rep-logsnr 6 4 2 0 -2 -4 -6     # first rewrite representative_steps.csv
                                                                # and diag_summary.csv for new targets

Figures (plots.py):
    R1  baseline_sign.png                 sign of every DoG-family baseline vs the main variable
    R2  direction_summary.png             direction agreement rate per model x illusion at log-SNR +4, +2, 0, -2
    R3  s_panel_<rule>.png                S vs the main variable at one representative point
    R4  waveform_summary_<rule>.png       r_max and sigma_eff at one representative point (needs waveform.csv.gz)
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from analysis import plots                                              # noqa: E402
from analysis.run_analysis import diag_summary, representative_steps   # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="output/analysis", help="folder with the tables written by run_analysis.py")
    p.add_argument("--out", default=None, help="where to write the figures (default: <dir>/figures)")
    p.add_argument("--figures", nargs="+", default=list(plots.PAPER_FIGURES), choices=list(plots.PAPER_FIGURES))
    p.add_argument("--rule", default="logsnr_0", help="representative point of R3 and R4")
    p.add_argument("--rep-logsnr", nargs="+", type=float, default=None,
                   help="recompute representative_steps.csv and diag_summary.csv for these targets before drawing")
    a = p.parse_args(argv)
    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    df = pd.read_csv(d / "metrics_long.csv", low_memory=False)
    if a.rep_logsnr is not None:
        reps = representative_steps(df, a.rep_logsnr)
        reps.to_csv(d / "representative_steps.csv", index=False)
        diag_summary(df, reps).to_csv(d / "diag_summary.csv", index=False)
        print(f"rewrote {d / 'representative_steps.csv'} and {d / 'diag_summary.csv'}")
    else:
        reps = pd.read_csv(d / "representative_steps.csv")
    missing = sorted({a.rule, *plots.REP_RULES} - set(reps.rule))
    if missing:
        print(f"WARNING: representative_steps.csv has no rule(s) {missing}; panels for them are left out")
    wf = None
    if "R4" in a.figures:
        f = d / "waveform.csv.gz"
        if f.exists():
            wf = pd.read_csv(f, low_memory=False)
        else:
            print(f"{f} not found; R4 skipped")
    plots.make_paper(df, wf, reps, out, figures=a.figures, rule=a.rule)


if __name__ == "__main__":
    main()
