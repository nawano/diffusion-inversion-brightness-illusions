"""analysis/rep_summary.py -- direction agreement, S and d' at each representative step.

Joins metrics_long.csv with representative_steps.csv and writes
rep_summary.csv: one row per source x illusion x resolution x rule with
    n            stimuli counted (main set; excluded conditions of Methods 2.5.2 dropped)
    signrate     direction agreement rate, fraction with S > 0 (as in figure R-2)
    S_med, S_q25, S_q75      median and quartiles of S (luminance units, 0-1 scale)
    absS_med     median of |S|
    dprime_med   median d' (NaN where d' is not defined)
    dprime_gt2   fraction with d' > 2 (NaN where d' is not defined)
    step, log_snr            the representative step and its actual log-SNR

Usage (from the project root):
    python analysis/rep_summary.py                       # reads/writes output/analysis
    python analysis/rep_summary.py --dir output/analysis_check   # tables of another run

S is not scaled by default (--scale 1), so S_med, S_q25 and S_q75 are in luminance units.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

USECOLS = ["kind", "source", "illusion", "is_diag", "resolution", "step", "log_snr", "variant",
           "S", "dprime", "is_marked_condition", "is_edge_condition"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="output/analysis")
    p.add_argument("--scale", type=float, default=1.0, help="multiply S by this (e.g. 1000 or 255) in the output")
    a = p.parse_args(argv)
    d = Path(a.dir)

    m = pd.read_csv(d / "metrics_long.csv", usecols=lambda c: c in USECOLS, low_memory=False)
    reps = pd.read_csv(d / "representative_steps.csv").dropna(subset=["step"])
    reps["step"] = reps["step"].astype(int)

    m = m[(m.kind == "inversion") & (m.variant == "delta") & (~m.is_diag.astype(bool))]
    for c in ("is_marked_condition", "is_edge_condition"):
        if c not in m.columns:
            m[c] = False
        m[c] = m[c].eq(True)                         # empty (NaN) counts as False
    m = m[~m.is_marked_condition & ~m.is_edge_condition]

    rows = []
    for _, r in reps.iterrows():
        g = m[(m.source == r.source) & (m.illusion == r.illusion)
              & (m.resolution == int(r.resolution)) & (m.step == r.step)]
        if g.empty:
            continue
        s = g["S"].astype(float) * a.scale
        dp = g["dprime"].astype(float) if "dprime" in g else pd.Series(np.nan, index=g.index)
        dp = dp.dropna()                             # d' only where it is defined (median and fraction alike)
        rows.append({
            "source": r.source, "illusion": r.illusion, "resolution": int(r.resolution), "rule": r.rule,
            "step": r.step, "log_snr": float(g["log_snr"].iloc[0]),
            "n": int(len(g)), "signrate": float((s > 0).mean()),
            "S_med": float(s.median()), "S_q25": float(s.quantile(0.25)), "S_q75": float(s.quantile(0.75)),
            "absS_med": float(s.abs().median()),
            "dprime_med": float(dp.median()) if len(dp) else np.nan,
            "dprime_gt2": float((dp > 2).mean()) if len(dp) else np.nan,
        })
    out = pd.DataFrame(rows)
    order = sorted(set(out.rule), key=lambda r: -float(r.split("_", 1)[1]))      # logsnr_6, logsnr_4, ...
    out["rule"] = pd.Categorical(out["rule"], order, ordered=True)
    out = out.sort_values(["source", "illusion", "resolution", "rule"]).reset_index(drop=True)
    out.to_csv(d / "rep_summary.csv", index=False)
    print(f"wrote {d / 'rep_summary.csv'}: {len(out)} rows (S scaled x{a.scale:g})")

    # compact pivot for a quick look: median S and median d' per rule
    for col in ("S_med", "dprime_med"):
        pv = out.pivot_table(index=["source", "illusion", "resolution"], columns="rule", values=col, observed=True)
        print(f"\n== {col} ==")
        with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.3g}".format):
            print(pv)


if __name__ == "__main__":
    main()
