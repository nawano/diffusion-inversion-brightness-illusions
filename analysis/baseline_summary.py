"""analysis/baseline_summary.py -- direction agreement and S of the DoG-family baselines.

Baselines have a single output (step 0), so no representative step is involved.  Exclusion
(Methods 2.5.2): only the Mach edge conditions (ramp width <= 2 px at 512 px, 0 px at 64 px) are dropped; the below-cell
exclusion applies to latent-space models only.

Outputs (in --dir unless --out is given):
    baseline_summary_bywidth.csv   source x illusion x resolution x main_value
    baseline_summary.csv           source x illusion x resolution (levels of the main variable pooled)

The columns (n, signrate, S_med, S_q25, S_q75, absS_med) are those of rep_summary.csv.  S is
multiplied by --scale (default 1000; the filter outputs are in arbitrary units).  rep_summary.py
does not scale S by default, so the two tables are on different scales.

Usage (from the project root):
    python analysis/baseline_summary.py
    python analysis/baseline_summary.py --dir output/analysis_check   # tables of another run
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS_W = ["source", "illusion", "resolution", "main_variable", "main_value"]
KEYS = ["source", "illusion", "resolution"]


def _agg(g: pd.DataFrame) -> pd.Series:
    s = g["S"].to_numpy(dtype=float)
    return pd.Series(
        {
            "n": int(s.size),
            "signrate": float(np.mean(s > 0)),
            "S_med": float(np.median(s)),
            "S_q25": float(np.percentile(s, 25)),
            "S_q75": float(np.percentile(s, 75)),
            "absS_med": float(np.median(np.abs(s))),
        }
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("output/analysis"), help="folder with metrics_long.csv")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: --dir)")
    ap.add_argument("--scale", type=float, default=1000.0, help="multiply S by this")
    args = ap.parse_args(argv)
    out = args.out or args.dir

    d = pd.read_csv(args.dir / "metrics_long.csv", low_memory=False)
    m = (d["kind"] == "baseline") & (d["variant"] == "delta") & (~d["is_diag"].astype(bool))
    m &= ~d["is_edge_condition"].eq(True)                            # NaN: not Mach bands
    b = d.loc[m, KEYS_W + ["S"]].copy()
    if b["S"].isna().any():
        raise ValueError("NaN S in baseline rows")
    b["S"] = b["S"] * args.scale

    byw = b.groupby(KEYS_W, sort=True).apply(_agg, include_groups=False).reset_index()
    byw["n"] = byw["n"].astype(int)
    pooled = b.groupby(KEYS, sort=True).apply(_agg, include_groups=False).reset_index()
    pooled["n"] = pooled["n"].astype(int)

    out.mkdir(parents=True, exist_ok=True)
    byw.to_csv(out / "baseline_summary_bywidth.csv", index=False)
    pooled.to_csv(out / "baseline_summary.csv", index=False)
    print(f"rows used: {len(b)}  bywidth: {len(byw)}  pooled: {len(pooled)}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
