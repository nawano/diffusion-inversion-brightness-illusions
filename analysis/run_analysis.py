"""analysis/run_analysis.py  --  metrics for every inversion output and baseline.

Usage (from the project root)
-----
    python analysis/run_analysis.py --all-models --rep-logsnr 6 4 2 0 -2 -4 -6 --waveform-logsnr 4 2 0 -2 -4
    python analysis/run_analysis.py --model sd_v1_5 --illusion white_illusion
    python analysis/run_analysis.py --all-models --no-waveform      # S / d' only (fast)
    python analysis/run_analysis.py --list

Outputs (output/analysis/)
    metrics_long.csv          1 row = source x stimulus x step x variant: S, the window means it is
                              made of, d' (inversion only) and the exclusion flags.  variant "delta"
                              is Δ_k = L_k - L_0; variant "vae_step0" is L_0 - stimulus (the VAE
                              round trip alone; identically 0 for pixel-space models)
    waveform.csv.gz           r_K1 per (source, stimulus, step, template), computed on residual maps
                              (metrics.residualize); template "dogsig_grid_max" carries the best
                              single-scale DoG (r_K1 = r_max) and the effective scale
    representative_steps.csv  per (model, illusion, resolution): the step nearest each --rep-logsnr value
    diag_summary.csv          shift series: S against the 1-px shift at each representative step

The figures are drawn from these tables by analysis/replot.py.

Templates for the waveform correlation are the published multiscale models
(ODOG / LODOG / FLODOG at 32 px/deg, mirror padding) read from output/baselines,
and the single-scale isotropic DoG at 7 values of σ_c, computed on the fly from
the stimulus (baselines.dog_iso; not stored).
"""
from __future__ import annotations
import argparse
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_root = _here.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from analysis import loader as L                     # noqa: E402
from analysis import metrics as M                    # noqa: E402

ANALYSIS_DIR = Path("output/analysis")
TEMPLATE_IDS = ("odog_32ppd_mirror", "lodog_32ppd_mirror", "flodog_32ppd_mirror")
# Groups for which conditions below the 8-px latent cell are flagged for exclusion
# (VAE compression).  Pixel-space groups keep every condition.
LATENT_GROUPS = {"ddim", "flow_matching"}
# d' is set to NaN when the Δ pixels inside the control tiles vary less than this
# (ctrl_pixel_sd: SD around each context's mean; GI: inner test rows), i.e. when the
# change there is at the level of float16 rounding: 2 x the float16 spacing near 0.5.
DPRIME_SD_FLOOR = 2.0 * 2 ** -11


def _scalar(v):
    if isinstance(v, (np.floating, float)):
        return float(v)
    return v


def _nearest_steps(log_snr: list, targets) -> set:
    """Steps whose log-SNR is nearest to each target value (finite values only)."""
    out = set()
    vals = [(i, v) for i, v in enumerate(log_snr) if v is not None and np.isfinite(v)]
    for t in targets:
        if vals:
            out.add(min(vals, key=lambda iv: abs(iv[1] - t))[0])
    return out


def analyse_record(rec: L.Record, steps_filter, templates: dict, dogsig, with_waveform: bool,
                   waveform_logsnr=None):
    """Return (metric rows, waveform rows) for one record.

    Waveform correlations are computed on maps with the part that depends only on the
    stimulus luminance removed (metrics.residualize), for both the data and the templates.
    waveform_logsnr restricts the waveform rows to the steps nearest those log-SNR values.
    """
    ld = rec.load()
    ill = rec.illusion
    base = {"kind": rec.kind, "source": rec.name, "group": rec.group, "illusion_dir": rec.illusion_dir,
            "illusion": ill, "is_diag": rec.is_diag, "resolution": rec.resolution, "stem": rec.stem,
            **ld.condition()}
    if ill == "grating_induction":
        base["cycles_per_test_height"] = ld.meta["parameters"]["cycles_per_test_height"]
    rows, wf_rows = [], []
    with_dprime = rec.kind == "inversion"
    wf_idx = None if waveform_logsnr is None else _nearest_steps(ld.log_snr, waveform_logsnr)
    tmpl_perp = {tid: M.residualize(t, ld.stimulus)
                 for tid, t in templates.get((rec.illusion_dir, rec.resolution, rec.stem), {}).items()}
    dogsig_perp = None if dogsig is None else {sg: M.residualize(t, ld.stimulus) for sg, t in dogsig.items()}

    apply_marking = rec.kind == "inversion" and rec.group in LATENT_GROUPS

    def emit(d, step, log_snr, variant, want_wf=True):
        p = M.primary(ill, d, ld.meta)
        # below_8px_cell keeps the stimulus property; is_marked_condition (the exclusion)
        # applies to latent-space inversion models only.
        if "is_marked_condition" in p:
            p["below_8px_cell"] = bool(p["is_marked_condition"])
            p["is_marked_condition"] = bool(p["is_marked_condition"]) and apply_marking
        if with_dprime:
            p.update(M.dprime(ill, d, ld.meta, p))
            sd = p.get("ctrl_pixel_sd")
            p["dprime_below_floor"] = bool(sd is not None and np.isfinite(sd) and sd < DPRIME_SD_FLOOR)
            if p["dprime_below_floor"]:
                p["dprime"] = float("nan")
        rows.append({**base, "step": step, "log_snr": log_snr, "variant": variant,
                     **{k: _scalar(v) for k, v in p.items()}})
        if with_waveform and variant == "delta" and want_wf:
            d_perp = M.residualize(d, ld.stimulus)
            wbase = {**base, "step": step, "log_snr": log_snr}
            for tid, tmpl in tmpl_perp.items():
                wf_rows.append({**wbase, "template": tid, "r_K1": M.waveform_corr(ill, d_perp, tmpl, ld.meta)})
            if dogsig_perp is not None:
                r_sig = {}
                for s, tmpl in dogsig_perp.items():
                    r_sig[s] = M.waveform_corr(ill, d_perp, tmpl, ld.meta)
                    wf_rows.append({**wbase, "template": f"dogsig_{s:03d}", "r_K1": r_sig[s]})
                es = M.effective_scale(r_sig)
                wf_rows.append({**wbase, "template": "dogsig_grid_max", "r_K1": es["r_max"],
                                "sigma_eff_grid": es["sigma_eff_grid"], "sigma_eff_interp": es["sigma_eff_interp"],
                                "at_grid_edge": es["at_grid_edge"]})

    for i, step in enumerate(ld.steps):
        if steps_filter is not None and int(step) not in steps_filter:
            continue
        emit(ld.delta[i], int(step), ld.log_snr[i], "delta", want_wf=(wf_idx is None or i in wf_idx))
    if ld.delta0 is not None:
        emit(ld.delta0, 0, ld.log_snr[0], "vae_step0")        # L_0 - stimulus
    return rows, wf_rows


# ------------------------------------------------------------------ templates
def build_templates(baseline_recs: list[L.Record], ids) -> dict:
    """{(illusion_dir, res, stem): {template_id: Δ}} for the requested baseline ids."""
    out: dict = defaultdict(dict)
    for r in baseline_recs:
        if r.name in ids:
            out[(r.illusion_dir, r.resolution, r.stem)][r.name] = r.load().delta[0]
    return out


def dogsig_templates(stimulus: np.ndarray, resolution: int) -> dict:
    """Single-scale isotropic DoG at every σ_c of the grid (64 px: 8x nearest-neighbour
    upsampling, filtering at 512 px, 8 x 8 block mean)."""
    from baselines.dog_iso import dog_iso, SIGMA_GRID
    if resolution == 512:
        return {s: dog_iso(stimulus, s) for s in SIGMA_GRID}
    from baselines.resample import upsample_nearest, block_mean
    up = upsample_nearest(stimulus, 8)
    return {s: block_mean(dog_iso(up, s), 8) for s in SIGMA_GRID}


# ------------------------------------------------------------------ representative steps
def representative_steps(df: pd.DataFrame, rep_logsnr: list[float]) -> pd.DataFrame:
    """Per (model, illusion, resolution): the step whose log-SNR is nearest each target."""
    rows = []
    d = df[(df.kind == "inversion") & (df.variant == "delta") & (~df.is_diag)]
    for (model, ill, res), g in d.groupby(["source", "illusion", "resolution"]):
        ls = g.dropna(subset=["log_snr"]).groupby("step")["log_snr"].first()
        if not len(ls):
            continue
        for target in rep_logsnr:
            step = int((ls - target).abs().idxmin())
            rows.append({"source": model, "illusion": ill, "resolution": res, "rule": f"logsnr_{target:g}",
                         "step": step, "log_snr": float(ls[step])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ shift series
def _repeat_share(vals: np.ndarray, period: int) -> float:
    """Fraction of the shift-variance of S(shift) that repeats every `period` shifts.

    S is averaged over the shifts that are equal modulo `period` (e.g. period 8 with
    shifts 0..15: shifts 0 and 8, 1 and 9, ..., 7 and 15); the variance of this
    repeating pattern is divided by the variance of S.  Any pattern that repeats with
    that period counts, whatever its shape.  A pattern that repeats every 2 shifts also
    repeats every 4 and 8, so share(2) <= share(4) <= share(8).  NaN unless the number
    of shifts is a multiple of `period` larger than `period` (shifts 0..N-1 in 1-px steps).
    """
    n = len(vals)
    if n <= period or n % period:
        return float("nan")
    x = np.asarray(vals, dtype=np.float64)
    var = float(np.mean((x - x.mean()) ** 2))
    if var <= 0:
        return float("nan")
    pattern = x.reshape(n // period, period).mean(axis=0)      # mean over shifts with equal residue
    return float(np.mean((pattern - x.mean()) ** 2) / var)


def diag_summary(df: pd.DataFrame, reps: pd.DataFrame) -> pd.DataFrame:
    """S as a function of the 1-px shift in the shift series, per (source, illusion,
    resolution, condition, representative step).

    shift_var_ratio = SD over shifts / RMS over shifts (both population, so 0..1): 0 when S
    does not change with the shift, close to 1 when the shift-variation dominates any
    constant part (exactly 1 when the mean over shifts is 0).
    rep_frac_p{2,4,8} = fraction of the shift-variance that repeats every 2 / 4 / 8 shifts
    (_repeat_share).  Period 8 is the latent cell, period 2 the pixel parity; a response
    locked to a 16-px unit (PixelDiT patch, SD3 / FLUX token) is in 1 - rep_frac_p8.
    With 8 shifts (64 px) only periods 2 and 4 are defined.
    """
    d = df[(df.kind == "inversion") & (df.variant == "delta") & (df.is_diag)]
    if d.empty:
        return pd.DataFrame()
    steps_of: dict = {}
    for _, r in reps.dropna(subset=["step"]).iterrows():
        steps_of.setdefault((r.source, r.illusion, int(r.resolution)), set()).add((int(r.step), r.rule))
    rows = []
    keys = ["source", "group", "illusion", "resolution", "main_value", "contrast_ratio", "direction"]
    for (src, grp, ill, res, mv, cr, dr), g in d.groupby(keys, dropna=False):
        for step, rule in sorted(steps_of.get((src, ill, int(res)), ()), key=str):
            gs = g[g.step == step]
            if gs.empty:
                continue
            by_shift = gs.groupby("shift_px")["S"].mean().sort_index()
            sh = by_shift.index.to_numpy(dtype=float); vals = by_shift.to_numpy(dtype=float)
            if len(vals) < 2 or not np.all(np.diff(sh) == 1):
                continue
            rms = float(np.sqrt(np.mean(vals ** 2)))
            rows.append({"source": src, "group": grp, "illusion": ill, "resolution": res, "main_value": mv,
                         "contrast_ratio": cr, "direction": dr, "step": step, "rule": rule,
                         "log_snr": gs["log_snr"].iloc[0], "n_shifts": len(vals),
                         "S_mean": float(vals.mean()), "S_sd_shift": float(vals.std(ddof=1)),
                         "S_min": float(vals.min()), "S_max": float(vals.max()),
                         "shift_var_ratio": float(vals.std(ddof=0) / rms) if rms > 0 else float("nan"),
                         "rep_frac_p2": _repeat_share(vals, 2), "rep_frac_p4": _repeat_share(vals, 4),
                         "rep_frac_p8": _repeat_share(vals, 8),
                         "sign_consistent": bool(np.sign(vals.min()) == np.sign(vals.max())),
                         "S_by_shift": ";".join(f"{int(x)}:{v:+.4g}" for x, v in zip(sh, vals))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ CLI
def _build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--all-models", action="store_true")
    g.add_argument("--model", nargs="+")
    p.add_argument("--illusion", nargs="+")
    p.add_argument("--resolution", nargs="+", type=int)
    p.add_argument("--steps", nargs="+", type=int, help="subset of inversion steps (default: all)")
    p.add_argument("--inversion-root", default="output/inversion")
    p.add_argument("--baseline-root", default="output/baselines")
    p.add_argument("--stimuli-root", default="output/stimuli")
    p.add_argument("--templates", nargs="+", default=list(TEMPLATE_IDS))
    p.add_argument("--no-waveform", action="store_true")
    p.add_argument("--waveform-logsnr", nargs="+", type=float, default=None,
                   help="compute waveform rows only at the steps nearest these log-SNR values (default: all steps)")
    p.add_argument("--no-dogsig", action="store_true", help="skip the single-scale DoG templates")
    p.add_argument("--no-baselines", action="store_true", help="skip metrics rows for baseline records")
    p.add_argument("--rep-logsnr", nargs="+", type=float, default=[4.0, 2.0, 0.0, -2.0])
    p.add_argument("--out", default=str(ANALYSIS_DIR))
    p.add_argument("--list", action="store_true")
    return p


def main(argv=None):
    a = _build_parser().parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = None if (a.all_models or a.model is None) else a.model
    inv = L.discover_inversion(a.inversion_root, models, a.illusion, a.resolution, a.stimuli_root)
    base = L.discover_baselines(a.baseline_root, None, a.illusion, a.resolution, a.stimuli_root)
    if a.list:
        for r in inv + base:
            print(r.kind, r.name, r.illusion_dir, r.resolution, r.stem)
        print(f"{len(inv)} inversion, {len(base)} baseline records")
        return
    templates = {} if a.no_waveform else build_templates(base, set(a.templates))
    t0 = time.time()
    rows, wf_rows = [], []
    todo = inv + ([] if a.no_baselines else base)
    stim_cache: dict = {}
    n_failed = 0
    for i, rec in enumerate(todo):
        dogsig = None
        if not a.no_waveform and not a.no_dogsig and rec.kind == "inversion":
            key = (rec.illusion_dir, rec.resolution, rec.stem)
            if key not in stim_cache:
                stim_cache.clear()
                stim_cache[key] = dogsig_templates(rec.stimulus()[0], rec.resolution)
            dogsig = stim_cache[key]
        try:
            r, w = analyse_record(rec, set(a.steps) if a.steps else None, templates, dogsig, not a.no_waveform,
                                  a.waveform_logsnr)
        except Exception as e:                       # keep going; counted and reported at the end
            warnings.warn(f"{rec.lum_path}: {type(e).__name__}: {e}")
            n_failed += 1
            continue
        rows += r; wf_rows += w
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"[{i + 1}/{len(todo)}] {rec.name} {rec.stem}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        print("no records"); return
    df.to_csv(out / "metrics_long.csv", index=False)
    if wf_rows:
        pd.DataFrame(wf_rows).to_csv(out / "waveform.csv.gz", index=False, float_format="%.5g")
    reps = representative_steps(df, a.rep_logsnr)
    reps.to_csv(out / "representative_steps.csv", index=False)
    diag = diag_summary(df, reps)
    diag.to_csv(out / "diag_summary.csv", index=False)
    print(f"wrote {len(df)} metric rows, {len(wf_rows)} waveform rows, {len(diag)} shift-series rows to {out}")
    if n_failed:
        print(f"WARNING: {n_failed} of {len(todo)} records could not be analysed (see the warnings above)")


if __name__ == "__main__":
    main()
