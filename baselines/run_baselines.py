"""baselines/run_baselines.py -- compute the outputs of the DoG-family baseline models.

For every baseline and stimulus of the main set, writes (format: inversion/OUTPUT_FORMAT.md, section 4)
    output/baselines/<baseline>/<illusion>/<size>/{stem}_lum.npz   lum float32 (1, H, W), steps [0]
    output/baselines/<baseline>/<illusion>/<size>/{stem}_baseline.json

Baselines and the stimuli they cover (the shift series is not used):
    dogsig_1 ... dogsig_64                    single-scale isotropic DoG, sigma_c = 1 ... 64 px   all stimuli
    odog|lodog|flodog _32ppd_mirror           published multiscale models at 32 px/deg            all stimuli
    odog_16ppd_mirror, odog_64ppd_mirror      ODOG at 16 and 64 px/deg                            shift 0 only (standard and mirrored)

64 px stimuli: nearest-neighbour x8 -> filtered at the 512 px geometry -> 8x8 block mean.
Borders: mirror padding by 1/4 of the image size per side.  The normalisation of ODOG,
LODOG and FLODOG is computed over the stimulus only.

Usage (project root):
    python baselines/run_baselines.py                      # everything, until done
    python baselines/run_baselines.py --budget 3600        # stop after ~1 h (resume by re-running)
    python baselines/run_baselines.py --workers 4          # multiprocessing
    python baselines/run_baselines.py --baseline odog_32ppd_mirror dogsig_4 --illusion white_illusion --size 512
    python baselines/run_baselines.py --list               # count remaining jobs
Existing output files are skipped, so the run can be interrupted and resumed.
"""
from __future__ import annotations
import argparse
import datetime as _dt
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from baselines.dog_iso import dog_multiscale, SIGMA_GRID                                   # noqa: E402
from baselines import resample                                                              # noqa: E402

STIM_ROOT = Path("output/stimuli")
OUT_ROOT = Path("output/baselines")
MS_MODELS = ("odog", "lodog", "flodog")
PAD_FRAC = 0.25
NORM_SCOPE = "stimulus"

# ------------------------------------------------------------------ baseline catalogue
def catalogue() -> dict[str, dict]:
    """baseline id -> spec.  ``all_shifts`` False = shift-0 stimuli only."""
    cat = {}
    for m in MS_MODELS:
        cat[f"{m}_32ppd_mirror"] = dict(kind="ms", model=m, ppd=32, pad="mirror", all_shifts=True)
    for ppd in (16, 64):                    # ODOG also at 16 and 64 px/deg (shift-0 stimuli only)
        cat[f"odog_{ppd}ppd_mirror"] = dict(kind="ms", model="odog", ppd=ppd, pad="mirror", all_shifts=False)
    # Single-scale isotropic DoG at each sigma of the grid (dog_multiscale with a
    # single sigma is the single-scale DoG).
    for s in SIGMA_GRID:
        cat[f"dogsig_{int(s)}"] = dict(kind="dogms", sigmas=[float(s)], all_shifts=True)
    return cat


# ------------------------------------------------------------------ one job
def _compute(spec: dict, img512: np.ndarray) -> tuple[np.ndarray, dict]:
    """Filter output at 512 px geometry and a description for the JSON."""
    if spec["kind"] == "ms":
        from baselines import odog_multyscale as om
        out = om.apply(img512, spec["model"], spec["ppd"], spec["pad"], PAD_FRAC)
        om._cache.clear()
        desc = dict(model=spec["model"], ppd=spec["ppd"], pad=spec["pad"], pad_frac=PAD_FRAC, norm_scope=NORM_SCOPE,
                    sigma_c_px=[float(s) for s in om.center_sigmas_px(spec["model"], spec["ppd"])])
    elif spec["kind"] == "dogms":
        out = dog_multiscale(img512, spec["sigmas"], pad_mode="mirror", pad_frac=PAD_FRAC)
        desc = dict(model="dog_iso_multiscale", ppd=None, pad="mirror", pad_frac=PAD_FRAC, norm_scope=None,
                    sigma_c_px=[float(s) for s in spec["sigmas"]], surround_ratio=2.0, weights="equal")
    else:
        raise ValueError(f"unknown baseline kind {spec['kind']!r}")
    return out, desc


def _replace_retry(src: Path, dst: Path, tries: int = 20, wait: float = 0.5) -> None:
    """os.replace with retries: on Windows a just-written file may be held briefly
    by an antivirus scanner / indexer, which raises PermissionError."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))


def run_job(job: tuple) -> str:
    bid, spec, ill_dir, res, stem = job
    out_dir = OUT_ROOT / bid / ill_dir / f"{res:03d}"
    npz_path = out_dir / f"{stem}_lum.npz"
    if npz_path.exists():
        return "skip"
    sdir = STIM_ROOT / ill_dir / f"{res:03d}"
    img = np.asarray(Image.open(sdir / f"{stem}.png").convert("L"), dtype=np.float64) / 255.0
    img512 = resample.upsample_nearest(img, 8) if res == 64 else img
    out, desc = _compute(spec, img512)
    if res == 64:
        out = resample.block_mean(out, 8)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_name(f"{stem}_lum.tmp.npz")
    if tmp.exists():                                        # leftover from an interrupted run
        tmp.unlink()
    np.savez_compressed(tmp, lum=out.astype(np.float32)[None], steps=np.array([0], dtype=np.int32))
    _replace_retry(tmp, npz_path)                           # atomic: a half-written file never counts as done
    info = {"format_version": 2, "baseline": bid, **desc, "illusion": ill_dir, "stimulus": stem,
            "resolution": res, "image_shape": list(out.shape), "upsampled_from": 64 if res == 64 else None,
            "luminance": "filter output (arbitrary units, may be negative), float32; Δ = lum[0]",
            "created": _dt.datetime.now().isoformat(timespec="seconds")}
    with open(out_dir / f"{stem}_baseline.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return "done"


# ------------------------------------------------------------------ job list
def build_jobs(baselines=None, illusions=None, sizes=None) -> list[tuple]:
    cat = catalogue()
    jobs = []
    for bid, spec in cat.items():
        if baselines is not None and bid not in baselines:
            continue
        for ill_path in sorted(STIM_ROOT.iterdir()):
            ill_dir = ill_path.name
            if not ill_path.is_dir():
                continue
            if ill_dir.endswith("_diag"):                     # shift series: not used for the baselines
                continue
            if illusions is not None and ill_dir not in illusions:
                continue
            for res_path in sorted(ill_path.iterdir()):
                res = int(res_path.name)
                if sizes is not None and res not in sizes:
                    continue
                for js in sorted(res_path.glob("*.json")):
                    stem = js.stem
                    if not spec["all_shifts"] and "_s00_" not in stem:
                        continue
                    jobs.append((bid, spec, ill_dir, res, stem))
    return jobs


def _pending(jobs):
    return [j for j in jobs if not (OUT_ROOT / j[0] / j[2] / f"{j[3]:03d}" / f"{j[4]}_lum.npz").exists()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", nargs="+")
    p.add_argument("--illusion", nargs="+")
    p.add_argument("--size", nargs="+", type=int)
    p.add_argument("--budget", type=float, default=None, help="seconds; stop submitting new jobs after this")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    jobs = build_jobs(a.baseline, a.illusion, a.size)
    todo = _pending(jobs)
    print(f"{len(jobs)} jobs, {len(todo)} pending", flush=True)
    if a.list:
        by = {}
        for j in todo:
            by[j[0]] = by.get(j[0], 0) + 1
        for k, v in sorted(by.items()):
            print(f"  {k:28s} {v}")
        return
    t0 = time.time(); n = 0
    if a.workers > 1:
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(run_job, todo, chunksize=1):
                n += r == "done"
                if n % 20 == 0:
                    print(f"{n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
                if a.budget is not None and time.time() - t0 > a.budget:
                    print("BUDGET reached; terminating pool (finished files are kept)", flush=True)
                    pool.terminate(); break
    else:
        for j in todo:
            if a.budget is not None and time.time() - t0 > a.budget:
                print("BUDGET reached", flush=True); break
            run_job(j); n += 1
            if n % 20 == 0:
                print(f"{n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"finished {n} jobs in {time.time() - t0:.0f}s; remaining {len(_pending(jobs))}", flush=True)


if __name__ == "__main__":
    main()
