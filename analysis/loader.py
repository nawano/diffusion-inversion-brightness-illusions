"""analysis/loader.py  --  reading inversion and baseline outputs.

Contract (inversion/OUTPUT_FORMAT.md):
    output/inversion/<model>/<illusion_dir>/<res>/{stem}_lum.npz   (+ _steps.json)
    output/baselines/<baseline>/<illusion_dir>/<res>/{stem}_lum.npz (+ _baseline.json)
    output/stimuli/<illusion_dir>/<res>/{stem}.json / .png

A ``Record`` describes one (source, stimulus) pair.  ``Record.load()`` returns
the delta stack Δ_t = lum[t] - lum[0] (inversion) or lum[0] itself (baseline),
the step axis (step index and log-SNR where available) and the stimulus
metadata.  Windows are never read from the npz; they come from the stimulus
JSON only.  Metrics (analysis/metrics.py) are pure functions of
(Δ, stimulus JSON) and know nothing about files.

Inversion outputs must have format_version 3 (inversion/OUTPUT_FORMAT.md);
``discover_inversion`` stops if any output found has another value.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

INVERSION_FORMAT_VERSION = 3     # inversion/OUTPUT_FORMAT.md

MAIN_VARIABLE = {
    "mach_bands": "ramp_width_px",
    "chevreul": "step_width_px",
    "hermann_grid": "corridor_width_px",
    "grating_induction": "period_px",
    "white_illusion": "stripe_width_px",
    "simultaneous_contrast": "patch_size_px",
}


def base_illusion(illusion_dir: str) -> str:
    return illusion_dir[:-5] if illusion_dir.endswith("_diag") else illusion_dir


def _res_dirname(res: int) -> str:
    return f"{res:03d}"


# --------------------------------------------------------------------------- Record
@dataclass
class Record:
    kind: str                 # "inversion" | "baseline"
    name: str                 # model name or baseline id
    illusion_dir: str         # e.g. "mach_bands_diag"
    resolution: int
    stem: str
    lum_path: Path
    info_path: Path | None = None       # _steps.json / _baseline.json (may be missing)
    stim_root: Path = field(default=Path("output/stimuli"))
    group: str | None = None
    _info: dict | None = field(default=None, repr=False)

    # ---- derived
    @property
    def illusion(self) -> str:
        return base_illusion(self.illusion_dir)

    @property
    def is_diag(self) -> bool:
        return self.illusion_dir.endswith("_diag")

    @property
    def stim_json(self) -> Path:
        return self.stim_root / self.illusion_dir / _res_dirname(self.resolution) / f"{self.stem}.json"

    @property
    def stim_png(self) -> Path:
        return self.stim_json.with_suffix(".png")

    # ---- loading
    def info(self) -> dict:
        if self._info is None:
            if self.info_path is not None and self.info_path.exists():
                with open(self.info_path, encoding="utf-8") as f:
                    self._info = json.load(f)
            else:
                self._info = {}
        return self._info

    def stimulus(self) -> tuple[np.ndarray, dict]:
        with open(self.stim_json, encoding="utf-8") as f:
            meta = json.load(f)
        img = np.asarray(Image.open(self.stim_png).convert("L"), dtype=np.float32) / 255.0
        return img, meta

    def lum(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw luminance stack (S, H, W) float32 and step numbers."""
        z = np.load(self.lum_path)
        lum = z["lum"].astype(np.float32)
        steps = z["steps"].astype(np.int32) if "steps" in z else np.arange(lum.shape[0], dtype=np.int32)
        return lum, steps

    def step_axis(self, steps: np.ndarray) -> list:
        """log-SNR per step from _steps.json (None where undefined / unavailable)."""
        sched = self.info().get("schedule")
        if not sched:
            return [None] * len(steps)
        by_step = {int(s["step"]): s.get("log_snr") for s in sched}
        return [by_step.get(int(s)) for s in steps]

    def load(self) -> "Loaded":
        lum, steps = self.lum()
        img, meta = self.stimulus()
        if lum.shape[1:] != img.shape:
            raise ValueError(f"{self.lum_path}: lum shape {lum.shape[1:]} != stimulus {img.shape}")
        if self.kind == "inversion":
            if steps[0] != 0:
                raise ValueError(f"{self.lum_path}: first step is {steps[0]}, expected 0")
            delta = lum - lum[0][None]
            delta0 = lum[0] - img                      # VAE round trip only
        else:
            delta = lum                                 # filter output = Δ
            delta0 = None
        return Loaded(self, delta, steps, self.step_axis(steps), img, meta, delta0)


@dataclass
class Loaded:
    rec: Record
    delta: np.ndarray            # (S, H, W)
    steps: np.ndarray            # (S,)
    log_snr: list                # (S,) float or None
    stimulus: np.ndarray         # (H, W) in [0, 1]
    meta: dict
    delta0: np.ndarray | None    # L_0 - stimulus (inversion only)

    @property
    def main_value(self):
        return self.meta["parameters"][MAIN_VARIABLE[self.rec.illusion]]

    def condition(self) -> dict:
        p = self.meta["parameters"]
        return {"main_variable": MAIN_VARIABLE[self.rec.illusion], "main_value": self.main_value,
                "contrast_ratio": p.get("contrast_ratio"), "shift_px": p.get("shift_px"),
                "direction": p.get("direction", p.get("polarity"))}


# ------------------------------------------------------------------------ discovery
def _walk(root: Path, kind: str, names, illusions, resolutions, stim_root, info_suffix) -> list[Record]:
    out: list[Record] = []
    if not root.exists():
        return out
    for npz in sorted(root.rglob("*_lum.npz")):
        parts = npz.relative_to(root).parts
        if len(parts) != 4:
            continue
        name, ill_dir, res_s, fname = parts
        try:
            res = int(res_s)
        except ValueError:
            continue
        if names is not None and name not in names:
            continue
        if illusions is not None and ill_dir not in illusions and base_illusion(ill_dir) not in illusions:
            continue
        if resolutions is not None and res not in resolutions:
            continue
        stem = fname[: -len("_lum.npz")]
        info = npz.with_name(f"{stem}{info_suffix}")
        out.append(Record(kind, name, ill_dir, res, stem, npz, info if info.exists() else None, Path(stim_root)))
    return out


def discover_inversion(root="output/inversion", models=None, illusions=None, resolutions=None,
                       stim_root="output/stimuli") -> list[Record]:
    recs = _walk(Path(root), "inversion", models, illusions, resolutions, stim_root, "_steps.json")
    _require_format(recs)
    for r in recs:
        r.group = group_of(r.name)
    return recs


def _require_format(recs: list[Record]) -> None:
    """Stop if any inversion output is not INVERSION_FORMAT_VERSION (or has no _steps.json)."""
    bad = [r for r in recs if r.info().get("format_version") != INVERSION_FORMAT_VERSION]
    if bad:
        models = sorted({r.name for r in bad})
        examples = "\n  ".join(str(r.lum_path) for r in bad[:3])
        raise RuntimeError(
            f"{len(bad)} inversion outputs are not format_version {INVERSION_FORMAT_VERSION} "
            f"(models: {', '.join(models)}).  Move these outputs out of the inversion root "
            f"or re-run inversion/run_all.py for them.\n  e.g. {examples}")


def discover_baselines(root="output/baselines", baselines=None, illusions=None, resolutions=None,
                       stim_root="output/stimuli") -> list[Record]:
    return _walk(Path(root), "baseline", baselines, illusions, resolutions, stim_root, "_baseline.json")


_GROUP_CACHE: dict | None = None


def group_of(model: str) -> str:
    """Architecture group of a model from inversion/config.py.  The group decides whether
    the below-cell conditions are excluded, so an unknown model is an error."""
    global _GROUP_CACHE
    if _GROUP_CACHE is None:
        import importlib.util
        cfg_path = Path(__file__).resolve().parent.parent / "inversion" / "config.py"
        spec = importlib.util.spec_from_file_location("inversion_config", cfg_path)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)                 # config.py has no side effects
        _GROUP_CACHE = {k: v["group"] for k, v in cfg.MODEL_CONFIGS.items()}
    if model not in _GROUP_CACHE:
        raise KeyError(f"model {model!r} is not in inversion/config.py")
    return _GROUP_CACHE[model]
