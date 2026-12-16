# inversion/base_inverter.py
"""
Abstract base class for the DDIM and flow matching inverters.

Handles stimulus discovery, loading, result saving, checkpointing and
logging, so that each concrete inverter only implements load_model() and
invert_image().

Output contract (OUTPUT_FORMAT.md): for every stimulus the base class writes
{stem}_lum.npz (luminance at every step, float16, shape S x H x W, not
clipped to [0, 1]), {stem}_steps.json (per-step noise schedule, log-SNR and
run information) and a few 8-bit PNGs for visual inspection.  The analysis
reads nothing else.
"""

import abc
import datetime as _dt
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

OUTPUT_FORMAT_VERSION = 3   # bump when the file contract changes (OUTPUT_FORMAT.md)


@dataclass
class InversionResult:
    """What invert_image() returns.

    frames   : {step_index: float32 array (H, W, 3)} for every step
               0..num_steps, on the 0-1 scale of the stimulus but NOT clipped
               to [0, 1]: changes beyond the displayable range are part of the
               measurement.  Step 0 is the encode -> decode round trip (VAE
               for latent models, identity for pixel-space models).
    schedule : one dict per step, index 0..num_steps, with the noise level
               the frame corresponds to.  Exactly one of the two keys is set:
                 "alpha_bar" (DDIM / DeepFloyd, alphas_cumprod[t]) or
                 "sigma"     (flow matching, x_t = (1 - sigma) x0 + sigma eps)
               plus "t" (scheduler timestep; 0 for step 0).
    """
    frames: dict[int, np.ndarray]
    schedule: list[dict] = field(default_factory=list)


def frame_to_pil(frame: np.ndarray) -> Image.Image:
    """8-bit RGB preview of a frame.  Clipped to [0, 1] before the conversion,
    so out-of-range values saturate instead of wrapping around in uint8.
    Used for the inspection PNGs only, never for the saved luminance."""
    return Image.fromarray((np.clip(frame, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")


def frame_luminance(frame: np.ndarray) -> np.ndarray:
    """Luminance = equal-weight mean of R, G, B (stimuli are achromatic)."""
    return frame.astype(np.float32).mean(axis=2)


def log_snr(entry: dict) -> Optional[float]:
    """log-SNR of a schedule entry; None where it is +/- infinite."""
    if "alpha_bar" in entry and entry["alpha_bar"] is not None:
        a = float(entry["alpha_bar"])
        if a <= 0.0 or a >= 1.0:
            return None
        return math.log(a / (1.0 - a))
    if "sigma" in entry and entry["sigma"] is not None:
        sg = float(entry["sigma"])
        if sg <= 0.0 or sg >= 1.0:
            return None
        return 2.0 * math.log((1.0 - sg) / sg)
    return None


class BaseInverter(abc.ABC):
    """
    Abstract base class for diffusion model inversion.

    Concrete subclasses
    -------------------
    DDIMInverter          : SD 1.5 / 2.1 / XL           (latent-space DDIM)
    FlowMatchingInverter  : SD3 / SD3.5 Medium, FLUX.1  (latent-space flow matching)
    PixelDiTInverter      : PixelDiT-C / PixelDiT-T     (pixel-space flow matching)
    DeepFloydInverter     : DeepFloyd IF Stage I         (pixel-space DDIM, 64 px)
    ADMInverter           : ADM ImageNet 64              (pixel-space DDIM, 64 px)

    Each subclass implements load_model() and invert_image(); everything
    else (I/O, checkpointing, logging) is handled here.
    """

    def __init__(
        self,
        model_name: str,
        model_config: dict,
        stimuli_root: Path,
        output_root: Path,
        capture_steps: list[int],
        device: str = "cuda",
        log_level: int = logging.INFO,
    ) -> None:
        """
        Parameters
        ----------
        model_name : str
            Short identifier used for output directories (e.g. "sd_v1_5").
        model_config : dict
            Entry from config.MODEL_CONFIGS for this model.
        stimuli_root : Path
            Root of generated stimuli (output/stimuli/).
        output_root : Path
            Root for inversion outputs (output/inversion/).
        capture_steps : list[int]
            Steps at which an 8-bit PNG preview is written (visual
            inspection only; the luminance of every step is always saved).
            Step 0 and the final step are always added.
        device : str
            "cuda" or "cpu".
        log_level : int
            Python logging level.
        """
        self.model_name = model_name
        self.model_config = model_config
        self.stimuli_root = Path(stimuli_root)
        self.output_root = Path(output_root)
        self.capture_steps = sorted(set(capture_steps))
        self.device = device
        self.pipeline = None  # populated by load_model()

        self._setup_logging(log_level)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _setup_logging(self, log_level: int) -> None:
        log_dir = self.output_root / self.model_name
        log_dir.mkdir(parents=True, exist_ok=True)

        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(log_dir / "inversion.log", encoding="utf-8")
        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)

        self.logger = logging.getLogger(f"{self.__class__.__name__}.{self.model_name}")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        self.logger.addHandler(file_handler)
        self.logger.addHandler(stream_handler)
        self.logger.propagate = False

    # ------------------------------------------------------------------
    # Abstract interface — implemented by each concrete inverter
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def load_model(self) -> None:
        """
        Load the diffusion model pipeline and assign it to self.pipeline.
        Called once before the main processing loop.
        """

    @abc.abstractmethod
    def invert_image(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Run inversion and return decoded frames + noise schedule at ALL
        steps 0..num_steps (see InversionResult).

        Parameters
        ----------
        image : PIL.Image.Image
            Input stimulus (RGB, model-native resolution).
        num_steps : int
            Total number of inversion steps (from config).

        Note
        ----
        Frames are float32, taken before any 8-bit conversion and not
        clipped to [0, 1], so the saved luminance keeps sub-1/255 precision
        (float16) and values outside the displayable range.  Every step is
        decoded because the full trajectory is saved.
        """

    def precision_info(self) -> dict:
        """Run-precision description written into {stem}_steps.json.
        Subclasses override to report dtype / quantisation / offloading."""
        return {"dtype": None, "quantization": None, "offload": None}

    # ------------------------------------------------------------------
    # Stimulus discovery and loading
    # ------------------------------------------------------------------

    def discover_stimuli(self, illusion_type: str, resolution: int) -> list[Path]:
        """
        Return sorted list of PNG paths for one illusion at one resolution.
        """
        subdir = self.stimuli_root / illusion_type / f"{resolution:03d}"
        if not subdir.exists():
            self.logger.warning(f"Stimulus directory not found: {subdir}")
            return []
        paths = sorted(subdir.glob("*.png"))
        self.logger.info(f"Found {len(paths)} stimuli: {subdir}")
        return paths

    def load_stimulus(self, png_path: Path) -> tuple[Image.Image, dict]:
        """
        Load a stimulus PNG and its companion JSON metadata file.

        Returns
        -------
        image : PIL.Image.Image  —  RGB at native resolution
        metadata : dict          —  parsed JSON (parameters, regions, etc.)
        """
        image = Image.open(png_path).convert("RGB")
        json_path = png_path.with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(f"Metadata file missing: {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return image, metadata

    # ------------------------------------------------------------------
    # Output path helpers
    # ------------------------------------------------------------------

    def _output_subdir(self, illusion_type: str, resolution: int) -> Path:
        d = self.output_root / self.model_name / illusion_type / f"{resolution:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------
    # Result saving
    # ------------------------------------------------------------------

    def save_results(
        self,
        stem: str,
        illusion_type: str,
        resolution: int,
        metadata: dict,
        result: InversionResult,
        png_steps: list[int],
    ) -> None:
        """
        Persist one stimulus according to OUTPUT_FORMAT.md.

        Written files
        -------------
        {stem}_lum.npz          key "lum": float16 array (S, H, W), luminance
                                (mean of RGB) of the decoded frame at every
                                step 0..num_steps, not clipped to [0, 1];
                                key "steps": int array of the step indices
                                (row order).
        {stem}_steps.json       per-step schedule with log-SNR, plus model,
                                resolution, precision and run information.
        {stem}_step{t:03d}.png  8-bit decoded frames for t in png_steps
                                (visual inspection only).
        """
        out_dir = self._output_subdir(illusion_type, resolution)
        steps = sorted(result.frames.keys())
        # Validate against the trajectory actually run (contiguous 0..N).
        # N differs from num_inversion_steps only when invert_image() is
        # called with fewer steps; the realised value is recorded in the JSON.
        n_run = steps[-1] if steps else -1
        if steps != list(range(n_run + 1)):
            raise ValueError(f"{stem}: frames must cover contiguous steps 0..N, got {steps}")
        if len(result.schedule) != len(steps):
            raise ValueError(f"{stem}: schedule has {len(result.schedule)} entries for {len(steps)} steps")
        if n_run != self.model_config["num_inversion_steps"]:
            self.logger.warning(
                f"  {stem}: ran {n_run} steps (config num_inversion_steps="
                f"{self.model_config['num_inversion_steps']})"
            )

        # PNGs for visual inspection
        for step in png_steps:
            if step in result.frames:
                frame_to_pil(result.frames[step]).save(out_dir / f"{stem}_step{step:03d}.png")

        # Luminance at all steps, float16 (no clipping, no integer conversion;
        # float16 holds values far outside [0, 1], up to +-65504)
        lum = np.stack([frame_luminance(result.frames[t]) for t in steps]).astype(np.float16)
        if not np.isfinite(lum).all():
            raise ValueError(f"{stem}: non-finite luminance (NaN or float16 overflow)")
        np.savez_compressed(out_dir / f"{stem}_lum.npz", lum=lum, steps=np.asarray(steps, dtype=np.int32))

        schedule = []
        for t, entry in zip(steps, result.schedule):
            e = {"step": int(t), "t": entry.get("t"),
                 "alpha_bar": entry.get("alpha_bar"), "sigma": entry.get("sigma")}
            e["log_snr"] = log_snr(e)
            schedule.append(e)

        info = {
            "format_version": OUTPUT_FORMAT_VERSION,
            "model": self.model_name,
            "model_id": self.model_config["model_id"],
            "group": self.model_config["group"],
            "illusion": illusion_type,
            "stimulus": stem,
            "resolution": resolution,
            "image_shape": [int(lum.shape[1]), int(lum.shape[2])],
            "num_inversion_steps": n_run,
            "num_inversion_steps_config": self.model_config["num_inversion_steps"],
            "luminance": "mean(R,G,B) of the decoded frame, 0-1 scale, not clipped, float16",
            "noise_parameter": "alpha_bar" if schedule[-1]["alpha_bar"] is not None else "sigma",
            "png_steps": [int(t) for t in png_steps],
            "precision": self.precision_info(),
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "schedule": schedule,
        }
        with open(out_dir / f"{stem}_steps.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

        self.logger.info(
            f"  Saved {stem}  (lum {lum.shape}, {len(png_steps)} PNGs)"
        )

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    @property
    def _checkpoint_path(self) -> Path:
        return self.output_root / self.model_name / "checkpoint.json"

    def _load_checkpoint(self) -> set[str]:
        """Return set of already-processed stimulus keys."""
        if self._checkpoint_path.exists():
            with open(self._checkpoint_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return set(data.get("processed", []))
        return set()

    def _save_checkpoint(self, processed: set[str]) -> None:
        with open(self._checkpoint_path, "w", encoding="utf-8") as f:
            json.dump({"processed": sorted(processed)}, f, indent=2)

    # ------------------------------------------------------------------
    # Main processing loop
    # ------------------------------------------------------------------

    def run(
        self,
        illusion_types: list[str],
        resolution: Optional[int] = None,
        dry_run: bool = False,
    ) -> None:
        """
        Invert all stimuli for this model.

        The model is loaded once and kept in memory for the full run;
        results are checkpointed after every stimulus so interrupted runs
        can resume without re-processing completed stimuli.

        Parameters
        ----------
        illusion_types : list[str]
            Illusion subdirectory names to process (subset of ILLUSION_TYPES).
        resolution : int or None
            Override model-native resolution (rarely needed).
        dry_run : bool
            Discover stimuli and log them without running inversion.
        """
        if resolution is None:
            resolution = self.model_config["resolution"]

        self.logger.info(
            f"=== Inversion run: model={self.model_name}  "
            f"resolution={resolution}  illusions={illusion_types} ==="
        )

        # Load the model once for all stimuli
        if not dry_run:
            self.logger.info(f"Loading model: {self.model_config['model_id']}")
            self.load_model()
            self.logger.info("Model ready.")

        processed = self._load_checkpoint()
        self.logger.info(f"Checkpoint: {len(processed)} stimuli already done.")

        n_processed = n_skipped = n_errors = 0
        # PNG previews: step 0, CAPTURE_STEPS and the final step
        final_step = self.model_config["num_inversion_steps"]
        png_steps = sorted(set([0] + self.capture_steps + [final_step]))

        for illusion in illusion_types:
            png_paths = self.discover_stimuli(illusion, resolution)
            if not png_paths:
                continue

            for png_path in png_paths:
                stem = png_path.stem
                # Checkpoint key encodes illusion, resolution, and filename
                key = f"{illusion}/{resolution:03d}/{stem}"

                if key in processed:
                    self.logger.debug(f"  Skip (done): {key}")
                    n_skipped += 1
                    continue

                if dry_run:
                    self.logger.info(f"  [dry_run] {key}")
                    n_processed += 1
                    continue

                self.logger.info(f"Processing: {key}")
                try:
                    image, metadata = self.load_stimulus(png_path)
                    result = self.invert_image(
                        image=image,
                        num_steps=self.model_config["num_inversion_steps"],
                    )
                    self.save_results(
                        stem=stem,
                        illusion_type=illusion,
                        resolution=resolution,
                        metadata=metadata,
                        result=result,
                        png_steps=png_steps,
                    )
                    processed.add(key)
                    self._save_checkpoint(processed)
                    n_processed += 1

                except Exception:
                    self.logger.error(
                        f"  ERROR: {key}", exc_info=True
                    )
                    n_errors += 1

        self.logger.info(
            f"=== Done: processed={n_processed}, "
            f"skipped={n_skipped}, errors={n_errors} ==="
        )
