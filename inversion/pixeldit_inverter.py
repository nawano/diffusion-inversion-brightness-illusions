# inversion/pixeldit_inverter.py
"""
Pixel-space Flow Matching ODE inversion for PixelDiT (Yu et al., CVPR 2026).

Why this model
--------------
PixelDiT is a single-stage diffusion transformer that denoises in pixel
space (no VAE): the same sampler family as the latent-space flow matching
models (rectified flow, velocity prediction, timestep shift) on the same
512-px stimuli, without a latent bottleneck.

Two variants are registered in config.py
----------------------------------------
pixdit_c2i_512   ImageNet class-conditional PixelDiT-XL trained at 512 px,
                 conditioned on the null class (index 1000; the model was
                 trained with 10 % label dropout for CFG).
pixdit_t2i_512   Text-conditional PixelDiT-T2I (1.3 B) released at 1024 px,
                 run here at 512 px with the empty prompt.

Time conventions (both are mapped to the project's sigma convention,
x_sigma = (1 - sigma) x0 + sigma eps, sigma = 1 at pure noise)
--------------------------------------------------------------------
c2i  : upstream uses alpha(t) = t, sigma(t) = 1 - t (t = 0 is noise, t = 1
       is the image), network output v_up = x0 - eps, sampling x <- x + v_up dt
       with t increasing.  Mapping: t = 1 - sigma, v = -v_up.
       Network timestep input: t in [0, 1].
t2i  : upstream (SANA-style DPM-solver wrapper) uses sigma = t (t = 1 is
       noise), network output v = eps - x0.  Network timestep input:
       sigma * 1000.  Identical to SD3's convention.

Inversion (same scheme as FlowMatchingInverter, exact reversal of the
upstream Euler/ODE generation step)
--------------------------------------------------------------------
    sigma_i  = shift * u_i / (1 + (shift - 1) * u_i),   u_i = i / N,  i = 0..N
    x_{i+1}  = x_i + (sigma_{i+1} - sigma_i) * v(x_i, sigma_{i+1})

The velocity is evaluated at the target sigma of the step, as in
flow_matching_inverter.py (which reverses the diffusers Euler sampler that
evaluates at the *source* sigma of each generation step, i.e. at the same
grid points).  shift = 3.0 for both variants (the value used for 512-px
training of both models; the 1024-px stage of T2I used 4.0).  The realised
sigma_i are recorded, so the log-SNR axis is exact regardless of shift.

The c2i grid u_i = i / N is the upstream c2i sampler's own grid
(linspace(0, 1 - 1/N, N) + [1] in alpha, i.e. sigma_1 = shift(1/N)); it is
used for T2I too so that both PixelDiT variants share one grid.  SD3 / FLUX
have sigma_1 = shift(1/1000) instead; the difference only affects the first
inner point and is absorbed by the log-SNR axis.

Precision (no quantisation; matches the upstream inference paths)
--------------------------------------------------------------------
c2i : EMA weights kept in float32, forward under torch.autocast(bfloat16)
      (upstream lightning predict path).
t2i : weights cast to bfloat16 (upstream inference.py), plain forward.
Frames are float32 on the 0-1 scale, not clipped to [0, 1] and not rounded
to 8 bits.

Patches
-------
patch_size = 16: pixel-level blocks attend only within each 16 x 16 patch;
cross-patch interaction is through the patch tokens.  The shift series at
512 px covers shifts 0..15 px, one full patch period.

Checkpoints
-----------
Placed by hand in config.PIXELDIT_CHECKPOINT_DIR (default models/pixeldit/):
    imagenet512_pixeldit_xl.ckpt   from nvidia/PixelDiT-ImageNet
    pixeldit_t2i_v1.pth            from nvidia/PixelDiT-1300M-1024px
If a file is absent it is fetched with huggingface_hub.hf_hub_download.
Text encoder for t2i: Efficient-Large-Model/gemma-2-2b-it (decoder only,
bfloat16), used once for the empty prompt and then moved to CPU.

License: NVIDIA License (NSCLv1), non-commercial / research use.  The
vendored model definitions live in pixdit_core/ together with the license.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from base_inverter import BaseInverter, InversionResult

# pixdit_core/ sits at the project root (next to inversion/ and stimuli/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class PixelDiTInverter(BaseInverter):
    """
    Pixel-space rectified-flow inversion for PixelDiT.

    Handles model_name in {"pixdit_c2i_512", "pixdit_t2i_512"}; the branch
    is selected from model_config["variant"] ("c2i" or "t2i").
    """

    NULL_CLASS: int = 1000        # ClassEmbedder(num_classes + 1): index 1000 = null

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
        super().__init__(
            model_name, model_config, stimuli_root, output_root,
            capture_steps, device, log_level,
        )
        self.variant: str = model_config["variant"]
        if self.variant not in ("c2i", "t2i"):
            raise ValueError(f"{model_name}: variant must be 'c2i' or 't2i', got {self.variant!r}")
        self.shift: float = float(model_config.get("flow_shift", 3.0))

        self.model: Optional[torch.nn.Module] = None
        self._cond: Optional[torch.Tensor] = None      # null class ids or empty-prompt embeddings
        self._last_state: Optional[torch.Tensor] = None  # final ODE state of the last call (not saved)
        self._weight_dtype: torch.dtype = torch.float32
        self._autocast: bool = False

    # ======================================================================
    # Checkpoint location
    # ======================================================================

    def _checkpoint_file(self) -> Path:
        import config as cfg

        ckpt_dir = Path(self.model_config.get("checkpoint_dir", cfg.PIXELDIT_CHECKPOINT_DIR))
        fname = self.model_config["checkpoint"]
        local = ckpt_dir / fname
        if local.exists():
            self.logger.info(f"Checkpoint: {local}")
            return local
        self.logger.info(f"Checkpoint {local} not found; downloading from {self.model_config['model_id']}")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=self.model_config["model_id"], filename=fname,
                               local_dir=str(ckpt_dir))
        return Path(path)

    @staticmethod
    def _extract_state_dict(raw: dict, prefixes: list[str]) -> dict:
        """Return the sub-state-dict under the first prefix that matches."""
        sd = raw.get("state_dict", raw)
        for p in prefixes:
            sub = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
            if sub:
                # torch.compile'd modules (upstream compiles the EMA net) save
                # their parameters under an extra "_orig_mod." prefix.
                sub = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                       for k, v in sub.items()}
                return sub
        raise KeyError(f"None of the prefixes {prefixes} found in checkpoint keys "
                       f"(first keys: {list(sd)[:5]})")

    # ======================================================================
    # load_model
    # ======================================================================

    def load_model(self) -> None:
        if self.variant == "c2i":
            self._load_c2i()
        else:
            self._load_t2i()
        self.pipeline = self.model     # BaseInverter expects .pipeline to be set

    def _load_c2i(self) -> None:
        from pixdit_core.pixeldit_c2i import PixDiT

        arch = self.model_config["arch"]
        self.logger.info(f"Building PixDiT (c2i): {arch}")
        model = PixDiT(**arch)

        ckpt = torch.load(self._checkpoint_file(), map_location="cpu", weights_only=False)
        # Upstream samples with the EMA weights; fall back to raw weights.
        sd = self._extract_state_dict(ckpt, ["ema_denoiser.", "denoiser."])
        missing, unexpected = model.load_state_dict(sd, strict=False)
        self._report_keys(missing, unexpected)
        del ckpt, sd

        # Upstream predict: float32 params + autocast(bfloat16).
        self._weight_dtype = torch.float32
        self._autocast = True
        self.model = model.eval().to(self.device, dtype=self._weight_dtype)

        self._cond = torch.full((1,), self.NULL_CLASS, dtype=torch.long, device=self.device)
        self.logger.info(f"PixelDiT c2i loaded on {self.device} (null class {self.NULL_CLASS}, "
                         f"float32 + autocast bf16, patch {arch['patch_size']} px)")

    def _load_t2i(self) -> None:
        from pixdit_core.pixeldit_t2i import PixDiT_T2I

        arch = self.model_config["arch"]
        self.logger.info(f"Building PixDiT_T2I: {arch}")
        model = PixDiT_T2I(**arch)

        ckpt = torch.load(self._checkpoint_file(), map_location="cpu", weights_only=False)
        sd = self._extract_state_dict(ckpt, ["core."])
        missing, unexpected = model.load_state_dict(sd, strict=False)
        self._report_keys(missing, unexpected)
        del ckpt, sd

        # Encode the empty prompt first (Gemma on the GPU alone), then retire
        # the text encoder to CPU before the transformer is moved -- same
        # pattern as DeepFloyd / FLUX.
        self._prepare_empty_prompt()

        # Upstream inference.py: model.eval().to(bfloat16)
        self._weight_dtype = torch.bfloat16
        self._autocast = False
        self.model = model.eval().to(self.device, dtype=self._weight_dtype)
        self.logger.info(f"PixelDiT t2i loaded on {self.device} (empty prompt, bfloat16, "
                         f"patch {arch['patch_size']} px)")

    def _report_keys(self, missing, unexpected) -> None:
        if missing:
            self.logger.warning(f"  Missing keys ({len(missing)}): {missing[:8]}")
        if unexpected:
            self.logger.warning(f"  Unexpected keys ({len(unexpected)}): {unexpected[:8]}")
        if not missing and not unexpected:
            self.logger.info("  State dict loaded with no missing / unexpected keys")

    # ------------------------------------------------------------------
    # Empty-prompt conditioning (t2i)
    # ------------------------------------------------------------------

    def _prepare_empty_prompt(self) -> None:
        """
        Gemma-2-2b-it decoder hidden states for the empty prompt "".

        This is exactly the unconditional branch of the upstream CFG
        (inference.py: null_caption_token = tokenizer("") -> text_encoder(...)[0]);
        the CHI prompt-enhancement prefix is NOT applied to the empty prompt
        upstream, so it is not applied here either.  The embeddings are raw
        (no y_norm scaling is applied anywhere in the upstream wrapper).
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        te_id = self.model_config["text_encoder_id"]
        max_len = int(self.model_config["arch"]["txt_max_length"])
        self.logger.info(f"Loading text encoder: {te_id}")
        tokenizer = AutoTokenizer.from_pretrained(te_id)
        tokenizer.padding_side = "right"
        text_encoder = (
            AutoModelForCausalLM.from_pretrained(te_id, torch_dtype=torch.bfloat16)
            .get_decoder()
            .to(self.device)
            .eval()
        )
        with torch.no_grad():
            tok = tokenizer("", max_length=max_len, padding="max_length",
                            truncation=True, return_tensors="pt").to(self.device)
            embs = text_encoder(tok.input_ids, tok.attention_mask)[0]   # [1, L, 2304]
        self._cond = embs.detach().to(self.device)
        self.logger.info(f"  Empty-prompt embeddings: {tuple(self._cond.shape)}, dtype {self._cond.dtype}")

        text_encoder.to("cpu")
        del text_encoder
        torch.cuda.empty_cache()

    # ======================================================================
    # Precision info
    # ======================================================================

    def precision_info(self) -> dict:
        return {
            "dtype": "float32+autocast_bfloat16" if self._autocast else str(self._weight_dtype).replace("torch.", ""),
            "quantization": None,
            "offload": None,
            "flow_shift": self.shift,
            "conditioning": "null_class_1000" if self.variant == "c2i" else "empty_prompt",
            "patch_size": int(self.model_config["arch"]["patch_size"]),
        }

    # ======================================================================
    # Helpers
    # ======================================================================

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL RGB -> [-1, 1] BCHW tensor on device (float32)."""
        t = to_tensor(image).unsqueeze(0)        # [1, 3, H, W] in [0, 1]
        t = (t - 0.5) * 2.0
        return t.to(self.device, dtype=torch.float32)

    @staticmethod
    def _to_frame(x: torch.Tensor) -> np.ndarray:
        """State on the [-1, 1] scale (BCHW) -> float32 (H, W, 3) frame on the 0-1
        scale (the identity 'decode' of a pixel-space model); not clipped."""
        out = x.float() / 2 + 0.5
        return np.ascontiguousarray(out.detach().cpu().squeeze(0).permute(1, 2, 0).numpy(), dtype=np.float32)

    def _sigma_grid(self, num_steps: int) -> list[float]:
        """sigma_i = shift u / (1 + (shift - 1) u), u = i / N, i = 0..N."""
        u = np.arange(num_steps + 1, dtype=np.float64) / num_steps
        s = self.shift * u / (1.0 + (self.shift - 1.0) * u)
        return [float(v) for v in s]

    def _velocity(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Velocity in the project convention (v = eps - x0) at noise level sigma."""
        b = x.shape[0]
        if self.variant == "c2i":
            t = torch.full((b,), 1.0 - sigma, device=self.device, dtype=torch.float32)
            y = self._cond.expand(b)
        else:
            t = torch.full((b,), sigma * 1000.0, device=self.device, dtype=torch.float32)
            y = self._cond.expand(b, -1, -1).to(self._weight_dtype)

        x_in = x.to(self._weight_dtype)
        with torch.no_grad():
            if self._autocast:
                with torch.autocast(device_type="cuda" if self.device.startswith("cuda") else "cpu",
                                    dtype=torch.bfloat16):
                    out = self.model(x_in, t.to(self._weight_dtype), y)
            else:
                out = self.model(x_in, t.to(self._weight_dtype), y)
        out = out.float()
        if self.variant == "c2i":
            out = -out                      # v_up = x0 - eps  ->  v = eps - x0
        return out

    # ======================================================================
    # invert_image
    # ======================================================================

    def invert_image(self, image: Image.Image, num_steps: int) -> InversionResult:
        """
        Forward rectified-flow ODE inversion in pixel space.

        Step 0 is the original image (identity; no VAE), like DeepFloyd.
        """
        frames: dict[int, np.ndarray] = {}
        x = self._preprocess(image)                      # float32 state
        frames[0] = self._to_frame(x)

        sigmas = self._sigma_grid(num_steps)
        for i in range(num_steps):
            s_cur, s_next = sigmas[i], sigmas[i + 1]
            v = self._velocity(x, s_next)                # evaluated at the target sigma
            x = x + (s_next - s_cur) * v
            frames[i + 1] = self._to_frame(x)
        self._last_state = x.detach()

        schedule = []
        for i, s in enumerate(sigmas):
            if i == 0:
                t_val = 0.0
            else:
                t_val = (1.0 - s) if self.variant == "c2i" else s * 1000.0   # network input time
            schedule.append({"t": float(t_val), "sigma": float(s)})
        return InversionResult(frames=frames, schedule=schedule)
