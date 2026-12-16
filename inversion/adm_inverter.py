# inversion/adm_inverter.py
"""
DDIM inversion for ADM ImageNet 64x64 (Dhariwal & Nichol, NeurIPS 2021,
openai/guided-diffusion) -- the 64-px pixel-space control for DeepFloyd IF.

Why this model
--------------
ADM ImageNet-64 matches DeepFloyd IF Stage I in pixel space, U-Net, DDIM
(cosine schedule, epsilon prediction, learned variance) and 64 px, and
differs in the conditioning (ImageNet class labels instead of T5 text), the
training data (ImageNet instead of LAION) and the size.  Running the same
DDIM inversion on ADM separates responses specific to DeepFloyd from those
of 64-px pixel-space operation.

What is shared with DeepFloydInverter (inherited unchanged)
-----------------------------------------------------------
- invert_image(): timestep pairing, inversion loop, step-0 round trip.
- _ddim_inversion_step(): the DDIM forward formula (float32 arithmetic).
- _encode_image() / _decode_latent(): [0,255] <-> [-1,1] rescaling
  (pixel space, identity round trip; frames not clipped).
- The DDIMScheduler is built from DeepFloyd IF's own scheduler config
  (config "scheduler_from"), so the timestep grid and the alpha_bar table
  are identical to DeepFloyd's.  Both models use the
  cosine schedule of Nichol & Dhariwal 2021 (diffusers name
  "squaredcos_cap_v2"; guided-diffusion name "cosine"; same formula,
  max beta 0.999, 1000 steps).  The alpha_bar values recorded in the
  {stem}_steps.json files agree with the guided-diffusion formula to within
  float32 rounding.

What differs
------------
Network        vendored guided-diffusion UNetModel (adm_core/, MIT), built
               from config "arch" (the README flags of the 64x64 model),
               weights 64x64_diffusion.pt loaded with strict=True.
Timestep input a 1-D float tensor of the integer timestep, one per batch
               element (guided_diffusion.nn.timestep_embedding), not a
               0-d tensor.
Output         6 channels (learn_sigma): channels 0-2 = epsilon, 3-5 =
               learned variance, discarded (same split as DeepFloyd).
Precision      float32 weights and state.  DeepFloyd runs in float16
               because its 4.3 B-param UNet does not fit a 16-GB GPU in
               float32; ADM (296 M) does.

Conditioning (ADM has no null class)
------------------------------------
ADM was trained without label dropout, so unlike PixelDiT c2i (null class
1000) or the text models (empty prompt) there is no learned unconditional
input.  The epsilon prediction is the mean over all 1000 classes,

    eps = (1/1000) * sum_y eps_theta(x_t, t, y),

i.e. the classes are marginalised under a uniform prior (no sampling
arbitrariness).  The mean of class-conditional epsilons equals the
unconditional epsilon only if the classes are weighted by p(y | x_t); for
these out-of-distribution stimuli a uniform weight is the natural choice.
Forward passes are batched over labels in chunks of config "class_batch".

Checkpoint
----------
models/adm/64x64_diffusion.pt (config.ADM_CHECKPOINT_DIR).  If absent it
is downloaded from config "checkpoint_url" (openaipublic Azure blob).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import torch
from diffusers import DDIMScheduler

from deepfloyd_inverter import DeepFloydInverter

# adm_core/ sits at the project root (next to inversion/ and pixdit_core/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class ADMInverter(DeepFloydInverter):
    """
    DDIM inversion for ADM ImageNet-64 with the epsilon prediction averaged
    over all classes.  See module docstring.
    """

    _dtype: torch.dtype = torch.float32

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.unet = None
        self.scheduler = None
        self._class_ids: torch.Tensor | None = None   # class labels averaged over
        self._class_batch: int = int(self.model_config.get("class_batch", 100))

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def _checkpoint_file(self) -> Path:
        import config as cfg
        path = Path(cfg.ADM_CHECKPOINT_DIR) / self.model_config["checkpoint"]
        if path.exists():
            return path
        url = self.model_config.get("checkpoint_url")
        if not url:
            raise FileNotFoundError(f"ADM checkpoint not found: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Downloading ADM checkpoint from {url} -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
        return path

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        from adm_core.unet import UNetModel

        mc = self.model_config

        # Network from the recorded architecture flags (strict key match)
        arch = dict(mc["arch"])
        self.logger.info(f"Building ADM UNetModel: {arch}")
        unet = UNetModel(
            image_size=arch["image_size"],
            in_channels=arch["in_channels"],
            model_channels=arch["model_channels"],
            out_channels=arch["out_channels"],
            num_res_blocks=arch["num_res_blocks"],
            attention_resolutions=tuple(arch["attention_resolutions"]),
            dropout=arch["dropout"],
            channel_mult=tuple(arch["channel_mult"]),
            num_classes=arch["num_classes"],
            use_checkpoint=False,
            use_fp16=False,
            num_heads=arch["num_heads"],
            num_head_channels=arch["num_head_channels"],
            num_heads_upsample=arch["num_heads_upsample"],
            use_scale_shift_norm=arch["use_scale_shift_norm"],
            resblock_updown=arch["resblock_updown"],
            use_new_attention_order=arch["use_new_attention_order"],
        )
        ckpt = self._checkpoint_file()
        state = torch.load(ckpt, map_location="cpu")
        unet.load_state_dict(state, strict=True)
        n_params = sum(p.numel() for p in unet.parameters())
        self.logger.info(f"Loaded {ckpt.name}: {n_params / 1e6:.1f} M params, strict key match")

        unet.eval().to(self.device)
        self.unet = unet

        num_classes = int(mc["arch"]["num_classes"])
        self._class_ids = torch.arange(num_classes, dtype=torch.long, device=self.device)

        # Scheduler: DeepFloyd's config -> identical grid and alpha_bar table
        self.scheduler = self._build_scheduler()
        self._require_epsilon()          # inherited from DeepFloydInverter
        self.pipeline = None          # no diffusers pipeline object for ADM
        self.logger.info(
            f"ADM ImageNet-64 ready on {self.device} (float32); "
            f"epsilon averaged over {num_classes} classes"
        )

    def _build_scheduler(self) -> DDIMScheduler:
        src = self.model_config.get("scheduler_from")
        if src:
            try:
                sch = DDIMScheduler.from_pretrained(src, subfolder="scheduler")
                self.logger.info(f"DDIMScheduler built from {src} scheduler config")
                return sch
            except Exception as e:   # gated repo not cached / offline
                self.logger.warning(
                    f"Could not load scheduler config from {src} ({e!r}); "
                    "falling back to an explicit cosine DDIMScheduler.  Compare its "
                    "timesteps and alpha_bar with a DeepFloyd _steps.json file."
                )
        # Explicit construction: cosine schedule of Nichol & Dhariwal 2021,
        # 1000 steps, epsilon prediction.  timestep_spacing / steps_offset
        # keep the diffusers defaults ("leading", 0).
        return DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
            clip_sample=False,
            set_alpha_to_one=False,
        )

    # ------------------------------------------------------------------
    # Noise prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _predict_noise(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        epsilon prediction at integer timestep t, averaged over the class
        labels in self._class_ids.  xt: (1, 3, H, W).  Returns (1, 3, H, W)
        in xt.dtype; the class average is accumulated in float32.
        """
        t_val = float(t.item()) if torch.is_tensor(t) else float(t)
        ids = self._class_ids
        n = int(ids.shape[0])
        acc = torch.zeros_like(xt, dtype=torch.float32)
        for start in range(0, n, self._class_batch):
            y = ids[start:start + self._class_batch]
            b = int(y.shape[0])
            x = xt.float().expand(b, -1, -1, -1)
            ts = torch.full((b,), t_val, device=self.device, dtype=torch.float32)
            raw = self.unet(x, ts, y=y)                 # (b, 6, H, W)
            eps = raw[:, :3].float()                    # drop learned variance
            acc += eps.sum(dim=0, keepdim=True)
        return (acc / n).to(dtype=xt.dtype)

    # ------------------------------------------------------------------
    # Run info
    # ------------------------------------------------------------------

    def precision_info(self) -> dict:
        n = int(self._class_ids.shape[0]) if self._class_ids is not None else None
        return {
            "dtype": "float32",
            "quantization": None,
            "offload": None,
            "conditioning": f"epsilon averaged over {n} classes",
            "num_classes_averaged": n,
            "scheduler_from": self.model_config.get("scheduler_from"),
        }
