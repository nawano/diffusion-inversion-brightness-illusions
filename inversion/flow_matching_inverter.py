# inversion/flow_matching_inverter.py
"""
Flow matching ODE inversion for SD3 Medium, SD3.5 Medium and FLUX.1 [dev].

Algorithm
---------
Inversion integrates the flow ODE from the image (sigma = 0) toward noise
(sigma = sigma_max) with Euler steps,

    z_{sigma_{i+1}} = z_{sigma_i} + (sigma_{i+1} - sigma_i) * v_theta(z_{sigma_i}, sigma_{i+1}),

i.e. the velocity is evaluated at the arrival noise level of each step,
which reverses the generation step of FlowMatchEulerDiscreteScheduler on the
same grid.  The scheduler's sigmas are in generation order (descending,
sigma_max -> 0) and are flipped to the inversion order (ascending).

Architecture branches
---------------------
SD3 / SD3.5 Medium
  Pipeline   : StableDiffusion3Pipeline
  Latents    : [B, 16, H//8, W//8]  (standard spatial layout)
  Timestep   : passed as-is from scheduler to transformer
  Text enc.  : CLIP-L + CLIP-G  (T5-XXL not loaded, to save ~5 GB VRAM)

FLUX.1 [dev]
  Pipeline   : FluxPipeline
  Latents    : packed [B, (H//16)*(W//16), 64] inside transformer;
               standard [B, 16, H//8, W//8] for VAE encode/decode
  Timestep   : divided by 1000 before passing to transformer
  Guidance   : guidance-distilled model; guidance = 1.0 is passed (unguided ODE)
  Schedule   : dynamic time shifting (mu from the image sequence length,
               exactly as FluxPipeline computes it).  The realised sigma_i
               are recorded in the InversionResult schedule, so the log-SNR
               axis is exact.

Decoding
  Every step is decoded with the VAE; frames are not clipped to [0, 1].

VRAM — the FLUX transformer is ~24 GB in bfloat16, more than a 16-GB GPU.
  "offload" in the config entry selects how it is run without quantisation:
    None      : everything on the GPU (needs >= 24 GB free after T5 is moved off)
    "group"   : diffusers group offloading of the transformer (block level,
                CUDA-stream prefetch): weights live in pinned CPU RAM and are
                streamed per block.  ~2-3 s per step on PCIe 4.0; needs
                >= 32 GB free system RAM.  Numerically identical to None.
  Weight precision is never reduced below the released bfloat16 checkpoint.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from base_inverter import BaseInverter, InversionResult


class FlowMatchingInverter(BaseInverter):
    """
    Flow Matching ODE inversion.

    Handles model_name in {"sd3_medium", "sd3_5_medium", "flux_dev"}.
    The architecture branch (SD3 vs FLUX) is selected automatically from
    model_name; both branches share the same Euler inversion logic.
    """

    # bfloat16: the released precision of SD3 / SD3.5 / FLUX.1 weights
    DTYPE: torch.dtype = torch.bfloat16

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
        self._is_flux: bool = model_name.startswith("flux")

        # Empty-prompt embeddings, encoded once in load_model() and kept on
        # the GPU for every stimulus.
        self._prompt_embeds = None   # [1, seq_len, d_model]
        self._pooled_embeds = None   # [1, d_pool]
        self._text_ids      = None   # FLUX only: [1, seq_len, 3]
        self._last_state    = None   # final latent of the last invert_image() (not saved)

    # ======================================================================
    # load_model
    # ======================================================================

    def load_model(self) -> None:
        if self._is_flux:
            self._load_flux()
        else:
            self._load_sd3()

    # ------------------------------------------------------------------
    # SD3 / SD3.5
    # ------------------------------------------------------------------

    def _load_sd3(self) -> None:
        from diffusers import StableDiffusion3Pipeline

        model_id = self.model_config["model_id"]
        self.logger.info(f"Loading StableDiffusion3Pipeline: {model_id}")

        self.pipeline = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            torch_dtype=self.DTYPE,
            text_encoder_3=None,   # T5-XXL not loaded (saves ~5 GB VRAM)
            tokenizer_3=None,
        )
        self.pipeline.to(self.device)

        self.logger.info("Encoding empty prompt (SD3)...")
        with torch.no_grad():
            (
                self._prompt_embeds,
                _neg_embeds,
                self._pooled_embeds,
                _neg_pooled,
            ) = self.pipeline.encode_prompt(
                prompt="",
                prompt_2="",
                prompt_3="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )

        # Move CLIP encoders to CPU after encoding — the transformer will use
        # the freed VRAM during the inversion loop.
        self.pipeline.text_encoder.to("cpu")
        self.pipeline.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()
        self.logger.info("SD3 pipeline ready.")

    # ------------------------------------------------------------------
    # FLUX.1
    # ------------------------------------------------------------------

    def _load_flux(self) -> None:
        from diffusers import FluxPipeline

        model_id = self.model_config["model_id"]
        offload  = self.model_config.get("offload", None)   # None | "group"
        if offload not in (None, "group"):
            raise ValueError(f"unknown offload mode {offload!r}")
        self._offload_mode = offload

        self.logger.info(f"Loading FluxPipeline: {model_id}  (offload={offload})")
        self.pipeline = FluxPipeline.from_pretrained(model_id, torch_dtype=self.DTYPE)

        # Text encoders + VAE on the GPU; the transformer stays on CPU for now
        # (it may not fit next to T5).
        self.pipeline.text_encoder.to(self.device)
        self.pipeline.text_encoder_2.to(self.device)
        self.pipeline.vae.to(self.device)

        self.logger.info("Encoding empty prompt (FLUX)...")
        with torch.no_grad():
            (
                self._prompt_embeds,
                self._pooled_embeds,
                self._text_ids,
            ) = self.pipeline.encode_prompt(
                prompt="",
                prompt_2="",
                device=self.device,
                num_images_per_prompt=1,
                max_sequence_length=256,   # enough for the empty prompt; saves memory
            )

        # Retire text encoders (CLIP-L + T5-XXL) after the one-time encoding.
        self.pipeline.text_encoder.to("cpu")
        self.pipeline.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()
        if offload == "group":
            # Block-level group offloading with CUDA-stream prefetch: weights
            # stay in pinned host memory, each transformer block is moved to
            # the GPU just before use.  Requires diffusers >= 0.33
            # (ModelMixin.enable_group_offload).
            self.pipeline.transformer.enable_group_offload(
                onload_device=torch.device(self.device),
                offload_device=torch.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=self.model_config.get("num_blocks_per_group", 1),
                use_stream=True,
            )
            self.logger.info("Transformer: group offloading (block_level, stream) enabled.")
        else:
            self.pipeline.transformer.to(self.device)

        self.logger.info("FLUX pipeline ready.")

    # ======================================================================
    # invert_image  (public interface required by BaseInverter)
    # ======================================================================

    def precision_info(self) -> dict:
        return {"dtype": "bfloat16", "quantization": None,
                "offload": getattr(self, "_offload_mode", None)}

    def invert_image(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Run ODE inversion and return decoded frames + sigma schedule at all
        steps 0..num_steps (InversionResult).  Step 0 is the VAE round trip;
        schedule entry i carries sigma_i (0 at step 0, sigma_max at the end).
        """
        if self._is_flux:
            return self._invert_flux(image, num_steps)
        else:
            return self._invert_sd3(image, num_steps)

    # ======================================================================
    # Shared preprocessing
    # ======================================================================

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL RGB -> normalised [-1, 1] BCHW tensor on device."""
        t = to_tensor(image).unsqueeze(0)   # [1, 3, H, W], range [0, 1]
        t = (t - 0.5) * 2.0                # -> [-1, 1]
        return t.to(self.device, dtype=self.DTYPE)

    # ======================================================================
    # SD3 / SD3.5 helpers
    # ======================================================================

    def _encode_sd3(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Deterministic VAE encode (uses .mean, not .sample)."""
        vae = self.pipeline.vae
        with torch.no_grad():
            z = vae.encode(img_tensor).latent_dist.mean
            z = (z - vae.config.shift_factor) * vae.config.scaling_factor
        return z   # [1, 16, H//8, W//8]

    def _decode_sd3(self, z: torch.Tensor) -> np.ndarray:
        """VAE decode -> float32 RGB frame (H, W, 3) on the 0-1 scale, not clipped."""
        vae = self.pipeline.vae
        with torch.no_grad():
            out = vae.decode(
                z / vae.config.scaling_factor + vae.config.shift_factor
            ).sample
        out = out / 2 + 0.5
        return np.ascontiguousarray(out.cpu().float().squeeze(0).permute(1, 2, 0).numpy(), dtype=np.float32)

    # ======================================================================
    # SD3 / SD3.5 inversion
    # ======================================================================

    def _invert_sd3(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Forward ODE inversion for SD3 / SD3.5.

        The scheduler's timesteps / sigmas are in generation order
        (sigma_max -> 0) and are flipped to the inversion order
        (0 -> sigma_max), so that each Euler step moves the latent toward
        higher noise:

            dt = sigma_{i+1} - sigma_i  > 0
            z  = z + dt * v_theta(z, t),   t = inv_timesteps[i] (= 1000 sigma_{i+1})
        """
        frames: dict[int, np.ndarray] = {}

        # Encode and record step-0 reconstruction
        z = self._encode_sd3(self._preprocess(image))
        frames[0] = self._decode_sd3(z)
        self._log_step0_rmse(image, frames[0])

        # Build inversion schedule by reversing the generation schedule
        sched = self.pipeline.scheduler
        sched.set_timesteps(num_steps, device=self.device)

        # sched.sigmas    : (num_steps + 1,) descending [sigma_max, ..., 0]
        # sched.timesteps : (num_steps,)     descending [t_max,    ..., t_min]
        inv_sigmas    = sched.sigmas.flip(0)     # ascending [0, ..., sigma_max]
        inv_timesteps = sched.timesteps.flip(0)  # ascending [t_min, ..., t_max]

        for i, t in enumerate(inv_timesteps):
            dt = (inv_sigmas[i + 1] - inv_sigmas[i]).item()   # always > 0

            with torch.no_grad():
                velocity = self.pipeline.transformer(
                    hidden_states          = z,
                    timestep               = t.expand(z.shape[0]),
                    encoder_hidden_states  = self._prompt_embeds,
                    pooled_projections     = self._pooled_embeds,
                    joint_attention_kwargs = None,
                    return_dict            = False,
                )[0]

            z = z + dt * velocity
            frames[i + 1] = self._decode_sd3(z)

        self._last_state = z.detach()            # final latent (not saved)
        return InversionResult(frames=frames, schedule=self._sigma_schedule(inv_sigmas, inv_timesteps))

    # ======================================================================
    # Shared helpers
    # ======================================================================

    @staticmethod
    def _sigma_schedule(inv_sigmas: torch.Tensor, inv_timesteps: torch.Tensor) -> list[dict]:
        """Schedule entries for steps 0..N: sigma_0 = 0, sigma_i = inv_sigmas[i]."""
        sig = inv_sigmas.detach().cpu().float().tolist()
        ts  = [0.0] + inv_timesteps.detach().cpu().float().tolist()
        return [{"t": float(ts[i]), "sigma": float(sig[i])} for i in range(len(sig))]

    def _log_step0_rmse(self, image: Image.Image, frame0: np.ndarray) -> None:
        arr_orig = np.array(image, dtype=np.float32)
        rmse_0 = float(np.sqrt(np.mean((arr_orig - frame0 * 255.0) ** 2)))
        self.logger.info(f"  VAE reconstruction RMSE (step 0): {rmse_0:.3f}")

    # ======================================================================
    # FLUX static utilities
    # ======================================================================

    @staticmethod
    def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
        """
        Pack FLUX latents from spatial layout to sequence layout.
        [B, C, H, W]  ->  [B, (H//2)*(W//2), C*4]

        FLUX's DiT operates on 2x2 spatial super-pixels. Each 2x2 block of
        C channels is merged into a single sequence token of C*4 dimensions.
        """
        B, C, H, W = latents.shape
        x = latents.view(B, C, H // 2, 2, W // 2, 2)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // 2) * (W // 2), C * 4)

    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor,
        latent_h: int,
        latent_w: int,
    ) -> torch.Tensor:
        """
        Unpack FLUX latents from sequence layout to spatial layout.
        [B, (H//2)*(W//2), C*4]  ->  [B, C, H, W]
        where H = latent_h and W = latent_w (VAE output dimensions).
        """
        B, _seq, C4 = latents.shape
        C, Hh, Wh = C4 // 4, latent_h // 2, latent_w // 2
        x = latents.view(B, Hh, Wh, C, 2, 2)
        x = x.permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, C, latent_h, latent_w)

    @staticmethod
    def _make_latent_image_ids(
        packed_h: int,
        packed_w: int,
        device: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Create FLUX latent image position IDs for rotary position embeddings.

        Each token in the packed sequence gets a 3-element ID:
          [0, row_index, col_index]  (channel=0, spatial row, spatial col)

        Parameters
        ----------
        packed_h : latent_h // 2   (e.g. 32 for a 512-px image with 8x VAE)
        packed_w : latent_w // 2

        Returns
        -------
        torch.Tensor, shape [packed_h * packed_w, 3]
        """
        ids = torch.zeros(packed_h, packed_w, 3)
        ids[..., 1] = ids[..., 1] + torch.arange(packed_h)[:, None]
        ids[..., 2] = ids[..., 2] + torch.arange(packed_w)[None, :]
        return ids.reshape(packed_h * packed_w, 3).to(device=device, dtype=dtype)

    # ======================================================================
    # FLUX VAE helpers
    # ======================================================================

    def _encode_flux(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Deterministic VAE encode for FLUX. Returns unpacked spatial latent."""
        vae = self.pipeline.vae
        with torch.no_grad():
            z = vae.encode(img_tensor).latent_dist.mean
            z = (z - vae.config.shift_factor) * vae.config.scaling_factor
        return z   # [1, 16, H//8, W//8]

    def _decode_flux(
        self,
        z_packed: torch.Tensor,
        latent_h: int,
        latent_w: int,
    ) -> np.ndarray:
        """Unpack a FLUX latent and decode it -> float32 frame on the 0-1 scale, not clipped."""
        vae = self.pipeline.vae
        z   = self._unpack_latents(z_packed, latent_h, latent_w)
        with torch.no_grad():
            out = vae.decode(
                z / vae.config.scaling_factor + vae.config.shift_factor
            ).sample
        out = out / 2 + 0.5
        return np.ascontiguousarray(out.cpu().float().squeeze(0).permute(1, 2, 0).numpy(), dtype=np.float32)

    # ======================================================================
    # FLUX inversion
    # ======================================================================

    def _invert_flux(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Forward ODE inversion for FLUX.1 [dev].

        Key differences from _invert_sd3:
          1. Latents must be packed before the transformer and unpacked after.
          2. Transformer receives normalised timestep  t / 1000.
          3. txt_ids and img_ids are required for FLUX's RoPE attention.
          4. guidance = 1.0 (unguided ODE).
          5. The scheduler uses dynamic shifting: mu is computed from the
             image sequence length exactly as FluxPipeline does.
        """
        frames: dict[int, np.ndarray] = {}

        # Encode original image (unpacked spatial latent)
        img_tensor = self._preprocess(image)
        z0 = self._encode_flux(img_tensor)            # [1, 16, H//8, W//8]
        latent_h, latent_w = z0.shape[2], z0.shape[3]

        # Pack for transformer; latent_h//2 and latent_w//2 are the packed dims
        z = self._pack_latents(z0)                    # [1, seq, 64]

        # Image position IDs are fixed for a given spatial resolution
        latent_image_ids = self._make_latent_image_ids(
            packed_h = latent_h // 2,
            packed_w = latent_w // 2,
            device   = self.device,
            dtype    = self.DTYPE,
        )

        # Step 0: VAE round-trip reconstruction
        frames[0] = self._decode_flux(z, latent_h, latent_w)
        self._log_step0_rmse(image, frames[0])

        # Build inversion schedule (same flip logic as SD3).  The scheduler
        # uses dynamic shifting and needs mu; compute it the same way
        # FluxPipeline.__call__ does.
        from diffusers.pipelines.flux.pipeline_flux import calculate_shift
        sched = self.pipeline.scheduler
        if not sched.config.get("use_dynamic_shifting", False):
            raise ValueError("FLUX.1 [dev] scheduler is expected to use dynamic shifting")
        image_seq_len = (latent_h // 2) * (latent_w // 2)
        mu = calculate_shift(
            image_seq_len,
            sched.config.get("base_image_seq_len", 256),
            sched.config.get("max_image_seq_len", 4096),
            sched.config.get("base_shift", 0.5),
            sched.config.get("max_shift", 1.15),
        )
        sched.set_timesteps(num_steps, device=self.device, mu=mu)

        inv_sigmas    = sched.sigmas.flip(0)
        inv_timesteps = sched.timesteps.flip(0)
        guidance = torch.full((z.shape[0],), 1.0, device=self.device, dtype=self.DTYPE)   # unguided ODE

        for i, t in enumerate(inv_timesteps):
            dt = (inv_sigmas[i + 1] - inv_sigmas[i]).item()   # always > 0

            # FLUX transformer expects timestep normalised to approximately [0, 1]
            t_norm = (t / 1000.0).expand(z.shape[0]).to(dtype=self.DTYPE)

            kwargs: dict = dict(
                hidden_states          = z,
                timestep               = t_norm,
                encoder_hidden_states  = self._prompt_embeds,
                pooled_projections     = self._pooled_embeds,
                txt_ids                = self._text_ids,
                img_ids                = latent_image_ids,
                guidance               = guidance,
                joint_attention_kwargs = None,
                return_dict            = False,
            )

            with torch.no_grad():
                velocity = self.pipeline.transformer(**kwargs)[0]

            z = z + dt * velocity
            frames[i + 1] = self._decode_flux(z, latent_h, latent_w)

        self._last_state = z.detach()            # final packed latent (not saved)
        return InversionResult(frames=frames, schedule=self._sigma_schedule(inv_sigmas, inv_timesteps))
