# inversion/ddim_inverter.py
"""
DDIM inversion for the latent-space Stable Diffusion models SD 1.5, SD 2.1
and SDXL.

All three share the same inversion algorithm; architectural differences
(dual text encoder, SDXL conditioning) are confined to load_model(),
_prepare_empty_prompt() and _predict_noise().

Algorithm
---------
1. Encode the stimulus image with the VAE (posterior mean; deterministic,
   as in flow_matching_inverter.py).
2. Reverse the denoising timestep schedule to obtain inversion order.
3. At each step, run the UNet (empty prompt, no CFG), convert its output to
   an epsilon prediction according to the scheduler's prediction_type
   (SD 1.5 / SDXL: "epsilon"; SD 2.1: "v_prediction"), and apply the DDIM
   formula to move one step toward pure noise.
4. Decode the latent at every step (not clipped to [0, 1]) so that the base
   class can save the luminance of the full trajectory.

Precision
---------
UNet in float16 (input cast to float16, output cast back).  The latent
state and the DDIM arithmetic are float32 for all three models.  VAE in
float16 (SD 1.5 / 2.1) or float32 (SDXL).

Timestep pairs
--------------
scheduler.set_timesteps(N) produces N timesteps in denoising order
[T_N, ..., T_1].  Reversed to inversion order [T_1, ..., T_N] and
prepended with 0, we obtain exactly N consecutive pairs:

    (0, T_1), (T_1, T_2), ..., (T_{N-1}, T_N)

Step 0 = decode of initial VAE encoding (no inversion applied).
Step k = decode after k DDIM inversion steps (progressively noisier).
"""

import numpy as np
import torch
from PIL import Image

from diffusers import (
    DDIMScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
)

from base_inverter import BaseInverter, InversionResult


class DDIMInverter(BaseInverter):
    """
    DDIM inversion for SD 1.5, SD 2.1 and SDXL.

    The is_sdxl flag (set from model_name) selects the appropriate
    pipeline class and conditioning interface at load time.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.is_sdxl: bool = "sdxl" in self.model_name.lower()

        # Populated by _prepare_empty_prompt() inside load_model()
        self._empty_prompt_embeds: torch.Tensor | None = None
        self._empty_prompt_added_cond_kwargs: dict | None = None  # SDXL only

        # Cached scheduler and model sub-components
        self.vae = None
        self.unet = None
        self.scheduler = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load pipeline, swap in DDIMScheduler, cache sub-components."""
        model_id = self.model_config["model_id"]
        dtype = torch.float16

        if self.is_sdxl:
            pipeline = StableDiffusionXLPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                use_safetensors=True,
            )
            # SDXL's VAE is numerically unstable in float16 and produces NaN.
            # Keep the VAE in float32; UNet and text encoders remain float16.
            pipeline.vae = pipeline.vae.to(dtype=torch.float32)
        else:
            pipeline = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                use_safetensors=True,
                safety_checker=None,           # stimuli are greyscale research images
                requires_safety_checker=False,
            )

        # Ensure DDIM scheduler (some checkpoints ship with PNDM or others)
        pipeline.scheduler = DDIMScheduler.from_config(
            pipeline.scheduler.config,
        )
        pipeline = pipeline.to(self.device)
        self.pipeline = pipeline

        # Direct references to sub-modules used in the inversion loop
        self.vae = pipeline.vae
        self.unet = pipeline.unet
        self.scheduler = pipeline.scheduler

        pt = self.scheduler.config.prediction_type
        if pt not in ("epsilon", "v_prediction"):
            raise ValueError(f"{model_id}: unsupported prediction_type {pt!r}")

        # Empty-prompt embeddings, computed once and reused for every stimulus
        self._prepare_empty_prompt()

        self.logger.info(
            f"Loaded {'SDXL' if self.is_sdxl else 'SD'} pipeline: {model_id} "
            f"(prediction_type={pt})"
        )

    # ------------------------------------------------------------------
    # Empty-prompt conditioning
    # ------------------------------------------------------------------

    def _prepare_empty_prompt(self) -> None:
        """
        Pre-compute embeddings for empty-string prompts.

        The empty prompt without classifier-free guidance is the
        unconditional setting: no text content steers the inversion.
        """
        if self.is_sdxl:
            self._prepare_empty_prompt_sdxl()
        else:
            self._prepare_empty_prompt_sd()

    def _prepare_empty_prompt_sd(self) -> None:
        with torch.no_grad():
            result = self.pipeline.encode_prompt(
                prompt="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
        self._empty_prompt_embeds = result[0]  # (1, seq_len, 768)

    def _prepare_empty_prompt_sdxl(self) -> None:
        resolution = self.model_config["resolution"]

        with torch.no_grad():
            result = self.pipeline.encode_prompt(
                prompt="",
                prompt_2="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
        self._empty_prompt_embeds = result[0]  # (1, seq_len, 2048)
        pooled = result[2]                       # (1, 1280)

        # SDXL conditions on original size, crop offset, and target size.
        # All stimuli are square at model-native resolution with no crop.
        add_time_ids = torch.tensor(
            [[resolution, resolution, 0, 0, resolution, resolution]],
            dtype=torch.float16,
            device=self.device,
        )
        self._empty_prompt_added_cond_kwargs = {
            "text_embeds": pooled,
            "time_ids": add_time_ids,
        }

    # ------------------------------------------------------------------
    # Image encoding / latent decoding
    # ------------------------------------------------------------------

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a PIL RGB image to a VAE latent.

        Normalises [0, 255] -> [-1, 1] as expected by the VAE, takes the
        posterior MEAN (deterministic; a sample would make the starting
        point of the inversion random), then applies the VAE scaling factor
        used during training.

        Returns
        -------
        torch.Tensor, shape (1, 4, H//8, W//8), float32, on self.device
        """
        arr = np.array(image, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
        tensor = (
            torch.from_numpy(arr)
            .permute(2, 0, 1)           # (3, H, W)
            .unsqueeze(0)               # (1, 3, H, W)
            .to(device=self.device, dtype=self.vae.dtype)  # float32 for SDXL, float16 for others
        )
        with torch.no_grad():
            latent = self.vae.encode(tensor).latent_dist.mean
            latent = latent * self.vae.config.scaling_factor
        return latent.float()

    def _decode_latent(self, latent: torch.Tensor) -> np.ndarray:
        """
        Decode a VAE latent to a float32 RGB frame (H, W, 3) on the 0-1
        scale.  Not clipped to [0, 1] and not rounded to 8 bits: the base
        class stores float16 luminance, including values outside the range.

        The float32 latent is cast to the VAE's dtype before decoding
        (float32 for SDXL, float16 for SD 1.5 / 2.1).
        """
        with torch.no_grad():
            latent_input = (latent / self.vae.config.scaling_factor).to(dtype=self.vae.dtype)
            decoded = self.vae.decode(latent_input).sample
            decoded = decoded / 2.0 + 0.5
            decoded = decoded.cpu().float().permute(0, 2, 3, 1).numpy()
        return np.ascontiguousarray(decoded[0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Noise prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _predict_noise(
        self, latent: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Raw UNet output at timestep t under empty-prompt conditioning.

        The output is what the model was trained to predict (epsilon for
        SD 1.5 / SDXL, v for SD 2.1); convert it with _to_epsilon() before
        using it in the DDIM formula.  The float32 latent is cast to the
        UNet dtype (float16) for the forward pass and the output is returned
        in float32.
        """
        latent_unet = latent.to(dtype=self.unet.dtype)
        kwargs = dict(encoder_hidden_states=self._empty_prompt_embeds)
        if self.is_sdxl:
            kwargs["added_cond_kwargs"] = self._empty_prompt_added_cond_kwargs
        out = self.unet(latent_unet, t, **kwargs).sample
        return out.float()

    def _to_epsilon(
        self, model_out: torch.Tensor, z_t: torch.Tensor, t: int
    ) -> torch.Tensor:
        """Convert the UNet output to an epsilon prediction (float32).

        prediction_type is read from the scheduler config:
          "epsilon"      -> returned unchanged
          "v_prediction" -> eps = sqrt(abar_t) * v + sqrt(1 - abar_t) * z_t
                            (z_t = sqrt(abar) x0 + sqrt(1 - abar) eps,
                             v   = sqrt(abar) eps - sqrt(1 - abar) x0)
        """
        pt = self.scheduler.config.prediction_type
        if pt == "epsilon":
            return model_out
        if pt == "v_prediction":
            abar = self.scheduler.alphas_cumprod.to(device=self.device, dtype=torch.float32)[t]
            return abar.sqrt() * model_out + (1 - abar).sqrt() * z_t.float()
        raise ValueError(f"unsupported prediction_type: {pt!r}")

    # ------------------------------------------------------------------
    # DDIM inversion step
    # ------------------------------------------------------------------

    def _ddim_inversion_step(
        self,
        z_t: torch.Tensor,
        noise_pred: torch.Tensor,
        t: int,
        t_next: int,
    ) -> torch.Tensor:
        """
        Single DDIM inversion step: z_t (cleaner) -> z_{t_next} (noisier).

        Applies the DDIM forward formula:
            x0_pred    = (z_t - sqrt(1 - alpha_t) * eps) / sqrt(alpha_t)
            z_{t_next} = sqrt(alpha_{t_next}) * x0_pred
                       + sqrt(1 - alpha_{t_next}) * eps

        where alpha_t = alphas_cumprod[t] from the DDIM noise schedule and
        eps is the epsilon prediction (after _to_epsilon).  Arithmetic is
        float32.

        Parameters
        ----------
        z_t       : latent at current (less noisy) training timestep t
        noise_pred: epsilon prediction eps_theta(z_t, t) (after _to_epsilon)
        t         : current training timestep index (int, 0..999)
        t_next    : next (more noisy) training timestep index
        """
        alphas = self.scheduler.alphas_cumprod.to(device=self.device, dtype=torch.float32)
        alpha_t      = alphas[t]
        alpha_t_next = alphas[t_next]

        z_f   = z_t.float()
        eps_f = noise_pred.float()
        x0_pred = (z_f - (1 - alpha_t).sqrt() * eps_f) / alpha_t.sqrt()
        z_next  = (
            alpha_t_next.sqrt() * x0_pred
            + (1 - alpha_t_next).sqrt() * eps_f
        )
        return z_next

    # ------------------------------------------------------------------
    # Main inversion loop
    # ------------------------------------------------------------------

    def precision_info(self) -> dict:
        return {"dtype": "float16 (UNet); VAE float32 for SDXL, float16 otherwise; "
                         "latent state and DDIM arithmetic float32",
                "quantization": None, "offload": None,
                "prediction_type": self.scheduler.config.prediction_type if self.scheduler else None,
                "vae_encode": "posterior mean"}

    def invert_image(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Perform DDIM inversion and return decoded frames + schedule at every
        step (InversionResult).  Schedule entry i (i >= 1) carries
        alpha_bar = alphas_cumprod[t_i] of the timestep the latent sits at;
        step 0 (clean data) is recorded as alpha_bar = 1.0.
        """
        self.scheduler.set_timesteps(num_steps, device=self.device)

        # Build inversion timestep pairs
        # scheduler.timesteps: denoising order [T_N, ..., T_1]
        # reversed:            inversion order [T_1, ..., T_N]
        # pairs: (0, T_1), (T_1, T_2), ..., (T_{N-1}, T_N) -- exactly N pairs
        timesteps_inv = list(reversed(self.scheduler.timesteps.tolist()))
        t_from = [0] + timesteps_inv[:-1]
        t_to   = timesteps_inv

        # Encode stimulus to latent space
        latent = self._encode_image(image)

        # Step 0: decode initial VAE encoding (no inversion applied)
        frames: dict[int, np.ndarray] = {0: self._decode_latent(latent)}
        schedule: list[dict] = [{"t": 0, "alpha_bar": 1.0}]
        alphas_cpu = self.scheduler.alphas_cumprod.cpu().numpy()

        # VAE reconstruction error of step 0 (8-bit scale), as a sanity check
        arr_orig  = np.array(image, dtype=np.float32)
        arr_step0 = frames[0] * 255.0
        rmse_0 = float(np.sqrt(np.mean((arr_orig - arr_step0) ** 2)))
        self.logger.info(f"  VAE reconstruction RMSE (step 0): {rmse_0:.3f}")
        if rmse_0 > 10.0:
            self.logger.warning(
                f"  Step 0 RMSE {rmse_0:.3f} exceeds 10.0 — "
                "check VAE encoding or image normalisation"
            )

        # Inversion loop
        for step_idx, (t, t_next) in enumerate(zip(t_from, t_to), start=1):
            t_tensor   = torch.tensor(t, device=self.device, dtype=torch.long)
            model_out  = self._predict_noise(latent, t_tensor)
            noise_pred = self._to_epsilon(model_out, latent, t)
            latent     = self._ddim_inversion_step(latent, noise_pred, t, t_next)
            frames[step_idx] = self._decode_latent(latent)
            schedule.append({"t": int(t_next), "alpha_bar": float(alphas_cpu[int(t_next)])})

        return InversionResult(frames=frames, schedule=schedule)
