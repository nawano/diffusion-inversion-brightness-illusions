# inversion/deepfloyd_inverter.py
"""
DDIM inversion for DeepFloyd IF Stage I (pixel-space diffusion model).

Differences from DDIMInverter (SD 1.5 / 2.1 / SDXL)
-----------------------------------------------------
No VAE
    _encode_image  : rescales [0, 255] -> [-1, 1]  (no encoder call)
    _decode_latent : rescales [-1, 1] -> 0-1 scale, not clipped (no decoder call)
    Step-0 RMSE threshold: < 1.0 (float16 rounding only; no lossy compression)

T5 text encoder
    _prepare_empty_prompt caches both the embeddings and the attention mask.
    _predict_noise passes encoder_attention_mask to the UNet.

Algorithm
---------
Identical to DDIMInverter:
1. Encode the stimulus with the trivial pixel-space "encoder" (normalisation).
2. Reverse the denoising timestep schedule to obtain inversion order.
3. At each step predict noise with the UNet (empty prompt, no CFG) and
   apply the DDIM formula to move one step toward pure noise.
4. Rescale the pixel-space state at every step so that the base class can
   save the luminance of the full trajectory.

Timestep pairs
--------------
Same structure as DDIMInverter:
    scheduler.timesteps  ->  denoising order [T_N, ..., T_1]
    reversed             ->  inversion order  [T_1, ..., T_N]
    t_from = [0] + [T_1, ..., T_{N-1}]
    t_to   = [T_1, ..., T_N]
    pairs  : (0, T_1), (T_1, T_2), ..., (T_{N-1}, T_N)   -- exactly N pairs
"""

import numpy as np
import torch
from PIL import Image

from diffusers import IFPipeline, DDIMScheduler

from base_inverter import BaseInverter, InversionResult


class DeepFloydInverter(BaseInverter):
    """
    DDIM inversion for DeepFloyd IF Stage I.

    Stimulus discovery, checkpointing and result saving come from
    BaseInverter; only the model-specific encode / decode / noise-prediction
    logic lives here.
    """

    # dtype of the pixel-space state x_t (and of the UNet input).  DeepFloyd
    # IF-I-XL (4.3 B params) only fits the 16-GB GPU in float16; subclasses
    # that can afford float32 (ADMInverter) override this attribute.  The
    # DDIM arithmetic itself is always done in float32 (see
    # _ddim_inversion_step) and cast back to this dtype.
    _dtype: torch.dtype = torch.float16

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Populated by _prepare_empty_prompt() inside load_model()
        self._empty_prompt_embeds: torch.Tensor | None = None
        self._empty_prompt_attention_mask: torch.Tensor | None = None  # T5-specific

        # Cached sub-components (set inside load_model)
        self.unet = None
        self.scheduler = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Load DeepFloyd IF Stage I pipeline and replace the default
        DDPMScheduler with DDIMScheduler for deterministic inversion.

        Notes
        -----
        - safety_checker and watermarker are disabled to avoid post-
          processing artefacts on research stimuli.
        - Unlike SDXL's VAE, the DeepFloyd pixel-space UNet is stable in
          float16 and requires no dtype workaround.
        """
        model_id = self.model_config["model_id"]
        self.logger.info(f"Loading DeepFloyd IF pipeline: {model_id}")

        pipe = IFPipeline.from_pretrained(
            model_id,
            variant="fp16",
            torch_dtype=torch.float16,
            safety_checker=None,
            watermarker=None,
            requires_safety_checker=False,
        )

        # Swap DDPMScheduler -> DDIMScheduler (same pattern as DDIMInverter)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)

        self.pipeline = pipe
        self.unet = pipe.unet.eval()
        self.scheduler = pipe.scheduler
        self._require_epsilon()

        # VRAM: UNet (IF-I-XL, 4.3B) ~8.6 GB fp16 + T5-XXL (4.7B) ~9.5 GB fp16
        # do not fit together on a 12/16-GB GPU.  T5 is needed only once,
        # for the empty-prompt embedding: put T5 on the GPU alone, encode,
        # retire it to CPU, then move the UNet.  Same pattern as FLUX.
        pipe.text_encoder.to(self.device)
        self._prepare_empty_prompt()
        pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        self.unet.to(self.device)

        self.logger.info(f"DeepFloyd IF loaded on {self.device}")

    def _require_epsilon(self) -> None:
        """The DDIM formula below takes the first output half as epsilon.
        Stop if the scheduler declares any other prediction type."""
        pt = self.scheduler.config.prediction_type
        if pt != "epsilon":
            raise ValueError(f"{self.model_name}: expected prediction_type 'epsilon', got {pt!r}")
        self.logger.info(f"prediction_type = {pt}")

    # ------------------------------------------------------------------
    # Empty-prompt conditioning (T5)
    # ------------------------------------------------------------------

    def _prepare_empty_prompt(self) -> None:
        """
        Pre-compute T5 embeddings for an empty-string prompt (no CFG), as
        in DDIMInverter._prepare_empty_prompt_sd().

        IFPipeline.encode_prompt return signature by diffusers version:
          >= 0.20 : (prompt_embeds, negative_embeds,
                     attention_mask, negative_attention_mask)
          older   : (prompt_embeds, negative_embeds)
        """
        with torch.no_grad():
            result = self.pipeline.encode_prompt(
                prompt="",
                do_classifier_free_guidance=False,
                num_images_per_prompt=1,
                device=self.device,
            )

        if len(result) == 4:
            self._empty_prompt_embeds, _, self._empty_prompt_attention_mask, _ = result
        else:
            self._empty_prompt_embeds, _ = result
            self._empty_prompt_attention_mask = None
            self.logger.warning(
                "encode_prompt returned 2 values; encoder_attention_mask "
                "unavailable. Consider upgrading diffusers."
            )

    # ------------------------------------------------------------------
    # Image encode / decode  (pixel-space; no VAE)
    # ------------------------------------------------------------------

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Normalise PIL Image [0, 255] -> tensor [-1, 1] of dtype self._dtype
        (float16 for DeepFloyd).

        DeepFloyd IF is a pixel-space model (no VAE), so encoding is simply
        a linear rescaling—the inverse of _decode_latent.

        Returns
        -------
        torch.Tensor, shape (1, 3, H, W), self._dtype, on self.device
        """
        arr = np.array(image.convert("RGB"), dtype=np.float32)
        arr = arr / 127.5 - 1.0                                     # [0,255] -> [-1,1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
        return tensor.to(self.device, dtype=self._dtype)

    def _decode_latent(self, latent: torch.Tensor) -> np.ndarray:
        """
        Rescale a pixel-space state on the [-1, 1] scale to a float32 frame
        (H, W, 3) on the 0-1 scale, not clipped.  No VAE decoder is involved;
        this is the exact inverse of _encode_image, so the step-0 error comes
        only from float16 precision.
        """
        arr = latent.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        return np.ascontiguousarray((arr + 1.0) * 0.5, dtype=np.float32)

    # ------------------------------------------------------------------
    # Noise prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _predict_noise(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        UNet noise prediction at timestep t under empty-prompt conditioning.

        Output channel note
        -------------------
        DeepFloyd IF's UNet outputs 2 * in_channels = 6 channels:
          - channels 0-2 : noise prediction  (epsilon)
          - channels 3-5 : learned variance  (discarded for DDIM inversion)
        We split with chunk(2, dim=1) and keep only the first half.
        This differs from SD-family UNets, which output exactly in_channels.

        The T5-conditioned UNet also requires encoder_attention_mask in addition
        to encoder_hidden_states — the other interface difference from the
        CLIP-conditioned UNets in DDIMInverter._predict_noise().
        """
        unet_kwargs: dict = dict(
            encoder_hidden_states=self._empty_prompt_embeds,
            return_dict=False,
        )
        if self._empty_prompt_attention_mask is not None:
            unet_kwargs["encoder_attention_mask"] = self._empty_prompt_attention_mask

        raw = self.unet(xt, t, **unet_kwargs)[0]  # [1, 6, H, W]
        noise_pred, _ = raw.chunk(2, dim=1)        # keep first 3 channels (epsilon)
        return noise_pred

    # ------------------------------------------------------------------
    # DDIM inversion step
    # ------------------------------------------------------------------

    def _ddim_inversion_step(
        self,
        xt: torch.Tensor,
        noise_pred: torch.Tensor,
        t: int,
        t_next: int,
    ) -> torch.Tensor:
        """
        Single DDIM inversion step: x_t (cleaner) -> x_{t_next} (noisier).

        Identical formula to DDIMInverter._ddim_inversion_step(), applied
        directly in pixel space instead of latent space:

            x0_pred    = (x_t - sqrt(1 - alpha_t) * eps) / sqrt(alpha_t)
            x_{t_next} = sqrt(alpha_{t_next}) * x0_pred
                       + sqrt(1 - alpha_{t_next}) * eps

        Arithmetic is performed in float32 for numerical stability and the
        result is cast back to the original dtype (xt.dtype, i.e. self._dtype).
        """
        alphas = self.scheduler.alphas_cumprod.to(device=self.device)
        alpha_t      = alphas[t].to(dtype=torch.float32)
        alpha_t_next = alphas[t_next].to(dtype=torch.float32)

        xt_f   = xt.float()
        eps_f  = noise_pred.float()

        x0_pred = (xt_f - (1 - alpha_t).sqrt() * eps_f) / alpha_t.sqrt()
        xt_next = (
            alpha_t_next.sqrt() * x0_pred
            + (1 - alpha_t_next).sqrt() * eps_f
        )
        return xt_next.to(dtype=xt.dtype)

    # ------------------------------------------------------------------
    # Main inversion loop
    # ------------------------------------------------------------------

    def precision_info(self) -> dict:
        return {"dtype": "float16", "quantization": None, "offload": None}

    def invert_image(
        self,
        image: Image.Image,
        num_steps: int,
    ) -> InversionResult:
        """
        Perform DDIM inversion in pixel space and return decoded frames +
        schedule at every step (InversionResult); same contract as
        DDIMInverter.invert_image().
        """
        self.scheduler.set_timesteps(num_steps, device=self.device)

        # Build inversion timestep pairs  (same logic as DDIMInverter)
        # scheduler.timesteps: denoising order [T_N, ..., T_1]
        # reversed:            inversion order  [T_1, ..., T_N]
        # pairs: (0, T_1), (T_1, T_2), ..., (T_{N-1}, T_N) -- exactly N pairs
        timesteps_inv = list(reversed(self.scheduler.timesteps.tolist()))
        t_from = [0] + timesteps_inv[:-1]
        t_to   = timesteps_inv

        # Encode stimulus to pixel-space tensor
        xt = self._encode_image(image)

        # Step 0: decode from initial encoding (roundtrip sanity check)
        frames: dict[int, np.ndarray] = {0: self._decode_latent(xt)}
        schedule: list[dict] = [{"t": 0, "alpha_bar": 1.0}]
        alphas_cpu = self.scheduler.alphas_cumprod.cpu().numpy()

        arr_orig  = np.array(image, dtype=np.float32)
        arr_step0 = frames[0] * 255.0
        rmse_0 = float(np.sqrt(np.mean((arr_orig - arr_step0) ** 2)))
        self.logger.info(f"  Pixel roundtrip RMSE (step 0): {rmse_0:.3f}")
        if rmse_0 > 1.0:
            self.logger.warning(
                f"  Step 0 RMSE {rmse_0:.3f} exceeds 1.0 — "
                "check image normalisation (expected < 1.0 for float16)"
            )

        # Inversion loop
        for step_idx, (t, t_next) in enumerate(zip(t_from, t_to), start=1):
            t_tensor   = torch.tensor(t, device=self.device, dtype=torch.long)
            noise_pred = self._predict_noise(xt, t_tensor)
            xt         = self._ddim_inversion_step(xt, noise_pred, t, t_next)
            frames[step_idx] = self._decode_latent(xt)
            schedule.append({"t": int(t_next), "alpha_bar": float(alphas_cpu[int(t_next)])})

        return InversionResult(frames=frames, schedule=schedule)
