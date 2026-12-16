# inversion/config.py
"""
Project-wide configuration for diffusion model inversion experiments.

MODEL_CONFIGS keys are used as output directory names, so keep them
short and filesystem-safe.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Model configurations
# ---------------------------------------------------------------------------
# num_inversion_steps: number of DDIM / ODE inversion steps (50 for every model).
#
# Models are compared on the log-SNR axis, computed from the realised
# per-step alpha_bar / sigma recorded in {stem}_steps.json (OUTPUT_FORMAT.md),
# not on the step index.
#
MODEL_CONFIGS = {
    # ------------------------------------------------------------------
    # DDIM group — latent-space models
    # ------------------------------------------------------------------
    "sd_v1_5": {
        # The official repository runwayml/stable-diffusion-v1-5 was removed
        # from the Hugging Face Hub.  The runs of the paper used a local copy
        # of it at commit 451f4fe16113bff5a5d2269ed5ad43b0592e9a14, so their
        # _steps.json files record model_id "runwayml/stable-diffusion-v1-5".
        # This repository states that it mirrors the official one; its main
        # branch was at the same commit in November 2026.
        "model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "group": "ddim",
        "resolution": 512,
        "num_inversion_steps": 50,
    },
    "sd_v2_1": {
        # The official repository stabilityai/stable-diffusion-2-1 was removed
        # from the Hugging Face Hub after SD 2.x was deprecated; this community
        # repository states that it mirrors it.  Identity with the official
        # weights could not be checked independently.  768-px v-prediction
        # model, run at 512 px like the other latent-space models.
        "model_id": "sd2-community/stable-diffusion-2-1",
        "group": "ddim",
        "resolution": 512,
        "num_inversion_steps": 50,
    },
    "sdxl": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "group": "ddim",
        "resolution": 512,
        "num_inversion_steps": 50,
    },
    # ------------------------------------------------------------------
    # DDIM group — pixel-space model (64 px)
    # ------------------------------------------------------------------
    # DeepFloyd IF Stage I operates directly in pixel space at 64 x 64; the
    # model used by Gomez-Villa et al. (CVPR 2025) for their illusion
    # examples.  Stages II / III are not used.
    "deepfloyd_if": {
        "model_id": "DeepFloyd/IF-I-XL-v1.0",
        "group": "ddim_pixel",
        "resolution": 64,
        "num_inversion_steps": 50,
    },
    # ------------------------------------------------------------------
    # Flow Matching group
    # ------------------------------------------------------------------
    "sd3_medium": {
        "model_id": "stabilityai/stable-diffusion-3-medium-diffusers",
        "group": "flow_matching",
        "resolution": 512,
        "num_inversion_steps": 50,
    },
    "sd3_5_medium": {
        "model_id": "stabilityai/stable-diffusion-3.5-medium",
        "group": "flow_matching",
        "resolution": 512,
        "num_inversion_steps": 50,
    },
    "flux_dev": {
        # Guidance-distilled but not step-distilled, so a full 50-step
        # trajectory exists (unlike FLUX.1 [schnell]).  Gated repository;
        # FLUX.1 [dev] Non-Commercial License.
        "model_id": "black-forest-labs/FLUX.1-dev",
        "group": "flow_matching",
        "resolution": 512,
        "num_inversion_steps": 50,
        # The transformer is ~24 GB in bfloat16.  No quantisation is used
        # (the study measures sub-1/255 luminance changes); on a 16-GB GPU it
        # runs with group offloading (needs >= 32 GB free system RAM).  Set
        # to None on a GPU with >= 24 GB.
        "offload": "group",
        "num_blocks_per_group": 1,
    },
    # ------------------------------------------------------------------
    # Flow Matching group — pixel-space models (PixelDiT, CVPR 2026)
    # ------------------------------------------------------------------
    # Rectified-flow models that work on pixels (no VAE), on the same 512-px
    # stimuli.  Conventions in pixeldit_inverter.py.  NVIDIA License
    # (NSCLv1), research use.  Checkpoints go into PIXELDIT_CHECKPOINT_DIR.
    "pixdit_c2i_512": {
        # ImageNet class-conditional PixelDiT-XL trained at 512 px, run on
        # the null class (index 1000; 10 % label dropout in training).
        "model_id": "nvidia/PixelDiT-ImageNet",
        "checkpoint": "imagenet512_pixeldit_xl.ckpt",
        "group": "flow_matching_pixel",
        "variant": "c2i",
        "resolution": 512,
        "num_inversion_steps": 50,
        "flow_shift": 3.0,          # value used for 512-px training (pix512_xl.yaml)
        # c2i/configs/pix512_xl.yaml -> model.denoiser.init_args
        "arch": {
            "in_channels": 3, "patch_size": 16, "num_groups": 16,
            "hidden_size": 1152, "patch_depth": 26, "pixel_depth": 4,
            "num_classes": 1000, "pixel_hidden_size": 16,
        },
    },
    "pixdit_t2i_512": {
        # Text-conditional PixelDiT-T2I (1.3 B).  Only the 1024-px stage-3
        # checkpoint is released; it is run at 512 px with the empty prompt.
        "model_id": "nvidia/PixelDiT-1300M-1024px",
        "checkpoint": "pixeldit_t2i_v1.pth",
        "text_encoder_id": "Efficient-Large-Model/gemma-2-2b-it",
        "group": "flow_matching_pixel",
        "variant": "t2i",
        "resolution": 512,
        "num_inversion_steps": 50,
        "flow_shift": 3.0,          # 512-px stages used 3.0 (1024 stage: 4.0)
        # t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml -> model.extra
        "arch": {
            "in_channels": 3, "patch_size": 16, "num_groups": 24,
            "hidden_size": 1536, "pixel_hidden_size": 16,
            "pixel_attn_hidden_size": 1152, "pixel_num_groups": 16,
            "patch_depth": 14, "pixel_depth": 2, "num_text_blocks": 4,
            "txt_embed_dim": 2304, "txt_max_length": 300,
            "use_text_rope": True, "text_rope_theta": 10000.0,
            "repa_encoder_index": 6,
        },
    },
    # ------------------------------------------------------------------
    # DDIM group — pixel-space model (64 px), control for DeepFloyd IF
    # ------------------------------------------------------------------
    # ADM ImageNet-64 (Dhariwal & Nichol 2021) matches DeepFloyd IF Stage I
    # in pixel space, U-Net, cosine schedule, epsilon prediction, learned
    # variance (6-channel output) and 64 px, and differs in conditioning,
    # training data and size; it separates responses specific to DeepFloyd
    # from those of 64-px pixel-space operation.  Same group as DeepFloyd
    # ("ddim_pixel"); "inverter": "adm" selects ADMInverter in run_all.py.
    #
    # Conditioning: ADM has no null class (no label dropout in training);
    # the epsilon prediction is averaged over all 1000 classes (uniform class
    # prior).  See adm_inverter.py.  Model: MIT license; weights in
    # ADM_CHECKPOINT_DIR.
    "adm_imagenet64": {
        "model_id": "openai/guided-diffusion:64x64_diffusion",
        "checkpoint": "64x64_diffusion.pt",
        "checkpoint_url": "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/64x64_diffusion.pt",
        "group": "ddim_pixel",
        "inverter": "adm",
        "resolution": 64,
        "num_inversion_steps": 50,
        # DDIMScheduler built from DeepFloyd IF's scheduler config, so the
        # timestep grid and alpha_bar table are identical to DeepFloyd's
        # (both cosine / squaredcos_cap_v2, 1000 steps).
        "scheduler_from": "DeepFloyd/IF-I-XL-v1.0",
        # forward passes over the 1000 class labels in chunks of this size
        "class_batch": 100,
        # guided-diffusion README flags for the 64x64 model
        # (--attention_resolutions 32,16,8 --class_cond True --learn_sigma True
        #  --noise_schedule cosine --num_channels 192 --num_head_channels 64
        #  --num_res_blocks 3 --resblock_updown True --use_new_attention_order
        #  True --use_scale_shift_norm True --dropout 0.1)
        "arch": {
            "image_size": 64, "in_channels": 3, "model_channels": 192,
            "out_channels": 6, "num_res_blocks": 3,
            "attention_resolutions": (2, 4, 8),      # 64/32, 64/16, 64/8
            "dropout": 0.1, "channel_mult": (1, 2, 3, 4), "num_classes": 1000,
            "num_heads": 4, "num_head_channels": 64, "num_heads_upsample": -1,
            "use_scale_shift_norm": True, "resblock_updown": True,
            "use_new_attention_order": True,
        },
    },
}


# ---------------------------------------------------------------------------
# Illusion types
# ---------------------------------------------------------------------------
ILLUSION_TYPES = [
    "simultaneous_contrast",
    "white_illusion",
    "chevreul",
    "mach_bands",
    "grating_induction",
    "hermann_grid",
    # shift series (1-px shifts of selected levels), one per illusion
    "simultaneous_contrast_diag",
    "white_illusion_diag",
    "chevreul_diag",
    "mach_bands_diag",
    "grating_induction_diag",
    "hermann_grid_diag",
]

# ---------------------------------------------------------------------------
# PNG previews
# ---------------------------------------------------------------------------
# Steps at which an 8-bit PNG preview is written (visual inspection only).
# Step 0 and the final step are always added by BaseInverter.
CAPTURE_STEPS = [3, 5, 10, 20]

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
STIMULI_DIR = Path("output/stimuli")
# PixelDiT checkpoints (fetched with huggingface_hub if a file is missing)
PIXELDIT_CHECKPOINT_DIR = Path("models/pixeldit")
# ADM checkpoint (fetched from MODEL_CONFIGS[...]["checkpoint_url"] if missing)
ADM_CHECKPOINT_DIR = Path("models/adm")
INVERSION_OUTPUT_DIR = Path("output/inversion")
