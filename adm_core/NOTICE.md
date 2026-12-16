# adm_core — vendored model definition from openai/guided-diffusion

Files `unet.py`, `nn.py`, `fp16_util.py` and `logger.py` are copied
**unmodified** from

    https://github.com/openai/guided-diffusion  (guided_diffusion/,
    commit 22e0df8, 2022-07-15)

(Dhariwal & Nichol, "Diffusion Models Beat GANs on Image Synthesis",
NeurIPS 2021), MIT License — see `LICENSE` in this directory.

Only the network definition is vendored; the diffusion / sampling code of
the upstream repository is not used.  The noise schedule (cosine, 1000
steps, max beta 0.999) is reproduced by the diffusers `DDIMScheduler`
(`squaredcos_cap_v2`), which uses the identical formula.

Why vendored instead of `pip install`: the upstream package imports
`mpi4py` (via `dist_util`) at import time of its scripts, which is not
needed here and is awkward to install on Windows.  `fp16_util.py` imports
the upstream `logger` module, so `logger.py` is included as well.

Checkpoint (not included; place in `models/adm/`):
    64x64_diffusion.pt
    https://openaipublic.blob.core.windows.net/diffusion/jul-2021/64x64_diffusion.pt
Model card: https://github.com/openai/guided-diffusion/blob/main/model-card.md
