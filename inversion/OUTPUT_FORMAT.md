# Output format of the inversion and the baselines

The inversion (`inversion/`) and the DoG-family baselines (`baselines/`) write their outputs in the format described here. `analysis/loader.py` reads only these files, and the functions in `analysis/metrics.py` take one change map and the stimulus JSON. All measurement windows come from the stimulus JSON (`output/stimuli/<illusion>/<size>/<stem>.json`, described in the docstrings of `stimuli/illusions/*.py`); the outputs described here contain no windows.

## 1. Files

```
output/inversion/<model>/<illusion>/<size>/<stem>_lum.npz
output/inversion/<model>/<illusion>/<size>/<stem>_steps.json
output/inversion/<model>/<illusion>/<size>/<stem>_step<kkk>.png   8-bit previews (section 2)
output/inversion/<model>/checkpoint.json                         stimuli already processed
output/inversion/<model>/inversion.log                           run log
output/baselines/<baseline>/<illusion>/<size>/<stem>_lum.npz
output/baselines/<baseline>/<illusion>/<size>/<stem>_baseline.json
```

`<model>` is a key of `MODEL_CONFIGS` in `inversion/config.py` and `<baseline>` a baseline ID of `baselines/run_baselines.py`. `<illusion>` is a stimulus folder (the main set, or the shift series with the suffix `_diag`), `<size>` the image size in three digits (`512`, `064`), and `<stem>` the stimulus file name without extension (for example `mb_rw016_cr075_s03_fwd`). `<kkk>` is the step number in three digits.

## 2. `<stem>_lum.npz`

| Key | Type | Shape | Contents |
|---|---|---|---|
| `lum` | float16 | (S, H, W) | Luminance of the decoded image at each step: the mean of R, G and B, on the 0–1 scale of the stimulus. Values are not clipped to [0, 1] and not rounded to 8 bits. |
| `steps` | int32 | (S,) | Step number of each row of `lum`: 0, 1, …, N for the inversion (N = 50), `[0]` for the baselines |

Step 0 is the encoding and decoding of the stimulus without any inversion step: the VAE round trip for the latent-space models, and the stimulus itself for the pixel-space models. The analysis uses Δ_k = `lum[k]` − `lum[0]` as the change map. The baselines store the filter output itself in `lum[0]` (arbitrary units, may be negative), and the analysis uses it directly as the change map.

The 8-bit previews `<stem>_step<kkk>.png` are written at the steps listed in `png_steps` of `<stem>_steps.json` (step 0, `CAPTURE_STEPS` in `inversion/config.py`, and the final step). They are clipped to [0, 1] before the conversion to 8 bits. The analysis does not read them.

The published dataset keeps step 0 and the seven representative steps of each `_lum.npz` file; see its README.

## 3. `<stem>_steps.json` (inversion)

Example (SD 1.5, shortened; the file itself is written with an indent of 2):

```json
{
  "format_version": 3,
  "model": "sd_v1_5",
  "model_id": "runwayml/stable-diffusion-v1-5",
  "group": "ddim",
  "illusion": "chevreul",
  "stimulus": "ch_w004_cr050_s00_fwd",
  "resolution": 512,
  "image_shape": [512, 512],
  "num_inversion_steps": 50,
  "num_inversion_steps_config": 50,
  "luminance": "mean(R,G,B) of the decoded frame, 0-1 scale, not clipped, float16",
  "noise_parameter": "alpha_bar",
  "png_steps": [0, 3, 5, 10, 20, 50],
  "precision": {"dtype": "float16 (UNet); VAE float32 for SDXL, float16 otherwise; latent state and DDIM arithmetic float32",
                "quantization": null, "offload": null,
                "prediction_type": "epsilon", "vae_encode": "posterior mean"},
  "created": "2026-10-17T13:32:37",
  "schedule": [
    {"step": 0, "t": 0, "alpha_bar": 1.0, "sigma": null, "log_snr": null},
    {"step": 1, "t": 1, "alpha_bar": 0.9982960224151611, "sigma": null, "log_snr": 6.373084574092875},
    "... steps 2 to 49 ...",
    {"step": 50, "t": 981, "alpha_bar": 0.005775495897978544, "sigma": null, "log_snr": -5.148338917910685}
  ]
}
```

| Field | Contents |
|---|---|
| `format_version` | 3. `analysis/loader.py` stops if an inversion output has another value. |
| `model`, `model_id`, `group` | Key in `MODEL_CONFIGS`, checkpoint, and architecture group: `ddim` (latent-space DDIM), `ddim_pixel` (pixel-space DDIM), `flow_matching` (latent-space flow matching), `flow_matching_pixel` (pixel-space flow matching) |
| `illusion`, `stimulus`, `resolution`, `image_shape` | The stimulus folder, file name and size |
| `num_inversion_steps` | Number of steps run (N) |
| `num_inversion_steps_config` | Number of steps in `MODEL_CONFIGS` (50 for every model). `run_all.py` runs this number of steps, so the two fields are equal. |
| `luminance` | How `lum` was computed |
| `noise_parameter` | `alpha_bar` (DDIM models) or `sigma` (flow-matching models) |
| `png_steps` | Steps with an 8-bit preview |
| `precision` | Settings of the run (table below) |
| `created` | Time at which the file was written |
| `schedule` | One entry per step 0, 1, …, N with `step`, `t`, `alpha_bar`, `sigma` and `log_snr` |

In `schedule`:

- `t` is the time value of steps 1, …, N in each model's own convention: the integer timestep for the DDIM models, 1000σ for SD3 Medium, SD3.5 Medium, FLUX.1 [dev] and PixelDiT-T, and 1 − σ for PixelDiT-C. It is the time input of the network, except for FLUX.1 [dev], whose transformer receives `t` / 1000. At step 0, `t` is 0 for every model.
- `alpha_bar` (DDIM models): `scheduler.alphas_cumprod[t]`; 1.0 at step 0. `null` for the flow-matching models.
- `sigma` (flow-matching models): σ in x_σ = (1 − σ) x_0 + σ ε; 0 at step 0 and 1 at step N. `null` for the DDIM models. For FLUX.1 [dev], σ includes the time shift that the scheduler computes from the image size. For PixelDiT, σ_i = s u_i / (1 + (s − 1) u_i) with u_i = i / N and s = 3.0 (`flow_shift`).
- `log_snr`: log(ᾱ / (1 − ᾱ)) for the DDIM models and 2 log((1 − σ) / σ) for the flow-matching models; `null` where it is infinite (step 0 for every model, step N for the flow-matching models). The analysis compares models at the steps whose `log_snr` is nearest given targets.

For DeepFloyd IF Stage I and ADM, the first timestep of the DDIM grid is 0, so step 1 has `t` = 0 like step 0. The update from step 0 to step 1 therefore does not change the state (up to floating-point rounding); `alpha_bar` at step 1 is `alphas_cumprod[0]`.

`precision` contains `dtype`, `quantization` and `offload` for every model and further keys for some models:

| Key | Models | Contents |
|---|---|---|
| `dtype` | all | Floating-point formats of the network and the state |
| `quantization` | all | Always `null` (no quantisation) |
| `offload` | all | `null`, or `"group"` for FLUX.1 [dev] (block-level offloading of the transformer to CPU memory) |
| `prediction_type` | SD 1.5, SD 2.1, SDXL | Prediction type in the scheduler configuration: `epsilon`, or `v_prediction` for SD 2.1 (converted to an epsilon prediction before the DDIM update) |
| `vae_encode` | SD 1.5, SD 2.1, SDXL | `posterior mean`: the latent is the mean of the VAE posterior, not a sample. The flow-matching models with a VAE also use the mean but do not record this key. |
| `flow_shift`, `conditioning`, `patch_size` | PixelDiT-C, PixelDiT-T | 3.0; `null_class_1000` (PixelDiT-C) or `empty_prompt` (PixelDiT-T); 16 |
| `conditioning`, `num_classes_averaged`, `scheduler_from` | ADM | The epsilon prediction is the mean over the 1000 class labels; 1000; the repository whose scheduler configuration is used (DeepFloyd IF) |

## 4. `<stem>_baseline.json` (baselines)

Example (ODOG at 32 px per degree, 64-px stimulus; the file itself is written with an indent of 1):

```json
{"format_version": 2, "baseline": "odog_32ppd_mirror", "model": "odog",
 "ppd": 32, "pad": "mirror", "pad_frac": 0.25, "norm_scope": "stimulus",
 "sigma_c_px": [1.0606601717798212, 2.1213203435596424, "...", 67.88225099390856],
 "illusion": "chevreul", "stimulus": "ch_w002_cr050_s00_fwd",
 "resolution": 64, "image_shape": [64, 64], "upsampled_from": 64,
 "luminance": "filter output (arbitrary units, may be negative), float32; Δ = lum[0]",
 "created": "2026-08-29T14:04:21"}
```

| Field | Contents |
|---|---|
| `format_version` | 2 |
| `baseline` | Baseline ID |
| `model` | `odog`, `lodog`, `flodog`, or `dog_iso_multiscale` (single-scale DoGs) |
| `ppd` | Pixels per degree of visual angle; `null` for `dog_iso_multiscale` |
| `pad`, `pad_frac` | Mirror padding by this fraction of the image size on each side (0.25) |
| `norm_scope` | `stimulus`: the normalisation of ODOG, LODOG and FLODOG is computed over the image only, not over the padding. `null` for `dog_iso_multiscale`. |
| `sigma_c_px` | Centre σ of each scale, in units of 512-px pixels |
| `surround_ratio`, `weights` | `dog_iso_multiscale` only: surround σ / centre σ (2.0) and the weights of the scales (`equal`) |
| `illusion`, `stimulus`, `resolution`, `image_shape` | The stimulus |
| `upsampled_from` | 64 for the 64-px stimuli, which are upsampled 8 times by nearest neighbour to 512 px, filtered, and averaged over 8 × 8 blocks back to 64 px; `null` for the 512-px stimuli |
| `luminance` | What `lum` contains |
| `created` | Time at which the file was written |
