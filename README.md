# Code for "Does deterministic inversion of diffusion models reproduce human brightness illusions?"

This repository contains the code of the article "Does deterministic inversion of diffusion models reproduce human brightness illusions?". It generates the stimuli of six brightness illusions, runs a 50-step deterministic inversion of every stimulus with ten diffusion models, computes the outputs of 12 DoG-family baseline models on the same stimuli, computes the metrics and summary tables, and draws the results figures of the article.

The data are published on Zenodo in two records: the main record (https://doi.org/10.5281/zenodo.25275441) and a record of the inversion outputs of four models whose licences restrict commercial use (https://doi.org/10.5281/zenodo.25275796).

## Contents

| Folder | Contents |
|---|---|
| `stimuli/` | Stimulus generation: `generate_all.py` and one module per illusion in `illusions/` (the docstring of each module describes the stimulus and its JSON metadata) |
| `inversion/` | Deterministic inversion: `run_all.py`, the model settings in `config.py`, one inverter per architecture, and the output format in `OUTPUT_FORMAT.md` |
| `baselines/` | DoG-family baselines: `run_baselines.py` and the filters |
| `analysis/` | Metrics (`run_analysis.py`, `metrics.py`, `loader.py`), summary tables (`rep_summary.py`, `baseline_summary.py`) and figures (`replot.py`, `plots.py`) |
| `adm_core/` | Network definition of ADM, copied unmodified from openai/guided-diffusion (see `NOTICE.md`) |
| `pixdit_core/` | Network definitions of PixelDiT, copied unmodified from NVlabs/PixelDiT (see `NOTICE.md`) |

All scripts are run from the root of the repository and write to `output/`. Checkpoints that are not taken from the Hugging Face Hub are read from `models/`. `--help` lists the options of each script.

## Requirements

The inversion and the analysis were run with Python 3.12.14 on Ubuntu 26.04 LTS under WSL 2 with an NVIDIA GeForce RTX 4070 Ti SUPER (16 GB). `requirements.txt` pins all packages; it takes the CUDA 12.4 builds of PyTorch from the PyTorch package index and installs multyscale from GitHub. Some pinned packages (`triton` and the `nvidia-*` libraries) exist for Linux only.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The inversion needs a CUDA GPU; everything else runs on the CPU. On a 16-GB GPU, FLUX.1 [dev] offloads its transformer to CPU memory (`"offload": "group"` in `inversion/config.py`), which needs at least 32 GB of free system memory; set it to `None` on a GPU with at least 24 GB.

## Model weights

| `config.py` key | Model | Weights |
|---|---|---|
| `sd_v1_5` | SD 1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` (a mirror of the removed official repository, including commit 451f4fe used for the article) |
| `sd_v2_1` | SD 2.1 | `sd2-community/stable-diffusion-2-1` (a mirror of the removed official repository) |
| `sdxl` | SDXL | `stabilityai/stable-diffusion-xl-base-1.0` |
| `sd3_medium` | SD3 Medium | `stabilityai/stable-diffusion-3-medium-diffusers` |
| `sd3_5_medium` | SD3.5 Medium | `stabilityai/stable-diffusion-3.5-medium` |
| `flux_dev` | FLUX.1 [dev] | `black-forest-labs/FLUX.1-dev` |
| `pixdit_c2i_512` | PixelDiT-C | `imagenet512_pixeldit_xl.ckpt` from `nvidia/PixelDiT-ImageNet`, in `models/pixeldit/` |
| `pixdit_t2i_512` | PixelDiT-T | `pixeldit_t2i_v1.pth` from `nvidia/PixelDiT-1300M-1024px`, in `models/pixeldit/`; text encoder `Efficient-Large-Model/gemma-2-2b-it` |
| `deepfloyd_if` | DeepFloyd IF Stage I | `DeepFloyd/IF-I-XL-v1.0` |
| `adm_imagenet64` | ADM (ImageNet 64) | `64x64_diffusion.pt` from openai/guided-diffusion, in `models/adm/` |

Hugging Face repositories are downloaded on first use; for the gated ones, accept the licence on the model page and log in (`huggingface-cli login`) first. Missing PixelDiT and ADM checkpoints are downloaded automatically or can be placed in `models/` by hand. Each model has its own licence (see the README of the data).

## Reproducing the results

### 1. Stimuli

```
python stimuli/generate_all.py
```

writes the 1,108 stimuli to `output/stimuli/`.

### 2. Inversion (GPU)

```
python inversion/run_all.py --all-models     # or --model sd_v1_5, --group flow_matching
```

writes, per stimulus, `_lum.npz` (luminance at all 51 steps), `_steps.json` and a few 8-bit preview images to `output/inversion/<model>/` (format: `inversion/OUTPUT_FORMAT.md`). An interrupted run continues where it stopped.

### 3. Baselines (CPU)

```
python baselines/run_baselines.py --workers 4
```

computes the 7,788 baseline outputs. Existing outputs are skipped.

### 4. Metrics and summary tables (CPU)

```
python analysis/run_analysis.py --all-models --rep-logsnr 6 4 2 0 -2 -4 -6 --waveform-logsnr 4 2 0 -2 -4
python analysis/rep_summary.py
python analysis/baseline_summary.py
```

write the tables to `output/analysis/`. `--rep-logsnr` gives the log-SNR targets of the representative steps, and `--waveform-logsnr` restricts the waveform correlations to the steps nearest these targets (without it they are computed at every step, which takes much longer).

### 5. Figures

```
python analysis/replot.py
```

draws the results figures from the tables into `output/analysis/figures/`. With `--rep-logsnr`, it first rewrites `representative_steps.csv` and `diag_summary.csv`; leave it out to draw the figures from the published tables.

The comments, the docstrings and the `--figures` option of `replot.py` use the names below. Section numbers in the comments are those of the article.

| Name in the code | In the article | Written by `replot.py` |
|---|---|---|
| figure M-1 | figure 1 | — |
| table M-1 | table 1 | — |
| R-1 (`--figures R1`) | figure 2 | `baseline_sign` |
| R-2 (`R2`) | figure 3 | `direction_summary` |
| R-3 (`R3`) | figure 4 | `s_panel_<rule>` |
| R-4 (`R4`) | figure 5 | `waveform_summary_<rule>` |

### Starting from the published data

Unpack the zip files of the data at the root of the repository; the files land where the scripts read them, and steps 1–3 can be skipped. To recompute the tables without overwriting the published ones, give another folder:

```
python analysis/run_analysis.py --all-models --rep-logsnr 6 4 2 0 -2 -4 -6 --waveform-logsnr 4 2 0 -2 -4 --out output/analysis_check
python analysis/rep_summary.py --dir output/analysis_check
python analysis/baseline_summary.py --dir output/analysis_check
```

`metrics_long.csv` then contains only the rows of the steps kept in the data.

## Licences

| Part | Licence |
|---|---|
| Code of this repository, except `adm_core/` and `pixdit_core/` | MIT (`LICENSE`) |
| `adm_core/` (from openai/guided-diffusion) | MIT (`adm_core/LICENSE`) |
| `pixdit_core/` (from NVlabs/PixelDiT) | NVIDIA License (NSCLv1), non-commercial use only (`pixdit_core/LICENSE`) |
| multyscale (installed with `requirements.txt`, not included) | MIT |
| Model weights (not included) | The licence of each model (see the README of the data) |

## Citation

Please cite the article and the Zenodo record of the version of the code that you used (its DOI is given on the record page). If you use the data, please also cite the two data records (https://doi.org/10.5281/zenodo.25275441 and https://doi.org/10.5281/zenodo.25275796).
