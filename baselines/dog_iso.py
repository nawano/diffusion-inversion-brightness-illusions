"""Isotropic single-scale DoG and equal-weight multiscale sum.

Conventions
  * Each Gaussian is normalised to unit sum, so a DoG has zero DC response.
  * Output sign: centre positive -> brighter regions give positive output,
    the same convention as the diffusion-model delta (L_t - L_0).
  * Surround/centre sigma ratio defaults to 2 (multyscale / RHS2007).
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from . import padding

SIGMA_GRID = (1, 2, 4, 8, 16, 32, 64)


def dog_iso(image: np.ndarray, sigma_c: float, sigma_s: float | None = None,
            ratio: float = 2.0, pad_mode: str = "mirror", pad_frac: float = 0.25) -> np.ndarray:
    if sigma_s is None:
        sigma_s = ratio * sigma_c
    padded, pads = padding.pad(image, pad_mode, pad_frac)
    out = gaussian_filter(padded, sigma_c, mode="nearest") - gaussian_filter(padded, sigma_s, mode="nearest")
    return padding.crop(out, pads, image.shape)


def dog_multiscale(image: np.ndarray, sigmas=SIGMA_GRID, ratio: float = 2.0,
                   pad_mode: str = "mirror", pad_frac: float = 0.25) -> np.ndarray:
    """Equal-weight sum of isotropic DoGs over ``sigmas`` (centre sigma, px)."""
    padded, pads = padding.pad(image, pad_mode, pad_frac)
    out = np.zeros_like(padded)
    for s in sigmas:
        out += gaussian_filter(padded, s, mode="nearest") - gaussian_filter(padded, ratio * s, mode="nearest")
    return padding.crop(out, pads, image.shape)
