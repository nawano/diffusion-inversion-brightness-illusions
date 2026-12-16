"""Image-border handling shared by the baseline models.

The image is reflect-padded ("mirror") by ``frac`` of its size on every side
before filtering, and the output is cropped back to the image.
"""
from __future__ import annotations
import numpy as np


def pad(image: np.ndarray, mode: str, frac: float = 0.25) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad ``image`` (H, W) and return (padded, (pad_h, pad_w))."""
    h, w = image.shape
    ph, pw = int(round(h * frac)), int(round(w * frac))
    if mode != "mirror":
        raise ValueError(f"unknown pad mode {mode!r}")
    out = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")
    return out, (ph, pw)


def crop(padded: np.ndarray, pads: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    ph, pw = pads
    h, w = shape
    return padded[ph:ph + h, pw:pw + w]
