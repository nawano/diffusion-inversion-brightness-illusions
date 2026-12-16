"""64 px stimuli: nearest-neighbour x8 up to 512 px for filtering, 8x8 block
mean back to 64 px afterwards."""
from __future__ import annotations
import numpy as np

FACTOR = 8


def upsample_nearest(image: np.ndarray, factor: int = FACTOR) -> np.ndarray:
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def block_mean(image: np.ndarray, factor: int = FACTOR) -> np.ndarray:
    h, w = image.shape
    return image.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
