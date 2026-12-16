"""
utils.py
--------
Shared utilities for saving illusion images and their metadata.
"""

import json
import os

import numpy as np
from PIL import Image


def save_illusion(
    image: np.ndarray,
    metadata: dict,
    output_dir: str,
    filename: str,
) -> None:
    """
    Save an illusion image as PNG and its metadata as JSON.

    The JSON file shares the same base filename as the image and is saved
    in the same directory.

    Args:
        image:      RGB numpy array of shape (H, W, 3), dtype uint8.
        metadata:   Dictionary containing parameters and target regions.
        output_dir: Directory in which to save files (created if absent).
        filename:   Base filename without extension.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- image ---
    img_path = os.path.join(output_dir, f"{filename}.png")
    Image.fromarray(image, mode="RGB").save(img_path)

    # --- metadata ---
    json_path = os.path.join(output_dir, f"{filename}.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"Saved: {img_path}")
