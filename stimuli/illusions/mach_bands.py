"""
mach_bands.py
-------------
Generate Mach bands stimuli.

Structure (direction = "dark_to_light", the default)
----------------------------------------------------
The image consists of three vertical bands spanning the full height:

  uniform_dark  |  linear ramp  |  uniform_light
  (lum_min)     |  min -> max   |  (lum_max)

The two uniform plateaus are physically constant, yet two illusory bands are
seen next to the ramp (Mach, 1865; Ratliff, 1965):

  DARK   Mach band : on the DARK plateau, just outside the dark/ramp knee
  BRIGHT Mach band : on the LIGHT plateau, just outside the ramp/light knee

The band at the lower knee of the ramp is dark and the band at the upper
knee is bright.  A centre-surround (DoG) filter gives the same signs: the
luminance profile is convex at the lower knee and concave at the upper knee.

direction = "light_to_dark"
---------------------------
The mirrored stimulus is *generated* (not flipped): the light plateau is
on the left, the ramp descends, and the dark plateau is on the right.  All
metadata coordinates are computed directly for this layout, so the
dark/bright labels are correct by construction.

Ramp definition
---------------
    ramp_width_px = w  (w >= 0)
    ramp_start    = (size - w) // 2 + shift_px    # first ramp pixel
    ramp_end      = ramp_start + w                # one past last ramp pixel

    For pixel x in [ramp_start, ramp_end):
        t   = (x - ramp_start + 0.5) / w          # strictly inside (0, 1)
        lum = rint(lum_left + t * (lum_right - lum_left))

    Before rounding, the w ramp values are equally spaced between the two
    plateau values.  w = 0 is a pure step edge (no intermediate pixel);
    w = 1 is a step with a single mid-grey pixel.  When adjacent ramp values
    differ by less than one grey level, rounding can make the first and last
    ramp pixels equal to the plateau values; in the stimulus set this happens
    only at contrast 0.50 with w = 128 px (values 64 and 191).

shift_px
--------
Translates the whole ramp horizontally (positive values to the right).  The
main set uses shifts of 0, 3 and 5 px as replicates of each condition; the
shift series use shifts in 1-px steps to show whether a response moves with
the stimulus or stays at a position fixed in the image (generate_all.py).

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_min = round((1 - contrast_ratio) * 128)
    lum_max = 255 - lum_min
Pixel values are treated as luminance (no gamma correction).

Metadata (JSON)
---------------
  illusion, resolution
  parameters : ramp_width_px, contrast_ratio, shift_px, direction,
               lum_min, lum_max, ramp_start_x, ramp_end_x
  regions    : {uniform_dark, ramp, uniform_light} -> [x1, y1, x2, y2]
               (x2, y2 exclusive).  Names refer to luminance, not position:
               for direction="light_to_dark", uniform_dark is on the right.
  knees      : dark  -> {x, plateau_side}   boundary dark plateau / ramp
               bright-> {x, plateau_side}   boundary ramp / light plateau
               ``x`` is the index of the first pixel *after* the boundary
               (i.e. the boundary lies between x-1 and x).
               ``plateau_side`` is "left" or "right": on which side of x the
               relevant plateau lies.
  expected   : sign of the change predicted by the illusion on the plateau
               next to each knee:
                 dark_band  : sign -1 (plateau gets darker)
                 bright_band: sign +1 (plateau gets brighter)
"""

from __future__ import annotations

import numpy as np


# Minimum plateau width that must remain on each side after shifting.
# Expressed as a fraction of image size.
_MIN_PLATEAU_FRACTION = 0.25


def generate_mach_bands(
    size: int = 512,
    ramp_width_px: int = 16,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    direction: str = "dark_to_light",
) -> tuple[np.ndarray, dict]:
    """
    Generate a Mach bands stimulus.

    Args:
        size:           Edge length of the square image in pixels.
        ramp_width_px:  Width of the linear ramp in pixels (>= 0).
                        0 = pure step edge.  Must not exceed size // 4.
        contrast_ratio: Luminance range as a fraction of 0-255, symmetric
                        around mid-grey 128 (0 < contrast_ratio <= 1).
        shift_px:       Horizontal translation of the ramp (may be negative).
        direction:      "dark_to_light" (dark plateau on the left) or
                        "light_to_dark" (light plateau on the left).

    Returns:
        image:    RGB uint8 array of shape (size, size, 3).
        metadata: Dictionary with parameters, regions, knees and expected
                  signs.

    Raises:
        ValueError: For invalid parameter combinations.
    """
    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    if not isinstance(ramp_width_px, (int, np.integer)) or ramp_width_px < 0:
        raise ValueError(f"ramp_width_px must be a non-negative int, got {ramp_width_px!r}")
    if ramp_width_px > size // 4:
        raise ValueError(
            f"ramp_width_px={ramp_width_px} exceeds size//4={size // 4}; "
            "plateaus would be too narrow"
        )
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if direction not in ("dark_to_light", "light_to_dark"):
        raise ValueError(f"direction must be 'dark_to_light' or 'light_to_dark', got {direction!r}")

    # ------------------------------------------------------------------
    # Luminance range
    # ------------------------------------------------------------------
    lum_min = int(round((1.0 - contrast_ratio) * 128))
    lum_max = 255 - lum_min

    # ------------------------------------------------------------------
    # Ramp geometry
    # ------------------------------------------------------------------
    w = int(ramp_width_px)
    ramp_start = (size - w) // 2 + int(shift_px)
    ramp_end = ramp_start + w

    min_plateau = int(round(size * _MIN_PLATEAU_FRACTION))
    if ramp_start < min_plateau or (size - ramp_end) < min_plateau:
        raise ValueError(
            f"shift_px={shift_px} leaves a plateau narrower than {min_plateau} px "
            f"(ramp [{ramp_start}, {ramp_end}) in size {size})"
        )

    if direction == "dark_to_light":
        lum_left, lum_right = lum_min, lum_max
    else:
        lum_left, lum_right = lum_max, lum_min

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[:, :ramp_start, :] = lum_left
    img[:, ramp_end:, :] = lum_right

    if w > 0:
        # w equally spaced values between the plateaus, rounded (see docstring).
        t = (np.arange(w, dtype=np.float64) + 0.5) / w
        ramp_vals = np.rint(lum_left + t * (lum_right - lum_left)).astype(np.uint8)
        img[:, ramp_start:ramp_end, :] = ramp_vals[None, :, None]

    # ------------------------------------------------------------------
    # Knees and plateaus (labels follow luminance, not position)
    # ------------------------------------------------------------------
    # The boundary at x=ramp_start lies between pixels ramp_start-1 and
    # ramp_start; the boundary at x=ramp_end lies between ramp_end-1 and
    # ramp_end.  Each knee records the first pixel after its boundary and
    # on which side of that boundary the relevant plateau lies.
    if direction == "dark_to_light":
        dark_plateau = [0, 0, ramp_start, size]
        light_plateau = [ramp_end, 0, size, size]
        dark_knee = {"x": ramp_start, "plateau_side": "left"}
        bright_knee = {"x": ramp_end, "plateau_side": "right"}
    else:
        light_plateau = [0, 0, ramp_start, size]
        dark_plateau = [ramp_end, 0, size, size]
        bright_knee = {"x": ramp_start, "plateau_side": "left"}
        dark_knee = {"x": ramp_end, "plateau_side": "right"}

    ramp_region = [ramp_start, 0, ramp_end, size]   # empty when w == 0

    metadata = {
        "illusion": "mach_bands",
        "resolution": size,
        "parameters": {
            "ramp_width_px": w,
            "contrast_ratio": contrast_ratio,
            "shift_px": int(shift_px),
            "direction": direction,
            "lum_min": lum_min,
            "lum_max": lum_max,
            "ramp_start_x": ramp_start,
            "ramp_end_x": ramp_end,
        },
        # Pixel bounding boxes [x1, y1, x2, y2], x2/y2 exclusive.
        "regions": {
            "uniform_dark": dark_plateau,
            "ramp": ramp_region,
            "uniform_light": light_plateau,
        },
        "knees": {
            "dark": dark_knee,
            "bright": bright_knee,
        },
        # Expected sign of the change on the plateau next to each knee.
        "expected": {
            "dark_band": {
                "sign": -1,
                "measure_on": "uniform_dark",
                "adjacent_to_knee": "dark",
                "description": "dark plateau next to the dark/ramp knee looks darker",
            },
            "bright_band": {
                "sign": +1,
                "measure_on": "uniform_light",
                "adjacent_to_knee": "bright",
                "description": "light plateau next to the ramp/light knee looks brighter",
            },
        },
    }

    return img, metadata
