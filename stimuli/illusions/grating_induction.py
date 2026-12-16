"""
grating_induction.py
--------------------
Generate grating induction (GI) stimuli (McCourt, 1982).

Terminology
-----------
"Grating Induction" is the formal term from McCourt (1982), referring to the
process by which the inducing gratings cause an illusory modulation in the
test field.  "Induced Grating" refers to the resulting percept.  This module
uses "Grating Induction" (GI) as the canonical name throughout.

Structure
---------
Three horizontal bands spanning the full image width:

  +----------------------------+
  |  top inducer               |  vertical sinusoidal grating (varies in x)
  +----------------------------+
  |  test band (uniform grey)  |  physically uniform, illusory grating seen
  +----------------------------+
  |  bottom inducer            |  same grating, same phase as top
  +----------------------------+

Both inducers are the same row repeated:

    lum(x) = 127.5 + sign * amplitude * sin(2 pi (x - shift_px) / period_px)

with sign = +1 for direction "rising" and -1 for "falling".  The row is
rounded to uint8 (floor(v + 0.5)); its values span exactly lum_min..lum_max,
and its mean differs from 127.5 by at most 1/period_px grey levels.
The test band is uniform at 128, the value of the test regions of the other
illusions; it differs from the inducer mean 127.5 of the formula by half a
grey level.

Because ``size`` must be an integer multiple of ``period_px`` the grating
closes at the image edges, so a horizontal shift is equivalent to a phase
shift (wrap-around).  The "mirror" stimulus (direction "falling") is
generated from the formula with sign = -1, which is what a left-right
reversal of a full-cycle sinusoid amounts to (light and dark bars swap).

Fixed and varied parameters
---------------------------
The test-band height ``test_height_px`` is FIXED per resolution by the caller
(32 at 512 px, 4 at 64 px).  Only the inducer period varies between
conditions.  The inducing-field height is whatever remains,
(size - test_height_px) / 2 per side, and is therefore also constant across
periods (it changes only with the shift).

Human grating induction depends on the product of the inducing spatial
frequency and the test-field height, i.e. the number of inducing cycles per
test-field height, and weakens as this product grows (Foley & McCourt, 1985;
Blakeslee & McCourt, 2011):

    cycles_per_test_height = test_height_px / period_px

The 512 px levels (periods 16..512 px) give products 2..0.0625; the 64 px
levels (periods 8..64 px with a 4 px band) give 0.5..0.0625, the same
products as periods 64..512 px at 512 px.

shift_px
--------
Positive values translate the whole pattern by shift_px pixels to the right
AND down (diagonal shift, as in hermann_grid.py): the grating phase moves
along x and the band edges move along y, relative to a grid fixed in the
image (for example the 8 x 8 px cells of the latent-space models).

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_min   = round((1 - contrast_ratio) * 128)
    lum_max   = 255 - lum_min
    amplitude = (lum_max - lum_min) / 2
    Pixel values are treated as luminance (no gamma correction).

Metadata (JSON)
---------------
  illusion, resolution
  parameters : period_px, n_cycles, cycles_per_test_height, test_height_px,
               inducer_height_px {top, bottom}, inducer_to_test_ratio,
               inducer_to_period_ratio, shift_px (diagonal), shift_axes,
               direction, contrast_ratio, lum_min, lum_max,
               inducer_mean_lum (127.5), amplitude, test_lum (128)
  grating    : formula, sign, phase_at_x0 (radians), peak_columns_x,
               trough_columns_x  -- columns of the light / dark inducer bars
  regions    : top_inducer, test, bottom_inducer  [x0, y0, x1, y1]
               (x1, y1 exclusive)
  test_rows  : [y0, y1 - 1] of the test band (inclusive)
  expected   : test_vs_inducer_phase = "antiphase"
               sign = -1  (test-band luminance modulation correlates
                           negatively with the inducer luminance in the
                           same column: the band looks DARK above/below a
                           LIGHT bar and LIGHT above/below a DARK bar)
               statement, human_reference
"""

from __future__ import annotations

import numpy as np


# Smallest admissible period: below 8 px a sampled sinusoid has fewer than
# 4 samples per period and is no longer a grating.
_MIN_PERIOD_PX = 8

# Each inducing field must be at least this many test-band heights tall
# after shifting.
_MIN_INDUCER_TEST_RATIO = 1.0

INDUCER_MEAN_LUM = 127.5
TEST_LUM = 128


def generate_grating_induction(
    size: int = 512,
    period_px: int = 128,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    direction: str = "rising",
    test_height_px: int = 32,
) -> tuple[np.ndarray, dict]:
    """
    Generate a Grating Induction stimulus.

    Args:
        size:            Edge length of the square image in pixels.
        period_px:       Period of the inducing sinusoid in pixels (>= 8).
                         Must divide ``size`` so that the grating contains an
                         integer number of cycles.
        contrast_ratio:  Luminance range as a fraction of 0-255, symmetric
                         around mid-grey (0 < contrast_ratio <= 1).
        shift_px:        Diagonal translation of the pattern (right and
                         down; may be negative).
        direction:       "rising" (luminance increases to the right of the
                         unshifted x = 0: +sin) or "falling" (-sin; the
                         left-right mirrored placement, generated directly).
        test_height_px:  Height of the uniform test band in pixels (>= 1).
                         Fixed per resolution by the caller (32 at 512 px,
                         4 at 64 px).

    Returns:
        image:    RGB numpy array of shape (size, size, 3), dtype uint8.
        metadata: Dictionary with parameters, regions, expected sign and the
                  inducer bar positions.

    Raises:
        ValueError: For invalid parameter combinations (period too small,
                    period not dividing the image width, test band too tall
                    for the inducing fields to keep their minimum height).
    """
    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if period_px < _MIN_PERIOD_PX:
        raise ValueError(f"period_px must be >= {_MIN_PERIOD_PX}, got {period_px}")
    if size % period_px != 0:
        raise ValueError(
            f"period_px must divide size ({size}) so that the grating "
            f"contains an integer number of cycles, got {period_px}"
        )
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if direction not in ("rising", "falling"):
        raise ValueError(f"direction must be 'rising' or 'falling', got {direction!r}")
    if test_height_px < 1:
        raise ValueError(f"test_height_px must be >= 1, got {test_height_px}")

    # ------------------------------------------------------------------
    # Luminance parameters
    # ------------------------------------------------------------------
    lum_min = int(round((1.0 - contrast_ratio) * 128))
    lum_max = 255 - lum_min
    amplitude = (lum_max - lum_min) / 2.0
    sign = 1 if direction == "rising" else -1

    # ------------------------------------------------------------------
    # Layout (band centred, then shifted down by shift_px)
    # ------------------------------------------------------------------
    test_y0 = (size - test_height_px) // 2 + shift_px
    test_y1 = test_y0 + test_height_px
    top_h = test_y0
    bottom_h = size - test_y1
    min_h = int(np.ceil(_MIN_INDUCER_TEST_RATIO * test_height_px))
    if top_h < min_h or bottom_h < min_h:
        raise ValueError(
            f"inducing fields must be >= {min_h} px tall after shifting; "
            f"got top={top_h}, bottom={bottom_h} (size={size}, "
            f"test_height_px={test_height_px}, shift_px={shift_px})"
        )

    # ------------------------------------------------------------------
    # Inducer row: one sinusoid, integer cycles, shifted right by shift_px
    # ------------------------------------------------------------------
    x = np.arange(size, dtype=np.float64)
    phase = 2.0 * np.pi * (x - shift_px) / period_px
    row_f = INDUCER_MEAN_LUM + sign * amplitude * np.sin(phase)
    row = np.clip(np.floor(row_f + 0.5), 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------
    img = np.empty((size, size), dtype=np.uint8)
    img[:test_y0, :] = row[np.newaxis, :]
    img[test_y0:test_y1, :] = TEST_LUM
    img[test_y1:, :] = row[np.newaxis, :]
    image = np.repeat(img[:, :, np.newaxis], 3, axis=2)

    # ------------------------------------------------------------------
    # Bar positions (columns of the light and dark inducer bars)
    # ------------------------------------------------------------------
    quarter = period_px // 4
    n_cycles = size // period_px
    base = shift_px % period_px
    pos_cols = [(base + quarter + k * period_px) % size for k in range(n_cycles)]
    neg_cols = [(base + 3 * quarter + k * period_px) % size for k in range(n_cycles)]
    pos_cols.sort()
    neg_cols.sort()
    if sign > 0:
        peak_cols, trough_cols = pos_cols, neg_cols
    else:
        peak_cols, trough_cols = neg_cols, pos_cols

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    metadata = {
        "illusion": "grating_induction",
        "resolution": size,
        "parameters": {
            "period_px": period_px,
            "n_cycles": n_cycles,
            "cycles_per_test_height": test_height_px / period_px,
            "test_height_px": test_height_px,
            "inducer_height_px": {"top": top_h, "bottom": bottom_h},
            "inducer_to_test_ratio": min(top_h, bottom_h) / test_height_px,
            "inducer_to_period_ratio": min(top_h, bottom_h) / period_px,
            "shift_px": shift_px,
            "shift_axes": "diagonal (right and down)",
            "direction": direction,
            "contrast_ratio": contrast_ratio,
            "lum_min": lum_min,
            "lum_max": lum_max,
            "inducer_mean_lum": INDUCER_MEAN_LUM,
            "amplitude": amplitude,
            "test_lum": TEST_LUM,
        },
        "grating": {
            "formula": "127.5 + sign * amplitude * sin(2*pi*(x - shift_px)/period_px)",
            "sign": sign,
            "phase_at_x0": float((-2.0 * np.pi * shift_px / period_px) % (2.0 * np.pi)),
            "peak_columns_x": peak_cols,
            "trough_columns_x": trough_cols,
        },
        # [x0, y0, x1, y1], x1/y1 exclusive
        "regions": {
            "top_inducer": [0, 0, size, test_y0],
            "test": [0, test_y0, size, test_y1],
            "bottom_inducer": [0, test_y1, size, size],
        },
        "test_rows": [test_y0, test_y1 - 1],
        "expected": {
            "test_vs_inducer_phase": "antiphase",
            "sign": -1,
            "statement": (
                "Inside the test band the perceived luminance is modulated at "
                "the inducer period in counterphase: dark under/over the light "
                "bars (peak_columns_x), light under/over the dark bars "
                "(trough_columns_x)."
            ),
            "human_reference": [
                "McCourt (1982) Vision Res. 22, 119-134",
                "Foley & McCourt (1985) J. Opt. Soc. Am. A 2, 1220-1230",
                "Blakeslee & McCourt (2011) Vision Res. 51, 1872-1879",
            ],
        },
    }

    return image, metadata
