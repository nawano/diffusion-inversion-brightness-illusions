"""
chevreul.py
-----------
Generate Chevreul illusion stimuli.

Structure (direction = "dark_to_light", the default)
----------------------------------------------------
The image consists of n_steps vertical bands of uniform luminance spanning
the full height, arranged as a staircase from darkest (left) to brightest
(right):

  step 0 | step 1 | step 2 | step 3 | step 4        (n_steps = 5)
  (end)  |      interior steps, width w each       | (end)

The (n_steps - 2) interior steps all have the same width ``step_width_px``
and are centred in the image (plus ``shift_px``).  The two end steps extend
from the interior block to the image edges, so their width is whatever is
left over; it is always >= step_width_px by construction.  Only the interior
steps are measurement targets (each has a darker neighbour on one side and a
brighter neighbour on the other); the end steps provide the context.

The number of steps is fixed (n_steps = 5 in the stimulus set), so the
interior step width and the luminance range can be varied independently.

Perceptual effect (Chevreul, 1839; Geier & Hudak, 2011, Fig. 1)
---------------------------------------------------------------
Each physically uniform step looks inhomogeneous: its side adjoining the
BRIGHTER neighbour looks darker, its side adjoining the DARKER neighbour
looks brighter.  For an ascending staircase (dark_to_light) the perceived
brightness therefore *decreases* from left to right within every interior
step.  A centre-surround (DoG) filter predicts the same sign.

The illusion is a gradient across the whole step (Peromaa & Laurinen, 2004),
not a narrow band next to the edge.  The metadata therefore record the
expected sign of the change across each interior step rather than a band
position.

direction = "light_to_dark"
---------------------------
The mirrored stimulus is *generated* (not flipped): the brightest step
is on the left and the staircase descends.  Step indices in the metadata
always count from left to right; luminance-based labels ("darker_side")
are computed for the actual layout.

shift_px
--------
Translates the whole staircase horizontally (positive values to the right),
as in mach_bands.py.

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_min = round((1 - contrast_ratio) * 128)
    lum_max = 255 - lum_min
    step luminances are linearly spaced between lum_min and lum_max
    (n_steps values, rounded to integers).  Pixel values are treated as
    luminance (no gamma correction).  With n_steps = 5, the centre step is
    128 and the per-step difference is about 32 / 48 / 64 for
    contrast_ratio 0.50 / 0.75 / 1.00.

Metadata (JSON)
---------------
  illusion, resolution
  parameters : n_steps, step_width_px, contrast_ratio, shift_px, direction,
               lum_min, lum_max, step_luminances (left to right),
               interior_x_start, interior_x_end  (x_end exclusive)
  steps      : list (left to right) of
               {index, luminance, region [x1, y1, x2, y2] (x2, y2 exclusive),
                width_px, is_interior}
  interior_step_indices : indices of the measurement targets
  boundaries : list of {x, darker_side ("left" | "right")} for each boundary
               (x is the first pixel of the right-hand step)
  expected   : within_step_sign  -- sign of
                 (change at the step's right edge) - (change at its left edge)
               on each interior step.  -1 for dark_to_light, +1 for
               light_to_dark.  Equivalent, direction-free statement: the side
               adjoining the brighter neighbour gets darker, the side
               adjoining the darker neighbour gets brighter.
               measure_on, description
"""

from __future__ import annotations

import numpy as np


# Each end step must be at least this many step widths wide after shifting.
_MIN_END_STEP_WIDTHS = 1.0


def generate_chevreul(
    size: int = 512,
    step_width_px: int = 32,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    direction: str = "dark_to_light",
    n_steps: int = 5,
) -> tuple[np.ndarray, dict]:
    """
    Generate a Chevreul illusion stimulus.

    Args:
        size:           Edge length of the square image in pixels.
        step_width_px:  Width of each interior step in pixels (>= 1).
        contrast_ratio: Luminance range as a fraction of 0-255, symmetric
                        around mid-grey 128 (0 < contrast_ratio <= 1).
        shift_px:       Horizontal translation of the staircase (may be
                        negative).
        direction:      "dark_to_light" (darkest step on the left, ascending)
                        or "light_to_dark" (brightest step on the left).
        n_steps:        Total number of steps including the two end steps.
                        Must be odd and >= 3 so that the centre step has
                        luminance 128 and sits at the image centre.

    Returns:
        image:    RGB uint8 array of shape (size, size, 3).
        metadata: Dictionary with parameters, step regions, boundaries and
                  the expected sign.

    Raises:
        ValueError: For invalid parameter combinations.
    """
    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    if n_steps < 3 or n_steps % 2 == 0:
        raise ValueError(f"n_steps must be odd and >= 3, got {n_steps}")
    if not isinstance(step_width_px, (int, np.integer)) or step_width_px < 1:
        raise ValueError(f"step_width_px must be a positive int, got {step_width_px!r}")
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if direction not in ("dark_to_light", "light_to_dark"):
        raise ValueError(f"direction must be 'dark_to_light' or 'light_to_dark', got {direction!r}")

    w = int(step_width_px)
    n_interior = n_steps - 2

    # ------------------------------------------------------------------
    # Geometry: interior block centred, end steps fill the remainder
    # ------------------------------------------------------------------
    interior_w = n_interior * w
    x_int0 = (size - interior_w) // 2 + int(shift_px)
    x_int1 = x_int0 + interior_w

    min_end = int(round(_MIN_END_STEP_WIDTHS * w))
    if x_int0 < min_end or (size - x_int1) < min_end:
        raise ValueError(
            f"step_width_px={w}, shift_px={shift_px}, n_steps={n_steps} leaves an "
            f"end step narrower than {min_end} px in size {size} "
            f"(interior block [{x_int0}, {x_int1}))"
        )

    # Step edges, left to right: [0, x_int0, x_int0 + w, ..., x_int1, size]
    edges = [0] + [x_int0 + i * w for i in range(n_interior + 1)] + [size]

    # ------------------------------------------------------------------
    # Luminances (left to right)
    # ------------------------------------------------------------------
    lum_min = int(round((1.0 - contrast_ratio) * 128))
    lum_max = 255 - lum_min
    ascending = [
        int(round(lum_min + i * (lum_max - lum_min) / (n_steps - 1)))
        for i in range(n_steps)
    ]
    step_lums = ascending if direction == "dark_to_light" else ascending[::-1]

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------
    img = np.empty((size, size, 3), dtype=np.uint8)
    steps: list[dict] = []
    for i in range(n_steps):
        x1, x2 = edges[i], edges[i + 1]
        img[:, x1:x2, :] = step_lums[i]
        steps.append({
            "index": i,
            "luminance": step_lums[i],
            "region": [x1, 0, x2, size],
            "width_px": x2 - x1,
            "is_interior": 0 < i < n_steps - 1,
        })

    # ------------------------------------------------------------------
    # Boundaries
    # ------------------------------------------------------------------
    # Boundary k lies between step k and step k+1; x is the first pixel of
    # step k+1.  darker_side tells which side holds the darker step.
    boundaries = []
    for k in range(n_steps - 1):
        darker = "left" if step_lums[k] < step_lums[k + 1] else "right"
        boundaries.append({"x": edges[k + 1], "darker_side": darker})

    within_step_sign = -1 if direction == "dark_to_light" else +1

    metadata = {
        "illusion": "chevreul",
        "resolution": size,
        "parameters": {
            "n_steps": n_steps,
            "step_width_px": w,
            "contrast_ratio": contrast_ratio,
            "shift_px": int(shift_px),
            "direction": direction,
            "lum_min": lum_min,
            "lum_max": lum_max,
            "step_luminances": step_lums,
            "interior_x_start": x_int0,
            "interior_x_end": x_int1,
        },
        "steps": steps,
        "interior_step_indices": list(range(1, n_steps - 1)),
        "boundaries": boundaries,
        # Expected sign of (change at the right edge - change at the left
        # edge) within each interior step.
        "expected": {
            "within_step_sign": within_step_sign,
            "measure_on": "interior_steps",
            "description": (
                "within each interior step the side adjoining the brighter "
                "neighbour becomes darker and the side adjoining the darker "
                "neighbour becomes brighter; sign refers to right edge minus "
                "left edge"
            ),
        },
    }

    return img, metadata
