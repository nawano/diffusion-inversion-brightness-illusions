"""
simultaneous_contrast.py
------------------------
Generate simultaneous brightness contrast (SBC) stimuli.

Structure
---------
The image is split into a LEFT and a RIGHT half of equal width (size / 2),
one dark and one light.  A square grey test patch (luminance 128) of side
``patch_size_px`` (a) is centred in each half:

  +------------+------------+
  |            |            |
  |    ####    |    ####    |   ## = grey patch (128), side a, centred in
  |    ####    |    ####    |        its half at (size/4, size/2) and
  |            |            |        (3 size/4, size/2)
  +------------+------------+
   dark half     light half        (direction "fwd")

The patch on the DARK half appears LIGHTER and the patch on the LIGHT half
appears DARKER (Heinemann, 1955).  The layout corresponds to the SBC
stimulus of Blakeslee & McCourt (1999) and to SBC-small / SBC-large of the
RHS2007 stimulus set (Robinson, Hammon & de Sa, 2007).

Fixed and varied parameters
---------------------------
Only the patch side a varies between conditions (log-spaced in pixels).
The inducing field (each half, size/2 wide and size tall), the patch
position (centre of each half, independent of a) and the luminance
convention are FIXED per resolution, so the distance from the patch centre
to the half boundary, D = size/4, is the same for every a.  The contrast
ratio is the secondary factor (same three levels as the other illusions).
The ratio a / (size/2) runs from 0.016 to 0.5 at 512 px and from 0.06 to
0.5 at 64 px.

Limits on a
-----------
``patch_size_px`` must satisfy max(size // 128, 2) <= a <= size // 4
(the upper limit keeps the patch within the central half of its field, i.e.
at least a/2 of inducing field between the patch and the half boundary on
either side).  After the diagonal shift, at least ``_MIN_EDGE_CONTEXT_PX``
columns of inducing field must remain between the right patch and the
image edge and rows between the patches and the bottom edge (the image
edge is NOT an inducing edge -- the field is uniform up to it -- so only a
positive margin is required; the meaningful context, the distance to the
half boundary, does not depend on the shift).

Polarity
--------
Under the luminance convention below, the increment on the dark half and
the decrement on the light half are equal to within one grey level
(dark = 128 - k, light = 255 - dark = 128 + k - 1).  Both patches are
recorded separately (``targets`` labels ``on_dark_surround`` /
``on_light_surround``).

shift_px
--------
Positive values translate the whole pattern (half boundary AND patches) by
shift_px pixels to the right AND down (diagonal shift, as in the other
illusions).  The distance from each patch centre to the half boundary is
unchanged; the right patch loses shift_px columns of field before the
image edge and the left patch gains them (both patches lose shift_px rows
at the bottom and gain them at the top).  The vacated left columns / top
rows take the luminance of the adjacent half.

direction
---------
"fwd": the LEFT half is dark (its patch appears lighter) and the RIGHT half
is light.  "mir": the left-right mirrored layout, generated directly.  At
shift 0 ``mir`` is the exact left-right flip of ``fwd``, i.e. mirror
placement and polarity reversal coincide.

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_dark  = round((1 - contrast_ratio) * 128)   -> dark half
    lum_light = 255 - lum_dark                       -> light half
    patch     = 128
    Pixel values are treated as luminance (no gamma correction).

Metadata (JSON)
---------------
  illusion, resolution
  parameters : patch_size_px (a), half_width_px, patch_to_half_width_ratio,
               patch_centre_to_boundary_px (D), patch_to_boundary_px
               (edge-to-boundary gap, (half - a)/2), patch_to_edge_px
               {left, right, top, bottom} (after shifting), shift_px
               (diagonal), shift_axes, direction, contrast_ratio, lum_dark,
               lum_light, patch_lum (128), increment_px (128 - lum_dark),
               decrement_px (lum_light - 128), field_mean_lum
  halves     : two entries {polarity, lum, x0, x1} (x1 exclusive) after
               shifting
  targets    : two entries with label "on_dark_surround" (appears lighter)
               and "on_light_surround" (appears darker), region
               [x0, y0, x1, y1] (x1/y1 exclusive), centre, side,
               surround_polarity, surround_lum, appears
  control_windows : same-size windows in the same half and columns as each
               patch, above ("above") and below ("below") it, separated
               from the patch by a/2 rows; entries that would leave the
               image are omitted
  patch_rows : [y0, y1 - 1] (inclusive)
  expected   : dark_surround_patch_minus_light_surround_patch_sign = +1,
               per_patch_sign, statement, human_reference (list of
               references)
"""

from __future__ import annotations

import numpy as np


PATCH_LUM = 128
FIELD_MEAN_LUM = 127.5

# Minimum number of inducing-field pixels between a patch and the image edge
# after shifting (the image edge is not an inducing edge; see docstring).
_MIN_EDGE_CONTEXT_PX = 2

def generate_simultaneous_contrast(
    size: int = 512,
    patch_size_px: int = 32,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    direction: str = "fwd",
) -> tuple[np.ndarray, dict]:
    """
    Generate a simultaneous brightness contrast stimulus.

    Args:
        size:            Edge length of the square image in pixels (even).
        patch_size_px:   Side of the square test patches in pixels (a).
                         Must satisfy max(size // 128, 2) <= a <= size // 4.
        contrast_ratio:  Luminance range of the two halves as a fraction of
                         the full range, in (0, 1]; see docstring.
        shift_px:        Diagonal shift (right and down) of the whole
                         pattern in pixels (>= 0).
        direction:       "fwd" (left half dark) or "mir" (left half light).

    Returns:
        image:    RGB numpy array of shape (size, size, 3), dtype uint8.
        metadata: Dictionary with parameters, halves, target regions,
                  control windows and the expected direction.

    Raises:
        ValueError: if the patch side is outside its limits, the size is
                    odd, or the shift leaves too little field before the
                    image edge.
    """
    a = patch_size_px

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if size < 8 or size % 2 != 0:
        raise ValueError(f"size must be an even integer >= 8, got {size}")
    a_min = max(size // 128, 2)
    a_max = size // 4
    if not (a_min <= a <= a_max):
        raise ValueError(
            f"patch_size_px must satisfy {a_min} <= a <= {a_max} for "
            f"size={size}, got {a}"
        )
    if a % 2 != 0:
        raise ValueError(f"patch_size_px must be even (centred patch), got {a}")
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if direction not in ("fwd", "mir"):
        raise ValueError(f"direction must be 'fwd' or 'mir', got {direction!r}")
    if shift_px < 0:
        raise ValueError(f"shift_px must be >= 0, got {shift_px}")

    half = size // 2
    D = size // 4                      # patch centre to half boundary
    gap_boundary = (half - a) // 2     # patch edge to half boundary
    s = shift_px

    right_edge_ctx = gap_boundary - s          # right patch to right image edge
    bottom_ctx = (size - a) // 2 - s           # patches to bottom image edge
    if right_edge_ctx < _MIN_EDGE_CONTEXT_PX or bottom_ctx < _MIN_EDGE_CONTEXT_PX:
        raise ValueError(
            f"shift_px={s} leaves fewer than {_MIN_EDGE_CONTEXT_PX} px of field "
            f"between a patch and the image edge (right={right_edge_ctx}, "
            f"bottom={bottom_ctx}) for patch_size_px={a}, size={size}"
        )

    # ------------------------------------------------------------------
    # Luminance parameters
    # ------------------------------------------------------------------
    lum_dark = int(round((1.0 - contrast_ratio) * 128))
    lum_light = 255 - lum_dark
    left_lum, right_lum = (lum_dark, lum_light) if direction == "fwd" else (lum_light, lum_dark)
    left_pol, right_pol = ("dark", "light") if direction == "fwd" else ("light", "dark")

    # ------------------------------------------------------------------
    # Image
    # ------------------------------------------------------------------
    boundary = half + s
    img = np.empty((size, size), dtype=np.uint8)
    img[:, :boundary] = left_lum
    img[:, boundary:] = right_lum

    cy = half + s
    y0, y1 = cy - a // 2, cy + a // 2
    centres = [(D + s, "left"), (3 * D + s, "right")]
    targets = []
    for cx, side in centres:
        x0, x1 = cx - a // 2, cx + a // 2
        img[y0:y1, x0:x1] = PATCH_LUM
        pol = left_pol if side == "left" else right_pol
        targets.append(
            {
                "label": f"on_{pol}_surround",
                "region": [x0, y0, x1, y1],
                "centre": [cx, cy],
                "side": side,
                "surround_polarity": pol,
                "surround_lum": lum_dark if pol == "dark" else lum_light,
                "appears": "lighter" if pol == "dark" else "darker",
            }
        )
    # Order targets so that on_dark_surround comes first (as in the other
    # illusions the first target is the one that appears lighter).
    targets.sort(key=lambda t: 0 if t["surround_polarity"] == "dark" else 1)

    image = np.stack([img, img, img], axis=-1)

    # ------------------------------------------------------------------
    # Control windows (same half, same columns, above and below the patch)
    # ------------------------------------------------------------------
    ctrl_gap = a // 2
    control_windows = []
    for tgt in targets:
        x0, ty0, x1, ty1 = tgt["region"]
        for kind, wy0 in (("above", ty0 - ctrl_gap - a), ("below", ty1 + ctrl_gap)):
            wy1 = wy0 + a
            if wy0 < 0 or wy1 > size:
                continue
            control_windows.append(
                {
                    "for_target": tgt["label"],
                    "kind": kind,
                    "surround_polarity": tgt["surround_polarity"],
                    "gap_px": ctrl_gap,
                    "region": [x0, wy0, x1, wy1],
                }
            )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    metadata = {
        "illusion": "simultaneous_contrast",
        "resolution": size,
        "parameters": {
            "patch_size_px": a,
            "half_width_px": half,
            "patch_to_half_width_ratio": a / half,
            "patch_centre_to_boundary_px": D,
            "patch_to_boundary_px": gap_boundary,
            "patch_to_edge_px": {
                "left": gap_boundary + s,
                "right": right_edge_ctx,
                "top": (size - a) // 2 + s,
                "bottom": bottom_ctx,
            },
            "shift_px": s,
            "shift_axes": "diagonal (right and down)",
            "direction": direction,
            "contrast_ratio": contrast_ratio,
            "lum_dark": lum_dark,
            "lum_light": lum_light,
            "patch_lum": PATCH_LUM,
            "increment_px": PATCH_LUM - lum_dark,
            "decrement_px": lum_light - PATCH_LUM,
            "field_mean_lum": FIELD_MEAN_LUM,
        },
        "halves": [
            {"polarity": left_pol, "lum": left_lum, "x0": 0, "x1": boundary},
            {"polarity": right_pol, "lum": right_lum, "x0": boundary, "x1": size},
        ],
        "targets": targets,
        "control_windows": control_windows,
        "patch_rows": [y0, y1 - 1],
        "expected": {
            "dark_surround_patch_minus_light_surround_patch_sign": 1,
            "per_patch_sign": {"on_dark_surround": 1, "on_light_surround": -1},
            "statement": (
                "The patch on the dark half appears lighter and the patch on "
                "the light half appears darker (simultaneous brightness "
                "contrast; Heinemann 1955; Blakeslee & McCourt 1999)."
            ),
            "human_reference": [
                "Heinemann (1955) J. Exp. Psychol. 50, 89-96",
                "Blakeslee & McCourt (1999) Vision Res. 39, 4361-4377",
            ],
        },
    }

    return image, metadata
