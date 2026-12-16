"""
white_illusion.py
-----------------
Generate White's illusion stimuli (White, 1979, 1981).

Structure
---------
Vertical square-wave stripes of width ``stripe_width_px`` (w) tile the whole
image (w must divide ``size``; the unshifted stripe boundaries lie at
multiples of w, i.e. on cell boundaries of the latent-space models
for w >= 8).  Two grey
test patches of width w and height ``patch_height_px`` (L) are placed on two
stripes of OPPOSITE polarity, symmetric about the vertical centre line:

  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  |  |  |##|  |  |##|  |  |   ## = grey patch (luminance 128), width w,
  |  |  |##|  |  |##|  |  |        height L, centred vertically
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
   ctx  ctx P   gap    P  ctx ctx

The patch on a DARK stripe (flanked by light stripes) appears LIGHTER, the
patch on a LIGHT stripe (flanked by dark stripes) appears DARKER -- the
direction opposite to simultaneous contrast (White, 1979, 1981; Blakeslee &
McCourt, 2004).

Patch placement
---------------
The two patches are centred on stripes at the same distance from the centre
line x = size / 2 (which is itself a stripe boundary).  Their centre-to-centre
distance is the largest ODD multiple of w that does not exceed size / 2, so
that the two stripes always have opposite polarity.  With this distance,
(2m + 1) w, there are 2m full stripes between the patches and m + 1 between
each patch and the image edge at shift 0 (512 px, w = 4 / 8 / 16 / 32 / 64:
62 / 30 / 14 / 6 / 2 stripes between the patches and 32 / 16 / 8 / 4 / 2
outside).  Widths that would leave the patches adjacent (w >= size / 4) or
leave fewer than one full stripe between a patch and the image edge after
shifting raise ``ValueError``.

Fixed and varied parameters
---------------------------
Only the stripe width w varies between conditions.  Because a White patch
sits on a single stripe, the patch WIDTH is necessarily equal to w; the
patch HEIGHT L (its extent along the stripe) is FIXED per resolution by the
caller (128 at 512 px, 16 at 64 px), as are the surrounding grating (the
whole image) and the luminance convention.  The two patches are recorded
separately (``targets`` labels ``on_dark_stripe`` / ``on_light_stripe``).

shift_px
--------
Positive values translate the whole pattern (stripes AND patches) by
shift_px pixels to the right AND down (diagonal shift, as in hermann_grid.py
and grating_induction.py).  Horizontally this is a phase shift of the
periodic stripe pattern (wrap-around): for 0 < shift_px mod w, a partial
stripe of width (shift_px mod w) appears at the left edge and one of the
remaining width at the right edge, both of the same polarity.  The patches move with their stripes (they must
stay on a single stripe).  Vertically the patch rows move relative to a
grid fixed in the image.

direction
---------
"fwd": the LEFT patch is on a DARK stripe (appears lighter) and the RIGHT
patch on a LIGHT stripe.  "mir": the left-right mirrored placement, generated
directly.  Because the layout is symmetric about x = size/2 and the number
of stripes is even, the mirrored placement is exactly the polarity-reversed
grating (at shift 0, ``mir`` equals the left-right flip of ``fwd``).

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_min = round((1 - contrast_ratio) * 128)   -> dark stripes
    lum_max = 255 - lum_min                        -> light stripes
    patch   = 128  (the stripe mean is 127.5)
    Pixel values are treated as luminance (no gamma correction).

Metadata (JSON)
---------------
  illusion, resolution
  parameters : stripe_width_px, n_stripes, patch_width_px (= w),
               patch_height_px, patch_height_to_width_ratio, shift_px
               (diagonal), shift_axes, direction, stripe_at_x0
               ("dark"/"light": polarity of the stripe segment containing
               column 0 after shifting), contrast_ratio, lum_min, lum_max,
               lum_dark_stripe, lum_light_stripe, patch_lum (128),
               stripe_mean_lum (127.5), patch_separation_px,
               n_stripes_between_patches, n_context_stripes {left, right}
               (full stripes between each patch and the image edge after
               shifting), edge_partial_stripe_widths_px {left, right},
               coaxial_context_px {top, bottom} (rows from the patch ends to
               the image edges)
  stripes    : list of [x0, x1, polarity] segments covering the image
               (x1 exclusive; the first/last may be partial after shifting)
  targets    : two entries with label "on_dark_stripe" (appears lighter) and
               "on_light_stripe" (appears darker), region [x0, y0, x1, y1]
               (x1/y1 exclusive), stripe_index, side ("left"/"right"),
               appears
  control_windows : same-size windows on same-polarity stripes carrying no
               patch, at the same rows: kind "outer" (nearest such stripe on
               the side away from the other patch) and "interior" (nearest
               such stripe between the patches)
  patch_rows : [y0, y1 - 1] (inclusive)
  expected   : dark_stripe_patch_minus_light_stripe_patch_sign = +1
               per_patch_sign {on_dark_stripe: +1, on_light_stripe: -1}
               statement, human_reference
"""

from __future__ import annotations

import numpy as np


PATCH_LUM = 128
STRIPE_MEAN_LUM = 127.5

# Each coaxial stripe segment beyond the patch ends must be at least this
# many patch heights long after shifting (context guarantee).
_MIN_COAXIAL_CONTEXT_RATIO = 1.0
# At least this many FULL stripes between each patch and the image edge
# after shifting.
_MIN_CONTEXT_STRIPES = 1


def _patch_stripe_indices(size: int, w: int) -> tuple[int, int, int]:
    """Return (left_index, right_index, m) for the two patch stripes.

    Stripe index k covers unshifted columns [k*w, (k+1)*w).  The centre line
    x = size/2 is the boundary between stripes n_half-1 and n_half where
    n_half = size / (2 w).  The patches sit on stripes n_half-1-m and
    n_half+m with m = (n_half - 1) // 2, i.e. separated by (2m+1) stripes'
    worth of width, the largest odd multiple of w not exceeding size/2.
    """
    n_half = size // (2 * w)
    m = (n_half - 1) // 2
    return n_half - 1 - m, n_half + m, m


def generate_white_illusion(
    size: int = 512,
    stripe_width_px: int = 16,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    direction: str = "fwd",
    patch_height_px: int = 128,
) -> tuple[np.ndarray, dict]:
    """
    Generate a White's illusion stimulus.

    Args:
        size:             Edge length of the square image in pixels.
        stripe_width_px:  Width of each stripe (= patch width) in pixels.
                          Must divide ``size`` (the pattern closes at the
                          edges, so a horizontal shift is a phase shift).
        contrast_ratio:   Luminance range as a fraction of 0-255, symmetric
                          around mid-grey (0 < contrast_ratio <= 1).
        shift_px:         Diagonal translation of the pattern (right and
                          down; 0 <= shift_px < stripe_width_px is the
                          natural range, larger values wrap).
        direction:        "fwd" (left patch on a dark stripe) or "mir" (the
                          left-right mirrored placement, generated directly).
        patch_height_px:  Height of the patches along the stripes (>= 1).
                          Fixed per resolution by the caller (128 at 512 px,
                          16 at 64 px).

    Returns:
        image:    RGB numpy array of shape (size, size, 3), dtype uint8.
        metadata: Dictionary with parameters, stripe segments, target and
                  control regions and the expected direction.

    Raises:
        ValueError: For invalid parameter combinations (width not dividing
                    the image, patches adjacent, too little context after
                    shifting, invalid contrast or direction).
    """
    w = stripe_width_px
    L = patch_height_px

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if w < 1:
        raise ValueError(f"stripe_width_px must be >= 1, got {w}")
    if size % w != 0:
        raise ValueError(
            f"stripe_width_px must divide size ({size}) so that the stripes "
            f"tile the image, got {w}"
        )
    if size % (2 * w) != 0:
        raise ValueError(
            f"size ({size}) must contain an even number of stripes of width {w}"
        )
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if direction not in ("fwd", "mir"):
        raise ValueError(f"direction must be 'fwd' or 'mir', got {direction!r}")
    if L < 1:
        raise ValueError(f"patch_height_px must be >= 1, got {L}")
    if shift_px < 0:
        raise ValueError(f"shift_px must be >= 0, got {shift_px}")

    n_stripes = size // w
    i_left, i_right, m = _patch_stripe_indices(size, w)
    if m < 1:
        raise ValueError(
            f"stripe_width_px={w} leaves no stripe between the two patches "
            f"(size={size}); use a width <= size // 8"
        )

    # ------------------------------------------------------------------
    # Luminance parameters
    # ------------------------------------------------------------------
    lum_min = int(round((1.0 - contrast_ratio) * 128))
    lum_max = 255 - lum_min

    # ------------------------------------------------------------------
    # Stripe polarity.  "fwd": the left patch stripe (index i_left) is dark;
    # every stripe with the same parity as i_left is dark.  "mir": the
    # opposite assignment (left patch stripe is light).
    # ------------------------------------------------------------------
    def is_dark(k: int) -> bool:
        same_parity = (k - i_left) % 2 == 0
        return same_parity if direction == "fwd" else not same_parity

    # ------------------------------------------------------------------
    # Canvas: shifted stripes (phase shift with wrap-around)
    # ------------------------------------------------------------------
    x = np.arange(size)
    k_of_x = np.floor_divide(x - shift_px, w)          # stripe index per column
    dark_col = np.array([is_dark(int(k)) for k in k_of_x])
    row = np.where(dark_col, lum_min, lum_max).astype(np.uint8)
    img = np.repeat(row[np.newaxis, :], size, axis=0)

    # ------------------------------------------------------------------
    # Patches (move with their stripes)
    # ------------------------------------------------------------------
    y0 = (size - L) // 2 + shift_px
    y1 = y0 + L
    top_ctx = y0
    bottom_ctx = size - y1
    min_ctx = int(np.ceil(_MIN_COAXIAL_CONTEXT_RATIO * L))
    if top_ctx < min_ctx or bottom_ctx < min_ctx:
        raise ValueError(
            f"coaxial context must be >= {min_ctx} px above and below the "
            f"patches after shifting; got top={top_ctx}, bottom={bottom_ctx}"
        )

    def stripe_x0(k: int) -> int:
        return k * w + shift_px

    targets = []
    for side, k in (("left", i_left), ("right", i_right)):
        x0 = stripe_x0(k)
        x1 = x0 + w
        if x1 > size:
            raise ValueError("patch would leave the image after shifting")
        img[y0:y1, x0:x1] = PATCH_LUM
        on_dark = is_dark(k)
        targets.append(
            {
                "label": "on_dark_stripe" if on_dark else "on_light_stripe",
                "side": side,
                "stripe_index": k,
                "stripe_polarity": "dark" if on_dark else "light",
                "appears": "lighter" if on_dark else "darker",
                "region": [x0, y0, x1, y1],
            }
        )
    image = np.repeat(img[:, :, np.newaxis], 3, axis=2)

    # ------------------------------------------------------------------
    # Stripe segments covering the image (first/last partial when shifted)
    # ------------------------------------------------------------------
    s = shift_px % w
    stripes = []
    if s > 0:
        k = int(k_of_x[0])
        stripes.append([0, s, "dark" if is_dark(k) else "light"])
    x_start = s
    while x_start < size:
        x_end = min(x_start + w, size)
        k = int(np.floor_divide(x_start - shift_px, w))
        stripes.append([x_start, x_end, "dark" if is_dark(k) else "light"])
        x_start = x_end
    edge_left = s
    edge_right = (w - s) if s > 0 else 0

    # Full context stripes between each patch and the image edge
    left_x0 = targets[0]["region"][0]
    right_x1 = targets[1]["region"][2]
    n_ctx_left = left_x0 // w                 # full stripes in [0, left_x0)
    n_ctx_right = (size - right_x1) // w      # full stripes in [right_x1, size)
    if n_ctx_left < _MIN_CONTEXT_STRIPES or n_ctx_right < _MIN_CONTEXT_STRIPES:
        raise ValueError(
            f"at least {_MIN_CONTEXT_STRIPES} full stripe(s) must remain "
            f"between each patch and the image edge after shifting; got "
            f"left={n_ctx_left}, right={n_ctx_right}"
        )

    # ------------------------------------------------------------------
    # Control windows (same polarity stripe, no patch, same rows)
    # ------------------------------------------------------------------
    control_windows = []
    for tgt, k, outer_k, inner_k in (
        (targets[0], i_left, i_left - 2, i_left + 2),
        (targets[1], i_right, i_right + 2, i_right - 2),
    ):
        for kind, kk in (("outer", outer_k), ("interior", inner_k)):
            if kk < 0 or kk >= n_stripes or kk in (i_left, i_right):
                continue
            x0 = stripe_x0(kk)
            x1 = x0 + w
            if x0 < 0 or x1 > size:
                continue
            control_windows.append(
                {
                    "for_target": tgt["label"],
                    "kind": kind,
                    "stripe_index": kk,
                    "stripe_polarity": tgt["stripe_polarity"],
                    "region": [x0, y0, x1, y1],
                }
            )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    sep = (2 * m + 1) * w
    metadata = {
        "illusion": "white_illusion",
        "resolution": size,
        "parameters": {
            "stripe_width_px": w,
            "n_stripes": n_stripes,
            "patch_width_px": w,
            "patch_height_px": L,
            "patch_height_to_width_ratio": L / w,
            "shift_px": shift_px,
            "shift_axes": "diagonal (right and down)",
            "direction": direction,
            "stripe_at_x0": stripes[0][2],
            "contrast_ratio": contrast_ratio,
            "lum_min": lum_min,
            "lum_max": lum_max,
            "lum_dark_stripe": lum_min,
            "lum_light_stripe": lum_max,
            "patch_lum": PATCH_LUM,
            "stripe_mean_lum": STRIPE_MEAN_LUM,
            "patch_separation_px": sep,
            "n_stripes_between_patches": 2 * m,
            "n_context_stripes": {"left": n_ctx_left, "right": n_ctx_right},
            "edge_partial_stripe_widths_px": {"left": edge_left, "right": edge_right},
            "coaxial_context_px": {"top": top_ctx, "bottom": bottom_ctx},
        },
        "stripes": stripes,
        "targets": targets,
        "control_windows": control_windows,
        "patch_rows": [y0, y1 - 1],
        "expected": {
            "dark_stripe_patch_minus_light_stripe_patch_sign": 1,
            "per_patch_sign": {"on_dark_stripe": 1, "on_light_stripe": -1},
            "statement": (
                "The patch on the dark stripe (flanked by light stripes) "
                "appears lighter and the patch on the light stripe appears "
                "darker, opposite to simultaneous contrast, at every stripe "
                "width and patch height (White 1979, 1981; Blakeslee & "
                "McCourt 2004)."
            ),
            "human_reference": [
                "White (1979) Perception 8, 413-416",
                "White (1981) Perception 10, 215-230",
                "Blakeslee & McCourt (2004) Vision Res. 44, 2483-2503",
            ],
        },
    }

    return image, metadata
