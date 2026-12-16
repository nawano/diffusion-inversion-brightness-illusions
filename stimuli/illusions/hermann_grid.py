"""
hermann_grid.py
---------------
Generate Hermann grid stimuli.

Structure (polarity = "dark_squares", the default)
--------------------------------------------------
Two full-length light corridors run horizontally and two run vertically
across a dark field, so that the image contains a 2 x 2 block of interior
intersections:

        | edge sq |  w  |   interior sq (s)   |  w  | edge sq |
        +---------+-----+---------------------+-----+---------+
   edge |         |     |                     |     |         |
   sq   |         |     |                     |     |         |
        +---------+ (1) +---------------------+ (2) +---------+
    w   |   ctrl  |     |        ctrl         |     |   ctrl  |
        +---------+-----+---------------------+-----+---------+
        |         |     |                     |     |         |
   int. |         |     |    interior         |     |         |
   sq   |         |     |    square           |     |         |
        |         |     |                     |     |         |
        +---------+ (3) +---------------------+ (4) +---------+
    w   |   ctrl  |     |        ctrl         |     |   ctrl  |
        +---------+-----+---------------------+-----+---------+
   edge |         |     |                     |     |         |
   sq   |         |     |                     |     |         |
        +---------+-----+---------------------+-----+---------+

The corridor width ``corridor_width_px`` (w) is the independent variable.
The interior square size ``square_size_px`` (s) is a fixed constant per
resolution (120 px at 512, 12 px at 64) so that only w changes between
conditions.  The four edge squares extend to the image border and are always
at least s wide after shifting; this is enforced by construction
(ValueError otherwise).

Measurement targets are the four interior intersections (1)-(4), each a
w x w window.  Corridor windows of the same size ("ctrl" above) are placed
on the corridors away from any intersection: at the mid-point of every
corridor segment between two intersections ("interior") and at the
mid-point of every segment between an intersection and the image edge
("outer").  The analysis compares the intersections with the outer corridor
windows.

Perceptual effect (Hermann, 1870; Spillmann, 1994)
--------------------------------------------------
With dark squares and light corridors, illusory dark spots are seen at
the intersections (they are absent at the fixated intersection).  With
light squares and dark corridors, light spots are seen instead
(Spillmann & Levine, 1971).  Direction-free statement: the intersection
shifts towards the luminance of the squares relative to the corridor.

Widest corridor
---------------
At the widest width per resolution (64 px at 512, 8 px at 64) the interior
square is less than twice the corridor width (square_to_corridor_ratio
1.875 and 1.5).

shift_px
--------
Positive values translate the whole pattern by shift_px pixels to the
right AND down (diagonal shift), so that the position of the pattern
relative to a grid fixed in the image (for example the 8 x 8 px cells of
the latent-space models) changes along both axes with one parameter.

Luminance range (same convention as the other illusions)
--------------------------------------------------------
    lum_min = round((1 - contrast_ratio) * 128)
    lum_max = 255 - lum_min
    dark_squares : squares = lum_min, corridors = lum_max
    light_squares: squares = lum_max, corridors = lum_min
    Pixel values are treated as luminance (no gamma correction).

Metadata (JSON)
---------------
  illusion, resolution
  parameters : corridor_width_px, square_size_px, n_corridors,
               n_interior_intersections, shift_px (diagonal), shift_axes,
               polarity, contrast_ratio, lum_min, lum_max, lum_square,
               lum_corridor, square_to_corridor_ratio,
               edge_square_px {left, right, top, bottom}
  corridors  : {"vertical": [{index, x0, x1}], "horizontal": [{index, y0, y1}]}
               (x1, y1 exclusive; corridors span the full image)
  intersections : list of {index, row, col, region [x0, y0, x1, y1]}
               -- the w x w measurement windows
  corridor_control_segments : list of
               {index, orientation ("horizontal"|"vertical"),
                corridor_index, kind ("interior"|"outer"),
                region [x0, y0, x1, y1]}
               -- the w x w corridor windows
  interior_squares : list of {index, region} (one square for n_corridors = 2)
  expected   : intersection_minus_corridor_sign
                 -1 for dark_squares (intersection darker than corridor),
                 +1 for light_squares (intersection lighter).
               measure_on, description
"""

from __future__ import annotations

import numpy as np


# Each edge square must be at least this many square sizes wide after shifting.
_MIN_EDGE_SQUARE_SIZES = 1.0


def generate_hermann_grid(
    size: int = 512,
    corridor_width_px: int = 16,
    contrast_ratio: float = 1.0,
    shift_px: int = 0,
    polarity: str = "dark_squares",
    square_size_px: int = 120,
    n_corridors: int = 2,
) -> tuple[np.ndarray, dict]:
    """
    Generate a Hermann grid illusion stimulus.

    Args:
        size:              Edge length of the square image in pixels.
        corridor_width_px: Width of every corridor in pixels (>= 1).
        contrast_ratio:    Luminance range as a fraction of 0-255, symmetric
                           around mid-grey 128 (0 < contrast_ratio <= 1).
        shift_px:          Diagonal translation of the pattern (right and
                           down; may be negative).
        polarity:          "dark_squares" (light corridors; dark illusory
                           spots) or "light_squares" (dark corridors; light
                           illusory spots).
        square_size_px:    Size of the interior square(s) in pixels.  Fixed
                           per resolution by the caller (120 at 512 px,
                           12 at 64 px).  Must be >= corridor_width_px.
        n_corridors:       Number of corridors per axis (>= 2); gives
                           n_corridors^2 interior intersections.  Default 2.

    Returns:
        image:    RGB uint8 array of shape (size, size, 3).
        metadata: Dictionary with parameters, regions and the expected
                  sign.

    Raises:
        ValueError: For invalid parameter combinations, including layouts
                    where an edge square would be narrower than
                    square_size_px after shifting.
    """
    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    if not isinstance(corridor_width_px, (int, np.integer)) or corridor_width_px < 1:
        raise ValueError(
            f"corridor_width_px must be a positive int, got {corridor_width_px!r}"
        )
    if not isinstance(square_size_px, (int, np.integer)) or square_size_px < 1:
        raise ValueError(f"square_size_px must be a positive int, got {square_size_px!r}")
    if square_size_px < corridor_width_px:
        raise ValueError(
            f"square_size_px ({square_size_px}) must be >= corridor_width_px "
            f"({corridor_width_px})"
        )
    if not (0.0 < contrast_ratio <= 1.0):
        raise ValueError(f"contrast_ratio must be in (0, 1], got {contrast_ratio}")
    if polarity not in ("dark_squares", "light_squares"):
        raise ValueError(
            f"polarity must be 'dark_squares' or 'light_squares', got {polarity!r}"
        )
    if not isinstance(n_corridors, (int, np.integer)) or n_corridors < 2:
        raise ValueError(f"n_corridors must be an int >= 2, got {n_corridors!r}")

    w = int(corridor_width_px)
    s = int(square_size_px)
    k = int(n_corridors)
    shift = int(shift_px)

    # ------------------------------------------------------------------
    # Geometry: interior block centred (+ diagonal shift), edge squares
    # fill the remainder.  Same coordinates on both axes.
    # ------------------------------------------------------------------
    inner = (k - 1) * s + k * w                # corridors + interior squares
    p0 = (size - inner) // 2 + shift           # first corridor start
    p1 = p0 + inner                            # last corridor end (exclusive)

    edge_lo = p0                               # left / top edge square
    edge_hi = size - p1                        # right / bottom edge square
    min_edge = int(round(_MIN_EDGE_SQUARE_SIZES * s))
    if edge_lo < min_edge or edge_hi < min_edge:
        raise ValueError(
            f"corridor_width_px={w}, square_size_px={s}, shift_px={shift}, "
            f"n_corridors={k} leaves an edge square narrower than {min_edge} px "
            f"in size {size} (edges {edge_lo} / {edge_hi})"
        )

    # Corridor extents along one axis: [c0, c0 + w) for each corridor
    corridor_starts = [p0 + i * (w + s) for i in range(k)]
    corridor_ends = [c + w for c in corridor_starts]

    # ------------------------------------------------------------------
    # Luminances
    # ------------------------------------------------------------------
    lum_min = int(round((1.0 - contrast_ratio) * 128))
    lum_max = 255 - lum_min
    if polarity == "dark_squares":
        lum_square, lum_corridor = lum_min, lum_max
    else:
        lum_square, lum_corridor = lum_max, lum_min

    # ------------------------------------------------------------------
    # Canvas: field of square luminance, corridors painted edge to edge
    # ------------------------------------------------------------------
    img = np.full((size, size, 3), lum_square, dtype=np.uint8)
    for c0, c1 in zip(corridor_starts, corridor_ends):
        img[:, c0:c1, :] = lum_corridor        # vertical corridor
        img[c0:c1, :, :] = lum_corridor        # horizontal corridor

    # ------------------------------------------------------------------
    # Regions
    # ------------------------------------------------------------------
    corridors = {
        "vertical": [
            {"index": i, "x0": c0, "x1": c1}
            for i, (c0, c1) in enumerate(zip(corridor_starts, corridor_ends))
        ],
        "horizontal": [
            {"index": i, "y0": c0, "y1": c1}
            for i, (c0, c1) in enumerate(zip(corridor_starts, corridor_ends))
        ],
    }

    # Interior intersections: w x w windows, row-major order
    intersections: list[dict] = []
    idx = 0
    for r, y0 in enumerate(corridor_starts):
        for c, x0 in enumerate(corridor_starts):
            intersections.append({
                "index": idx,
                "row": r,
                "col": c,
                "region": [x0, y0, x0 + w, y0 + w],
            })
            idx += 1

    # Control windows on corridors.  Segment mid-points along one axis:
    #   outer  : centre of the left/top edge square span and of the
    #            right/bottom edge square span
    #   interior: centre of every gap between two consecutive corridors
    segment_mids: list[tuple[int, str]] = []
    segment_mids.append((edge_lo // 2, "outer"))
    for i in range(k - 1):
        gap0, gap1 = corridor_ends[i], corridor_starts[i + 1]
        segment_mids.append(((gap0 + gap1) // 2, "interior"))
    segment_mids.append((p1 + edge_hi // 2, "outer"))

    control_segments: list[dict] = []
    idx = 0
    for i, (c0, c1) in enumerate(zip(corridor_starts, corridor_ends)):
        # horizontal corridor i: windows move along x
        for mid, kind in segment_mids:
            x0 = mid - w // 2
            control_segments.append({
                "index": idx,
                "orientation": "horizontal",
                "corridor_index": i,
                "kind": kind,
                "region": [x0, c0, x0 + w, c1],
            })
            idx += 1
    for i, (c0, c1) in enumerate(zip(corridor_starts, corridor_ends)):
        # vertical corridor i: windows move along y
        for mid, kind in segment_mids:
            y0 = mid - w // 2
            control_segments.append({
                "index": idx,
                "orientation": "vertical",
                "corridor_index": i,
                "kind": kind,
                "region": [c0, y0, c1, y0 + w],
            })
            idx += 1

    # Interior squares (between corridors), row-major
    interior_squares: list[dict] = []
    idx = 0
    for r in range(k - 1):
        for c in range(k - 1):
            interior_squares.append({
                "index": idx,
                "region": [
                    corridor_ends[c], corridor_ends[r],
                    corridor_starts[c + 1], corridor_starts[r + 1],
                ],
            })
            idx += 1

    sign = -1 if polarity == "dark_squares" else +1

    metadata = {
        "illusion": "hermann_grid",
        "resolution": size,
        "parameters": {
            "corridor_width_px": w,
            "square_size_px": s,
            "n_corridors": k,
            "n_interior_intersections": k * k,
            "shift_px": shift,
            "shift_axes": "diagonal",
            "polarity": polarity,
            "contrast_ratio": contrast_ratio,
            "lum_min": lum_min,
            "lum_max": lum_max,
            "lum_square": lum_square,
            "lum_corridor": lum_corridor,
            "square_to_corridor_ratio": s / w,
            "edge_square_px": {
                "left": edge_lo,
                "right": edge_hi,
                "top": edge_lo,
                "bottom": edge_hi,
            },
        },
        "corridors": corridors,
        "intersections": intersections,
        "corridor_control_segments": control_segments,
        "interior_squares": interior_squares,
        # Expected sign of (mean change in the intersection windows) -
        # (mean change in the corridor windows).
        "expected": {
            "intersection_minus_corridor_sign": sign,
            "measure_on": "intersections vs corridor_control_segments",
            "description": (
                "the intersection shifts towards the square luminance "
                "relative to the corridor: darker for dark_squares, "
                "lighter for light_squares"
            ),
        },
    }

    return img, metadata
