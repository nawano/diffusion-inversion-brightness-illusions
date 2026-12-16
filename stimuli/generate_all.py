"""
generate_all.py
---------------
Generate the stimulus set of the study (six brightness illusions).

Usage
-----
    python stimuli/generate_all.py                        # the full set
    python stimuli/generate_all.py --size 512             # one image size
    python stimuli/generate_all.py --illusion chevreul    # one illusion

Without arguments the script writes every stimulus used in the study: the
main sets at 512 and 64 px, and the shift series with shifts of 0-15 px at
512 px and 0-7 px at 64 px.  Generation is deterministic.

Output
------
PNG images and JSON metadata files are written to
    output/stimuli/<illusion>/<size>/         main set
    output/stimuli/<illusion>_diag/<size>/    shift series
where <size> has three digits (512, 064).
"""

import argparse
import os
import sys

# Ensure project root is on the path when executed directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from illusions.chevreul import generate_chevreul
from illusions.grating_induction import generate_grating_induction
from illusions.hermann_grid import generate_hermann_grid
from illusions.mach_bands import generate_mach_bands
from illusions.simultaneous_contrast import generate_simultaneous_contrast
from illusions.white_illusion import generate_white_illusion
from utils import save_illusion

# ---------------------------------------------------------------------------
# Output root (project_root/output/stimuli)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_BASE = os.path.join(os.path.dirname(_HERE), "output", "stimuli")

# ---------------------------------------------------------------------------
# Shift-series range
# ---------------------------------------------------------------------------
# The shift series shift each pattern by 0 .. N-1 px to reveal responses
# locked to a model's internal grid.  At 512 px, N = 16 covers one period of
# the largest processing unit (16-px patches and tokens); at 64 px, N = 8.
# The generators are deterministic, so shifts 0..7 are the same for any N.
DIAG_N_SHIFTS_BY_SIZE: dict[int, int] = {512: 16, 64: 8}
DIAG_N_SHIFTS_FALLBACK: int = 8


def set_diag_shifts(n: int) -> None:
    """Set the shift-series shift lists of every illusion to 0 .. n-1."""
    if n < 1:
        raise ValueError("--diag-shifts must be >= 1")
    shifts = list(range(n))
    for name in ("MB", "CH", "HG", "GI", "WI", "SC"):
        globals()[f"{name}_DIAG_SHIFTS_PX"] = list(shifts)


# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------
# The *_DIAG_* constants define the shift series (output folders
# "<illusion>_diag"): contrast 1.00, standard arrangement, shifts set by
# set_diag_shifts() in main().

# Chevreul illusion  (see illusions/chevreul.py)
# ---------------------------------------------------------------------------

# Number of steps is FIXED so that step width and per-step luminance
# difference can be varied independently.
CH_N_STEPS: int = 5

# Interior step width in PIXELS, log-spaced.  Per resolution:
#   * widths above size // CH_N_STEPS are skipped so that both end steps keep
#     at least one step width;
#   * widths below size // 128 are skipped (finer than 1/128 of the image
#     is only meaningful at 64 px, where it is 1 px).
# 512 px: 4, 8, 16, 32, 64 (5 widths).   64 px: 2, 4, 8 (3 widths).
CH_STEP_WIDTHS_PX: list[int] = [2, 4, 8, 16, 32, 64]

# Same luminance-range levels as Mach bands.
CH_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates (same scheme as Mach bands): forward
# (ascending) at three shifts + mirrored (descending) at 0.
CH_SHIFTS_PX: list[int] = [0, 3, 5]
CH_MIRROR_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "chevreul_diag").
CH_DIAG_STEP_WIDTHS_PX: list[int] = [16, 32, 64]
CH_DIAG_STEP_WIDTHS_PX_SMALL: list[int] = [4, 8]     # used when size < 128
CH_DIAG_CONTRAST_RATIO: float = 1.00
CH_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# Hermann grid  (see illusions/hermann_grid.py)
# ---------------------------------------------------------------------------

# Interior square size in PIXELS, fixed per resolution (only the corridor
# width varies between conditions).  120 (not 128) at 512 px and
# 12 (not 16) at 64 px leave room for the diagonal shifts at the widest
# corridor while keeping every edge square >= one square size.
HG_SQUARE_SIZE_PX: dict[int, int] = {512: 120, 64: 12}

# Corridors per axis -> 2 x 2 interior intersections.
HG_N_CORRIDORS: int = 2

# Corridor width in PIXELS, log-spaced.  Per resolution:
#   * widths below max(size // 128, 2) are skipped (same lower rule as
#     Chevreul);
#   * widths that do not fit with every edge square >= square size after
#     the largest replicate shift are skipped (the generator raises).
# 512 px: 4, 8, 16, 32, 64 (5 widths).   64 px: 2, 4, 8 (3 widths).
# At the widest width per resolution the interior square is less than twice
# the corridor width (square_to_corridor_ratio in the metadata).
HG_CORRIDOR_WIDTHS_PX: list[int] = [2, 4, 8, 16, 32, 64]

# Same luminance-range levels as Mach bands / Chevreul.
HG_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates: dark squares (light corridors, dark spots)
# at three DIAGONAL shifts + light squares (dark corridors,
# light spots) at 0.  Polarity inversion replaces the mirror image used for
# the 1-D illusions, because the grid is mirror-symmetric.
HG_SHIFTS_PX: list[int] = [0, 3, 5]
HG_POLARITY_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "hermann_grid_diag").
HG_DIAG_CORRIDOR_WIDTHS_PX: list[int] = [8, 16, 32]
HG_DIAG_CORRIDOR_WIDTHS_PX_SMALL: list[int] = [2, 4]   # used when size < 128
HG_DIAG_CONTRAST_RATIO: float = 1.00
HG_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# Grating Induction  (see illusions/grating_induction.py)
# ---------------------------------------------------------------------------

# Test-band height in PIXELS, fixed per resolution (only the inducer period
# varies between conditions).  32 px at 512 px = 4 rows of 8-px cells, band
# aligned to cell boundaries at shift 0;
# 4 px at 64 px is the 1/8-scaled copy, so the 64 px stimuli match the
# 512 px conditions of the same cycles-per-test-height product.
GI_TEST_HEIGHT_PX: dict[int, int] = {512: 32, 64: 4}

# Inducer period in PIXELS, log-spaced (octaves).  Must divide the image
# width (the generator raises otherwise).  Per resolution:
#   * periods larger than the image are skipped;
#   * periods below GI_MAIN_MIN_PERIOD_PX[size] are skipped.  At 512 px the
#     8 px period (4 cycles per test-band height, where human induction is
#     negligible; equal to the 8-px cell of the latent-space models) is not
#     in the main set; it is used only in the shift series, as a negative
#     control that is not included in the summaries.
# 512 px: 16 .. 512 (6 periods; Ht/P = 2 .. 0.0625).
#  64 px:  8 ..  64 (4 periods; Ht/P = 0.5 .. 0.0625).
GI_PERIODS_PX: list[int] = [8, 16, 32, 64, 128, 256, 512]
GI_MAIN_MIN_PERIOD_PX: dict[int, int] = {512: 16, 64: 8}

# Same luminance-range levels as the other illusions.
GI_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates: "rising" grating (+sin from x = 0) at three
# DIAGONAL shifts + "falling" grating (-sin; the mirrored
# placement, generated directly) at 0.
GI_SHIFTS_PX: list[int] = [0, 3, 5]
GI_MIRROR_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "grating_induction_diag").  The 8 px period
# is the negative control described above.
GI_DIAG_PERIODS_PX: list[int] = [8, 16, 64, 256]
GI_DIAG_PERIODS_PX_SMALL: list[int] = [8, 32]      # used when size < 128
GI_DIAG_CONTRAST_RATIO: float = 1.00
GI_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# White's illusion  (see illusions/white_illusion.py)
# ---------------------------------------------------------------------------

# Patch height (extent along the stripes) in PIXELS, fixed per resolution
# (only the stripe width varies between conditions; the patch width is the
# stripe width by construction).  128 px at 512 px = 16 rows of 8-px cells,
# patch aligned to cell boundaries at shift 0; 16 px at 64 px is the
# 1/8-scaled copy.  The coaxial stripe continues for (size - 128) / 2 =
# 192 px beyond each patch end.
WI_PATCH_HEIGHT_PX: dict[int, int] = {512: 128, 64: 16}

# Stripe width in PIXELS, log-spaced.  Must divide the image width with an
# even number of stripes (the generator raises otherwise).  Per resolution:
#   * widths below max(size // 128, 2) are skipped (same lower rule as
#     Chevreul / Hermann);
#   * widths that leave no stripe between the two patches, or fewer than
#     one full stripe between a patch and the image edge after the largest
#     replicate shift, are skipped (the generator raises).
# 512 px: 4, 8, 16, 32, 64 (5 widths).   64 px: 2, 4, 8 (3 widths).
# At the widest width per resolution, two full stripes lie between the
# patches and two between each patch and the image edge (at shift 0).
WI_STRIPE_WIDTHS_PX: list[int] = [2, 4, 8, 16, 32, 64, 128]

# Same luminance-range levels as the other illusions.
WI_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates: "fwd" (left patch on a dark stripe) at three
# DIAGONAL shifts + "mir" (the mirrored placement, generated
# directly; equal to the polarity-reversed grating) at 0.
WI_SHIFTS_PX: list[int] = [0, 3, 5]
WI_MIRROR_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "white_illusion_diag").
WI_DIAG_STRIPE_WIDTHS_PX: list[int] = [8, 16, 32]
WI_DIAG_STRIPE_WIDTHS_PX_SMALL: list[int] = [2, 4]    # used when size < 128
WI_DIAG_CONTRAST_RATIO: float = 1.00
WI_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# Simultaneous contrast  (see illusions/simultaneous_contrast.py)
# ---------------------------------------------------------------------------

# Patch side in PIXELS, log-spaced.  The inducing field is FIXED (the two
# halves of the image); only the patch side varies.  Per resolution:
#   * sides below max(size // 128, 2) are skipped (same lower rule as the
#     other illusions);
#   * sides above size // 4 are skipped (the patch would leave the central
#     half of its field; the generator raises).  The upper rule gives the
#     same patch / half-width ratio range (up to 0.5) at both resolutions.
# 512 px: 4, 8, 16, 32, 64, 128 (6 sides).   64 px: 2, 4, 8, 16 (4 sides).
SC_PATCH_SIZES_PX: list[int] = [2, 4, 8, 16, 32, 64, 128]

# Same luminance-range levels as the other illusions.
SC_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates: "fwd" (left half dark) at three DIAGONAL
# shifts + "mir" (left half light, generated directly;
# equal to the left-right flip of "fwd" at shift 0) at 0.
SC_SHIFTS_PX: list[int] = [0, 3, 5]
SC_MIRROR_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "simultaneous_contrast_diag").
SC_DIAG_PATCH_SIZES_PX: list[int] = [8, 16, 32]
SC_DIAG_PATCH_SIZES_PX_SMALL: list[int] = [2, 4]     # used when size < 128
SC_DIAG_CONTRAST_RATIO: float = 1.00
SC_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# Mach bands  (see illusions/mach_bands.py)
# ---------------------------------------------------------------------------

# Ramp width in PIXELS (not a fraction of image size).
#   0  = pure step edge (no intermediate pixel); humans see no Mach bands
#        at a step edge.
#   >0 = log-spaced (x2) up to 128 px.
# Per resolution, widths above size // 4 are skipped so that both plateaus
# keep at least 3/8 of the image width (512 px: all 9; 64 px: 0..16 -> 6).
MB_RAMP_WIDTHS_PX: list[int] = [0, 1, 2, 4, 8, 16, 32, 64, 128]

# Same luminance-range levels as Chevreul for direct comparability.
MB_CONTRAST_RATIOS: list[float] = [0.50, 0.75, 1.00]

# Within-condition replicates.  Inversion is deterministic, so each
# (width, contrast) condition is rendered several times:
#   * forward direction (dark plateau on the left) at three horizontal
#     shifts, and
#   * mirrored direction (light plateau on the left) at shift 0.
# -> 4 images per condition.
MB_SHIFTS_PX: list[int] = [0, 3, 5]
MB_MIRROR_SHIFTS_PX: list[int] = [0]

# Shift series (output directory "mach_bands_diag").  If a response moves
# with the stimulus it is a response to the stimulus; if it stays at the same
# image position it is locked to a grid fixed in the image.
MB_DIAG_RAMP_WIDTHS_PX: list[int] = [4, 16, 64]
MB_DIAG_CONTRAST_RATIO: float = 1.00
MB_DIAG_SHIFTS_PX: list[int] = list(range(8))

# ---------------------------------------------------------------------------
# Per-illusion generation functions
# ---------------------------------------------------------------------------

def _mb_filename(
    ramp_width_px: int,
    contrast_ratio: float,
    shift_px: int,
    direction: str,
) -> str:
    """Build a Mach bands filename: mb_rw{px}_cr{contrast}_s{shift}_{fwd|mir}."""
    tag = "fwd" if direction == "dark_to_light" else "mir"
    return (
        f"mb"
        f"_rw{ramp_width_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{tag}"
    )


def generate_mb_set(size: int) -> None:
    """Generate the Mach bands stimulus set (main set).

    Conditions: ramp widths (<= size // 4) x contrast ratios.
    Each condition is rendered at MB_SHIFTS_PX in the forward direction and
    at MB_MIRROR_SHIFTS_PX in the mirrored direction.
    512 px: 9 widths x 3 contrasts x 4 = 108 images.
     64 px: 6 widths x 3 contrasts x 4 =  72 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "mach_bands", f"{size:03d}")
    widths = [w for w in MB_RAMP_WIDTHS_PX if w <= size // 4]
    count = 0

    for ramp_width_px in widths:
        for contrast_ratio in MB_CONTRAST_RATIOS:
            variants = (
                [(s, "dark_to_light") for s in MB_SHIFTS_PX]
                + [(s, "light_to_dark") for s in MB_MIRROR_SHIFTS_PX]
            )
            for shift_px, direction in variants:
                image, metadata = generate_mach_bands(
                    size=size,
                    ramp_width_px=ramp_width_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    direction=direction,
                )
                filename = _mb_filename(ramp_width_px, contrast_ratio, shift_px, direction)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[mach_bands] {count} stimuli written to {output_dir}")


def generate_mb_diag_set(size: int) -> None:
    """Generate the Mach bands shift series.

    Written to a separate illusion directory ("mach_bands_diag") so that it
    can be inverted and analysed independently of the main set.  Metadata
    still reports illusion="mach_bands", so the same analysis functions apply.
    512 px: 3 widths x 16 shifts = 48 images.   64 px: 2 widths x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "mach_bands_diag", f"{size:03d}")
    widths = [w for w in MB_DIAG_RAMP_WIDTHS_PX if w <= size // 4]
    count = 0

    for ramp_width_px in widths:
        for shift_px in MB_DIAG_SHIFTS_PX:
            image, metadata = generate_mach_bands(
                size=size,
                ramp_width_px=ramp_width_px,
                contrast_ratio=MB_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                direction="dark_to_light",
            )
            filename = _mb_filename(
                ramp_width_px, MB_DIAG_CONTRAST_RATIO, shift_px, "dark_to_light"
            )
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[mach_bands_diag] {count} stimuli written to {output_dir}")


def _ch_filename(
    step_width_px: int,
    contrast_ratio: float,
    shift_px: int,
    direction: str,
) -> str:
    """Build a Chevreul filename: ch_w{px}_cr{contrast}_s{shift}_{fwd|mir}."""
    tag = "fwd" if direction == "dark_to_light" else "mir"
    return (
        f"ch"
        f"_w{step_width_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{tag}"
    )


def generate_ch_set(size: int) -> None:
    """Generate the Chevreul stimulus set (main set).

    Conditions: step widths (<= size // CH_N_STEPS) x contrast ratios.
    Each condition is rendered at CH_SHIFTS_PX in the forward direction and
    at CH_MIRROR_SHIFTS_PX in the mirrored direction.
    512 px: 5 widths x 3 contrasts x 4 = 60 images.
     64 px: 3 widths x 3 contrasts x 4 = 36 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "chevreul", f"{size:03d}")
    widths = [w for w in CH_STEP_WIDTHS_PX if size // 128 <= w <= size // CH_N_STEPS]
    count = 0

    for step_width_px in widths:
        for contrast_ratio in CH_CONTRAST_RATIOS:
            variants = (
                [(s, "dark_to_light") for s in CH_SHIFTS_PX]
                + [(s, "light_to_dark") for s in CH_MIRROR_SHIFTS_PX]
            )
            for shift_px, direction in variants:
                image, metadata = generate_chevreul(
                    size=size,
                    step_width_px=step_width_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    direction=direction,
                    n_steps=CH_N_STEPS,
                )
                filename = _ch_filename(step_width_px, contrast_ratio, shift_px, direction)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[chevreul] {count} stimuli written to {output_dir}")


def generate_ch_diag_set(size: int) -> None:
    """Generate the Chevreul shift series.

    Written to a separate illusion directory ("chevreul_diag").  Metadata
    still reports illusion="chevreul", so the same analysis functions apply.
    512 px: 3 widths x 16 shifts = 48 images.   64 px: 2 widths x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "chevreul_diag", f"{size:03d}")
    base = CH_DIAG_STEP_WIDTHS_PX if size >= 128 else CH_DIAG_STEP_WIDTHS_PX_SMALL
    widths = [w for w in base if w <= size // CH_N_STEPS]
    count = 0

    for step_width_px in widths:
        for shift_px in CH_DIAG_SHIFTS_PX:
            image, metadata = generate_chevreul(
                size=size,
                step_width_px=step_width_px,
                contrast_ratio=CH_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                direction="dark_to_light",
                n_steps=CH_N_STEPS,
            )
            filename = _ch_filename(
                step_width_px, CH_DIAG_CONTRAST_RATIO, shift_px, "dark_to_light"
            )
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[chevreul_diag] {count} stimuli written to {output_dir}")


def _hg_filename(
    corridor_width_px: int,
    contrast_ratio: float,
    shift_px: int,
    polarity: str,
) -> str:
    """Build a Hermann grid filename: hg_w{px}_cr{contrast}_s{shift}_{dsq|lsq}."""
    tag = "dsq" if polarity == "dark_squares" else "lsq"
    return (
        f"hg"
        f"_w{corridor_width_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{tag}"
    )


def _hg_square_size(size: int) -> int:
    """Interior square size for a resolution (must be listed in HG_SQUARE_SIZE_PX)."""
    if size not in HG_SQUARE_SIZE_PX:
        raise ValueError(
            f"No Hermann grid square size defined for size={size}; "
            f"add it to HG_SQUARE_SIZE_PX (known: {sorted(HG_SQUARE_SIZE_PX)})"
        )
    return HG_SQUARE_SIZE_PX[size]


def _hg_fits(size: int, corridor_width_px: int, max_shift_px: int) -> bool:
    """True if the layout is valid at the largest shift that will be used."""
    try:
        generate_hermann_grid(
            size=size,
            corridor_width_px=corridor_width_px,
            shift_px=max_shift_px,
            square_size_px=_hg_square_size(size),
            n_corridors=HG_N_CORRIDORS,
        )
    except ValueError:
        return False
    return True


def generate_hg_set(size: int) -> None:
    """Generate the Hermann grid stimulus set (main set).

    Conditions: corridor widths x contrast ratios, with the interior square
    size fixed per resolution.  Each condition is rendered at HG_SHIFTS_PX
    with dark squares and at HG_POLARITY_SHIFTS_PX with light squares.
    512 px: 5 widths x 3 contrasts x 4 = 60 images.
     64 px: 3 widths x 3 contrasts x 4 = 36 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "hermann_grid", f"{size:03d}")
    square = _hg_square_size(size)
    max_shift = max(HG_SHIFTS_PX + HG_POLARITY_SHIFTS_PX)
    widths = [
        w for w in HG_CORRIDOR_WIDTHS_PX
        if max(size // 128, 2) <= w and _hg_fits(size, w, max_shift)
    ]
    count = 0

    for corridor_width_px in widths:
        for contrast_ratio in HG_CONTRAST_RATIOS:
            variants = (
                [(s, "dark_squares") for s in HG_SHIFTS_PX]
                + [(s, "light_squares") for s in HG_POLARITY_SHIFTS_PX]
            )
            for shift_px, polarity in variants:
                image, metadata = generate_hermann_grid(
                    size=size,
                    corridor_width_px=corridor_width_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    polarity=polarity,
                    square_size_px=square,
                    n_corridors=HG_N_CORRIDORS,
                )
                filename = _hg_filename(corridor_width_px, contrast_ratio, shift_px, polarity)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[hermann_grid] {count} stimuli written to {output_dir}")


def generate_hg_diag_set(size: int) -> None:
    """Generate the Hermann grid shift series.

    Written to a separate illusion directory ("hermann_grid_diag").  Metadata
    still reports illusion="hermann_grid", so the same analysis functions
    apply.  Shifts are diagonal (x and y together).
    512 px: 3 widths x 16 shifts = 48 images.   64 px: 2 widths x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "hermann_grid_diag", f"{size:03d}")
    square = _hg_square_size(size)
    base = HG_DIAG_CORRIDOR_WIDTHS_PX if size >= 128 else HG_DIAG_CORRIDOR_WIDTHS_PX_SMALL
    widths = [w for w in base if _hg_fits(size, w, max(HG_DIAG_SHIFTS_PX))]
    count = 0

    for corridor_width_px in widths:
        for shift_px in HG_DIAG_SHIFTS_PX:
            image, metadata = generate_hermann_grid(
                size=size,
                corridor_width_px=corridor_width_px,
                contrast_ratio=HG_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                polarity="dark_squares",
                square_size_px=square,
                n_corridors=HG_N_CORRIDORS,
            )
            filename = _hg_filename(
                corridor_width_px, HG_DIAG_CONTRAST_RATIO, shift_px, "dark_squares"
            )
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[hermann_grid_diag] {count} stimuli written to {output_dir}")


def _gi_filename(
    period_px: int,
    contrast_ratio: float,
    shift_px: int,
    direction: str,
) -> str:
    """Build a Grating Induction filename: gi_p{px}_cr{contrast}_s{shift}_{fwd|mir}."""
    tag = "fwd" if direction == "rising" else "mir"
    return (
        f"gi"
        f"_p{period_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{tag}"
    )


def _gi_test_height(size: int) -> int:
    """Test-band height for a resolution (must be listed in GI_TEST_HEIGHT_PX)."""
    if size not in GI_TEST_HEIGHT_PX:
        raise ValueError(
            f"No Grating Induction test-band height defined for size={size}; "
            f"add it to GI_TEST_HEIGHT_PX (known: {sorted(GI_TEST_HEIGHT_PX)})"
        )
    return GI_TEST_HEIGHT_PX[size]


def generate_gi_set(size: int) -> None:
    """Generate the Grating Induction stimulus set (main set).

    Conditions: inducer periods x contrast ratios, with the test-band height
    fixed per resolution.  Each condition is rendered at GI_SHIFTS_PX with a
    rising grating and at GI_MIRROR_SHIFTS_PX with a falling grating.
    512 px: 6 periods x 3 contrasts x 4 = 72 images.
     64 px: 4 periods x 3 contrasts x 4 = 48 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "grating_induction", f"{size:03d}")
    test_height = _gi_test_height(size)
    periods = [
        p for p in GI_PERIODS_PX
        if GI_MAIN_MIN_PERIOD_PX[size] <= p <= size
    ]
    count = 0

    for period_px in periods:
        for contrast_ratio in GI_CONTRAST_RATIOS:
            variants = (
                [(s, "rising") for s in GI_SHIFTS_PX]
                + [(s, "falling") for s in GI_MIRROR_SHIFTS_PX]
            )
            for shift_px, direction in variants:
                image, metadata = generate_grating_induction(
                    size=size,
                    period_px=period_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    direction=direction,
                    test_height_px=test_height,
                )
                filename = _gi_filename(period_px, contrast_ratio, shift_px, direction)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[grating_induction] {count} stimuli written to {output_dir}")


def generate_gi_diag_set(size: int) -> None:
    """Generate the Grating Induction shift series.

    Written to a separate illusion directory ("grating_induction_diag").
    Metadata still reports illusion="grating_induction", so the same
    analysis functions apply.  Shifts are diagonal (x and y together).
    512 px: 4 periods x 16 shifts = 64 images.   64 px: 2 periods x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "grating_induction_diag", f"{size:03d}")
    test_height = _gi_test_height(size)
    base = GI_DIAG_PERIODS_PX if size >= 128 else GI_DIAG_PERIODS_PX_SMALL
    periods = [p for p in base if p <= size]
    count = 0

    for period_px in periods:
        for shift_px in GI_DIAG_SHIFTS_PX:
            image, metadata = generate_grating_induction(
                size=size,
                period_px=period_px,
                contrast_ratio=GI_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                direction="rising",
                test_height_px=test_height,
            )
            filename = _gi_filename(period_px, GI_DIAG_CONTRAST_RATIO, shift_px, "rising")
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[grating_induction_diag] {count} stimuli written to {output_dir}")


def _wi_filename(
    stripe_width_px: int,
    contrast_ratio: float,
    shift_px: int,
    direction: str,
) -> str:
    """Build a White's illusion filename: wi_w{px}_cr{contrast}_s{shift}_{fwd|mir}."""
    return (
        f"wi"
        f"_w{stripe_width_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{direction}"
    )


def _wi_patch_height(size: int) -> int:
    """Patch height for a resolution (must be listed in WI_PATCH_HEIGHT_PX)."""
    if size not in WI_PATCH_HEIGHT_PX:
        raise ValueError(
            f"No White's illusion patch height defined for size={size}; "
            f"add it to WI_PATCH_HEIGHT_PX (known: {sorted(WI_PATCH_HEIGHT_PX)})"
        )
    return WI_PATCH_HEIGHT_PX[size]


def _wi_fits(size: int, stripe_width_px: int, max_shift_px: int) -> bool:
    """True if the generator accepts this width at the largest replicate shift."""
    try:
        generate_white_illusion(
            size=size,
            stripe_width_px=stripe_width_px,
            shift_px=max_shift_px,
            patch_height_px=_wi_patch_height(size),
        )
    except ValueError:
        return False
    return True


def _wi_widths(size: int, base: list[int], max_shift_px: int) -> list[int]:
    return [
        w for w in base
        if max(size // 128, 2) <= w and _wi_fits(size, w, max_shift_px)
    ]


def generate_wi_set(size: int) -> None:
    """Generate the White's illusion stimulus set (main set).

    Conditions: stripe widths x contrast ratios, with the patch height fixed
    per resolution.  Each condition is rendered at WI_SHIFTS_PX with the
    "fwd" placement and at WI_MIRROR_SHIFTS_PX with the "mir" placement.
    512 px: 5 widths x 3 contrasts x 4 = 60 images.
     64 px: 3 widths x 3 contrasts x 4 = 36 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "white_illusion", f"{size:03d}")
    patch_height = _wi_patch_height(size)
    widths = _wi_widths(size, WI_STRIPE_WIDTHS_PX, max(WI_SHIFTS_PX))
    count = 0

    for stripe_width_px in widths:
        for contrast_ratio in WI_CONTRAST_RATIOS:
            variants = (
                [(s, "fwd") for s in WI_SHIFTS_PX]
                + [(s, "mir") for s in WI_MIRROR_SHIFTS_PX]
            )
            for shift_px, direction in variants:
                image, metadata = generate_white_illusion(
                    size=size,
                    stripe_width_px=stripe_width_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    direction=direction,
                    patch_height_px=patch_height,
                )
                filename = _wi_filename(stripe_width_px, contrast_ratio, shift_px, direction)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[white_illusion] {count} stimuli written to {output_dir}")


def generate_wi_diag_set(size: int) -> None:
    """Generate the White's illusion shift series.

    Written to a separate illusion directory ("white_illusion_diag").
    Metadata still reports illusion="white_illusion", so the same analysis
    functions apply.  Shifts are diagonal (x and y together).
    512 px: 3 widths x 16 shifts = 48 images.   64 px: 2 widths x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "white_illusion_diag", f"{size:03d}")
    patch_height = _wi_patch_height(size)
    base = WI_DIAG_STRIPE_WIDTHS_PX if size >= 128 else WI_DIAG_STRIPE_WIDTHS_PX_SMALL
    widths = _wi_widths(size, base, max(WI_DIAG_SHIFTS_PX))
    count = 0

    for stripe_width_px in widths:
        for shift_px in WI_DIAG_SHIFTS_PX:
            image, metadata = generate_white_illusion(
                size=size,
                stripe_width_px=stripe_width_px,
                contrast_ratio=WI_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                direction="fwd",
                patch_height_px=patch_height,
            )
            filename = _wi_filename(stripe_width_px, WI_DIAG_CONTRAST_RATIO, shift_px, "fwd")
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[white_illusion_diag] {count} stimuli written to {output_dir}")



def _sc_filename(
    patch_size_px: int,
    contrast_ratio: float,
    shift_px: int,
    direction: str,
) -> str:
    """Build a simultaneous contrast filename: sc_a{px}_cr{contrast}_s{shift}_{fwd|mir}."""
    return (
        f"sc"
        f"_a{patch_size_px:03d}"
        f"_cr{int(round(contrast_ratio * 100)):03d}"
        f"_s{shift_px:02d}"
        f"_{direction}"
    )


def _sc_fits(size: int, patch_size_px: int, max_shift_px: int) -> bool:
    """True if the generator accepts this patch side at the largest replicate shift."""
    try:
        generate_simultaneous_contrast(
            size=size, patch_size_px=patch_size_px, shift_px=max_shift_px
        )
    except ValueError:
        return False
    return True


def _sc_sizes(size: int, base: list[int], max_shift_px: int) -> list[int]:
    return [
        a for a in base
        if max(size // 128, 2) <= a and _sc_fits(size, a, max_shift_px)
    ]


def generate_sc_set(size: int) -> None:
    """Generate the simultaneous contrast stimulus set (main set).

    Conditions: patch sides x contrast ratios, with the inducing field (the
    two halves of the image) fixed.  Each condition is rendered at
    SC_SHIFTS_PX with the "fwd" placement and at SC_MIRROR_SHIFTS_PX with
    the "mir" placement.
    512 px: 6 sides x 3 contrasts x 4 = 72 images.
     64 px: 4 sides x 3 contrasts x 4 = 48 images.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "simultaneous_contrast", f"{size:03d}")
    sides = _sc_sizes(size, SC_PATCH_SIZES_PX, max(SC_SHIFTS_PX))
    count = 0

    for patch_size_px in sides:
        for contrast_ratio in SC_CONTRAST_RATIOS:
            variants = (
                [(s, "fwd") for s in SC_SHIFTS_PX]
                + [(s, "mir") for s in SC_MIRROR_SHIFTS_PX]
            )
            for shift_px, direction in variants:
                image, metadata = generate_simultaneous_contrast(
                    size=size,
                    patch_size_px=patch_size_px,
                    contrast_ratio=contrast_ratio,
                    shift_px=shift_px,
                    direction=direction,
                )
                filename = _sc_filename(patch_size_px, contrast_ratio, shift_px, direction)
                save_illusion(image, metadata, output_dir, filename)
                count += 1

    print(f"[simultaneous_contrast] {count} stimuli written to {output_dir}")


def generate_sc_diag_set(size: int) -> None:
    """Generate the simultaneous contrast shift series.

    Written to a separate illusion directory ("simultaneous_contrast_diag").
    Metadata still reports illusion="simultaneous_contrast", so the same
    analysis functions apply.  Shifts are diagonal (x and y together).
    512 px: 3 sides x 16 shifts = 48 images.   64 px: 2 sides x 8 = 16.

    Args:
        size: Edge length of the square output image in pixels.
    """
    output_dir = os.path.join(OUTPUT_BASE, "simultaneous_contrast_diag", f"{size:03d}")
    base = SC_DIAG_PATCH_SIZES_PX if size >= 128 else SC_DIAG_PATCH_SIZES_PX_SMALL
    sides = _sc_sizes(size, base, max(SC_DIAG_SHIFTS_PX))
    count = 0

    for patch_size_px in sides:
        for shift_px in SC_DIAG_SHIFTS_PX:
            image, metadata = generate_simultaneous_contrast(
                size=size,
                patch_size_px=patch_size_px,
                contrast_ratio=SC_DIAG_CONTRAST_RATIO,
                shift_px=shift_px,
                direction="fwd",
            )
            filename = _sc_filename(patch_size_px, SC_DIAG_CONTRAST_RATIO, shift_px, "fwd")
            save_illusion(image, metadata, output_dir, filename)
            count += 1

    print(f"[simultaneous_contrast_diag] {count} stimuli written to {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# Illusions currently available (name -> list of generator functions).
GENERATORS = {
    "mach_bands": [generate_mb_set, generate_mb_diag_set],
    "chevreul": [generate_ch_set, generate_ch_diag_set],
    "hermann_grid": [generate_hg_set, generate_hg_diag_set],
    "grating_induction": [generate_gi_set, generate_gi_diag_set],
    "white_illusion": [generate_wi_set, generate_wi_diag_set],
    "simultaneous_contrast": [generate_sc_set, generate_sc_diag_set],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate visual illusion stimuli for diffusion model inversion experiments."
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs="+",
        default=[512, 64],
        metavar="N",
        help=(
            "One or more edge lengths for square output images in pixels "
            "(default: 512 64)"
        ),
    )
    parser.add_argument(
        "--illusion",
        nargs="+",
        default=list(GENERATORS),
        choices=list(GENERATORS),
        metavar="NAME",
        help=f"Subset of illusions to generate (default: all available: {', '.join(GENERATORS)})",
    )
    parser.add_argument(
        "--diag-shifts",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of shifts (0 .. N-1 px) in the shift series, for every "
            "size (default: 16 at 512 px, 8 at 64 px)"
        ),
    )
    parser.add_argument(
        "--diag-only",
        action="store_true",
        help="Generate only the shift series (main sets untouched).",
    )
    args = parser.parse_args()

    for size in args.size:
        if args.diag_shifts is not None:
            set_diag_shifts(args.diag_shifts)
        else:
            set_diag_shifts(DIAG_N_SHIFTS_BY_SIZE.get(size, DIAG_N_SHIFTS_FALLBACK))
        print(f"Generating stimuli at {size} x {size} px ...")
        for name in args.illusion:
            fns = GENERATORS[name]
            if args.diag_only:
                fns = [fn for fn in fns if fn.__name__.endswith("_diag_set")]
            for fn in fns:
                fn(size)

    print("All done.")


if __name__ == "__main__":
    main()
