"""analysis/plots.py -- figures R-1 to R-4 (README.md gives their numbers in the article), drawn from the tables written by run_analysis.py.

    baseline_sign.png             R-1  sign of each DoG-family baseline vs the main variable, (a) 512 px, (b) 64 px
    direction_summary.png         R-2  direction agreement rate per model x illusion at the representative log-SNR values
    s_panel_<rule>.png            R-3  S vs the main variable at one representative log-SNR
    waveform_summary_<rule>.png   R-4  r_max and sigma_eff per model x illusion; sigma_c tuning of the 64-px models

make_paper() draws them as PNG + SVG + PDF; analysis/replot.py is the command-line entry point.

Conventions: file names keep the internal identifiers and the text drawn in the figures goes through
label(); every inversion source has one fixed colour and line style (MODEL_STYLE).  The four figures
are drawn at the text width of the paper (FIG_W = 144 mm) with matplotlib's constrained layout and
saved at that size, so the PDFs are included at 100% and the font sizes (FS_*) are the printed sizes.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ display names
LABELS = {
    # inversion sources
    "sd_v1_5": "SD 1.5", "sd_v2_1": "SD 2.1", "sdxl": "SDXL",
    "sd3_medium": "SD3 Medium", "sd3_5_medium": "SD3.5 Medium", "flux_dev": "FLUX.1 [dev]",
    "pixdit_c2i_512": "PixelDiT-C", "pixdit_t2i_512": "PixelDiT-T",
    "deepfloyd_if": "DeepFloyd IF Stage I", "adm_imagenet64": "ADM (ImageNet 64)",
    # baselines
    "odog_32ppd_mirror": "ODOG", "lodog_32ppd_mirror": "LODOG", "flodog_32ppd_mirror": "FLODOG",
    "odog_16ppd_mirror": "ODOG (16 ppd)", "odog_64ppd_mirror": "ODOG (64 ppd)",
    "dogsig_grid_max": "σ-grid DoG (best σ)",
    **{f"dogsig_{k}": f"DoG, σ = {k} px" for k in (1, 2, 4, 8, 16, 32, 64)},
    # illusions
    "mach_bands": "Mach bands", "chevreul": "Chevreul", "hermann_grid": "Hermann grid",
    "grating_induction": "Grating induction", "white_illusion": "White's illusion",
    "simultaneous_contrast": "Simultaneous brightness contrast",
}
SHORT_ILLUSION = {"chevreul": "Chev", "grating_induction": "GI", "hermann_grid": "Herm", "mach_bands": "Mach",
                  "simultaneous_contrast": "SBC", "white_illusion": "White"}
# Local edge effects first, then large-scale context effects (figure M-1 / table M-1).
ILLUSION_ORDER = ("mach_bands", "chevreul", "hermann_grid", "simultaneous_contrast", "white_illusion", "grating_induction")
MAIN_VAR_LABEL = {"mach_bands": "ramp width $w$ [px]", "chevreul": "step width $w$ [px]", "hermann_grid": "corridor width $w$ [px]",
                  "grating_induction": "period $P$ [px]", "white_illusion": "stripe width $w$ [px]",
                  "simultaneous_contrast": "patch size $a$ [px]"}
# Symbol of the primary variable only (figure R-1, whose panels are too narrow for MAIN_VAR_LABEL; see table M-1).
MAIN_VAR_SYMBOL = {"mach_bands": "$w$ [px]", "chevreul": "$w$ [px]", "hermann_grid": "$w$ [px]",
                   "grating_induction": "$P$ [px]", "white_illusion": "$w$ [px]", "simultaneous_contrast": "$a$ [px]"}


def label(key) -> str:
    """Display name for a model / baseline / illusion / representative-step identifier."""
    key = str(key)
    if key.startswith("logsnr_"):
        v = float(key.split("_", 1)[1])
        num = f"{v:+g}" if v != 0 else "0"
        return "log-SNR = " + num.replace("-", "−")
    return LABELS.get(key, key)


def fmt_cell(v: float, nd: int = 2) -> str:
    """A number printed in a heatmap cell: `nd` decimals, a minus sign (U+2212) rather than a hyphen,
    and no negative zero (a value that rounds to zero is printed as 0.00)."""
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
    return s.replace("-", "−")


# ------------------------------------------------------------------ styles
# Latent DDIM (solid), latent flow matching (dash-dot), 512-px pixel flow matching (dotted), 64-px pixel DDIM (dashed).
MODEL_ORDER = ("sd_v1_5", "sd_v2_1", "sdxl", "sd3_medium", "sd3_5_medium", "flux_dev",
               "pixdit_c2i_512", "pixdit_t2i_512", "deepfloyd_if", "adm_imagenet64")
MODEL_STYLE = {"sd_v1_5": ("C0", "-"), "sd_v2_1": ("C1", "-"), "sdxl": ("C2", "-"),
               "sd3_medium": ("C4", "-."), "sd3_5_medium": ("C5", "-."), "flux_dev": ("C6", "-."),
               "pixdit_c2i_512": ("C8", ":"), "pixdit_t2i_512": ("C9", ":"),
               "deepfloyd_if": ("C3", "--"), "adm_imagenet64": ("k", "--")}
DOGSIG_ORDER = tuple(f"dogsig_{k}" for k in (1, 2, 4, 8, 16, 32, 64))


def _tint(hex_colour: str, keep: float):
    c = np.array(matplotlib.colors.to_rgb(hex_colour)); return tuple(1 - keep * (1 - c))


# Diverging map for fractions: Okabe-Ito blue (0) -> white (0.5) -> Okabe-Ito vermillion (1), both ends
# lightened so that black cell text stays readable over the whole range.
DIVERGING_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "okabe_ito_div", [_tint("#0072B2", 0.75), _tint("#0072B2", 0.30), (1, 1, 1), _tint("#D55E00", 0.30), _tint("#D55E00", 0.75)])


# ------------------------------------------------------------------ page layout
FIG_W = 144 / 25.4       # figure width [in] = text width of Royal Society Open Science (144 mm)
FS_TITLE = 8             # font sizes [pt]: panel letters and panel titles
FS_LABEL = 7             #   axis labels, colour-bar labels, legends
FS_TICK = 7              #   tick labels, numbers in heatmap entries (figure R-4)
FS_NOTE = 6              #   notes inside panels, tick labels of figure R-4c
LAYOUT_PAD = 1 / 72      # constrained layout: padding around each axes and at the figure edge [in]


def _figure(h: float):
    """A figure FIG_W wide and `h` inches high with constrained layout (labels, colour bars and legends
    are kept inside the figure, so the figure is saved at its own size)."""
    fig = plt.figure(figsize=(FIG_W, h), layout="constrained")
    fig.get_layout_engine().set(w_pad=LAYOUT_PAD, h_pad=LAYOUT_PAD)
    return fig


def _panel_label(ax, text: str, **kw):
    ax.set_title(text, loc="left", fontsize=FS_TITLE, fontweight="bold", **kw)


SAVE_SVG = False         # also write <name>.svg next to every .png (text as paths, so the SVG looks like the PNG in any viewer)
SAVE_PDF = False         # also write <name>.pdf next to every .png (vector; fonts embedded as TrueType, pdf.fonttype 42)
PDF_DPI = 300            # resolution of the images (imshow) inside the PDF; lines and text stay vector
SHOW_TITLE = True        # figure titles (suptitle); make_paper turns them off for the paper figures


def _save(fig, path: Path, dpi: int = 130, svg: bool | None = None, pdf: bool | None = None, tight: bool = True):
    """Write <path> (PNG) and, if `svg` / `pdf` (default: module flags SAVE_SVG / SAVE_PDF), <path>.svg /
    <path>.pdf next to it.  The PDF embeds its fonts as TrueType (pdf.fonttype 42; with matplotlib's default,
    Type 3, characters such as the minus sign are lost when text is extracted) and draws images at PDF_DPI.
    `tight`: crop to the drawn content (bbox_inches="tight"); False keeps the figure size (figures R-1 to R-4,
    drawn with _figure)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    fig.savefig(path, dpi=dpi, bbox_inches=bbox)
    if SAVE_SVG if svg is None else svg:
        fig.savefig(path.with_suffix(".svg"), bbox_inches=bbox)
    if SAVE_PDF if pdf is None else pdf:
        with matplotlib.rc_context({"pdf.fonttype": 42}):
            fig.savefig(path.with_suffix(".pdf"), dpi=PDF_DPI, bbox_inches=bbox)
    plt.close(fig)


# ------------------------------------------------------------------ exclusions (Methods 2.5.2)
_EXCLUSION_FLAGS = ("is_edge_condition", "is_marked_condition")


def attach_edge_flag(wf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Copy the exclusion flags from metrics_long onto the waveform table, per stimulus:
    `is_edge_condition` (Mach bands, ramp width <= 2 px at 512 px and 0 px at 64 px, every model) and `is_marked_condition`
    (main variable below the 8-px VAE cell, latent-space models only).  waveform.csv.gz does not
    carry the flags itself."""
    flags = [f for f in _EXCLUSION_FLAGS if f in df and f not in wf]
    if not flags:
        return wf
    key = ["source", "illusion", "resolution", "stem"]
    flag = df[(df.kind == "inversion") & (df.variant == "delta")].drop_duplicates(key)[key + flags]
    out = wf.merge(flag, on=key, how="left")
    for f in flags:
        out[f] = out[f].fillna(False).astype(bool)
    return out


def _drop_edge(d: pd.DataFrame) -> pd.DataFrame:
    """Drop the rows excluded by Methods 2.5.2 (edge conditions, and below-cell conditions where flagged)."""
    for f in _EXCLUSION_FLAGS:
        if f in d:
            d = d[~d[f].fillna(False).astype(bool)]
    return d


# ------------------------------------------------------------------ baseline sign map (figure R-1)
BASELINE_GROUPS = (
    ("single-scale DoG", DOGSIG_ORDER),
    ("published (32 px/deg)", ("odog_32ppd_mirror", "lodog_32ppd_mirror", "flodog_32ppd_mirror")),
)
LABEL_OFFSET_PT = 36     # figure R-1: distance of the group names from the first axes (points)
R1_ROW_IN = 0.15         # figure R-1: height of one baseline row (in)
R1_GROUP_FS = 6.5        # figure R-1: font size of the group names (pt)
ZERO_TOL = 1e-12         # figure R-1: a cell whose stimuli all have |S| below this is a response at numerical zero
BASELINE_GROUP_LABEL = {"single-scale DoG": "single-scale DoG",
                        "published (32 px/deg)": "published\n(32 px/deg)"}   # figure R-1: group names as drawn
BASELINE_ROW_LABEL = {**{f"dogsig_{k}": f"$\\sigma_c$ = {k}" for k in (1, 2, 4, 8, 16, 32, 64)},
                      "odog_32ppd_mirror": "ODOG",
                      "lodog_32ppd_mirror": "LODOG", "flodog_32ppd_mirror": "FLODOG"}


def plot_baseline_sign(df: pd.DataFrame, outdir: Path, fname: str = "baseline_sign.png", groups=BASELINE_GROUPS,
                       resolutions=(512, 64)):
    """Figure R-1: sign of every DoG-family baseline (rows, two groups separated by a line) as a
    function of the main variable of each illusion (columns), one panel per illusion; one row of
    panels per resolution, (a) 512 px and (b) 64 px.  Entry = fraction of stimuli (contrast x shift
    x direction) with S in the human direction.  Baselines have a single output, so there is no step; the
    only exclusion is the Mach edge conditions (Methods 2.5.2).  The sign of these baselines does
    not depend on contrast (the single-σ DoG is linear; ODOG,
    LODOG and FLODOG divide by a positive normaliser), so an entry strictly between 0 and 1 comes
    from the shifted or mirrored replicates and is shown by colour alone.  An entry whose stimuli all
    have |S| < ZERO_TOL is a response at numerical zero, whose sign is set by rounding (the σ = 1
    row for GI at 64 px); it is left uncoloured and hatched.  The x axes give the symbol of the
    main variable only (MAIN_VAR_SYMBOL); one colour bar below (b) serves both rows."""
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [src for _, g in groups for src in g]
    d = df[(df.kind == "baseline") & (df.variant == "delta") & (~df.is_diag) & df.source.isin(rows)].copy()
    if "is_edge_condition" in d:
        d = d[~d["is_edge_condition"].fillna(False).astype(bool)]
    if d.empty:
        return
    ills = [i for i in ILLUSION_ORDER if i in set(d.illusion)]
    resolutions = [r for r in resolutions if r in set(d.resolution)]
    cmap = DIVERGING_CMAP
    h_row = R1_ROW_IN * len(rows) + 0.75          # panels + titles + x tick labels + x label
    fig = _figure(h_row * len(resolutions) + 0.45)  # + colour bar
    subfigs = np.atleast_1d(fig.subfigures(len(resolutions), 1, height_ratios=[h_row] * (len(resolutions) - 1) + [h_row + 0.45]))
    im = None
    for k, (sf, res) in enumerate(zip(subfigs, resolutions)):
        dr = d[d.resolution == res]
        widths = [max(dr[dr.illusion == i].main_value.nunique(), 1) for i in ills]
        axes = np.atleast_1d(sf.subplots(1, len(ills), sharey=True, gridspec_kw={"width_ratios": widths}))
        for ax, ill in zip(axes, ills):
            g = dr[dr.illusion == ill]; ws = sorted(g.main_value.unique())
            mat = np.full((len(rows), len(ws)), np.nan)
            zero = np.zeros(mat.shape, dtype=bool)
            for i, src in enumerate(rows):
                for j, w in enumerate(ws):
                    v = g[(g.source == src) & (g.main_value == w)].S
                    if len(v):
                        if v.abs().max() < ZERO_TOL:
                            zero[i, j] = True          # left uncoloured (NaN) and hatched
                        else:
                            mat[i, j] = (v > 0).mean()
            im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap, aspect="auto")
            for i, j in zip(*np.nonzero(zero)):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="0.4", lw=0))
            ax.set_xticks(range(len(ws))); ax.set_xticklabels([f"{w:g}" for w in ws], fontsize=FS_TICK, rotation=90)
            ax.set_xlabel(MAIN_VAR_SYMBOL[ill], fontsize=FS_LABEL, labelpad=2)
            ax.set_title(SHORT_ILLUSION.get(ill, ill), fontsize=FS_TITLE, pad=3)
            ax.tick_params(length=2, pad=1.5)
            y0 = 0
            for _, g_ in groups[:-1]:
                y0 += len(g_); ax.axhline(y0 - 0.5, color="k", lw=0.8)
        axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([BASELINE_ROW_LABEL.get(r, label(r)) for r in rows], fontsize=FS_TICK)
        sf.align_xlabels(axes)                    # x labels on one line although the tick labels differ in length
        y0 = 0
        # Group names and the panel label sit a fixed distance (points) left of the first axes, so that
        # they line up in (a) and (b) although the first panels differ in width.
        for name, g_ in groups:
            axes[0].annotate(BASELINE_GROUP_LABEL.get(name, name), xy=(0, y0 + len(g_) / 2 - 0.5), xycoords=axes[0].get_yaxis_transform(),
                             xytext=(-LABEL_OFFSET_PT, 0), textcoords="offset points",
                             ha="right", va="center", rotation=90, fontsize=R1_GROUP_FS, linespacing=1.0, multialignment="center")
            y0 += len(g_)
        axes[0].annotate(f"({'abcdef'[k]})  {res} px", xy=(0, 1), xycoords="axes fraction",
                         xytext=(-LABEL_OFFSET_PT - 16, 3), textcoords="offset points",
                         ha="left", va="bottom", fontsize=FS_TITLE, fontweight="bold")
        if k == len(resolutions) - 1:
            cb = sf.colorbar(im, ax=axes.tolist(), location="bottom", shrink=0.35, aspect=30, pad=0.02)
            cb.set_label("fraction in the human direction", fontsize=FS_LABEL)
            cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    _save(fig, outdir / fname, tight=False)


# ------------------------------------------------------------------ direction summary (figure R-2)
REP_RULES = ("logsnr_4", "logsnr_2", "logsnr_0", "logsnr_-2")
R2_ROW_IN = 0.18          # figure R-2: height of one model row (in); with square entries (aspect "equal") the panels then fill the width
R2_CELL_FS = 5.0          # figure R-2: font size of the numbers in the entries (pt); the colour carries the value as well
R2_WSPACE = 0.03          # figure R-2: gap between panels (constrained layout, fraction of the figure width)
R2_NCOLS = None           # figure R-2: panels per row; None: all panels in one row (otherwise they wrap onto further rows)


def plot_direction_summary(df: pd.DataFrame, reps: pd.DataFrame, outdir: Path, models=MODEL_ORDER,
                           fname: str = "direction_summary.png", rules=REP_RULES):
    """Figure R-2: direction agreement rate (fraction of stimuli with S > 0; main set, excluded
    conditions of Methods 2.5.2 dropped) per model x illusion at each representative log-SNR.
    `models` selects and orders the rows; `rules` selects and orders the panels (None: every
    logsnr_* rule present in `reps`).  Layout: FIG_W wide, R2_NCOLS panels per row (None: one row),
    R2_WSPACE between panels, illusion names written vertically, one colour bar below the panels."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = _drop_edge(df[(df.kind == "inversion") & (df.variant == "delta") & (~df.is_diag)])
    present = {r for r in reps.rule if r.startswith("logsnr_")}
    if rules is None:
        rules = sorted(present, key=lambda r: -float(r.split("_")[1]))
    else:
        rules = [r for r in rules if r in present]
    ills = [i for i in ILLUSION_ORDER if i in set(d.illusion)]; models = [m for m in models if m in set(d.source)]
    if not models or not rules:
        return
    ncols = len(rules) if R2_NCOLS is None else min(R2_NCOLS, len(rules))
    nrows = -(-len(rules) // ncols)
    fig = _figure(nrows * (R2_ROW_IN * len(models) + 0.62) + 0.42)
    fig.get_layout_engine().set(wspace=R2_WSPACE)
    axes = fig.subplots(nrows, ncols, squeeze=False, sharey=True)
    panels = axes.ravel()[:len(rules)]
    for ax in axes.ravel()[len(rules):]:
        ax.set_visible(False)                  # unused places in the last row
    for k, (ax, rule) in enumerate(zip(panels, rules)):
        mat = np.full((len(models), len(ills)), np.nan)
        for i, m in enumerate(models):
            for j, ill in enumerate(ills):
                rr = reps[(reps.source == m) & (reps.illusion == ill) & (reps.rule == rule)].dropna(subset=["step"])
                if rr.empty:
                    continue
                g = d[(d.source == m) & (d.illusion == ill) & (d.step == int(rr.iloc[0].step))]
                if len(g):
                    mat[i, j] = (g.S > 0).mean()
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=DIVERGING_CMAP, aspect="equal")   # square entries
        for i in range(len(models)):
            for j in range(len(ills)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center_baseline", fontsize=R2_CELL_FS)
        ax.set_xticks(range(len(ills))); ax.set_xticklabels([SHORT_ILLUSION.get(x, x) for x in ills], fontsize=FS_TICK, rotation=90)
        ax.set_yticks(range(len(models)))
        ax.tick_params(length=2, pad=1.5)
        if k % ncols == 0:                      # model names at the start of each row
            ax.set_yticklabels([label(m) for m in models], fontsize=FS_TICK)
        else:
            ax.tick_params(axis="y", left=False)
        ax.set_title(label(rule), fontsize=FS_TITLE, pad=3)
    cb = fig.colorbar(im, ax=panels.tolist(), location="bottom", shrink=0.35, aspect=30, pad=0.02)
    cb.set_label("direction agreement rate", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    if SHOW_TITLE:
        fig.suptitle("direction agreement (main set, below-cell and Mach edge conditions excluded)", fontsize=FS_TITLE)
    _save(fig, outdir / fname, tight=False)


# ------------------------------------------------------------------ S vs main variable (figure R-3)
# Models that do not set a panel's y-limits (their curves are still drawn; off-scale maxima are printed).
OFFSCALE_DEFAULT = {"chevreul": ("pixdit_c2i_512",), "hermann_grid": ("pixdit_c2i_512",),
                    "simultaneous_contrast": ("pixdit_c2i_512", "pixdit_t2i_512", "deepfloyd_if", "adm_imagenet64")}
# Explicit y-limits per panel, (ymin, ymax); None keeps the automatic value.
YLIM_DEFAULT = {"simultaneous_contrast": (None, 0.30)}
R3_AXES_H = 1.0           # figure R-3: height of the axes of one row of panels (in); titles and x labels add 0.45 in
R3_LEGEND_H = 0.90        # figure R-3: height of the row below the panels with the legend and the box on off-scale curves (in)
R3_BOX_LOC = "lower right" # figure R-3: place of the box on off-scale curves in the row below the panels
R3_HSPACE = 0.035         # figure R-3: gap between the rows (constrained layout, fraction of the figure height)


def plot_s_panel(df: pd.DataFrame, reps: pd.DataFrame, outdir: Path, rule: str = "logsnr_0",
                 models=MODEL_ORDER, fname: str | None = None, offscale=OFFSCALE_DEFAULT, ylim=YLIM_DEFAULT):
    """Figure R-3: S (luminance units, mean over contrast x shift x mirrored replicate) versus the
    main variable, one panel per illusion, every model at its representative step for `rule`.
    the main variable of the 64-px models is in pixels of the 64-px image; below-cell conditions (latent-space models only)
    are drawn with open markers.  Mach edge conditions (ramp width 0-2 px at 512 px, 0 px at 64 px) are not drawn.
    `offscale` maps illusion -> models that do not set that panel's y-limits; where such a model
    leaves the axes its maximum |S| is listed, one line per illusion, in a box below the legend.  The legend sits below the panels in four
    columns, one per group of models (MODEL_ORDER: latent DDIM, latent flow matching, pixel flow
    matching, pixel DDIM)."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = df[(df.kind == "inversion") & (df.variant == "delta") & (~df.is_diag)]
    if "is_edge_condition" in d:
        d = d[~d["is_edge_condition"].fillna(False).astype(bool)]
    ills = [i for i in ILLUSION_ORDER if i in set(d.illusion)]
    fig = _figure(2 * (R3_AXES_H + 0.45) + R3_LEGEND_H + 0.2)
    fig.get_layout_engine().set(hspace=R3_HSPACE)
    axd = fig.subplot_mosaic([["0", "1", "2"], ["3", "4", "5"], ["key", "key", "key"]],
                             height_ratios=[R3_AXES_H, R3_AXES_H, R3_LEGEND_H])
    axes = np.array([axd[str(k)] for k in range(6)]).reshape(2, 3)
    key = axd["key"]; key.set_axis_off()       # the row below the panels holds the legend and the note
    off_notes = []             # maxima of the off-scale curves, written below the legend (the panels have no room for them)
    for ax, ill in zip(axes.ravel(), ills):
        g_ill = d[d.illusion == ill]
        lo, hi = 0.0, 0.0; clipped = []; off = set(offscale.get(ill, ()))
        for src in models:
            gm = g_ill[g_ill.source == src]
            if gm.empty:
                continue
            res = int(gm.resolution.iloc[0])
            rr = reps[(reps.source == src) & (reps.illusion == ill) & (reps.resolution == res) & (reps.rule == rule)].dropna(subset=["step"])
            if rr.empty:
                continue
            gs = gm[gm.step == int(rr.iloc[0].step)]
            c = gs.groupby("main_value")["S"].mean()
            marked = gs.groupby("main_value")["is_marked_condition"].apply(lambda v: bool(v.fillna(False).astype(bool).any()))
            col, ls = MODEL_STYLE.get(src, ("k", "-"))
            if src in off:
                clipped.append((src, float(np.nanmax(np.abs(c.values)))))
            else:
                lo, hi = min(lo, float(np.nanmin(c.values))), max(hi, float(np.nanmax(c.values)))
            ax.plot(c.index, c.values, ls, color=col, lw=1.0, label=label(src))
            full = np.array([not marked.get(x, False) for x in c.index], dtype=bool)
            ax.plot(c.index[full], c.values[full], "o", color=col, ms=3)
            ax.plot(c.index[~full], c.values[~full], "o", color=col, ms=3, mfc="white", mew=0.8)
        ax.axhline(0, color="k", lw=0.5); ax.set_xscale("log", base=2)
        xs = g_ill.main_value.dropna()
        ax.set_xticks([2.0 ** k for k in range(int(np.log2(xs.min())), int(np.log2(xs.max())) + 1)])  # every level
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))   # plain numbers, not 2^k
        ax.xaxis.set_minor_formatter(NullFormatter())
        pad = 0.08 * (hi - lo) if hi > lo else 0.01
        y0, y1 = ylim.get(ill, (None, None))
        lo, hi = (lo - pad if y0 is None else y0), (hi + pad if y1 is None else y1)
        ax.set_ylim(lo, hi)
        note = [f"{label(src)} {m:.2f}" for src, m in clipped if m > hi or -m < lo]
        if note:
            off_notes.append(f"{SHORT_ILLUSION.get(ill, ill)}: " + ", ".join(note))
        ax.set_xlabel(MAIN_VAR_LABEL[ill], fontsize=FS_LABEL, labelpad=2)
        ax.set_title(SHORT_ILLUSION.get(ill, ill), fontsize=FS_TITLE, pad=3)
        ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("$S$ [luminance units]", fontsize=FS_LABEL, labelpad=2)
    h, l = axes[1, 2].get_legend_handles_labels()
    # four columns filled column by column: SD 1.5-SDXL | SD3 Medium-FLUX.1 | PixelDiT-C, -T | DeepFloyd, ADM
    models_key = key.legend(h, l, loc="upper center", ncol=4, fontsize=FS_LABEL, frameon=False, borderaxespad=0.0,
                            handlelength=2.6, columnspacing=1.2, labelspacing=0.3)
    if off_notes:
        # a framed box with a bold title and one bulleted line per illusion (text only: the entries have empty handles)
        key.add_artist(models_key)
        blank = [matplotlib.lines.Line2D([], [], lw=0) for _ in off_notes]
        box = key.legend(blank, [f"\u2022 {n}" for n in off_notes], title="Off-scale curves (maximum $\\boldsymbol{|S|}$)",
                         loc=R3_BOX_LOC, alignment="left", fontsize=FS_NOTE,
                         title_fontproperties={"size": FS_NOTE, "weight": "bold"},
                         handlelength=0, handletextpad=0, labelspacing=0.25,
                         borderaxespad=0.0, borderpad=0.5, frameon=True, fancybox=False, edgecolor="0.6")
        box.get_frame().set_linewidth(0.5)
    if SHOW_TITLE:
        fig.suptitle(f"S versus main variable at {label(rule)}", fontsize=FS_TITLE)
    _save(fig, outdir / (fname or f"s_panel_{rule}.png"), tight=False)


# ------------------------------------------------------------------ waveform summary (figure R-4)
TUNING_MODELS = ("deepfloyd_if", "adm_imagenet64")
TUNING_SIGMAS = (1, 2, 4, 8, 16, 32, 64)


def tuning_table(wf: pd.DataFrame, reps: pd.DataFrame, rule: str = "logsnr_0", models=TUNING_MODELS) -> pd.DataFrame:
    """Median and interquartile range over stimuli of r_K1 against the single-sigma templates
    dogsig_<sigma>, per (source, illusion, sigma_c), at the representative step `rule`.
    Same population as the R-4 heatmaps (main set, excluded conditions dropped)."""
    r = reps[reps.rule == rule].dropna(subset=["step"]).copy(); r["step"] = r["step"].astype(int)
    d = _drop_edge(wf[(~wf.is_diag.astype(bool)) & wf.source.isin(models) & wf.template.str.match(r"dogsig_\d+$")]).copy()
    d = d.merge(r[["source", "illusion", "resolution", "step"]], on=["source", "illusion", "resolution", "step"], how="inner")
    d["sigma_c"] = d.template.str.slice(7).astype(int)
    g = d.groupby(["source", "illusion", "sigma_c"]).r_K1
    return (g.quantile(0.25).rename("q25").to_frame().join(g.median().rename("median"))
             .join(g.quantile(0.75).rename("q75")).join(g.size().rename("n")).reset_index())


R4_ROW_IN = 0.17          # figure R-4: height of one model row of (a) and (b) (in)
R4_TUNING_H = 0.95        # figure R-4: height of the axes of (c) (in)
R4_WSPACE = 0.02          # figure R-4: gap between (a), its colour bar and (b) (fraction of the mean panel width)


def plot_waveform_summary(wf: pd.DataFrame, reps: pd.DataFrame, outdir: Path, rule: str = "logsnr_0",
                          models=MODEL_ORDER, fname: str | None = None, sigma_grid=(1, 64),
                          r_min: float = 0.5, min_frac: float = 0.5, tuning_models=TUNING_MODELS):
    """Figure R-4 at one representative point.  (a) median of r_max, the residual waveform
    correlation r_K1 with the best single-sigma DoG (template dogsig_grid_max), over all stimuli,
    models x illusions.  (b) median effective scale sigma_eff (px, log2 colour scale) over the
    stimuli with r_max >= `r_min` only (Methods 2.5.3); an entry is left blank, with the qualifying fraction
    printed in grey, when fewer than `min_frac` of its stimuli qualify.  Among qualifying
    stimuli, entries where more than half sit at an end of the sigma grid are hatched and the
    printed value is prefixed with <= or >=.  (c) sigma_c tuning curves of r_K1 (median, IQR)
    for `tuning_models`, one panel per illusion.  `wf` is waveform.csv.gz with the exclusion
    flags attached (attach_edge_flag); the excluded conditions of Methods 2.5.2 are dropped from
    every panel.  Representative steps come from `reps` (source, illusion, resolution, rule, step).
    Layout: (a)(b) and (c) are two sub-figures of the same width, so (c), with its axis labels,
    spans the width of (a)(b) with their model names and colour bars."""
    outdir.mkdir(parents=True, exist_ok=True)
    r = reps[reps.rule == rule].dropna(subset=["step"]).copy(); r["step"] = r["step"].astype(int)
    d = _drop_edge(wf[(wf.template == "dogsig_grid_max") & (~wf.is_diag.astype(bool))])
    d = d.merge(r[["source", "illusion", "resolution", "step"]], on=["source", "illusion", "resolution", "step"], how="inner")
    if d.empty:
        return
    ills = [i for i in ILLUSION_ORDER if i in set(d.illusion)]; models = [m for m in models if m in set(d.source)]
    tab = tuning_table(wf, reps, rule, tuning_models)
    tuning_models = [m for m in tuning_models if m in set(tab.source)]
    rmat = np.full((len(models), len(ills)), np.nan); smat = rmat.copy(); emat = rmat.copy(); fmat = rmat.copy()
    for i, m in enumerate(models):
        for j, ill in enumerate(ills):
            g = d[(d.source == m) & (d.illusion == ill)]
            if len(g):
                rmat[i, j] = g.r_K1.median()
                q = g[g.r_K1 >= r_min]                      # sigma_eff is reported only where the form is DoG-like
                fmat[i, j] = len(q) / len(g)
                if fmat[i, j] >= min_frac and len(q):
                    smat[i, j] = q.sigma_eff_interp.median()
                    emat[i, j] = q.at_grid_edge.astype(bool).mean()
    h_top = R4_ROW_IN * len(models) + 0.42
    h_bot = R4_TUNING_H + 0.62 if tuning_models else 0.0
    fig = _figure(h_top + h_bot)
    if tuning_models:
        top, bot = fig.subfigures(2, 1, height_ratios=[h_top, h_bot])
    else:
        top, bot = fig, None
    axes = top.subplots(1, 2, sharey=True, gridspec_kw={"wspace": R4_WSPACE})
    # (a): r_max
    ax = axes[0]
    _panel_label(ax, "(a)")
    seq = matplotlib.colors.LinearSegmentedColormap.from_list("okabe_ito_seq", [DIVERGING_CMAP(0.5), DIVERGING_CMAP(1.0)])
    im0 = ax.imshow(rmat, vmin=0, vmax=1, cmap=seq, aspect="auto")
    for i in range(len(models)):
        for j in range(len(ills)):
            if np.isfinite(rmat[i, j]):
                ax.text(j, i, fmt_cell(rmat[i, j]), ha="center", va="center_baseline", fontsize=FS_TICK)
    ax.set_title("$r_{\\max}$ (best single-scale DoG)", fontsize=FS_LABEL, pad=3)
    cb = top.colorbar(im0, ax=ax, shrink=0.9, pad=0.02, aspect=20)
    cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    # (b): sigma_eff, log2 scale
    ax = axes[1]
    _panel_label(ax, "(b)")
    lo, hi = np.log2(sigma_grid[0]), np.log2(sigma_grid[1])
    im1 = ax.imshow(np.log2(smat), vmin=lo, vmax=hi, cmap="Greys", aspect="auto")
    for i in range(len(models)):
        for j in range(len(ills)):
            if np.isfinite(smat[i, j]):
                edge = emat[i, j] > 0.5
                v = smat[i, j]
                txt = (f"≤{sigma_grid[0]:g}" if v <= sigma_grid[0] * 1.05 else f"≥{sigma_grid[1]:g}" if v >= sigma_grid[1] * 0.95 else f"{v:.0f}") if edge else f"{v:.0f}"
                dark = np.log2(v) > (lo + hi) / 2
                ax.text(j, i, txt, ha="center", va="center_baseline", fontsize=FS_TICK, color="white" if dark else "black")
                if edge:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="0.5", lw=0))
            elif np.isfinite(fmat[i, j]):
                ax.text(j, i, f"{100 * fmat[i, j]:.0f}%", ha="center", va="center_baseline", fontsize=FS_NOTE, color="0.55")
    ax.set_title(f"$\\sigma_{{\\mathrm{{eff}}}}$ [px], $r_{{\\max}} \\geq {r_min:g}$ only", fontsize=FS_LABEL, pad=3)
    cb = top.colorbar(im1, ax=ax, shrink=0.9, pad=0.02, aspect=20)
    ticks = [k for k in range(int(lo), int(hi) + 1)]; cb.set_ticks(ticks); cb.set_ticklabels([f"{2 ** k:g}" for k in ticks])
    cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    for ax in axes:
        ax.set_xticks(range(len(ills))); ax.set_xticklabels([SHORT_ILLUSION.get(i, i) for i in ills], fontsize=FS_TICK)
        ax.set_yticks(range(len(models))); ax.set_yticklabels([label(m) for m in models], fontsize=FS_TICK)
        ax.tick_params(length=2, pad=1.5)
    axes[1].tick_params(labelleft=False, left=False)
    # (c): sigma_c tuning curves, one panel per illusion
    if tuning_models:
        bax = np.atleast_1d(bot.subplots(1, len(ills), sharey=True, gridspec_kw={"wspace": 0.0}))
        for k, (ax, ill) in enumerate(zip(bax, ills)):
            ax.axhline(0, color="0.6", lw=0.5); ax.axhline(r_min, color="0.85", lw=0.5, ls=":")
            for m in tuning_models:
                t = tab[(tab.source == m) & (tab.illusion == ill)].sort_values("sigma_c")
                if t.empty:
                    continue
                c, ls = MODEL_STYLE[m]
                ax.fill_between(t.sigma_c, t.q25, t.q75, color=c, alpha=0.12, lw=0)
                ax.plot(t.sigma_c, t["median"], color=c, ls=ls, lw=1.0, marker="o", ms=2.2, label=label(m))
            ax.set_xscale("log", base=2); ax.set_xticks(TUNING_SIGMAS); ax.minorticks_off()
            # every sigma_c has a tick; every other one is numbered (the panels are about 55 pt wide)
            ax.set_xticklabels([str(v) if n % 2 == 0 else "" for n, v in enumerate(TUNING_SIGMAS)], fontsize=FS_NOTE)
            ax.set_ylim(-0.6, 1.0); ax.tick_params(axis="y", labelsize=FS_NOTE)
            ax.tick_params(length=2, pad=1.5)
            if k > 0:
                ax.tick_params(axis="y", left=False)
            ax.set_title(SHORT_ILLUSION.get(ill, ill), fontsize=FS_LABEL, pad=3)
            ax.set_xlabel("$\\sigma_c$ [px]", fontsize=FS_LABEL, labelpad=1.5)
        bax[0].set_ylabel("$r_{K1}$", fontsize=FS_LABEL, labelpad=1.5)
        _panel_label(bax[0], "(c)", pad=3)    # the pad is shared by the titles of an axes
        h, l = next(((h, l) for h, l in (ax.get_legend_handles_labels() for ax in bax) if l), ([], []))
        if l:
            bot.legend(h, l, fontsize=FS_LABEL, frameon=False, loc="outside lower center", ncol=len(l), handlelength=2.6)
    if SHOW_TITLE:
        fig.suptitle(f"residual form versus single-σ DoG at {label(rule)}", fontsize=FS_TITLE)
    _save(fig, outdir / (fname or f"waveform_summary_{rule}.png"), tight=False)


# ------------------------------------------------------------------ entry point
PAPER_FIGURES = ("R1", "R2", "R3", "R4")


def make_paper(df, wf, reps, outdir: Path, figures=PAPER_FIGURES, rule: str = "logsnr_0"):
    """Figures R-1 .. R-4 into `outdir`, PNG + SVG + PDF.  `wf` may be None (R-4 is then skipped).
    `rule` is the representative point of R-3 and R-4; R-2 shows the points in REP_RULES."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    if wf is not None:
        wf = attach_edge_flag(wf, df)
    global SAVE_SVG, SAVE_PDF, SHOW_TITLE
    prev, SAVE_SVG = SAVE_SVG, True
    prev_pdf, SAVE_PDF = SAVE_PDF, True
    prev_title, SHOW_TITLE = SHOW_TITLE, False
    try:
        for name in figures:
            if name == "R1":
                plot_baseline_sign(df, outdir)
            elif name == "R2":
                plot_direction_summary(df, reps, outdir)
            elif name == "R3":
                plot_s_panel(df, reps, outdir, rule=rule)
            elif name == "R4":
                if wf is None:
                    print("R4: waveform table not loaded, skipped"); continue
                plot_waveform_summary(wf, reps, outdir, rule=rule)
            else:
                raise ValueError(f"unknown figure {name!r}; choose from {PAPER_FIGURES}")
    finally:
        SAVE_SVG, SAVE_PDF, SHOW_TITLE = prev, prev_pdf, prev_title
    print(f"paper figures written to {outdir}")
