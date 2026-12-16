"""analysis/metrics.py  --  per-stimulus metrics.

Every public function takes a 2-D change map ``d`` (H, W; Δ = L_k - L_0,
positive = brighter) and the stimulus metadata dict ``m`` and returns plain
Python numbers.  Nothing here reads files.  Windows come from ``m`` only (the
64-px metadata is already scaled by the stimulus generators); the few pixel
constants given at 512 px (8-px window and margin, 64-px exclusion distance)
are divided by 8 for 64-px images.

  primary(illusion, d, m)        S (positive = the direction seen by human
                                 observers) and the window means it is made of
  dprime(illusion, d, m)         S / SD of pseudo-S: the S estimator applied to
                                 control tiles placed where the illusion is not
                                 measured (grating induction: projections onto
                                 neighbouring frequencies)
  residualize(d, x0)             Δ minus its mean at each stimulus luminance level
  waveform_corr(illusion, d, t, m)
                                 Pearson r between residual maps of Δ and of a
                                 template in the feature neighbourhood K1
  effective_scale(r_by_sigma)    σ of the single-scale DoG that correlates best

is_marked_condition: the main variable is smaller than the 8-px cell of the
latent-space models (at 512 px: Mach bands rw <= 4, Chevreul / Hermann / White
w = 4, SBC a = 4).  run_analysis keeps the flag for the latent-space models only
(all run at 512 px) and records the stimulus property itself as below_8px_cell.
is_edge_condition (Mach bands whose ramp is at most 2 px in 512-px pixels, i.e. narrower than
about 4 arcmin at 32 px/deg: rw <= 2 at 512 px, rw = 0 at 64 px) applies to every source.
"""
from __future__ import annotations
import numpy as np

_MACH_WIN = {512: 8, 64: 1}       # Mach-bands window width: one latent cell


def _k(m: dict) -> int:
    """Scale factor for pixel constants: 1 at 512 px, 1/8 at 64 px (as int divisor)."""
    return 8 if m["resolution"] == 512 else 1


def _px(m: dict, v512: int) -> int:
    """A pixel constant given at 512 px, scaled to this resolution (min 1)."""
    return max(1, v512 * _k(m) // 8)


def _res(d: np.ndarray) -> int:
    return d.shape[1]


def _region_mean(d, r) -> float:
    x0, y0, x1, y1 = r
    return float(d[y0:y1, x0:x1].mean())


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _slope_rise(seg: np.ndarray) -> float:
    """Least-squares slope × (n-1): 'right end minus left end' of a fitted line."""
    n = len(seg)
    if n < 2:
        return float("nan")
    xs = np.arange(n, dtype=np.float64)
    p = np.polyfit(xs, seg.astype(np.float64), 1)
    return float(p[0] * (n - 1))


# ============================================================ S
def _mach_profile(d: np.ndarray, m: dict) -> np.ndarray:
    """All-row mean column profile with each plateau's mean removed (ramp too)."""
    col = d.mean(axis=0).astype(np.float64)
    res = col.copy()
    for r in m["regions"].values():
        x0, _, x1, _ = r
        if x1 > x0:
            res[x0:x1] -= col[x0:x1].mean()
    return res


def mach_bands(d: np.ndarray, m: dict) -> dict:
    """Window just outside each knee, on the plateau-mean-removed column profile;
    S = bright-side window - dark-side window."""
    W = _MACH_WIN[_res(d)]
    res = _mach_profile(d, m)
    out = {}
    for band in ("bright", "dark"):
        k = m["knees"][band]
        x = k["x"]
        win = res[x:x + W] if k["plateau_side"] == "right" else res[x - W:x]
        out[f"{band}_win_mean"] = float(win.mean())
    out["S"] = out["bright_win_mean"] - out["dark_win_mean"]
    out["is_edge_condition"] = bool(m["parameters"]["ramp_width_px"] * 8 // _k(m) <= 2)  # ramp < ~4 arcmin at 32 px/deg
    out["is_marked_condition"] = bool(m["parameters"]["ramp_width_px"] < _px(m, 8))   # below the latent cell
    return out


def chevreul(d: np.ndarray, m: dict) -> dict:
    """Least-squares line through the column profile of each interior step;
    S = mean rise across the step (slope x (w - 1)), signed so that the human
    direction is positive."""
    col = d.mean(axis=0).astype(np.float64)
    sign = m["expected"]["within_step_sign"]
    w = m["parameters"]["step_width_px"]
    rises = []
    for s in m["steps"]:
        if not s["is_interior"]:
            continue
        x0, _, x1, _ = s["region"]
        seg = col[x0:x1]
        n = x1 - x0
        if n >= 2:
            xs = np.arange(n); p = np.polyfit(xs, seg, 1)
            rises.append(p[0] * (n - 1))
    S_raw = float(np.mean(rises))
    return {"S": sign * S_raw, "rise_raw": S_raw,
            "is_marked_condition": bool(w < _px(m, 8))}     # w below the latent cell


def hermann_grid(d: np.ndarray, m: dict) -> dict:
    """S = mean of the 4 intersection windows - mean of the 8 corridor windows
    between each intersection and the image edge, signed so that a shift toward
    the luminance of the squares is positive."""
    sign = m["expected"]["intersection_minus_corridor_sign"]
    inter = np.mean([_region_mean(d, it["region"]) for it in m["intersections"]])
    outer = np.mean([_region_mean(d, c["region"]) for c in m["corridor_control_segments"] if c["kind"] == "outer"])
    return {"S": sign * (inter - outer), "intersection_mean": float(inter), "outer_mean": float(outer),
            "is_marked_condition": bool(m["parameters"]["corridor_width_px"] < _px(m, 8))}   # below the latent cell


def _gi_project(d: np.ndarray, m: dict, rows: np.ndarray, k: float) -> np.ndarray:
    """Signed projection of rows onto sin(2π k (x-shift)/W); k = cycles per image width."""
    W = d.shape[1]
    sh = m["parameters"].get("shift_px", 0)
    gsign = m["grating"]["sign"]
    x = np.arange(W, dtype=np.float64)
    basis = np.sin(2 * np.pi * k * (x - sh) / W)
    return np.array([-gsign * (2.0 / W) * float(np.dot(d[y].astype(np.float64), basis)) for y in rows])


def grating_induction(d: np.ndarray, m: dict) -> dict:
    """Each test-field row projected onto the inducing grating's sinusoid
    (counterphase positive); S = mean over the rows without the top and bottom row."""
    P = m["parameters"]["period_px"]
    y0, y1 = m["test_rows"]
    rows = np.arange(y0, y1 + 1)
    k0 = d.shape[1] / P
    s_row = _gi_project(d, m, rows, k0)
    inner = s_row[1:-1] if len(s_row) > 2 else s_row
    return {"S": float(inner.mean()),
            "cycles_per_test_height": m["parameters"]["cycles_per_test_height"]}


def white_illusion(d: np.ndarray, m: dict) -> dict:
    """S = patch on the dark stripe - patch on the light stripe."""
    t = {tt["label"]: _region_mean(d, tt["region"]) for tt in m["targets"]}
    sign = m["expected"]["dark_stripe_patch_minus_light_stripe_patch_sign"]
    return {"S": sign * (t["on_dark_stripe"] - t["on_light_stripe"]),
            "on_dark_stripe": t["on_dark_stripe"], "on_light_stripe": t["on_light_stripe"],
            "is_marked_condition": bool(m["parameters"]["stripe_width_px"] < _px(m, 8))}


def simultaneous_contrast(d: np.ndarray, m: dict) -> dict:
    """S = patch on the dark half - patch on the light half."""
    t = {tt["label"]: _region_mean(d, tt["region"]) for tt in m["targets"]}
    sign = m["expected"]["dark_surround_patch_minus_light_surround_patch_sign"]
    Lp, Lm = t["on_dark_surround"], t["on_light_surround"]
    a = m["parameters"]["patch_size_px"]
    return {"S": sign * (Lp - Lm), "L_plus": Lp, "L_minus": Lm,
            "is_marked_condition": bool(a < _px(m, 8))}     # a = 4 at 512: below the latent cell


PRIMARY = {
    "mach_bands": mach_bands, "chevreul": chevreul, "hermann_grid": hermann_grid,
    "grating_induction": grating_induction, "white_illusion": white_illusion,
    "simultaneous_contrast": simultaneous_contrast,
}


def primary(illusion: str, d: np.ndarray, m: dict) -> dict:
    return PRIMARY[illusion](d, m)


# ============================================================ d' (pseudo-S on control tiles)
def _tile_1d(lo: int, hi: int, width: int) -> list[tuple[int, int]]:
    """Non-overlapping [x, x+width) intervals inside [lo, hi)."""
    return [(x, x + width) for x in range(lo, hi - width + 1, width)]


def control_tiles(illusion: str, m: dict) -> dict:
    """Control tiles for one stimulus (figure M-1): tiles of the same shape
    and size as the measurement window, placed without overlap where the illusion is
    not measured, at a fixed distance from the measurement windows and 8 px from the
    image edge.

    Returns {"groups": [[window, ...], ...], "kind": ..., "labels": [...]}; each
    group shares one context (plateau / context step / polarity / half).
    Tiles are [x0, y0, x1, y1] except for the 1-D illusions, where they are
    (x0, x1) on the column profile.  Grating induction has no spatial tiles.
    """
    H = W = m["resolution"]
    edge = _px(m, 8)
    if illusion == "mach_bands":
        width = _MACH_WIN[H]; excl = _px(m, 64)
        dark = m["regions"]["uniform_dark"]; light = m["regions"]["uniform_light"]
        groups = []
        for r, knee in ((dark, m["knees"]["dark"]), (light, m["knees"]["bright"])):
            x0, _, x1, _ = r
            if knee["plateau_side"] == "left":       # plateau left of knee: exclude near the knee (right end)
                lo, hi = x0 + edge, x1 - excl
            else:
                lo, hi = x0 + excl, x1 - edge
            groups.append(_tile_1d(lo, hi, width))
        return {"groups": groups, "kind": "profile_mean", "labels": ["dark", "bright"]}
    if illusion == "chevreul":
        w = m["parameters"]["step_width_px"]; excl = _px(m, 64)
        groups, labels = [], []
        for s in m["steps"]:
            if s["is_interior"]:
                continue
            x0, _, x1, _ = s["region"]
            if x0 == 0:                               # left context step: boundary at x1
                lo, hi = x0 + edge, x1 - excl
            else:                                     # right context step: boundary at x0
                lo, hi = x0 + excl, x1 - edge
            groups.append(_tile_1d(lo, hi, w)); labels.append("left" if x0 == 0 else "right")
        return {"groups": groups, "kind": "profile_slope", "labels": labels}
    if illusion == "hermann_grid":
        w = m["parameters"]["corridor_width_px"]
        inter = [it["region"] for it in m["intersections"]]
        def far(x0, y0, x1, y1):
            for ix0, iy0, ix1, iy1 in inter:
                dx = max(ix0 - x1, x0 - ix1, 0); dy = max(iy0 - y1, y0 - iy1, 0)
                if dx < 2 * w and dy < 2 * w:
                    return False
            return True
        tiles = []
        for c in m["corridors"]["vertical"]:
            x0, x1 = c["x0"], c["x1"]
            for y0, y1 in _tile_1d(edge, H - edge, w):
                if far(x0, y0, x1, y1):
                    tiles.append([x0, y0, x1, y1])
        for c in m["corridors"]["horizontal"]:
            y0, y1 = c["y0"], c["y1"]
            for x0, x1 in _tile_1d(edge, W - edge, w):
                if far(x0, y0, x1, y1):
                    tiles.append([x0, y0, x1, y1])
        return {"groups": [tiles], "kind": "region_mean", "labels": ["corridor"]}
    if illusion == "white_illusion":
        w = m["parameters"]["stripe_width_px"]; shift = m["parameters"]["shift_px"]
        stripes = m["stripes"]
        y0, y1 = m["targets"][0]["region"][1], m["targets"][0]["region"][3]
        target_k = [t2["stripe_index"] for t2 in m["targets"]]
        groups = []
        for tt in m["targets"]:
            pol = tt["stripe_polarity"]
            g = []
            for x0, x1, p in stripes:
                if p != pol or x1 - x0 != w or x0 < edge or x1 > W - edge:
                    continue
                # Stripe number in the generator's numbering (stripe_index of the targets): with a
                # shift, the list m["stripes"] starts with a partial stripe, so the list position
                # differs from this number by ceil(shift / w).
                k = (x0 - shift) // w
                if any(abs(k - kt) <= 2 for kt in target_k):
                    continue
                g.append([x0, y0, x1, y1])
            groups.append(g)
        return {"groups": groups, "kind": "region_mean", "labels": [tt["label"] for tt in m["targets"]]}
    if illusion == "simultaneous_contrast":
        a = m["parameters"]["patch_size_px"]
        groups = []
        for tt in m["targets"]:
            x0, py0, x1, py1 = tt["region"]
            g = []
            for cw in m["control_windows"]:
                if cw["for_target"] != tt["label"]:
                    continue
                _, cy0, _, cy1 = cw["region"]
                if cw["kind"] == "above":
                    y1 = cy1
                    while y1 - a >= edge:
                        g.append([x0, y1 - a, x1, y1]); y1 -= a
                else:
                    y0 = cy0
                    while y0 + a <= H - edge:
                        g.append([x0, y0, x1, y0 + a]); y0 += a
            groups.append(g)
        return {"groups": groups, "kind": "region_mean", "labels": [tt["label"] for tt in m["targets"]]}
    if illusion == "grating_induction":
        return {"groups": [], "kind": "frequency", "labels": []}
    raise KeyError(illusion)


_GI_OFFSETS = (-4, -3, -2, -1, 1, 2, 3, 4)     # cycles per image width around the inducing frequency


def _tile_values(t: dict, d: np.ndarray, m: dict) -> list[np.ndarray]:
    """Per-tile values of the single-window quantity (window mean / profile mean / slope rise)."""
    if t["kind"] == "profile_mean":
        prof = _mach_profile(d, m)
        return [np.array([float(prof[a:b].mean()) for a, b in g]) for g in t["groups"]]
    if t["kind"] == "profile_slope":
        col = d.mean(axis=0).astype(np.float64)
        return [np.array([_slope_rise(col[a:b]) for a, b in g]) for g in t["groups"]]
    return [np.array([_region_mean(d, r) for r in g]) for g in t["groups"]]


def _ctrl_pixel_sd(illusion: str, d: np.ndarray, m: dict, t: dict | None) -> float:
    """SD of the Δ pixels inside the control tiles around each context's mean (GI:
    inner test rows).  run_analysis leaves d' undefined when this is below the
    rounding floor, i.e. when Δ there does not vary beyond float16 rounding."""
    if illusion == "grating_induction":
        y0, y1 = m["test_rows"]
        rows = np.arange(y0, y1 + 1)
        rows = rows[1:-1] if len(rows) > 2 else rows
        groups = [[d[rows].ravel()]]
    elif t["kind"] in ("profile_mean", "profile_slope"):
        groups = [[d[:, a:b].ravel() for a, b in g] for g in t["groups"]]
    else:
        groups = [[d[y0:y1, x0:x1].ravel() for x0, y0, x1, y1 in g] for g in t["groups"]]
    ss, dof = 0.0, 0
    for g in groups:
        if g:
            x = np.concatenate(g).astype(np.float64)
            ss += float(((x - x.mean()) ** 2).sum()); dof += x.size - 1
    return float(np.sqrt(ss / dof)) if dof > 0 else float("nan")


def pseudo_S(illusion: str, d: np.ndarray, m: dict) -> dict:
    """SD of pseudo-S: the S estimator with its measurement windows replaced by control
    tiles (control_tiles; figure M-1) of the matching context.  Tiles are
    taken as independent (closed form from the tile SDs, ddof = 1), except for Chevreul
    (adjacent runs, below).
      Mach      bright-plateau tile - dark-plateau tile: var = s_b^2 + s_d^2
      SBC/White tile beside one target - tile beside the other: var = s_a^2 + s_b^2
      Hermann   mean of 4 corridor tiles - mean of 8 (one pool): var = s^2 (1/4 + 1/8)
      Chevreul  mean slope rise of 3 adjacent tiles within one context step (all runs
                of 3 in both context steps; SD over the runs)
      GI        the S projection (inner test rows, row mean) at the inducing frequency
                +-1..4 cycles per image width (SD over these)
    The context means are not used as a reference for S: for SBC and White the control
    tiles lie on the inducing field / stripes, whose luminance differs from the targets
    (128), so luminance-dependent changes (e.g. the contrast loss along the inversion)
    differ between contexts without affecting S.  NaN when the SD cannot be computed
    (a context with fewer than two tiles; for Chevreul, fewer than two runs).
    """
    nan = float("nan")
    if illusion == "grating_induction":
        P = m["parameters"]["period_px"]
        y0, y1 = m["test_rows"]
        rows = np.arange(y0, y1 + 1)
        rows = rows[1:-1] if len(rows) > 2 else rows
        k0 = d.shape[1] / P
        v = np.array([float(_gi_project(d, m, rows, k0 + o).mean()) for o in _GI_OFFSETS if k0 + o > 0])
        return {"ctrl_sd": float(v.std(ddof=1)) if len(v) >= 2 else nan, "n_tiles": int(len(v)), "n_groups": 1,
                "ctrl_pixel_sd": _ctrl_pixel_sd(illusion, d, m, None)}
    t = control_tiles(illusion, m)
    v = [x[np.isfinite(x)] for x in _tile_values(t, d, m)]
    var = nan
    if illusion in ("mach_bands", "simultaneous_contrast", "white_illusion"):
        if len(v) == 2 and all(len(x) >= 2 for x in v):
            var = float(v[0].var(ddof=1) + v[1].var(ddof=1))
    elif illusion == "hermann_grid":
        x = np.concatenate(v) if v else np.array([])
        if len(x) >= 2:                               # one pool of corridor tiles
            k_in = len(m["intersections"])
            k_out = sum(1 for c in m["corridor_control_segments"] if c["kind"] == "outer")
            var = float(x.var(ddof=1)) * (1.0 / k_in + 1.0 / k_out)
    elif illusion == "chevreul":
        # S averages k ADJACENT steps, whose rises are correlated when the noise is
        # (a shared boundary); so pseudo-S averages k adjacent tiles of one context step.
        # The two context steps are pooled: a slope within a uniform step does not depend
        # on the step's luminance, so the contexts need no separate means.
        k = sum(1 for s in m["steps"] if s["is_interior"])
        runs = np.array([g[i:i + k].mean() for g in v for i in range(len(g) - k + 1)])
        if len(runs) >= 2:
            var = float(runs.var(ddof=1))
    else:
        raise KeyError(illusion)
    return {"ctrl_sd": float(np.sqrt(var)) if np.isfinite(var) else nan,
            "n_tiles": int(sum(len(x) for x in v)), "n_groups": len(v),
            "ctrl_pixel_sd": _ctrl_pixel_sd(illusion, d, m, t)}


def dprime(illusion: str, d: np.ndarray, m: dict, prim: dict | None = None) -> dict:
    """d' = S / ctrl_sd: S in units of the SD of its own estimator on control tiles.
    NaN when ctrl_sd is undefined or zero.  The rounding floor (on ctrl_pixel_sd) is
    applied in run_analysis.
    """
    prim = prim if prim is not None else primary(illusion, d, m)
    out = pseudo_S(illusion, d, m)
    sd = out["ctrl_sd"]
    out["dprime"] = prim["S"] / sd if np.isfinite(sd) and sd > 0 else float("nan")
    return out


# ============================================================ waveform correlation and effective scale
def k1_windows(illusion: str, m: dict) -> list[list[int]]:
    """Feature neighbourhood K1 as windows [x0, y0, x1, y1] (figure M-1):
    Mach bands, the ramp and 64 px beyond each knee; Chevreul, the interior steps and
    one step width beyond; Hermann grid, a square of three corridor widths around each
    intersection; SBC / White, each patch and one patch side (stripe width) around it;
    grating induction, the test field and 8 rows above and below (64 px: /8)."""
    H = W = m["resolution"]
    clip = lambda v, hi: int(min(max(v, 0), hi))
    if illusion == "mach_bands":
        L = _px(m, 64)
        xs = [m["knees"]["dark"]["x"], m["knees"]["bright"]["x"]]
        return [[clip(min(xs) - L, W), 0, clip(max(xs) + L, W), H]]
    if illusion == "chevreul":
        w = m["parameters"]["step_width_px"]
        x0 = m["parameters"]["interior_x_start"]; x1 = m["parameters"]["interior_x_end"]
        return [[clip(x0 - w, W), 0, clip(x1 + w, W), H]]
    if illusion == "hermann_grid":
        w = m["parameters"]["corridor_width_px"]
        out = []
        for it in m["intersections"]:
            x0, y0, x1, y1 = it["region"]
            out.append([clip(x0 - w, W), clip(y0 - w, H), clip(x1 + w, W), clip(y1 + w, H)])
        return out
    if illusion == "grating_induction":
        y0, y1 = m["test_rows"]; e = _px(m, 8)
        return [[0, clip(y0 - e, H), W, clip(y1 + 1 + e, H)]]
    if illusion == "white_illusion":
        w = m["parameters"]["stripe_width_px"]
        return [[clip(x0 - w, W), clip(y0 - w, H), clip(x1 + w, W), clip(y1 + w, H)]
                for x0, y0, x1, y1 in (tt["region"] for tt in m["targets"])]
    if illusion == "simultaneous_contrast":
        a = m["parameters"]["patch_size_px"]
        return [[clip(x0 - a, W), clip(y0 - a, H), clip(x1 + a, W), clip(y1 + a, H)]
                for x0, y0, x1, y1 in (tt["region"] for tt in m["targets"])]
    raise KeyError(illusion)


def _wave_vectors(illusion: str, arr: np.ndarray, m: dict, windows) -> list[np.ndarray]:
    """What gets correlated: column profiles for 1-D illusions, pixels otherwise."""
    if illusion == "mach_bands":
        prof = _mach_profile(arr, m)
        return [prof[x0:x1] for x0, _, x1, _ in windows]
    if illusion == "chevreul":
        prof = arr.mean(axis=0).astype(np.float64)
        return [prof[x0:x1] for x0, _, x1, _ in windows]
    return [arr[y0:y1, x0:x1].astype(np.float64).ravel() for x0, y0, x1, y1 in windows]


def residualize(d: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Remove the part of a Δ (or filter output) map that depends only on the stimulus
    luminance.

    For each luminance value of the stimulus (8-bit levels), the mean of d over the pixels
    with that value is subtracted.  This removes any change that is a function of the
    pixel's own stimulus luminance, whatever its form: the stimulus-proportional term of an
    inversion trajectory (the image component is rescaled; exactly -σ·x0 for pixel-space
    FM and (√ᾱ-1)·x0 for pixel-space DDIM) and the non-linear tone changes that VAE
    decoding can add.  Such changes do not depend on the surround, so they are not part
    of the DoG-like shape under test, but they lower or shift the waveform correlation.
    The same operation is applied to the templates, so r between residuals does not
    depend on the size of the removed part.  The S metrics and d' are unaffected (they use
    differences between, or variation within, regions of equal stimulus luminance).
    A least-squares line in x0 would leave non-linear tone changes in the residual
    (e.g. a uniform offset on both SBC patches).  In Mach bands every ramp column has
    its own luminance, so the ramp is zero in both residuals and the correlation is
    set by the plateaus outside the knees.
    """
    x = x0.astype(np.float64)
    y = d.astype(np.float64)
    _, inv = np.unique(np.rint(x * 255).astype(np.int64).ravel(), return_inverse=True)
    inv = inv.ravel()
    level_mean = np.bincount(inv, weights=y.ravel()) / np.bincount(inv)
    return y - level_mean[inv].reshape(y.shape)


def waveform_corr(illusion: str, d: np.ndarray, template: np.ndarray, m: dict) -> float:
    """r_K1: Pearson r between Δ and a template over K1 (the windows concatenated)."""
    k1 = k1_windows(illusion, m)
    va = _wave_vectors(illusion, d, m, k1); vb = _wave_vectors(illusion, template, m, k1)
    return _pearson(np.concatenate(va), np.concatenate(vb))


def effective_scale(r_by_sigma: dict) -> dict:
    """σ_c with the largest r on the octave grid, refined by a parabola in log2 σ_c
    through it and its two neighbours (not at the ends of the grid)."""
    items = sorted((float(s), float(r)) for s, r in r_by_sigma.items() if np.isfinite(r))
    if not items:
        return {"sigma_eff_grid": float("nan"), "sigma_eff_interp": float("nan"), "r_max": float("nan"), "at_grid_edge": None}
    sig = np.array([s for s, _ in items]); r = np.array([v for _, v in items])
    i = int(np.argmax(r))
    interp = sig[i]
    if 0 < i < len(sig) - 1:
        x = np.log2(sig[i - 1:i + 2]); y = r[i - 1:i + 2]
        a, b, _ = np.polyfit(x, y, 2)
        if a < 0:
            xv = -b / (2 * a)
            interp = float(2 ** np.clip(xv, x[0], x[-1]))
    return {"sigma_eff_grid": float(sig[i]), "sigma_eff_interp": float(interp), "r_max": float(r[i]),
            "at_grid_edge": bool(i in (0, len(sig) - 1))}

