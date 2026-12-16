"""Wrapper around multyscale (ODOG / LODOG / FLODOG).

Visual-angle conversion is given in pixels per degree (ppd). The model's 7
scales are fixed in degrees, so ppd sets their pixel sizes:
  32 ppd -> sigma_c = 1.06 ... 67.9 px (primary; RHS2007 implementation value)
  16 ppd -> 0.53 ... 33.9 px            64 ppd -> 2.12 ... 135.8 px

Two corrections relative to a plain call of multyscale:

1. Pixel-centred filter grid.  multyscale builds its filter grid with
   np.linspace(-ext, ext, N); for even N there is no sample at 0, so every
   filter is centred half a pixel off and all outputs are shifted by -0.5 px
   in both axes (verified: a single bright pixel gives equal responses at
   rows i-1 and i).  Here the banks are rebuilt on a grid with an exact zero
   at index N//2 (same ppd), which makes the outputs symmetric.

2. Border handling and normalisation.  The image is mirror-padded outside
   multyscale (``pad_frac`` per side), the filter bank is applied to the
   padded image, and the filter outputs are cropped back to the stimulus
   before the normalisation (ODOG global RMS, LODOG/FLODOG local RMS), so the
   normalisation sees the stimulus only and the padding affects the
   convolution border only.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from multyscale import models, filterbank
from . import padding

MODEL_CLASSES = {
    "odog": models.ODOG_RHS2007,
    "lodog": models.LODOG_RHS2007,
    "flodog": models.FLODOG_RHS2007,
}
_cache: dict[tuple, object] = {}


def _centred_grid(shape: tuple[int, int], ppd: float):
    h, w = shape
    axish = (np.arange(w) - w // 2) / ppd   # exact 0 at index w//2
    axisv = (np.arange(h) - h // 2) / ppd
    return np.meshgrid(axisv, axish)          # same (quirky) axis order as multyscale


def build(model: str, shape: tuple[int, int], ppd: float):
    """Model instance for ``shape`` at ``ppd`` with a pixel-centred filter bank."""
    key = (model, shape, ppd)
    if key not in _cache:
        h, w = shape
        ext = (-w / ppd / 2, w / ppd / 2, -h / ppd / 2, h / ppd / 2)
        m = MODEL_CLASSES[model](shape, ext)
        x, y = _centred_grid(shape, ppd)
        m.bank = filterbank.ODOGBank(m.bank.orientations, m.bank.sigmas, x, y)
        if model in ("lodog", "flodog"):
            _patch_local_rms(m, ppd)
        _cache[key] = m
    return _cache[key]


def _patch_local_rms(m, ppd: float):
    """Replace LODOG/FLODOG spatial RMS averaging by scipy Gaussian filtering.

    multyscale applies the (even-sized) Gaussian window with
    filters.apply(window, map) (arguments in swapped order, pad=False), which
    shifts the local RMS map by one pixel; for FLODOG's small windows
    (2 sigma_c, down to 2 px) that shift makes the normalised output
    asymmetric.  A separable Gaussian filter is the same unit-sum spatial
    average without the shift (border: nearest).
    """
    sig_px = np.asarray(m.window_sigmas, dtype=float) * ppd   # (6, 7, 2) in px

    def normalizers_to_RMS(normalizers):
        rms = np.square(normalizers)
        for o, sidx in np.ndindex(rms.shape[:2]):
            rms[o, sidx] = gaussian_filter(rms[o, sidx], sig_px[o, sidx], mode="nearest")
        rms += 1e-6
        return np.sqrt(rms)

    m.normalizers_to_RMS = normalizers_to_RMS


def center_sigmas_px(model: str, ppd: float) -> np.ndarray:
    return np.asarray(build(model, (64, 64), ppd).center_sigmas) * ppd


def apply(image: np.ndarray, model: str, ppd: float, pad_mode: str = "mirror",
          pad_frac: float = 0.25) -> np.ndarray:
    """Output of ``model`` for ``image`` (H, W; luminance 0-1) at ``ppd``.

    The filter bank is applied to the padded image; the filter outputs are
    cropped to the image before weighting and normalisation.
    """
    padded, pads = padding.pad(image, pad_mode, pad_frac)
    fo = build(model, padded.shape, ppd).bank.apply(padded)   # (S, H, W) or (O, S, H, W)
    ph, pw = pads
    h, w = image.shape
    fo = fo[..., ph:ph + h, pw:pw + w]
    m = build(model, image.shape, ppd)                        # normalisation windows for the stimulus size
    wo = m.weight_outputs(fo)
    return m.normalize_outputs(wo).sum((0, 1))
