"""CalibControl-WCE v2 operators.

RP notation is used throughout:
    L_base = (1 - lam) * L_o + lam * L_c      (lam=0 -> O, lam=1 -> calibrated)
    a_base = (1 - eta) * a_o + eta * a_c
The monotone tone curve T and the edge-aware detail gain act on L only;
chroma is interpolated and gamut-mapped with constant hue (HPMINDE).
"""
import cv2
import numpy as np

from .color import (apply_affine, lab_to_rgb, lch_to_lab, lch_to_srgb_gamut,
                    linear_to_srgb, rgb_to_lab, rgb_to_lch, srgb_to_linear)


# ------------------------------------------------------------------ tone
def monotone_curve(L01, alphas):
    """Four chained quadratic steps.  alpha_k in [-0.75, 0.75] keeps dL/dL>0."""
    L = np.clip(L01, 0.0, 1.0).astype(np.float64)
    for a in alphas:
        a = float(np.clip(a, -0.75, 0.75))
        L = L + a * L * (1.0 - L)
    return np.clip(L, 0.0, 1.0)


# ------------------------------------------------------------- filtering
def _box(x, r):
    k = 2 * r + 1
    return cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)


def guided(I, guide=None, r=16, eps=1e-3):
    """Guided filter (float image in [0,1]); guide defaults to I."""
    I = I.astype(np.float32)
    p = I if guide is None else guide.astype(np.float32)
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp
    var = _box(p * p, r) - mp * mp
    a = cov / (var + eps)
    b = mI - a * mp
    return _box(a, r) * p + _box(b, r)


def rolling_guidance(I, guide=None, r=8, eps=1e-3, iters=3):
    """Edge-preserving base layer without halos (rolling guidance filter)."""
    g = I if guide is None else guide
    J = I.astype(np.float32)
    for _ in range(iters):
        J = guided(J, g, r, eps)
    return J


def detail_layer(L01, r=8, eps=1e-3, iters=3):
    base = rolling_guidance(L01, L01, r, eps, iters)
    return L01 - base, base


def fllf_like(L01, gain=1.6, r=8, eps=1e-3, iters=3):
    """Halo-free detail enhancement used in place of the guided-filter path."""
    d, b = detail_layer(L01, r, eps, iters)
    return np.clip(b + gain * d, 0.0, 1.0)


# ----------------------------------------------------------------- masks
def fov_mask(rgb, thr=8.0, erode=8, sigma=5):
    m = (rgb.max(2) >= thr).astype(np.uint8)
    if erode:
        m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)


def specular_mask(rgb, win=31, pct=95.0, ratio=0.72):
    """Yu-style adaptive-threshold highlight mask."""
    lab = rgb_to_lab(rgb)
    L = lab[..., 0].astype(np.float32)
    local = cv2.blur(L, (win, win))
    thr = np.percentile(L, pct)
    r, g, b = rgb[..., 0] + 1e-6, rgb[..., 1] + 1e-6, rgb[..., 2] + 1e-6
    chroma_ok = np.minimum(g / r, b / r) > ratio
    m = ((L > np.maximum(thr, local)) & chroma_ok).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return m.astype(np.float32)


def bile_mask(rgb, p_thr=0.5):
    """Gaussian posterior over a yellow/green bile prior in HSV.

    Fixed parameters stand in for the hand-labelled fit; documented as a
    heuristic until the labelled posterior is fitted.
    """
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = (hsv[..., 0].astype(np.float32) * 2.0, hsv[..., 1].astype(np.float32) / 255.0,
               hsv[..., 2].astype(np.float32) / 255.0)
    # yellow-green hues (OpenCV h in [0,180] -> degrees [0,360])
    ph = np.exp(-0.5 * ((h - 60.0) / 22.0) ** 2)
    ps = np.exp(-0.5 * ((s - 0.55) / 0.20) ** 2)
    pv = np.exp(-0.5 * ((v - 0.55) / 0.25) ** 2)
    post = ph * ps * pv
    return cv2.GaussianBlur((post > p_thr).astype(np.float32), (0, 0), 3.0)


def clean_weight(rgb, fov_erode=8, spec=True, bile=True, scale=0.5):
    """FOV/specular/bile cleanliness weight, computed at reduced resolution."""
    h, w = rgb.shape[:2]
    if scale != 1.0:
        small = cv2.resize(rgb, (max(16, int(w * scale)), max(16, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    e = max(2, int(round(fov_erode * scale)))
    wt = fov_mask(small, erode=e)
    if spec:
        wt = wt * (1.0 - cv2.GaussianBlur(specular_mask(small), (0, 0), 5.0 * scale))
    if bile:
        wt = wt * (1.0 - bile_mask(small))
    wt = cv2.GaussianBlur(wt.astype(np.float32), (0, 0), 5.0 * scale)
    if scale != 1.0:
        wt = cv2.resize(wt, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wt, 0.0, 1.0)


# ------------------------------------------------------------- rendering
def render_calibcontrol(rgb_o, rgb_c, lam=0.75, eta=0.9, alphas=(-0.15, -0.10, 0.0, 0.0),
                        detail_gain=1.6, detail_r=8, use_mask=True, mask_weight=None):
    """Render one image.  rgb_o: original O, rgb_c: unclipped calibrated C."""
    fov = fov_mask(rgb_o, erode=8)
    Lo, Co, ho = rgb_to_lch(rgb_o)
    Lc, Cc, hc = rgb_to_lch(np.clip(rgb_c, 0, 255))

    Lb = (1.0 - lam) * Lo + lam * Lc
    eta = float(np.clip(eta, 0.0, 1.0))
    lab_o, lab_c = rgb_to_lab(rgb_o), rgb_to_lab(rgb_c)
    a = (1 - eta) * lab_o[..., 1] + eta * lab_c[..., 1]
    b = (1 - eta) * lab_o[..., 2] + eta * lab_c[..., 2]

    Lt = monotone_curve(Lb / 100.0, alphas) * 100.0
    d, base = detail_layer(Lt / 100.0, detail_r)
    L_enh = (base + detail_gain * d) * 100.0

    if use_mask:
        w = clean_weight(rgb_o) if mask_weight is None else mask_weight
    else:
        w = fov
    L_out = Lb + w * (L_enh - Lb)

    out = lab_to_rgb(np.stack([L_out, a, b], -1), clip=False)
    oog = ~((out >= 0) & (out <= 255)).all(-1)
    if oog.any():
        # fast hue-preserving gamut compression in linear RGB (analytic chroma
        # scaling toward the pixel luminance); avoids the iterative Lab search
        lin = srgb_to_linear(out)
        Y = (lin @ np.array([0.2126729, 0.7151522, 0.0721750]))
        k = np.ones_like(Y)
        for c in range(3):
            num = np.where(lin[..., c] > 1.0, 1.0 - Y,
                           np.where(lin[..., c] < 0.0, -Y, np.inf))
            den = lin[..., c] - Y
            with np.errstate(divide="ignore", invalid="ignore"):
                kc = np.where(np.abs(den) > 1e-8, num / den, 1.0)
            k = np.minimum(k, kc)
        k = np.clip(k, 0.0, 1.0)
        lin = Y[..., None] + k[..., None] * (lin - Y[..., None])
        out = linear_to_srgb(np.clip(lin, 0.0, 1.0))
    return np.clip(out, 0, 255)


def calibrated(rgb_o, M, B):
    return apply_affine(rgb_o, M, B)


def metrics_pair(out, ref):
    """Global fidelity to the calibrated rendering and to the original."""
    from .color import delta_e_2000
    lo = rgb_to_lab(out)
    lr = rgb_to_lab(ref)
    d = delta_e_2000(lo, lr)
    return {"de00_median": float(np.median(d)), "de00_p95": float(np.percentile(d, 95))}
