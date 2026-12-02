"""Forward model of MER3 angular mixing on the 7-px lenslet torus.

A uniform pupil disc (radius b/(2*N*pixel) sensor px) is convolved with a shared
mixing kernel; neighbouring lenslets contribute through periodic convolution.
For integer views with uniformly distributed sub-pixel grid phase it predicts
the white per-view intensity W(u,v) and the depth-sensitivity centroid
x_eff(u,v) in micro-image px (pupil coordinate). Exploratory model, not a
calibrated camera model.

Limit (docs/calibration/errata.md ER-01, ER-03): a symmetric mixing kernel cannot
represent light that passes the un-chromed, non-focusing part of a cell. That light
lands by position under the cell border and comes from the opposite side of the pupil.
Kernel widths and weights fitted here are not light fractions. For that component use
ray_white(..., band_um > 0, band_power=0) below.
"""
import numpy as np

P = 7.0
ST = 0.1
NG = int(round(P / ST))
_g = (np.arange(NG) - NG // 2) * ST
YY, XX = np.meshgrid(_g, _g, indexing='ij')


def wrap(d):
    return (d + P / 2) % P - P / 2


def pconv(a, b):
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.fft.fft2(np.fft.ifftshift(b))))


def gauss(s):
    """Isotropic Gaussian, summed over neighbouring cells so broad kernels wrap correctly."""
    tot = np.zeros_like(XX)
    for jy in range(-3, 4):
        for jx in range(-3, 4):
            tot += np.exp(-((XX + jx * P) ** 2 + (YY + jy * P) ** 2) / (2 * s * s))
    return tot / tot.sum()


def square(w):
    """Top-hat square kernel of side w px (the shape of a defocused square lenslet aperture)."""
    if w >= P:
        return np.full_like(XX, 1 / XX.size)
    k = ((np.abs(wrap(XX)) <= w / 2) & (np.abs(wrap(YY)) <= w / 2)).astype(float)
    return k / k.sum()


def disc(R, dx=0.0, dy=0.0, ss=4):
    """Anti-aliased disc on the torus centred at (dx, dy)."""
    sub = (np.arange(ss) + .5) / ss * ST - ST / 2
    acc = np.zeros_like(XX)
    for oy in sub:
        for ox in sub:
            acc += (wrap(XX + ox - dx) ** 2 + wrap(YY + oy - dy) ** 2) <= R * R
    return acc / ss ** 2


def box_avg(a, w=1.0):
    """Periodic average over a w x w px box (symmetric trapezoid taps)."""
    n = int(round(w / ST))
    t = np.ones(n + 1)
    t[0] = t[-1] = .5
    k = np.zeros_like(a)
    c = NG // 2
    k[c - n // 2:c + n // 2 + 1, c - n // 2:c + n // 2 + 1] = np.outer(t, t)
    return pconv(a, k / k.sum())


def views(R, kernel, dx=0.0, dy=0.0):
    """W[7,7] (mean 1) and x_eff[7,7,2] (micro-image px) for integer views.

    The pixel aperture is a 1 px box; the uniformly distributed grid phase is a
    second 1 px box applied to W and to the per-pixel centroid.
    """
    D = disc(R, dx, dy)
    Wm = pconv(D, kernel)
    Nx = pconv(wrap(XX - dx) * D, kernel)
    Ny = pconv(wrap(YY - dy) * D, kernel)
    Wp = box_avg(Wm)
    ex, ey = box_avg(box_avg(Nx) / Wp), box_avg(box_avg(Ny) / Wp)
    idx = [NG // 2 + int(round(u / ST)) for u in range(-3, 4)]
    W = box_avg(Wp)[np.ix_(idx, idx)]
    return W / W.mean(), np.stack([ex[np.ix_(idx, idx)], ey[np.ix_(idx, idx)]], -1)


def footprint_ratio(R, kernel):
    """RMS pupil width (x) seen by the central pixel divided by the full-disc RMS width."""
    D = disc(R)
    W = box_avg(pconv(D, kernel))
    N1 = box_avg(pconv(wrap(XX) * D, kernel))
    N2 = box_avg(pconv(wrap(XX) ** 2 * D, kernel))
    c = NG // 2
    return float(np.sqrt(N2[c, c] / W[c, c] - (N1[c, c] / W[c, c]) ** 2) / (R / 2))


def harmonics(R, kernel):
    """First/second-harmonic modulation (2|c_k|/c_0) of the white micro-image lattice."""
    F = np.abs(np.fft.fft2(box_avg(pconv(disc(R), kernel))))
    return float(2 * F[0, 1] / F[0, 0]), float(2 * F[0, 2] / F[0, 0])


# ---------------------------------------------------------------------------
# Geometric ray model with an explicit MLA-sensor gap (2026-11-10). Same equations as
# docs/calibration/evidence/mer3_20261110_fnumber_gap/gap_model_scan.py and
# edge_band_model.py, kept here so later batches fit the same model.
RAY = dict(ps=2.74, p=19.18, f=26.85, L=25e3)  # um: pixel, lenslet pitch, lenslet focal length, pupil distance
# Hardware fact of the MER3 MLA: square full-fill and NOT chrome-coated, so every part of a cell transmits.
MLA_FACTS = dict(chrome=False)
# Model assumption, not a measured fact: the area within ~3 um of the cell border is under-powered
# (docs/calibration/experiments/20261015_mer3_mla_surface.md: measured valley slope ~0.45 of design). How far
# under-powered is unknown; power 0 (a window) and 0.45 fit the white field almost equally well, yet give
# opposite predictions for how the +-1 baseline changes with aperture at b = f. Report both.
NON_FOCUSING_BAND_ASSUMED = dict(band_um=3.0, band_powers=(0.0, 0.45))


def ray_white(b, N, band_um=0.0, band_power=1.0, n=2_000_000, seed=2):
    """Uniform circular pupil F/N through a thin square lenslet onto a sensor b um behind it.

    Returns H[7,7] (integer-pixel white micro-image, centre = 1) and X[7,7] (mean
    entrance-pupil x of the rays each pixel collects, mm). band_um > 0 gives the outer
    band of the cell (distance to the cell edge < band_um) a reduced power band_power
    (0 = flat), as measured on the MLA surface.
    """
    ps, p, f, L = (RAY[k] for k in ('ps', 'p', 'f', 'L'))
    rng = np.random.default_rng(seed)
    r0, a = np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    rx, ry = (rng.random(n) - .5) * p, (rng.random(n) - .5) * p
    R = L / (2 * N)
    X, Y = R * r0 * np.cos(a), R * r0 * np.sin(a)
    inv_f = np.full(n, 1 / f)
    if band_um > 0:
        inv_f[np.minimum(p / 2 - np.abs(rx), p / 2 - np.abs(ry)) < band_um] *= band_power
    x = rx + b * ((rx - X) / L - rx * inv_f)
    y = ry + b * ((ry - Y) / L - ry * inv_f)
    ix, iy = np.round(x / ps).astype(int), np.round(y / ps).astype(int)
    m = (np.abs(ix) <= 3) & (np.abs(iy) <= 3)
    H, SX = np.zeros((7, 7)), np.zeros((7, 7))
    np.add.at(H, (iy[m] + 3, ix[m] + 3), 1)
    np.add.at(SX, (iy[m] + 3, ix[m] + 3), X[m])
    Xm = np.divide(SX, H, out=np.zeros_like(SX), where=H > 0) / 1e3
    return H / H[3, 3], Xm


def reference_white(b, N, band_power=0.0, **kw):
    """Expected white micro-image at gap b and aperture N with the under-powered border band included.

    Compare measurements with this, not only with a whole-cell-focusing lenslet (band_um=0): the MLA is not
    chrome-coated, and comparing against the whole-cell ideal is how transmitted, un-focused light was
    repeatedly misread as light without angular information (errata ER-01). The band power is an assumption
    (NON_FOCUSING_BAND_ASSUMED); run every value in band_powers and report where the conclusions differ.
    """
    return ray_white(b, N, band_um=NON_FOCUSING_BAND_ASSUMED['band_um'], band_power=band_power, **kw)


def fit_offset(H, meas):
    """meas ~ c0 + c1*H; returns rms and the constant offset c0/c1 in units of the model centre.

    The offset is a nuisance term (black level, crosstalk, whatever the model lacks).
    It is not a share of the light and says nothing about angular information (ER-01).
    """
    A = np.c_[np.ones(H.size), H.ravel()]
    coef, *_ = np.linalg.lstsq(A, meas.ravel(), rcond=None)
    return float(np.sqrt(np.mean((A @ coef - meas.ravel()) ** 2))), float(coef[0] / coef[1])
