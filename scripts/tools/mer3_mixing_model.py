"""Forward model of MER3 angular mixing on the 7-px lenslet torus.

A uniform pupil disc (radius b/(2*N*pixel) sensor px) is convolved with a shared
mixing kernel; neighbouring lenslets contribute through periodic convolution.
For integer views with uniformly distributed sub-pixel grid phase it predicts
the white per-view intensity W(u,v) and the depth-sensitivity centroid
x_eff(u,v) in micro-image px (pupil coordinate). Exploratory model, not a
calibrated camera model.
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


def views(R, kernel, dx=0.0, dy=0.0, ped=0.0):
    """W[7,7] (mean 1) and x_eff[7,7,2] (micro-image px) for integer views.

    The pixel aperture is a 1 px box; the uniformly distributed grid phase is a
    second 1 px box applied to W and to the per-pixel centroid.
    """
    D = disc(R, dx, dy)
    Wm = pconv(D, kernel)
    Nx = pconv(wrap(XX - dx) * D, kernel)
    Ny = pconv(wrap(YY - dy) * D, kernel)
    if ped:
        Wm = Wm + ped * D.sum() / D.size  # spatially local, angle-uniform light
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
