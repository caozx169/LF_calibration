"""Geometric joint (position, pupil) kernel of single views, and the edge LSF it predicts.

Rays: MLA point x uniform over 3x3 cells, pupil point rho uniform in the unit disk.
Lensed rays (|x-c|<=19.8 um): s = c + (x-c)(1-g/f) + g*theta; gap rays: s = x + g*theta.
theta = -theta_max*rho.  Optional angle-free floor local to the lenslet (P10 reading).
A view pixel u collects rays with the quadratic B-spline (3.2 um pixel box * bilinear).
In the view image a ray shows the scene point x_i = x - S*rho (S = pupil radius in view px at
the frame's defocus), so the view LSF is the distribution of -(x-c)/p + S*rho projected on
edge normals within +/-35 deg of the axis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import numpy as np
P, A_R = 41.6, 19.8
PIX = P / 13.0114
rng = np.random.default_rng(7)


def bspline2(t):
    t = np.abs(t)
    return np.where(t <= .5, .75 - t * t, np.where(t <= 1.5, .5 * (1.5 - t) ** 2, 0.))


def rays(g, N_img, t_gap=1.0, f=116.48, blur_px=0.0, n=6_000_000, floor_frac=0.0):
    th = 1 / (2 * N_img)
    x = rng.uniform(-1.5 * P, 1.5 * P, (n, 2))
    r = np.sqrt(rng.uniform(0, 1, n)); a = rng.uniform(0, 2 * np.pi, n)
    rho = np.c_[r * np.cos(a), r * np.sin(a)]
    c = np.round(x / P) * P
    lens = np.hypot(*(x - c).T) <= A_R
    theta = -th * rho
    s = np.where(lens[:, None], c + (x - c) * (1 - g / f) + g * theta, x + g * theta)
    w = np.where(lens, 1.0, t_gap)
    if blur_px:
        s = s + rng.normal(0, blur_px * PIX, s.shape)
    keep = (np.abs(s[:, 0]) < 9 * PIX) & (np.abs(s[:, 1]) < 9 * PIX) & (w > 0)
    out = dict(s=s[keep] / PIX, x=x[keep] / P, rho=rho[keep], w=w[keep], lens=lens[keep], n=n)
    if floor_frac:
        # angle-free, lenslet-local floor: uniform over the cell on the sensor, rho uniform over the pupil,
        # spatial sample uniform over the lens aperture; flux = floor_frac of the total cell flux
        m = int(n * floor_frac / (1 - floor_frac) / 9 * (18 * 18) / 169 * 169 / 169)
        sf = rng.uniform(-9, 9, (m, 2))
        rr = np.sqrt(rng.uniform(0, 1, m)); aa = rng.uniform(0, 2 * np.pi, m)
        rr2 = np.sqrt(rng.uniform(0, 1, m)) * A_R / P; aa2 = rng.uniform(0, 2 * np.pi, m)
        cf = np.round(sf / 13.0114)
        out_f = dict(s=sf, x=cf + np.c_[rr2 * np.cos(aa2), rr2 * np.sin(aa2)], rho=np.c_[rr * np.cos(aa), rr * np.sin(aa)],
                     w=np.ones(m) * (n / 9 / (P * P)) / (m / (18 * 18 * PIX * PIX)) * floor_frac / (1 - floor_frac) * 0 + 1.0, lens=np.zeros(m, bool))
        # weight so that floor irradiance / total irradiance = floor_frac
        dens_main = out["w"].sum() / (18 * 18)          # per px^2 inside the window (approx. cell mean)
        dens_f = m / (18 * 18)
        out_f["w"] = np.full(m, dens_main / dens_f * floor_frac / (1 - floor_frac))
        for k in out:
            if k != "n":
                out[k] = np.concatenate([out[k], out_f[k]])
    return out


def view_samples(R, u, v):
    k = bspline2(R["s"][:, 0] - u) * bspline2(R["s"][:, 1] - v) * R["w"]
    sel = k > 0
    m = int(sel.sum())
    return dict(dx=-R["x"][sel], rho=R["rho"][sel], k=k[sel], lens=R["lens"][sel],
                phi=np.radians(rng.uniform(-35, 35, m)))


def kappa(R, u, th_nom=1 / 5.6, N_img=2.8):
    V = view_samples(R, u, 0)
    th = 1 / (2 * N_img)
    mean_rho = np.sum(V["k"] * V["rho"][:, 0]) / V["k"].sum()
    return -mean_rho * th / (th_nom * u / 6.5)    # theta=-th*rho; positive kappa for the lensed core


def lsf(V, S, bins, sigma_m, axis=0, half_angle=35):
    phi = V["phi"]
    d = V["dx"] + S * V["rho"]
    if axis == 0:
        proj = d[:, 0] * np.cos(phi) + d[:, 1] * np.sin(phi)
    else:
        proj = d[:, 1] * np.cos(phi) + d[:, 0] * np.sin(phi)
    h, _ = np.histogram(proj, bins=bins, weights=V["k"])
    h = h / h.sum() / np.diff(bins)
    sigma_m = min(max(float(sigma_m), .03), 2.0)
    step = bins[1] - bins[0]
    t = np.arange(-int(np.ceil(5 * sigma_m / step)) - 1, int(np.ceil(5 * sigma_m / step)) + 2) * step
    kern = np.exp(-.5 * (t / sigma_m) ** 2); kern /= kern.sum()
    h = np.convolve(h, kern, mode="same")
    return h
