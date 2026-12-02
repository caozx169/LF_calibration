"""Scalar wave model of one periodic cell of the 13x13 MLA under incoherent cone illumination.

Geometry from the March inspection sheet: square lattice, pitch 41.6 um, circular
clear aperture 39.6 um, design f 116.48 um (lens surface on the sensor side, fused
silica).  The inter-lens area is a flat window with amplitude transmission t_gap
(1 = no chrome, 0 = ideal chrome).  Each main-lens pupil point is a plane wave; the
intensity at the sensor is propagated with the exact angular spectrum.  Outputs are
(a) the white micro-image W(s) and (b) the first angular moment M(s)=sum theta*I,
both integrated over 3.2 um pixels, so the centroid baseline of any view follows
from M/W without assuming what the halo carries.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import numpy as np

P = 41.6           # um
A_R = 19.8         # um clear-aperture radius
PIX = P / 13.0114  # um per pooled sensor px (measured lattice period 13.0114 px)


def n_silica(lam):
    l2 = lam ** 2
    return np.sqrt(1 + .6961663 * l2 / (l2 - .0684043 ** 2) + .4079426 * l2 / (l2 - .1162414 ** 2)
                   + .8974794 * l2 / (l2 - 9.896161 ** 2))


class Cell:
    def __init__(self, n=160, lams=(.47, .53, .59, .65), wts=(.75, 1., 1., .8), pupil_step=.075, ss=4):
        self.n = n
        self.dx = P / n
        x = (np.arange(n) - n / 2 + .5) * self.dx
        self.X, self.Y = np.meshgrid(x, x, indexing="xy")
        # supersampled aperture coverage for an anti-aliased circular edge
        xs = (np.arange(n * ss) - n * ss / 2 + .5) * (self.dx / ss)
        XS, YS = np.meshgrid(xs, xs, indexing="xy")
        inside = (np.hypot(XS, YS) <= A_R).reshape(n, ss, n, ss).mean(axis=(1, 3))
        self.cover = inside
        self.R2 = self.X ** 2 + self.Y ** 2
        f = np.fft.fftfreq(n, d=self.dx)
        self.FX, self.FY = np.meshgrid(f, f, indexing="xy")
        self.lams = np.array(lams); self.wts = np.array(wts) / np.sum(wts)
        g = np.arange(-1, 1 + 1e-9, pupil_step)
        PX, PY = np.meshgrid(g, g)
        keep = np.hypot(PX, PY) <= 1
        self.rho = np.c_[PX[keep], PY[keep]]

    def transmission(self, lam, f_um, t_gap, conic=0.0, a4=0.0):
        """Thin-element lens: spherical/conic cap with R=f(n-1) at 0.55 um; a4 adds r^4 sag (um/um^4)."""
        R = f_um * (n_silica(.55) - 1)
        r2 = np.minimum(self.R2, A_R ** 2)
        c = 1 / R
        sag = c * r2 / (1 + np.sqrt(np.maximum(1 - (1 + conic) * c * c * r2, 1e-9))) + a4 * r2 ** 2
        sag_edge = c * A_R ** 2 / (1 + np.sqrt(1 - (1 + conic) * c * c * A_R ** 2)) + a4 * A_R ** 4
        h = sag_edge - sag           # glass thickness of the cap above the window plane
        phase = 2 * np.pi / lam * (n_silica(lam) - 1) * h
        return self.cover * np.exp(1j * phase) + (1 - self.cover) * t_gap

    def run(self, g_um, theta_max, f_um=116.48, t_gap=1.0, conic=0.0, a4=0.0, pupil=None):
        """Return pixel-unintegrated intensity I(x) and first moments Mx, My (theta in rad), cell-periodic."""
        I = np.zeros((self.n, self.n)); Mx = np.zeros_like(I); My = np.zeros_like(I)
        rho = self.rho if pupil is None else self.rho[pupil(self.rho)]
        for lam, w in zip(self.lams, self.wts):
            T = np.fft.fft2(self.transmission(lam, f_um, t_gap, conic, a4))
            k = 1 / lam
            for rx, ry in rho:
                tx, ty = theta_max * rx, theta_max * ry           # direction tangents of the incident wave
                sx, sy = tx / np.sqrt(1 + tx * tx + ty * ty), ty / np.sqrt(1 + tx * tx + ty * ty)
                fx = self.FX + sx * k; fy = self.FY + sy * k
                kz2 = k * k - fx * fx - fy * fy
                prop = np.where(kz2 > 0, np.exp(2j * np.pi * g_um * np.sqrt(np.maximum(kz2, 0))), 0)
                field = np.fft.ifft2(T * prop)
                inten = (field.real ** 2 + field.imag ** 2) * w
                I += inten; Mx += tx * inten; My += ty * inten
        norm = len(rho)
        return I / norm, Mx / norm, My / norm


def pixel_filter(cell, arr, blur_px=0.0, tri=False):
    """Convolve a cell-periodic map with the 3.2 um pixel box (and optional gaussian, bilinear view kernel)."""
    F = np.fft.fft2(arr)
    fx, fy = cell.FX * PIX, cell.FY * PIX     # cycles per sensor px
    H = np.sinc(fx) * np.sinc(fy)
    if blur_px:
        H = H * np.exp(-2 * np.pi ** 2 * blur_px ** 2 * (fx ** 2 + fy ** 2))
    if tri:
        H = H * np.sinc(fx) ** 2 * np.sinc(fy) ** 2
    return np.fft.ifft2(F * H).real


def sample(cell, arr, sx_px, sy_px):
    """Bilinear sample of a cell-periodic map at offsets in sensor px from the lenslet centre."""
    u = (np.asarray(sx_px) * PIX / cell.dx + cell.n / 2 - .5) % cell.n
    v = (np.asarray(sy_px) * PIX / cell.dx + cell.n / 2 - .5) % cell.n
    i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
    a = u - i0; b = v - j0
    i1 = (i0 + 1) % cell.n; j1 = (j0 + 1) % cell.n
    return (arr[j0, i0] * (1 - a) * (1 - b) + arr[j0, i1] * a * (1 - b) + arr[j1, i0] * (1 - a) * b + arr[j1, i1] * a * b)
