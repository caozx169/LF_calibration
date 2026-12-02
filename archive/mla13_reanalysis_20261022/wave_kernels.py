"""Per-pupil-sample response of single view pixels from the scalar wave model (angular marginal K(u, rho))."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import sys, numpy as np
from mla_wave import Cell, PIX, n_silica


def view_weights(cell, positions, blur_px):
    """Kernel maps (cell grid) = periodic B-spline (pixel box * bilinear) * gaussian blur, centred at each view position."""
    W = []
    for (px, py) in positions:
        dx = ((cell.X / PIX - px + 6.5 * 41.6 / 41.6 * 13.0114 / 13.0114 * 0 + 13.0114 / 2) % 13.0114) - 13.0114 / 2
        dy = ((cell.Y / PIX - py + 13.0114 / 2) % 13.0114) - 13.0114 / 2
        def b2(t):
            t = np.abs(t)
            return np.where(t <= .5, .75 - t * t, np.where(t <= 1.5, .5 * (1.5 - t) ** 2, 0.))
        k = b2(dx) * b2(dy)
        if blur_px:
            F = np.fft.fft2(k)
            fx, fy = cell.FX * PIX, cell.FY * PIX
            k = np.fft.ifft2(F * np.exp(-2 * np.pi ** 2 * blur_px ** 2 * (fx ** 2 + fy ** 2))).real
        W.append(k.ravel())
    return np.array(W)


def kernels(g, N_img, t_gap, positions, blur_px=0.0, pupil_step=.06):
    cell = Cell(pupil_step=pupil_step)
    th = 1 / (2 * N_img)
    Wk = view_weights(cell, positions, blur_px)
    K = np.zeros((len(cell.rho), len(positions)))
    for lam, w in zip(cell.lams, cell.wts):
        T = np.fft.fft2(cell.transmission(lam, 116.48, t_gap))
        k = 1 / lam
        for i, (rx, ry) in enumerate(cell.rho):
            tx, ty = th * rx, th * ry
            sx, sy = tx / np.sqrt(1 + tx * tx + ty * ty), ty / np.sqrt(1 + tx * tx + ty * ty)
            fx = cell.FX + sx * k; fy = cell.FY + sy * k
            kz2 = k * k - fx * fx - fy * fy
            prop = np.where(kz2 > 0, np.exp(2j * np.pi * g * np.sqrt(np.maximum(kz2, 0))), 0)
            field = np.fft.ifft2(T * prop)
            inten = (field.real ** 2 + field.imag ** 2).ravel()
            K[i] += w * (Wk @ inten)
    return cell.rho, K
