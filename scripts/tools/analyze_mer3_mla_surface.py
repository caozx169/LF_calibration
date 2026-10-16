"""MER3 MLA surface from white-light-interferometer screenshots, and what it does to the camera.

1. Digitize the slice profile plot of each screenshot and fold it onto one lenslet cell.
2. Invert the height colour map of MLA 1 through its colour bar, validate it against
   the slice, and fold it onto one 19.18 um cell.
3. Geometric ray trace (lens surface facing the sensor, quartz -> air, gap g):
   on-axis focal spot, total internal reflection, and the camera observables used in
   M12 (white per-view intensity, view pupil centroids, footprint ratio, modulation),
   for the ideal f=26.85 um lenslet and the measured surface, over a range of gaps.

Inputs are the user's screenshots copied to docs/calibration/evidence/mer3_mla_surface/
and the M12 analysis.json. Screenshot pixel calibrations below were read from the
plot ticks and colour bars of these two images; they do not transfer to other images.
Geometric optics only: no diffraction, no Fresnel loss, TIR rays counted as lost,
chief ray on axis (central lenslet).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial import cKDTree

P, PIX, NQ, F_MM, F_MLA = 19.18, 2.74, 1.4601, 25.0, 26.85
EVID = Path('docs/calibration/evidence/mer3_mla_surface')
M12 = Path('docs/calibration/evidence/mer3_20261015_angular/analysis.json')
SHOTS = {
    'MLA1': dict(file='wli_mla1.jpg', plot_x=(118, 10, 640, 100), plot_y=(701, 0, 554, 4), rows=(540, 716), cursors=[326, 384],
                 bar_col=968, bar_rows=(47, 473), bar_z=(3.888, -4.292), map_box=(233, 29, 695, 492), slice=((185, 330), (737, 343))),
    'MLA2': dict(file='wli_mla2.jpg', plot_x=(127, 10, 609, 90), plot_y=(698, 0, 548, 3), rows=(535, 712), cursors=[288, 349],
                 bar_col=965, bar_rows=(44, 471), bar_z=(4.055, -6.309), map_box=(230, 26, 692, 489), slice=((196, 160), (715, 197))),
}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def load(name):
    return np.asarray(Image.open(EVID / SHOTS[name]['file']).convert('RGB')).astype(float)


# ---------------------------------------------------------------- slice profiles
def digitize(name):
    c, a = SHOTS[name], load(name)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    m = (B - R >= 15) & (R > 55) & (G > 70) & (R < 215) & (B > 100)  # the steel-blue curve only
    m[:c['rows'][0]] = False
    m[c['rows'][1]:] = False
    m[:, :c['plot_x'][0] - 75] = False
    m[:, 652:] = False
    for cc in c['cursors']:
        m[:, cc - 2:cc + 3] = False
    xs, ys = [], []
    for col in range(a.shape[1]):
        r = np.flatnonzero(m[:, col])
        for run in np.split(r, np.flatnonzero(np.diff(r) > 2) + 1) if len(r) else []:
            w = 255 - a[run, col].mean(1)
            xs.append(col)
            ys.append(float((run * w).sum() / w.sum()))
    (x0p, x0, x1p, x1), (y0p, y0, y1p, y1) = c['plot_x'], c['plot_y']
    x = x0 + (np.array(xs) - x0p) * (x1 - x0) / (x1p - x0p)
    z = y0 + (np.array(ys) - y0p) * (y1 - y0) / (y1p - y0p)
    keep = (x > 8) & (x < 94.5)
    cols = np.round(x * 100).astype(int)
    multi = np.array([np.sum(cols == q) > 1 for q in cols])
    keep &= ~((np.abs(z) < 0.025) & multi)  # dashed cursor line at z=0 sharing a column with the curve
    if name == 'MLA2':
        keep &= ~((x > 36) & (x < 38) & (z > 2))  # one stray legend pixel
    o = np.argsort(x[keep])
    return x[keep][o], z[keep][o]


def fold_profile(x, z):
    cand = np.flatnonzero(z < 0.4)
    valleys = []
    for r in np.split(cand, np.flatnonzero(np.diff(x[cand]) > 5) + 1):
        if len(r) < 6 or x[r].min() < x.min() + 1 or x[r].max() > x.max() - 1:
            continue
        zs = np.convolve(z[r], np.ones(5) / 5, mode='same')
        valleys.append(x[r][2:-2][np.argmin(zs[2:-2])])
    v = np.array(valleys)
    radii = []
    for xm in v:  # each edge valley separately: concave radius from a parabola within +-2 um
        s = np.abs(x - xm) < 2.0
        radii.append(float(1 / (2 * np.polyfit(x[s] - xm, z[s], 2)[0])))
    per, org = np.polyfit(np.round((v - v[0]) / 19.3), v, 1)
    xc = ((x - org) / per) % 1 * per - per / 2  # 0 at the lenslet top
    keep = ~((np.abs(xc) < 5) & (z < 0.05))  # leftover dashed-cursor pixels at z=0 under the lens top
    x, z, xc = x[keep], z[keep], xc[keep]
    bins = np.arange(-per / 2, per / 2 + 1e-9, 0.25)
    idx = np.digitize(xc, bins) - 1
    med = np.array([np.median(z[idx == i]) if np.sum(idx == i) >= 2 else np.nan for i in range(len(bins) - 1)])
    bc = (bins[:-1] + bins[1:]) / 2
    top = float(np.nanmax(med))
    return dict(period_along_slice_um=float(per), valleys_um=v.tolist(), x_cell=xc.tolist(), z=z.tolist(), bins=bc.tolist(),
                median=[None if np.isnan(q) else float(q) for q in med], top_um=top,
                top_to_edge_um=float(top - np.nanmin(med)), edge_valley_R_um=radii,
                edge_valley_local_f_um=[-r / (NQ - 1) for r in radii])


# ---------------------------------------------------------------- height map
def _lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    X = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / [0.9505, 1, 1.089]
    f = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def invert_map(name):
    c, a = SHOTS[name], load(name)
    r0, r1 = c['bar_rows']
    rows = np.arange(r0 + 1, r1)
    bar = a[rows, c['bar_col'] - 2:c['bar_col'] + 3].mean(1)
    zbar = c['bar_z'][0] + (rows - r0) * (c['bar_z'][1] - c['bar_z'][0]) / (r1 - r0)
    x0, y0, x1, y1 = c['map_box']
    m = a[y0:y1, x0:x1]
    dist, idx = cKDTree(_lab(bar)).query(_lab(m.reshape(-1, 3)))
    Z = zbar[idx].reshape(m.shape[:2])
    Z[m.max(2) < 70] = np.nan  # black = no data (slope beyond the objective)
    return Z


def validate_map(name, Z, x, z):
    """Fit map scale/offset so the map sampled along the slice line matches the digitized slice."""
    c = SHOTS[name]
    x0, y0, x1, y1 = c['map_box']
    (sx0, sy0), (sx1, sy1) = c['slice']
    t = np.linspace(0, 1, 2000)
    px, py = sx0 + t * (sx1 - sx0), sy0 + t * (sy1 - sy0)
    ins = (px >= x0) & (px < x1 - 1) & (py >= y0) & (py < y1 - 1)
    zs = np.full(t.size, np.nan)
    zs[ins] = Z[np.rint(py[ins] - y0).astype(int), np.rint(px[ins] - x0).astype(int)]
    L = np.hypot(sx1 - sx0, sy1 - sy0)
    best = None
    for scale in np.linspace(0.17, 0.20, 61):
        for off in np.linspace(-3, 3, 61):
            zi = np.interp(x, t * L * scale + off, np.nan_to_num(zs, nan=-99))
            ok = zi > -50
            if ok.sum() < 100:
                continue
            d = z[ok] - zi[ok]
            e = np.median(np.abs(d - np.median(d)))
            if best is None or e < best[0]:
                best = (e, scale, off, np.median(d))
    e, scale, off, dz = best
    zi = np.interp(x, t * L * scale + off, np.nan_to_num(zs, nan=-99))
    ok = zi > -50
    d = z[ok] - zi[ok] - dz
    return {'um_per_px_fit': float(scale), 'height_offset_um': float(dz), 'residual_mad_um': float(e),
            'residual_rms_um': float(np.sqrt(np.mean(d ** 2))), 'residual_p90_um': float(np.percentile(np.abs(d), 90))}


def fold_map(Z, um_per_px, nb=96):
    H, W = Z.shape
    f = np.nan_to_num(Z - np.nanmean(Z))
    yy, xx = np.mgrid[:H, :W]
    k0 = um_per_px / P

    def refine(k):
        best = None
        for d1 in np.linspace(-0.25 * k0, 0.25 * k0, 101):
            for d2 in np.linspace(-0.08 * k0, 0.08 * k0, 33):
                kk = k + (np.array([d1, d2]) if k[0] else np.array([d2, d1]))
                amp = abs(np.sum(f * np.exp(-2j * np.pi * (kk[0] * xx + kk[1] * yy))))
                if best is None or amp > best[0]:
                    best = (amp, kk)
        return best[1]
    k1, k2 = refine(np.array([k0, 0.])), refine(np.array([0., k0]))
    ph1 = np.angle(np.sum(f * np.exp(-2j * np.pi * (k1[0] * xx + k1[1] * yy))))
    ph2 = np.angle(np.sum(f * np.exp(-2j * np.pi * (k2[0] * xx + k2[1] * yy))))
    u = ((k1[0] * xx + k1[1] * yy) + ph1 / (2 * np.pi) + 0.5) % 1 - 0.5  # 0 at the lens tops
    v = ((k2[0] * xx + k2[1] * yy) + ph2 / (2 * np.pi) + 0.5) % 1 - 0.5
    ok = np.isfinite(Z)
    e = np.linspace(-0.5, 0.5, nb + 1)
    iu, iv = np.clip(np.digitize(u, e) - 1, 0, nb - 1), np.clip(np.digitize(v, e) - 1, 0, nb - 1)
    cell = np.full((nb, nb), np.nan)
    for a in range(nb):
        sel = ok & (iv == a)
        for b in range(nb):
            s = sel & (iu == b)
            if s.sum() >= 3:
                cell[a, b] = np.median(Z[s])
    gc = (np.arange(nb) + .5) / nb - .5
    GU, GV = np.meshgrid(gc, gc)
    m = np.isfinite(cell)
    pts = np.vstack([np.c_[GU[m] + du, GV[m] + dv] for dv in (-1, 0, 1) for du in (-1, 0, 1)])
    filled = griddata(pts, np.tile(cell[m], 9), (GU, GV), method='linear')
    periods = (1 / np.linalg.norm(k1), 1 / np.linalg.norm(k2))
    return filled, ~m, periods


# ---------------------------------------------------------------- ray trace
def hyperboloid(nb=96, f=F_MLA, n=NQ):
    """Aberration-free quartz->air lenslet for collimated light (Cartesian surface), height with apex 0."""
    c = (np.arange(nb) + .5) / nb * P - P / 2
    X, Y = np.meshgrid(c, c)
    s = (-(n - 1) * f + np.sqrt(((n - 1) * f) ** 2 + (n * n - 1) * (X ** 2 + Y ** 2))) / (n * n - 1)
    return -s


class Surface:
    def __init__(self, h):
        nb = h.shape[0]
        d = P / nb
        hp = np.pad(h, nb, mode='wrap')
        c = (np.arange(3 * nb) + .5) * d - 1.5 * P
        gy, gx = np.gradient(hp, d)
        kw = dict(bounds_error=False, fill_value=None)
        self.w = RegularGridInterpolator((c, c), h.max() - hp, **kw)  # depth from the apex plane toward the main lens
        self.wx = RegularGridInterpolator((c, c), -gx, **kw)
        self.wy = RegularGridInterpolator((c, c), -gy, **kw)
        self.wmax = float((h.max() - h).max())

    @staticmethod
    def at(fun, x, y):
        return fun(np.c_[((y + 1.5 * P) % P) - P / 2, ((x + 1.5 * P) % P) - P / 2])


def trace(surf, ux, uy, g, nent=96, n=NQ):
    """One pupil direction (air tangents) through one cell; landing x, y (um, sensor at gap g) and TIR mask."""
    c = (np.arange(nent) + .5) / nent * P - P / 2
    X0, Y0 = [a.ravel() for a in np.meshgrid(c, c)]
    t = np.array([ux, uy]) / np.sqrt(1 + ux * ux + uy * uy) / n
    dz = -np.sqrt(1 - t @ t)
    w0 = surf.wmax + 0.2
    s = np.zeros_like(X0)
    for _ in range(40):
        s = 0.5 * s + 0.5 * (surf.at(surf.w, X0 + s * t[0], Y0 + s * t[1]) - w0) / dz
    xs, ys = X0 + s * t[0], Y0 + s * t[1]
    wh = surf.at(surf.w, xs, ys)
    N = np.stack([surf.at(surf.wx, xs, ys), surf.at(surf.wy, xs, ys), -np.ones_like(xs)], 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    d = np.array([t[0], t[1], dz])
    cosi = N @ d
    k = 1 - n * n * (1 - cosi ** 2)
    tir = k < 0
    T = n * d[None] + (np.sqrt(np.clip(k, 0, None)) - n * cosi)[:, None] * N
    sl = (-g - wh) / T[:, 2]
    return xs + sl * T[:, 0], ys + sl * T[:, 1], tir


def observables(surf, N, g, npup=11, nent=72, nphase=6):
    rho = np.linspace(-1, 1, npup)
    RX, RY = np.meshgrid(rho, rho)
    m = RX ** 2 + RY ** 2 <= 1
    xl, yl, rx, ry, tirs = [], [], [], [], []
    for a, b in zip(RX[m], RY[m]):
        x, y, tir = trace(surf, a / (2 * N), b / (2 * N), g, nent)
        xl.append(x[~tir]); yl.append(y[~tir]); rx.append(np.full((~tir).sum(), a)); ry.append(np.full((~tir).sum(), b)); tirs.append(tir.mean())
    xl, yl, rx, ry = map(np.concatenate, (xl, yl, rx, ry))
    px = (((xl + P / 2) % P) - P / 2) / PIX  # neighbours do the same: fold into one 7-px cell
    py = (((yl + P / 2) % P) - P / 2) / PIX
    W, CX, CY, fp = np.zeros((7, 7)), np.zeros((7, 7)), np.zeros((7, 7)), []
    for phx in (np.arange(nphase) + .5) / nphase - .5:
        for phy in (np.arange(nphase) + .5) / nphase - .5:
            ix = ((np.floor(px + phx + 0.5).astype(int) + 3) % 7) - 3
            iy = ((np.floor(py + phy + 0.5).astype(int) + 3) % 7) - 3
            for v in range(-3, 4):
                for u in range(-3, 4):
                    s = (ix == u) & (iy == v)
                    W[v + 3, u + 3] += s.sum()
                    if s.any():
                        CX[v + 3, u + 3] += rx[s].mean()
                        CY[v + 3, u + 3] += ry[s].mean()
                        if u == 0 and v == 0:
                            fp.append(rx[s].std())
    W /= W.mean()
    beta = F_MM / (2 * N)
    Bx, By = np.abs(beta * CX / nphase ** 2), np.abs(beta * CY / nphase ** 2)
    H, _, _ = np.histogram2d(py, px, bins=70, range=[[-3.5, 3.5], [-3.5, 3.5]])
    k = np.zeros_like(H)
    k[:10, :10] = 1
    Fm = np.abs(np.fft.fft2(np.real(np.fft.ifft2(np.fft.fft2(H) * np.fft.fft2(k)))))
    x0, y0, tir0 = trace(surf, 0, 0, g, nent)
    r0 = np.hypot(x0[~tir0], y0[~tir0])
    return {'W_row': W[3].tolist(), 'B_steps_mm': ((Bx[3, 4:] + Bx[3, 2::-1] + By[4:, 3] + By[2::-1, 3]) / 4).tolist(),
            'footprint_ratio': float(np.mean(fp) / np.sqrt(np.mean(RX[m] ** 2))), 'm1': float(2 * Fm[0, 1] / Fm[0, 0]),
            'onaxis_within_1px': float(np.mean(r0 < PIX) * (1 - tir0.mean())), 'onaxis_r50_um': float(np.median(r0)),
            'tir_fraction': float(np.mean(tirs)), 'W': W.tolist()}


def separable(profile, nb=96):
    """Surrogate 2D cell h(x)+h(y) from a folded centre-row profile (underestimates the deep, steep corners)."""
    bc = np.array(profile['bins'])
    med = np.array([np.nan if v is None else v for v in profile['median']])
    ok = np.isfinite(med)
    med = np.interp(bc, bc[ok], med[ok])
    med = (med + med[::-1]) / 2
    c = (np.arange(nb) + .5) / nb * P - P / 2
    g = np.interp(c, bc, med, period=P)
    return g[None, :] + g[:, None]


def slice_check(profile, g=F_MLA, n=NQ):
    """Instrument slice only: symmetrised, ~0.7 um-smoothed folded profile vs the ideal lenslet, slope by zone and
    1D landing position of on-axis light (ray bends in the slice plane only)."""
    bc = np.array(profile['bins'])
    med = np.array([np.nan if v is None else v for v in profile['median']])
    ok = np.isfinite(med)
    xs = np.linspace(-P / 2 + 0.05, P / 2 - 0.05, 800)
    h = np.interp(xs, bc, np.interp(bc, bc[ok], med[ok]))
    h = (h + h[::-1]) / 2
    h = np.convolve(np.pad(h, 15, mode='edge'), np.ones(31) / 31, mode='same')[15:-15]
    h -= h.max()
    hid = (-(n - 1) * F_MLA + np.sqrt(((n - 1) * F_MLA) ** 2 + (n * n - 1) * xs ** 2)) / (n * n - 1)
    hid = -hid

    def land(hh):
        dh = np.gradient(hh, xs)
        th = np.arctan(dh)
        s = n * np.sin(np.abs(th))
        tir = s > 1
        dev = (np.arcsin(np.clip(s, 0, 1)) - np.abs(th)) * np.sign(dh)
        return xs + np.tan(dev) * (g - hh), tir, np.degrees(np.abs(th))
    xl, tir, sl = land(h)
    xli, tiri, sli = land(hid)
    good = (~tir) & (np.abs(xl) < PIX)
    zones = {}
    for lo, hi in [(0, 3), (3, 5), (5, 6.5), (6.5, P / 2)]:
        m = (np.abs(xs) >= lo) & (np.abs(xs) < hi)
        zones[f'{lo}-{hi:.2f}'] = {'slope_deg_measured': float(np.median(sl[m])), 'slope_deg_ideal': float(np.median(sli[m])),
                                   'landing_um_median': float(np.median(np.abs(xl[m][~tir[m]]))) if (~tir[m]).any() else None,
                                   'tir_fraction': float(tir[m].mean()), 'within_1px_fraction': float(good[m].mean())}
    return {'zones': zones, 'row_within_1px': float(good.mean()),
            'row_within_1px_ideal': float(((~tiri) & (np.abs(xli) < PIX)).mean()),
            'row_fraction_slope_error_gt10deg': float(np.mean(np.abs(sl - sli) > 10)),
            'x_um': xs[::4].tolist(), 'h_um': h[::4].tolist(), 'h_ideal_um': hid[::4].tolist(),
            'slope_deg': sl[::4].tolist(), 'slope_ideal_deg': sli[::4].tolist()}


def measured(case, m12):
    G = m12['cases'][case]['colors']['G']
    B = np.abs(np.array(G['beff_mm']).reshape(7, 7, 2))
    v = G['blur_vs_defocus']['vfit']
    return {'B_steps_mm': ((B[3, 4:, 0] + B[3, 2::-1, 0] + B[4:, 3, 1] + B[2::-1, 3, 1]) / 4).tolist(),
            'W_row': m12['cases'][case]['white']['W_view_norm'][3], 'W': m12['cases'][case]['white']['W_view_norm'],
            'footprint_ratio': v['c']['k_px_m'] / v['full49']['k_px_m'], 'm1': m12['cases'][case]['white']['m1_median']}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('runs/mer3_mla_surface'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {'spec': {'material': 'quartz', 'n_550nm': NQ, 'pitch_um': P, 'f_um': F_MLA, 'substrate_mm': 0.5,
                    'fill': 'square, 100%', 'design_air_gap_um': F_MLA},
           'ideal_lenslet': {}, 'profiles': {}, 'maps': {}}
    s_ideal = -hyperboloid(nb=2001)[1000]
    res['ideal_lenslet'] = {'edge_sag_um': float(s_ideal[0]), 'corner_sag_um': float(-hyperboloid(nb=2001)[0, 0]),
                            'sphere_R_um': (NQ - 1) * F_MLA, 'sphere_edge_sag_um': float((NQ - 1) * F_MLA - np.sqrt(((NQ - 1) * F_MLA) ** 2 - (P / 2) ** 2))}
    profiles = {}
    for name in SHOTS:
        x, z = digitize(name)
        profiles[name] = (x, z)
        res['profiles'][name] = fold_profile(x, z)
        print(name, 'profile: period', round(res['profiles'][name]['period_along_slice_um'], 2), 'top->edge',
              round(res['profiles'][name]['top_to_edge_um'], 2), 'edge valley R', np.round(res['profiles'][name]['edge_valley_R_um'], 1), flush=True)
    for name in SHOTS:
        Z = invert_map(name)
        val = validate_map(name, Z, *profiles[name])
        res['maps'][name] = {'no_data_fraction': float(np.isnan(Z).mean()), 'validation_vs_slice': val}
        print(name, 'map validation', {k: round(v, 3) for k, v in val.items()}, flush=True)
    Z1 = invert_map('MLA1')
    cell, holes, periods = fold_map(Z1, 0.1871)
    np.save(a.out / 'cell_mla1.npy', cell)
    top = float(cell.max())
    nb = cell.shape[0]
    res['maps']['MLA1']['cell'] = {'lattice_period_px': list(periods), 'um_per_px': 0.1871, 'top_um': top,
                                   'edge_mid_depth_um': float(top - np.mean([cell[nb // 2, 0], cell[0, nb // 2]])),
                                   'corner_depth_um': float(top - np.mean([cell[0, 0], cell[0, -1], cell[-1, 0], cell[-1, -1]])),
                                   'no_data_fraction_in_cell': float(holes.mean()),
                                   'dome_fraction_within_1p5um_of_top': float(np.mean(cell > top - 1.5))}
    print('MLA1 cell', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res['maps']['MLA1']['cell'].items()}, flush=True)
    m12 = json.loads(M12.read_text(encoding='utf-8'))
    NB = m12['f_number_from_blur_growth']
    res['measured_camera'] = {c: measured(c, m12) for c in ['b2', 'b1', 'o12']}
    surfs = {'ideal': Surface(hyperboloid()), 'MLA1_map': Surface(cell)}
    res['trace'] = {}
    for sname, S in surfs.items():
        for g in [15, 20, 26.85, 30, 32.5, 35, 37.5, 40, 45, 55]:
            for c in ['b2', 'b1', 'o12']:
                o = observables(S, NB[c], g)
                res['trace'][f'{sname}|{g}|{c}'] = o
            print(sname, g, 'on-axis within 1px', round(o['onaxis_within_1px'], 2), 'TIR', round(o['tir_fraction'], 2), flush=True)
    res['onaxis_by_gap'] = {}
    for sname, h in [('ideal', hyperboloid()), ('MLA1_map', cell), ('MLA1_separable', separable(res['profiles']['MLA1'])),
                     ('MLA2_separable', separable(res['profiles']['MLA2']))]:
        S = Surface(h)
        for g in [15, 20, 26.85, 30, 35, 40, 45, 55]:
            x, y, tir = trace(S, 0, 0, g, 96)
            r = np.hypot(x[~tir], y[~tir])
            res['onaxis_by_gap'][f'{sname}|{g}'] = {'within_r_1px': float(np.mean(r < PIX) * (1 - tir.mean())), 'tir': float(tir.mean())}
        print(sname, 'on-axis within r<1px over gaps', [round(res['onaxis_by_gap'][f'{sname}|{g}']['within_r_1px'], 2) for g in [15, 20, 26.85, 30, 35, 40, 45, 55]],
              'TIR', round(res['onaxis_by_gap'][f'{sname}|26.85']['tir'], 2), flush=True)
    # 2026-10-15 correction: what the instrument slice alone supports, kept apart from the colour-rebuilt 2D map
    res['slice_only'] = {name: slice_check(res['profiles'][name]) for name in SHOTS}
    for name in SHOTS:
        print(name, 'slice-only zones', {k: (round(v['slope_deg_measured'], 1), round(v['slope_deg_ideal'], 1)) for k, v in res['slice_only'][name]['zones'].items()},
              'row within 1px', round(res['slice_only'][name]['row_within_1px'], 2), flush=True)
    res['trace_separable_design_gap'] = {}
    for sname in ['MLA1', 'MLA2']:
        S = Surface(separable(res['profiles'][sname]))
        for c in ['b2', 'b1', 'o12']:
            res['trace_separable_design_gap'][f'{sname}|{c}'] = observables(S, NB[c], F_MLA)
    share = {}
    idl, cam = res['trace'][f'ideal|{F_MLA}|b2'], res['measured_camera']['b2']
    for sname, o in [('MLA1_separable', res['trace_separable_design_gap']['MLA1|b2']), ('MLA1_map', res['trace'][f'MLA1_map|{F_MLA}|b2'])]:
        share[sname] = {'baseline_pm1': (idl['B_steps_mm'][0] - o['B_steps_mm'][0]) / (idl['B_steps_mm'][0] - cam['B_steps_mm'][0]),
                        'footprint': (o['footprint_ratio'] - idl['footprint_ratio']) / (cam['footprint_ratio'] - idl['footprint_ratio']),
                        'modulation': (idl['m1'] - o['m1']) / (idl['m1'] - cam['m1'])}
    res['explained_share_F2p56_design_gap'] = share
    print('explained share (F2.56, design gap)', {k: {q: round(v, 2) for q, v in d.items()} for k, d in share.items()}, flush=True)
    mis = {}
    for g in [26.85, 30, 32.5, 35, 37.5, 40]:
        t = 0
        for c in ['b2', 'b1', 'o12']:
            o, mm = res['trace'][f'MLA1_map|{g}|{c}'], res['measured_camera'][c]
            t += np.sum(((np.array(o['B_steps_mm']) - mm['B_steps_mm']) / 0.1) ** 2) / 3 + np.mean(((np.array(o['W']) - np.array(mm['W'])) / 0.03) ** 2)
            t += ((o['footprint_ratio'] - mm['footprint_ratio']) / 0.05) ** 2 + ((o['m1'] - mm['m1']) / 0.02) ** 2
        mis[str(g)] = float(t)
    res['gap_misfit_mla1'] = mis
    print('gap misfit', {k: round(v) for k, v in mis.items()}, flush=True)
    dump(a.out / 'mla_surface.json', res)
    figures(a.out, res, profiles, cell, holes)


def figures(out, res, profiles, cell, holes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink2, surf, grey = '#52514e', '#fcfcfb', '#9b9a96'
    col = {'MLA1': '#2a78d6', 'MLA2': '#eb6834'}
    plt.rcParams.update({'font.size': 9, 'axes.facecolor': surf, 'figure.facecolor': surf, 'axes.grid': True,
                         'grid.color': '#d9d8d4', 'grid.linewidth': .6, 'axes.edgecolor': ink2})
    # 1. cell profiles vs ideal
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    xi = np.linspace(-P / 2, P / 2, 401)
    s_id = (-(NQ - 1) * F_MLA + np.sqrt(((NQ - 1) * F_MLA) ** 2 + (NQ * NQ - 1) * xi ** 2)) / (NQ * NQ - 1)
    for ax, name in zip(axs[:2], ['MLA1', 'MLA2']):
        pr = res['profiles'][name]
        med = np.array([np.nan if v is None else v for v in pr['median']])
        ax.plot(pr['x_cell'], pr['z'], '.', ms=2, color=grey, label='all periods (digitized slice)')
        ax.plot(pr['bins'], med, color=col[name], lw=2, label='median cell profile')
        ax.plot(xi, pr['top_um'] - s_id, 'k--', lw=1.5, label=f'ideal f={F_MLA} um quartz lenslet')
        ax.set(xlabel='distance from lenslet centre along the slice (um)', ylabel='height (um)', title=f'{name}: centre row',
               ylim=(pr['top_um'] - 4.2, pr['top_um'] + .4))
        ax.legend(fontsize=7, frameon=False, loc='lower center')
    gc = ((np.arange(cell.shape[0]) + .5) / cell.shape[0] - .5) * P
    im = axs[2].imshow(cell - cell.max(), extent=(-P / 2, P / 2, P / 2, -P / 2), cmap='Blues_r', vmin=-8.5, vmax=0)
    axs[2].contour(gc, gc, holes, [0.5], colors='#eb6834', linewidths=1)
    plt.colorbar(im, ax=axs[2], label='height below the lenslet top (um)')
    axs[2].set(title='MLA1 folded cell (orange = too steep to measure)', xlabel='x (um)', ylabel='y (um)')
    axs[2].grid(False)
    fig.savefig(out / 'fig1_mla_cell_profiles.png', dpi=150)
    plt.close(fig)
    # 2. on-axis focal spots at the design gap
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4), constrained_layout=True)
    for ax, (name, h) in zip(axs, [('ideal f=26.85 um lenslet', hyperboloid()), ('MLA1 measured surface', cell)]):
        x, y, tir = trace(Surface(h), 0, 0, F_MLA, 96)
        ax.scatter(x[~tir], y[~tir], s=1, color='#2a78d6', alpha=.3)
        for k in range(-1, 2):
            ax.axvline(k * P + P / 2, color=grey, lw=.6)
            ax.axhline(k * P + P / 2, color=grey, lw=.6)
        ax.add_patch(plt.Circle((0, 0), PIX, fill=False, color='#eb6834', lw=1.2))
        within = np.mean(np.hypot(x[~tir], y[~tir]) < PIX) * (1 - tir.mean())
        ax.set(xlim=(-P, P), ylim=(-P, P), aspect='equal', xlabel='sensor x (um)', ylabel='sensor y (um)',
               title=f'{name}\nwithin r < 1 px: {within:.0%}, TIR lost: {tir.mean():.0%}')
    fig.suptitle('Pupil-centre light on the sensor, gap 26.85 um\n(orange circle: radius 1 px; grey: lenslet cells)')
    fig.savefig(out / 'fig2_onaxis_spots.png', dpi=150)
    plt.close(fig)
    # 3. observables vs gap, F2.56 and F2.15
    gaps = [15, 20, 26.85, 30, 32.5, 35, 37.5, 40, 45, 55]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, c in enumerate(['b2', 'b1']):
        mm = res['measured_camera'][c]
        for j, (key, lab) in enumerate([('B_steps_mm', 'view position (mm), +-1 and +-2'), ('footprint_ratio', 'centre-view footprint / full aperture'), ('m1', 'micro-image modulation m1')]):
            ax = axs[row, j]
            for sname, ls, colr in [('ideal', '--', grey), ('MLA1_map', '-', '#2a78d6')]:
                vals = [res['trace'][f'{sname}|{g}|{c}'][key] for g in gaps]
                if key == 'B_steps_mm':
                    for i, mk in [(0, 'o'), (1, 's')]:
                        ax.plot(gaps, [v[i] for v in vals], ls, color=colr, marker=mk, ms=4, label=f'{sname} +-{i + 1}')
                else:
                    ax.plot(gaps, vals, ls, color=colr, marker='o', ms=4, label=sname)
            if key == 'B_steps_mm':
                for i in range(2):
                    ax.axhline(mm[key][i], color='#eb6834', lw=1, ls=[':', '-.'][i], label=f'camera +-{i + 1}')
            else:
                ax.axhline(mm[key], color='#eb6834', lw=1.2, label='camera')
            ax.axvline(F_MLA, color=ink2, lw=.6, ls=':')
            ax.set(xlabel='MLA-sensor air gap (um)', title=f"{lab} - {m12_label(c)}")
            ax.legend(fontsize=7, frameon=False)
    fig.savefig(out / 'fig3_observables_vs_gap.png', dpi=150)
    plt.close(fig)
    # 4. instrument slice only: true-aspect profile and slope vs the ideal lenslet
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.5), constrained_layout=True, gridspec_kw={'height_ratios': [1, 1.6]})
    for j, name in enumerate(['MLA1', 'MLA2']):
        sc = res['slice_only'][name]
        x = np.array(sc['x_um'])
        axs[0, j].plot(x, sc['h_ideal_um'], 'k--', lw=1.5, label=f'ideal f={F_MLA} um quartz lenslet')
        axs[0, j].plot(x, sc['h_um'], color=col[name], lw=2, label='instrument slice (folded, symmetrised)')
        axs[0, j].set(aspect='equal', title=f'{name}: height at true aspect ratio', xlabel='x (um)', ylabel='height (um)')
        axs[0, j].legend(fontsize=7, frameon=False, loc='lower center')
        axs[1, j].plot(x, sc['slope_ideal_deg'], 'k--', lw=1.5, label='ideal |slope|')
        axs[1, j].plot(x, sc['slope_deg'], color=col[name], lw=2, label='measured |slope|')
        axs[1, j].axhline(43.2, color='#e34948', lw=1, ls=':', label='total internal reflection (43.2 deg)')
        for edge in (-5, 5):
            axs[1, j].axvline(edge, color=ink2, lw=.6, ls=':')
        axs[1, j].set(xlabel='x from lenslet centre (um)', ylabel='|surface slope| (deg)',
                      title=f"{name} slope: {sc['row_within_1px']:.0%} of the row lands within 1 px")
        axs[1, j].legend(fontsize=7, frameon=False, loc='upper center')
    fig.savefig(out / 'fig4_slice_slope_check.png', dpi=150)
    plt.close(fig)


def m12_label(c):
    return {'b2': 'F2.56 (10/15 batch 2)', 'b1': 'F2.15 (10/15 batch 1)', 'o12': 'F1.4'}[c]


if __name__ == '__main__':
    main()
