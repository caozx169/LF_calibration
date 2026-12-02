"""Main-lens F-number of the 2026-11-10 MER3 reassembly from full-aperture blur growth.

The sum of all 49 pixels under a lenslet is an ordinary camera whose pixel is the
lenslet and whose aperture is the whole main-lens pupil, independent of the
MLA-sensor gap. Its edge rise grows with defocus as rise^2 = b0^2 + k^2 (1/Z - 1/Z0)^2.

Two readings of k:
  relative  same estimator re-run on the 10/12 batch (recorded as F1.4): N = 1.4 k_ref / k.
            This is a ratio to the 10/12 batch, not an F-number: that batch's
            absolute reading is F1.48 (M17, errata ER-11).
  absolute  synthetic boards blurred by a uniform disk give rise per blur-disk
            diameter; disk diameter = D fx |1/Z - 1/Z0| (thin lens, entrance pupil D).
            This is the validated scale: on 2026-11-16 it read the ring's F2 and
            F2.8 as 2.00-2.08 and 2.83-2.94 (M17).

Reuses the estimator of analyze_mer3_angular_mixing (native integer green views,
cv2.estimateChessboardSharpness on the 49-view mean, restricted central PnP).
Writes only under --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np

from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board
from analyze_mer3_angular_mixing import (OFFS, read_raw, view, to8, rise, central_pnp,
                                       fit_views, vfit)

SETS = {
    'n10': dict(label='11/10 reassembly', boards='runs/mer3_7x7_20261110/checkerboards/source_raw/*.raw',
                grid='runs/mer3_7x7_20261110/calibration/mla_centers_ideal.npy', crop=0),
    'o12': dict(label='10/12 batch (F1.4 reference)', boards='runs/mer3_7x7_20261012_batch/source_raw/*.raw',
                grid='runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis/mla_centers_white_candidate_yx.npy',
                crop=2),
}
# 2026-11-16 aperture series (same assembly as n10): ring at F1.4 / F2 / F2.8, one exposure.
S16 = 'runs/mer3_7x7_20261116'
SETS.update({k: dict(label=f'11/16 ring {r}', boards=f'{S16}/source_raw/{r}/checker/*.raw',
                     grid=f'{S16}/aperture_series/centers_ideal.npy', crop=0)
             for k, r in [('a14', 'F1.4'), ('a20', 'F2'), ('a28', 'F2.8')]})
TRACK = {'c': 24, 'u-1': 23, 'u+1': 25, 'v-1': 17, 'v+1': 31}


def grid_of(key):
    cfg = SETS[key]
    g = np.load(cfg['grid'])
    if cfg['crop']:
        g = g[cfg['crop']:-cfg['crop'], cfg['crop']:-cfg['crop']]
    g = np.rint(g).astype(np.int32)
    assert g.shape == (638, 639, 2) and g.min() >= 3 and g.max() <= 4500, g.shape
    return g


def detect(args):
    f, key = args
    cv2.setNumThreads(1)
    raw, grid = read_raw(f), grid_of(key)
    vs = {k: view(raw, grid, *OFFS[k], 'G') for k in range(49)}
    corners = np.full((49, 8, 11, 2), np.nan, np.float32)
    ref = None
    for k in [24] + [k for k in range(49) if k != 24]:
        found = canonical_grid(detect_known_board(to8(vs[k]))[0])
        if found is None:
            continue
        if k == 24:
            ref = found
        corners[k] = align_corner_order(found, ref) if ref is not None else found
    sharp = {}
    if np.isfinite(corners[24]).all():
        sharp['full49'] = rise(sum(vs.values()) / 49, corners[24])
        for n, k in TRACK.items():
            if np.isfinite(corners[k]).all():
                sharp[n] = rise(vs[k], corners[k])
    return corners, sharp


def synthetic_rise_per_diameter(fx_like=20, base_sigma=0.9):
    """Rise (px) of a board blurred by a uniform disk of diameter c (px), same estimator."""
    sq, ox, oy, s = 40, 60, 60, 4  # render at 4x, square 40 px at 1x
    H, W = (8 + 1) * sq + 2 * oy, (11 + 1) * sq + 2 * ox
    yy, xx = np.mgrid[:H * s, :W * s] / s
    board = (((np.floor((xx - ox) / sq) + np.floor((yy - oy) / sq)) % 2) == 0).astype(np.float32)
    inside = (xx >= ox) & (xx < ox + 12 * sq) & (yy >= oy) & (yy < oy + 9 * sq)
    img = np.where(inside, 0.15 + 0.7 * board, 0.85).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(1, 12) * sq + ox, np.arange(1, 9) * sq + oy)
    corners = np.stack([gx, gy], -1).astype(np.float32)
    out = []
    for c in [0, 2, 4, 6, 8, 10, 12, 14]:
        k = img
        if c > 0:
            r = c * s / 2
            n = int(np.ceil(r))
            ky, kx = np.mgrid[-n:n + 1, -n:n + 1]
            disk = ((kx ** 2 + ky ** 2) <= r ** 2).astype(np.float32)
            k = cv2.filter2D(img, -1, disk / disk.sum(), borderType=cv2.BORDER_REPLICATE)
        k = cv2.resize(k, (W, H), interpolation=cv2.INTER_AREA)
        k = cv2.GaussianBlur(k, (0, 0), base_sigma)
        out.append((c, rise(k, corners)))
    c, r = np.array(out).T
    fit = vfit(c, r)  # rise^2 = b0^2 + a^2 c^2 with x0 free (should stay ~0)
    return {'table': out, 'rise_per_diameter': fit['k_px_m'], 'x0': fit['x0_inv_m'], 'b0': fit['b0_px']}


def analyze(key, out):
    files = sorted(Path('.').glob(SETS[key]['boards']))
    with ProcessPoolExecutor(min(24, len(files))) as ex:
        res = list(ex.map(detect, [(str(f), key) for f in files]))
    c = np.stack([r[0] for r in res])
    np.save(out / f'corners49_{key}.npy', c)
    K, D, rms, Z = central_pnp(c)
    fx = float(K[0, 0])
    slope, icpt, _ = fit_views(c, Z)
    z0 = {}
    for rr in [1, 2]:
        for ax, (p, m) in [('x', (24 + rr, 24 - rr)), ('y', (24 + 7 * rr, 24 - 7 * rr))]:
            ci = 0 if ax == 'x' else 1
            z0[f'{ax}_pm{rr}'] = float(-(slope[p, ci] - slope[m, ci]) / (icpt[p, ci] - icpt[m, ci]))
    z0m = float(np.mean([z0['x_pm1'], z0['y_pm1']]))
    zf = np.nanmean(Z, axis=1)
    x = 1 / zf - 1 / z0m
    fits = {n: vfit(x, np.array([r[1].get(n, np.nan) for r in res])) for n in ['full49'] + list(TRACK)}
    return {'label': SETS[key]['label'], 'frames': len(files), 'fx_px': fx, 'central_rms': rms,
            'z_range_m': [float(np.nanmin(zf)), float(np.nanmax(zf))], 'z0_m': z0, 'z0_used_m': z0m,
            'inv_z_minus_inv_z0': x.tolist(), 'rise_px': [r[1] for r in res], 'vfit': fits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/mer3_7x7_20261110/fnumber_blur_growth')
    ap.add_argument('--sets', default='n10,o12', help='comma list from ' + ','.join(SETS) + '; o12 is the F1.4 reference')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {'sets': {k: analyze(k, out) for k in a.sets.split(',')}, 'synthetic': synthetic_rise_per_diameter()}
    a = res['synthetic']['rise_per_diameter']
    for k, r in res['sets'].items():
        kf = r['vfit']['full49']['k_px_m']
        # Ratio to the 10/12 batch times 1.4 (ER-11): that batch is F1.48 absolute; use F_absolute_25mm.
        r['F_relative_to_o12'] = 1.4 * res['sets']['o12']['vfit']['full49']['k_px_m'] / kf
        r['F_relative_to_o12_fx_normalised'] = r['F_relative_to_o12'] * r['fx_px'] / res['sets']['o12']['fx_px']
        D_mm = kf / a / r['fx_px'] * 1000
        r['entrance_pupil_mm_absolute'] = D_mm
        r['F_absolute_25mm'] = 25.0 / D_mm
        r['view_over_full_growth'] = {n: r['vfit'][n]['k_px_m'] / kf for n in TRACK}
    (out / 'fnumber.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print('synthetic rise per disk diameter', round(a, 4), 'b0', round(res['synthetic']['b0'], 3))
    for k, r in res['sets'].items():
        f = r['vfit']['full49']
        print(f"{k}: frames {r['frames']} fx {r['fx_px']:.1f} Z0 {r['z0_used_m']:.3f} m  full49 k={f['k_px_m']:.2f}±{f['k_se']:.2f} "
              f"x0={f['x0_inv_m']:.3f} rms={f['rms_px']:.3f}  F_rel={r['F_relative_to_o12']:.2f} (fx-norm {r['F_relative_to_o12_fx_normalised']:.2f})  "
              f"F_abs={r['F_absolute_25mm']:.2f} (D={r['entrance_pupil_mm_absolute']:.1f} mm)  "
              f"view/full={ {n: round(v, 2) for n, v in r['view_over_full_growth'].items()} }")


if __name__ == '__main__':
    main()
