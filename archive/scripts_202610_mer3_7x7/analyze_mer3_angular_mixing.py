"""Measure how much angular separation the MER3 light-field camera actually delivers.

Stages:
  detect   all 49 integer views per board frame (green; red/blue for 10/15),
           corners plus edge rise distance of selected views and the 49-view sum.
  analyze  per-view inverse-depth slopes -> effective entrance-pupil positions,
           white per-view intensity, board-interior micro-images, modulation maps
           (field and per colour), blur-vs-defocus V fits, kernel-model comparison.
  figures  four report figures from analysis.json.

Reads source RAW and earlier grids only; writes under --out. No calibration is
published and no camera setting is touched.

f_number_from_blur_growth is a ratio to the 10/12 batch scaled by 1.4: it assumes
that batch was exactly F1.4. Its absolute reading is F1.48, and the system-equivalent wide-open reading is about
F1.6 (M17, errata ER-11; the lens alone was not measured). For absolute F-numbers use the synthetic-disc calibration
in measure_mer3_fnumber_blur_growth.py (F_absolute_25mm), which reproduced the ring
at F2 and F2.8 on 2026-11-16.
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
import tifffile
from scipy.optimize import least_squares

from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board
import mer3_mixing_model as mm

OFFS = [(v, u) for v in range(-3, 4) for u in range(-3, 4)]  # (dv, du); index 24 is the centre view
SEL = {'c': 24, 'u-1': 23, 'u+1': 25, 'u-2': 22, 'u+2': 26, 'u-3': 21, 'u+3': 27, 'v-1': 17, 'v+1': 31}
W_VIEW, H_VIEW = 639, 638
PIX_UM, F_MM, NOMINAL_B_UM = 2.74, 25.0, 27.0
MULTI = Path('runs/mer3_7x7_20261010/multiexposure')
CASES = {
    'o12': dict(label='10/12, F1.4', boards='runs/mer3_7x7_20261012_batch/source_raw/*.raw',
                grid='runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis/mla_centers_white_candidate_yx.npy',
                colors=['G']),
    'b1': dict(label='10/15 batch 1, F2-2.8', boards='runs/mer3_20261015/source_raw/*.raw',
               white='runs/mer3_20261015/foam_raw/*.raw',
               grid='runs/mer3_20261015_2/foam_analysis/centers_batch1_foam_yx.npy', colors=['G', 'R', 'B']),
    'b2': dict(label='10/15 batch 2, ~F2.8', boards='runs/mer3_20261015_2/source_raw/Pic_2026101523[3][12]*.raw',
               white='runs/mer3_20261015_2/source_raw/Pic_202610152330*.raw',
               grid='runs/mer3_20261015_2/foam_analysis/centers_batch2_foam_yx.npy', colors=['G', 'R', 'B']),
}
# 2026-11-16 aperture series on the 11/10 reassembly: ring at F1.4 / F2 / F2.8, one exposure,
# one lattice for all three (analyze_mer3_aperture_series grid stage; already cropped).
S16 = 'runs/mer3_7x7_20261116'
CASES.update({k: dict(label=f'11/16 ring {r}', boards=f'{S16}/source_raw/{r}/checker/*.raw',
                      white=f'{S16}/source_raw/{r}/white/*.raw', grid=f'{S16}/aperture_series/centers_ideal.npy',
                      crop=0, colors=['G']) for k, r in [('a14', 'F1.4'), ('a20', 'F2'), ('a28', 'F2.8')]})
ACTIVE = ['o12', 'b1', 'b2']  # --cases
REFERENCE = Path('runs/mer3_20261015_angular/analysis.json')  # o12 (recorded F1.4) when it is not re-run
PARITY = (np.arange(4504)[:, None] % 2) * 2 + (np.arange(4504)[None] % 2)  # 0 R, 1/2 G, 3 B


def _finite(o):
    """NaN (a frame or view without a detection) becomes null; everything else is unchanged."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return None if isinstance(o, float) and not np.isfinite(o) else o


def dump(path, obj):
    path.write_text(json.dumps(_finite(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def read_raw(f):
    return np.fromfile(f, np.uint8).reshape(4504, 4504)


def frames(pattern):
    files = sorted(Path('.').glob(pattern))
    assert files and all(f.stat().st_size == 4504 ** 2 for f in files), pattern
    return files


def grid_of(case):
    g, crop = np.load(CASES[case]['grid']), CASES[case].get('crop', 2)
    g = np.rint(g[crop:-crop, crop:-crop] if crop else g).astype(np.int32)
    assert g.shape == (H_VIEW, W_VIEW, 2) and g.min() >= 3 and g.max() <= 4500
    return g


def white_image(case):
    if case == 'o12':  # 10/10 F1.4 foam, 0 dB 40 ms, matched dark (AWB off at that time)
        return (tifffile.imread(MULTI / 'foam_white_gain0_20261010_164823/mean/40.tif').astype(np.float64)
                - tifffile.imread(MULTI / 'capped_dark_gain0_20261010_165346/mean/40.tif'))
    return np.mean([read_raw(f).astype(np.float64) for f in frames(CASES[case]['white'])], axis=0)


def view(raw, grid, dv, du, color):
    """Native integer sample per lenslet; keep one CFA colour, fill the rest by a normalised tent."""
    sy, sx = grid[..., 0] + dv, grid[..., 1] + du
    par = PARITY[sy, sx]
    measured = (par == 1) | (par == 2) if color == 'G' else par == {'R': 0, 'B': 3}[color]
    value = raw[sy, sx].astype(np.float32)
    t = [1, 2, 1] if color == 'G' else [1, 2, 3, 2, 1]  # R/B occupy a quarter of the lenslets
    kernel = np.outer(t, t).astype(np.float32)
    num = cv2.filter2D(np.where(measured, value, 0), -1, kernel)
    wt = cv2.filter2D(measured.astype(np.float32), -1, kernel)
    v = np.divide(num, wt, out=np.zeros_like(value), where=wt > 0)
    v[measured] = value[measured]
    return v


def to8(v):
    lo, hi = np.percentile(v, [1, 99])
    return np.rint(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def rise(img, corners):
    r, _ = cv2.estimateChessboardSharpness(to8(img), (11, 8), corners.reshape(-1, 1, 2).astype(np.float32))
    return float(r[0])


def detect_frame(args):
    f, case, color = args
    cv2.setNumThreads(1)
    raw, grid = read_raw(f), grid_of(case)
    vs = {k: view(raw, grid, *OFFS[k], color) for k in range(49)}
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
    if color == 'G':
        sharp = {n: rise(vs[k], corners[k]) for n, k in SEL.items() if np.isfinite(corners[k]).all()}
        if np.isfinite(corners[24]).all():
            sharp['full49'] = rise(sum(vs.values()) / 49, corners[24])
    return corners, sharp


def stage_detect(out):
    for case in ACTIVE:
        cfg = CASES[case]
        files = frames(cfg['boards'])
        for color in cfg['colors']:
            with ProcessPoolExecutor(24) as ex:
                res = list(ex.map(detect_frame, [(str(f), case, color) for f in files]))
            corners = np.stack([r[0] for r in res])
            np.save(out / f'corners49_{case}_{color}.npy', corners)
            if color == 'G':
                dump(out / f'sharpness_{case}.json', {'files': [f.name for f in files], 'rise_px': [r[1] for r in res]})
            print(case, color, len(files), 'complete views', int(np.isfinite(corners).all(axis=(2, 3, 4)).sum()), '/', len(files) * 49, flush=True)


def central_pnp(corners, square_mm=20.0):
    """Restricted central camera (fx=fy, fixed principal point, k1 only) and per-corner Z (m)."""
    yy, xx = np.mgrid[:8, :11]
    obj = np.stack([xx, yy, np.zeros_like(xx)], -1).reshape(-1, 3).astype(np.float32) * square_mm
    ids = np.flatnonzero(np.isfinite(corners[:, 24]).all(axis=(1, 2, 3)))
    pts = corners[ids, 24].reshape(-1, 88, 2)
    f0 = F_MM / (PIX_UM / 1000 * 7.0)
    k0 = np.array([[f0, 0, (W_VIEW - 1) / 2], [0, f0, (H_VIEW - 1) / 2], [0, 0, 1.]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, D, _, _ = cv2.calibrateCamera([obj.copy() for _ in ids], [p[:, None].copy() for p in pts],
                                          (W_VIEW, H_VIEW), k0, np.zeros(5), flags=flags)
    Z = np.full((corners.shape[0], 88), np.nan)
    for i, p in zip(ids, pts):
        ok, r, t = cv2.solvePnP(obj, p, K, D)
        assert ok
        R, _ = cv2.Rodrigues(r)
        Z[i] = (obj @ R.T + t.ravel())[:, 2] / 1000
    assert np.nanmin(Z) > 0
    return K, D, float(rms), Z


def fit_views(corners, Z, mask=None):
    """Displacement of each view relative to the centre view: d = a + s/Z per corner, pooled."""
    slope = np.full((49, 2), np.nan)
    icpt = np.full((49, 2), np.nan)
    n = np.zeros(49, int)
    c0 = corners[:, 24].reshape(-1, 88, 2)
    for k in range(49):
        d = corners[:, k].reshape(-1, 88, 2) - c0
        good = np.isfinite(d).all(axis=(1, 2)) & np.isfinite(Z).all(axis=1)
        if good.sum() < 5:
            continue
        m = np.ones((good.sum(), 88), bool) if mask is None else mask[good]
        if m.sum() < 150:
            continue
        A = np.c_[np.ones(m.sum()), 1 / Z[good][m]]
        coef = np.linalg.lstsq(A, d[good][m], rcond=None)[0]
        icpt[k], slope[k] = coef
        n[k] = good.sum()
    return slope, icpt, n


def per_step(slope, f):
    """Mean |baseline| per view step (mm) from the +-1 and +-2 pairs on both axes."""
    pairs = [(25, 23, 0, 2), (31, 17, 1, 2), (26, 22, 0, 4), (38, 10, 1, 4)]
    return float(-np.mean([(slope[a, c] - slope[b, c]) / s for a, b, c, s in pairs]) / f * 1000)


def white_views(img, grid):
    pm = np.array([img[PARITY == q].mean() for q in range(4)])
    bal = img / pm[PARITY]
    W = np.array([[bal[grid[..., 0] + dv, grid[..., 1] + du].mean() for du in range(-3, 4)] for dv in range(-3, 4)])
    return W / W.mean(), pm.tolist()


def modulation_map(img, tile=140):
    """Local first/second-harmonic modulation of the micro-image lattice (CFA-balanced)."""
    pm = np.array([img[PARITY == q].mean() for q in range(4)])
    bal = img / pm[PARITY]
    n = 4504 // tile
    win = np.outer(np.hanning(tile), np.hanning(tile))
    i1, i2 = int(round(tile / 7.004)), int(round(2 * tile / 7.004))
    m1, m2 = np.zeros((n, n)), np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            t = bal[a * tile:(a + 1) * tile, b * tile:(b + 1) * tile]
            F = np.abs(np.fft.fft2((t - t.mean()) * win))
            dc = (t * win).sum()
            pk = lambda iy, ix: F[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].max()
            m1[a, b] = (pk(0, i1) + pk(i1, 0)) / dc
            m2[a, b] = (pk(0, i2) + pk(i2, 0)) / dc
    return m1, m2


def colour_modulation(img):
    sub = img[1228:3276, 1228:3276]
    N = sub.shape[0]
    win = np.outer(np.hanning(N), np.hanning(N))
    par = PARITY[1228:3276, 1228:3276]
    out = {}
    for col, sel in [('R', par == 0), ('G', (par == 1) | (par == 2)), ('B', par == 3)]:
        F = np.abs(np.fft.fft2(sub * sel * win))
        i1, i2 = int(round(N / 7.004)), int(round(2 * N / 7.004))
        pk = lambda iy, ix: F[max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3].max()
        out[col] = [float((pk(0, i1) + pk(i1, 0)) / F[0, 0]), float((pk(0, i2) + pk(i2, 0)) / F[0, 0])]
    return out


def board_interiors(case, corners):
    """Mean 7x7 micro-image of lenslets deep inside white and black squares (central-view homography)."""
    grid = grid_of(case)
    vy, vx = np.mgrid[:H_VIEW, :W_VIEW]
    obj = np.stack(np.meshgrid(np.arange(11), np.arange(8)), -1).reshape(-1, 2).astype(np.float32)
    acc = {'white': [], 'black': []}
    for f, c in zip(frames(CASES[case]['boards']), corners[:, 24]):
        if not np.isfinite(c).all():
            continue
        raw = read_raw(f).astype(np.float64)
        Hm, _ = cv2.findHomography(c.reshape(-1, 2), obj)
        b = cv2.perspectiveTransform(np.stack([vx, vy], -1).reshape(-1, 1, 2).astype(np.float32), Hm).reshape(H_VIEW, W_VIEW, 2)
        inside = (b[..., 0] > -.7) & (b[..., 0] < 10.7) & (b[..., 1] > -.7) & (b[..., 1] < 7.7)
        deep = inside & (np.abs(b[..., 0] % 1 - .5) < .2) & (np.abs(b[..., 1] % 1 - .5) < .2)
        parity = (np.floor(b[..., 0]) + np.floor(b[..., 1])).astype(int) % 2
        centre = raw[grid[..., 0], grid[..., 1]]
        white_par = int(centre[deep & (parity == 1)].mean() > centre[deep & (parity == 0)].mean())
        for lab, sel in [('white', deep & (parity == white_par)), ('black', deep & (parity != white_par))]:
            ii, jj = np.nonzero(sel)
            acc[lab].append([[raw[grid[ii, jj, 0] + dv, grid[ii, jj, 1] + du].mean() for du in range(-3, 4)] for dv in range(-3, 4)])
    w, k = np.mean(acc['white'], 0), np.mean(acc['black'], 0)
    return {'frames': len(acc['white']), 'white_dn': w.tolist(), 'white_norm': (w / w.mean()).tolist(),
            'black_over_white': (k / w).tolist(), 'black_over_white_mean': float(k.mean() / w.mean())}


def vfit(x, y):
    """rise^2 = b0^2 + k^2 (x - x0)^2: k is the blur growth, x0 the sharpest plane."""
    ok = np.isfinite(y) & np.isfinite(x)
    s = least_squares(lambda p: np.hypot(p[0], p[1] * (x[ok] - p[2])) - y[ok], [2.5, 10, .1])
    cov = np.linalg.inv(s.jac.T @ s.jac) * np.sum(s.fun ** 2) / (ok.sum() - 3)
    return {'b0_px': abs(float(s.x[0])), 'k_px_m': abs(float(s.x[1])), 'x0_inv_m': float(s.x[2]),
            'k_se': float(np.sqrt(cov[1, 1])), 'x0_se': float(np.sqrt(cov[2, 2])), 'rms_px': float(np.sqrt(np.mean(s.fun ** 2)))}


def kernel_comparison(meas, n_by_case, b_bounds=(18., 40.)):
    """Fit one shared kernel family + gap b to W, baselines, footprint ratio and harmonics of all apertures.

    These families are symmetric mixing kernels. They cannot represent un-focused light transmitted by the
    un-chromed part of a cell (it comes from the opposite side of the pupil), so their weights are not light
    fractions and the fitted gap is only a model coordinate (docs/calibration/errata.md ER-01, ER-03).
    """
    families = {
        'gauss': (lambda p: mm.gauss(p[0]), [2.0], [.3], [5.]),
        'square': (lambda p: mm.square(p[0]), [6.], [1.], [9.]),
        'core+square': (lambda p: (1 - p[1]) * mm.gauss(p[0]) + p[1] * mm.square(p[2]), [.8, .8, 6.5], [.2, 0, 1], [3, 1, 9]),
        'core+gauss': (lambda p: (1 - p[1]) * mm.gauss(p[0]) + p[1] * mm.gauss(p[2]), [.8, .7, 2.5], [.2, 0, 1], [3, 1, 8]),
    }

    def predict(kfun, q):
        k, b = kfun(q[:-1]), q[-1]
        res = {}
        for case, N in n_by_case.items():
            R = b / (2 * N * PIX_UM)
            W, X = mm.views(R, k)
            res[case] = dict(W=W, B=-(F_MM * PIX_UM / b) * X, fp=mm.footprint_ratio(R, k), h=mm.harmonics(R, k))
        return res

    out = {}
    for name, (kfun, x0, lo, hi) in families.items():
        def resid(q):
            pr, r = predict(kfun, q), []
            for case, M in meas.items():
                P_ = pr[case]
                r += list(((P_['W'] - M['W']) / .03).ravel()) + list(((P_['B'] - M['B']) / .1).ravel())
                r += [(P_['fp'] - M['fp']) / .05, (P_['h'][0] - M['m1']) / .02, (P_['h'][1] - M['m2']) / .01]
            return np.array(r)
        s = least_squares(resid, x0 + [float(np.clip(27., *b_bounds))], bounds=(lo + [b_bounds[0]], hi + [b_bounds[1]]),
                          diff_step=1e-3)
        pr = predict(kfun, s.x)
        out[name] = {'params': s.x[:-1].tolist(), 'gap_b_um': float(s.x[-1]), 'half_chi2': float(s.cost), 'cases': {
            c: {'W_rms': float(np.sqrt(np.mean((pr[c]['W'] - meas[c]['W']) ** 2))),
                'B_rms_mm': float(np.sqrt(np.mean((pr[c]['B'] - meas[c]['B']) ** 2))),
                'Bx_pos_mm_model_u123': (-pr[c]['B'][3, 4:, 0]).tolist(),
                'footprint_ratio': pr[c]['fp'], 'm1_m2': list(pr[c]['h'])} for c in meas}}
        print('kernel', name, round(s.cost), np.round(s.x, 2), flush=True)
    return out


def stage_analyze(out, b_bounds=(18., 40.)):
    res = {'cases': {}, 'notes': [
        'Beff = inverse-depth slope / fitted central focal length: baseline on the entrance pupil, mm.',
        'Nominal step F*pixel/f_MLA = 25*2.74/27 = 2.537 mm per sensor px.',
        'PnP depths are inferred, not independent ground truth; LOO not repeated here (see M10/M11).']}
    for case in ACTIVE:
        cfg = CASES[case]
        r = {'label': cfg['label'], 'colors': {}}
        for color in cfg['colors']:
            c = np.load(out / f'corners49_{case}_{color}.npy')
            K, D, rms, Z = central_pnp(c)
            f = float(K[0, 0])
            slope, icpt, n = fit_views(c, Z)
            entry = {'fview_px': f, 'k1': float(D.ravel()[0]), 'central_rms_px': rms,
                     'z_range_m': [float(np.nanmin(Z)), float(np.nanmax(Z))],
                     'complete_views': int(np.isfinite(c).all(axis=(2, 3, 4)).sum()), 'requested_views': int(c.shape[0] * 49),
                     'beff_mm': (slope / f * 1000).tolist(), 'frames_per_view': n.tolist(), 'per_step_mm': per_step(slope, f)}
            if color == 'G':
                z0 = {}
                for rr in [1, 2]:
                    for ax, (p, m) in [('x', (24 + rr, 24 - rr)), ('y', (24 + 7 * rr, 24 - 7 * rr))]:
                        ci = 0 if ax == 'x' else 1
                        z0[f'{ax}_pm{rr}'] = float(-(slope[p, ci] - slope[m, ci]) / (icpt[p, ci] - icpt[m, ci]))
                entry['zero_disparity_Z0_m'] = z0
                c0 = c[:, 24].reshape(-1, 88, 2)
                regions = {}
                for iy in range(3):
                    for ix in range(3):
                        mask = ((c0[..., 0] >= ix * W_VIEW / 3) & (c0[..., 0] < (ix + 1) * W_VIEW / 3)
                                & (c0[..., 1] >= iy * H_VIEW / 3) & (c0[..., 1] < (iy + 1) * H_VIEW / 3))
                        s2, _, n2 = fit_views(c, Z, mask=mask)
                        regions[f'{iy}{ix}'] = {'corners': int(np.sum(mask)),
                                                'per_step_mm': per_step(s2, f) if np.isfinite(s2[[23, 25, 22, 26, 17, 31, 10, 38]]).all() else None}
                entry['regions_row_col'] = regions
                sh = json.loads((out / f'sharpness_{case}.json').read_text(encoding='utf-8'))
                x = 1 / np.nanmean(Z, axis=1) - 1 / np.mean(list(z0.values()))
                entry['blur_vs_defocus'] = {'inv_z_minus_inv_z0': x.tolist(), 'z0_used_m': float(np.mean(list(z0.values()))),
                                            'rise_px': sh['rise_px'],
                                            'vfit': {k: vfit(x, np.array([row.get(k, np.nan) for row in sh['rise_px']])) for k in list(SEL) + ['full49']}}
                entry['board_interiors'] = board_interiors(case, c)
            r['colors'][color] = entry
            print(case, color, 'per-step', round(entry['per_step_mm'], 3), flush=True)
        img = white_image(case)
        W, pm = white_views(img, grid_of(case))
        m1, m2 = modulation_map(img)
        r['white'] = {'W_view_norm': W.tolist(), 'cfa_means': pm, 'm1_map': m1.tolist(), 'm2_map': m2.tolist(),
                      'm1_median': float(np.median(m1)), 'm2_median': float(np.median(m2)),
                      'colour_m1_m2_centre': colour_modulation(img)}
        res['cases'][case] = r
    # Aperture from full-aperture blur growth, scaled so that the 10/12 batch is F1.4.
    # Relative only (ER-11): the 10/12 batch reads F1.48 absolute, so these values are ~5% low.
    # The absolute scale is F_absolute_25mm in measure_mer3_fnumber_blur_growth.py.
    ref = (res['cases'] if 'o12' in ACTIVE else json.loads(REFERENCE.read_text(encoding='utf-8'))['cases'])['o12']['colors']['G']
    k_ref = ref['blur_vs_defocus']['vfit']['full49']['k_px_m']
    n_by_case = {c: 1.4 * k_ref / res['cases'][c]['colors']['G']['blur_vs_defocus']['vfit']['full49']['k_px_m'] for c in ACTIVE}
    res['f_number_from_blur_growth'] = n_by_case
    # k scales with entrance pupil x view focal length, so the like-for-like ratio divides by fview.
    res['f_number_from_blur_growth_fx_normalised'] = {
        c: n_by_case[c] * res['cases'][c]['colors']['G']['fview_px'] / ref['fview_px'] for c in ACTIVE}
    meas = {}
    for c in ACTIVE:
        G = res['cases'][c]['colors']['G']
        v = G['blur_vs_defocus']['vfit']
        meas[c] = dict(W=np.array(res['cases'][c]['white']['W_view_norm']), B=np.array(G['beff_mm']).reshape(7, 7, 2),
                       fp=v['c']['k_px_m'] / v['full49']['k_px_m'], m1=res['cases'][c]['white']['m1_median'],
                       m2=res['cases'][c]['white']['m2_median'])
    res['kernel_models'] = kernel_comparison(meas, n_by_case, b_bounds)
    res['kernel_models_gap_bounds_um'] = list(b_bounds)
    ideal = {}
    for c, N in n_by_case.items():
        W, X = mm.views(NOMINAL_B_UM / (2 * N * PIX_UM), mm.gauss(.3))
        ideal[c] = {'W_view_norm': W.tolist(), 'beff_mm': (-(F_MM * PIX_UM / NOMINAL_B_UM) * X).tolist()}
    res['ideal_nominal_gap'] = ideal
    dump(out / 'analysis.json', res)


def stage_figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = json.loads((out / 'analysis.json').read_text(encoding='utf-8'))
    ink, ink2, grid_c, surf = '#0b0b0b', '#52514e', '#d9d8d4', '#fcfcfb'
    col = {'o12': '#2a78d6', 'b1': '#eb6834', 'b2': '#1baf7a', 'a14': '#2a78d6', 'a20': '#eb6834', 'a28': '#1baf7a'}
    Nb = res['f_number_from_blur_growth']
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2,
                         'ytick.color': ink2, 'axes.facecolor': surf, 'figure.facecolor': surf, 'axes.grid': True,
                         'grid.color': grid_c, 'grid.linewidth': .6})
    order = [c for c in CASES if c in res['cases']]
    # 1. effective entrance-pupil positions of all 49 views
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    for ax, c in zip(axs, order):
        N = Nb[c]
        rad = F_MM / (2 * N)
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, color=ink2, lw=1, ls='--', label=f'aperture F{N:.2f}'))
        uu, vv = np.meshgrid(range(-3, 4), range(-3, 4))
        step = F_MM * PIX_UM / NOMINAL_B_UM
        ax.scatter(uu * step, vv * step, s=22, facecolors='none', edgecolors='#9b9a96', lw=.8, label='nominal (2.54 mm/step)')
        B = -np.array(res['cases'][c]['colors']['G']['beff_mm']).reshape(7, 7, 2)
        ax.scatter(B[..., 0], B[..., 1], s=22, color=col[c], edgecolors=surf, lw=.6, zorder=3, label='measured')
        ax.plot(B[3, :, 0], B[3, :, 1], color=col[c], lw=1)
        ax.plot(B[:, 3, 0], B[:, 3, 1], color=col[c], lw=1)
        ax.set(xlim=(-9.5, 9.5), ylim=(-9.5, 9.5), aspect='equal', xlabel='entrance-pupil x (mm)', ylabel='entrance-pupil y (mm)',
               title=f"{res['cases'][c]['label']} (blur growth: F{N:.2f})")
        ax.legend(loc='upper right', fontsize=7, frameon=True, facecolor=surf, edgecolor='none')
    fig.suptitle('Where each of the 49 views actually looks from: inverse-depth slope / focal length', color=ink)
    fig.savefig(out / 'fig1_effective_pupil_positions.png', dpi=150)
    plt.close(fig)
    # 2. white per-view intensity, centre row, measured vs ideal
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True, sharey=True)
    for ax, c in zip(axs, order):
        u = np.arange(-3, 4)
        ax.plot(u, np.array(res['ideal_nominal_gap'][c]['W_view_norm'])[3], color='#9b9a96', lw=2, ls='--', marker='o', ms=4, label='ideal 27 um gap, sharp spot')
        ax.plot(u, np.array(res['cases'][c]['white']['W_view_norm'])[3], color=col[c], lw=2, marker='o', ms=5, label='measured white')
        ax.set(xlabel='view u (sensor px from grid centre)', title=f"{res['cases'][c]['label']}")
        ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel('white intensity per view (mean of 49 = 1)')
    fig.suptitle('Angular response of the white micro-image (centre row of views)', color=ink)
    fig.savefig(out / 'fig2_white_angular_response.png', dpi=150)
    plt.close(fig)
    # 3. blur vs defocus
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True, sharey=True)
    for ax, c in zip(axs, order):
        bd = res['cases'][c]['colors']['G']['blur_vs_defocus']
        x = np.array(bd['inv_z_minus_inv_z0'], dtype=float)  # null (frame without a board) -> nan
        xs = np.linspace(np.nanmin(x) - .02, np.nanmax(x) + .02, 200)
        for key, colr, lab in [('full49', '#9b9a96', 'sum of all 49 pixels'), ('c', col[c], 'centre view only')]:
            y = np.array([r.get(key, np.nan) for r in bd['rise_px']])
            v = bd['vfit'][key]
            ax.scatter(x, y, s=16, color=colr, edgecolors=surf, lw=.5, zorder=3)
            ax.plot(xs, np.hypot(v['b0_px'], v['k_px_m'] * (xs - v['x0_inv_m'])), color=colr, lw=2,
                    label=f"{lab}: {v['k_px_m']:.1f} px per 1/m")
        ax.axvline(0, color=ink2, lw=.8, ls=':')
        ax.axvline(bd['vfit']['full49']['x0_inv_m'], color=ink2, lw=.8, ls='--')
        ax.set(xlabel='1/Z - 1/Z0(zero disparity)  (1/m)', title=res['cases'][c]['label'])
        ax.legend(fontsize=7, frameon=False, loc='upper center')
    axs[0].set_ylabel('edge rise 10-90% (view px)')
    fig.suptitle('Edge rise against defocus: all 49 pixels and the centre view (dotted: zero disparity; dashed: sharpest plane)', color=ink)
    fig.savefig(out / 'fig3_blur_vs_defocus.png', dpi=150)
    plt.close(fig)
    # 4. field map of micro-image modulation (b2) with regional baselines
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for ax, c in zip(axs, order[-2:]):
        m1 = np.array(res['cases'][c]['white']['m1_map'])
        im = ax.imshow(m1, cmap='Blues', extent=(0, 4480, 4480, 0), vmin=0)
        plt.colorbar(im, ax=ax, label='1st-harmonic modulation of micro-image lattice')
        for key, reg in res['cases'][c]['colors']['G']['regions_row_col'].items():
            if reg['per_step_mm'] is None:
                continue
            iy, ix = int(key[0]), int(key[1])
            ax.text((ix + .5) * 4480 / 3, (iy + .5) * 4480 / 3, f"{reg['per_step_mm']:.2f} mm/step", ha='center', va='center',
                    color=ink, fontsize=8, bbox=dict(boxstyle='round,pad=.2', fc=surf, ec='none', alpha=.85))
        ax.set(xlabel='sensor x (px)', ylabel='sensor y (px)', title=f"{res['cases'][c]['label']}: foam modulation\n"
                                                               "labels = board baseline per view step")
        ax.grid(False)
    fig.savefig(out / 'fig4_field_modulation.png', dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('runs/mer3_20261015_angular'))
    p.add_argument('--stage', choices=['detect', 'analyze', 'figures', 'all'], required=True)
    p.add_argument('--cases', default=','.join(ACTIVE), help='comma list from ' + ','.join(CASES))
    p.add_argument('--gap-bounds', type=float, nargs=2, default=[18., 40.], help='kernel-model gap bounds, um')
    a = p.parse_args()
    ACTIVE[:] = a.cases.split(',')
    assert all(c in CASES for c in ACTIVE), ACTIVE
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage in ['detect', 'all']:
        stage_detect(a.out)
    if a.stage in ['analyze', 'all']:
        stage_analyze(a.out, tuple(a.gap_bounds))
    if a.stage in ['figures', 'all']:
        stage_figures(a.out)


if __name__ == '__main__':
    main()
