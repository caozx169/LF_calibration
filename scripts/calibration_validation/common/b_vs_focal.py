# -*- coding: utf-8 -*-
"""Does the fitted b in D = a/(Z+b) + c track the main-lens focal length? Corner observer, no network.

Measures the fitted b per batch. Against centre-view PnP depth, paraxial theory gives b = 0 for any decoding
lattice (the centre view is a pinhole on the same plane as the other views), so b carries no focal-length meaning.
Measured b swings in sign because a focal-plane slope dip (odd-symmetric about the zero-disparity plane) is
projected onto a/(Z+b)+c over each batch's depth window; see runs/calibration/20261119_chain_closure/neon_mechanism/.

Sources (existing, read-only):
  * field_calibration.mat of each batch: norm_disparitys (37 views x N corners), depths_valid (reference depth
    the production field calibration used for that batch), valid mask; D = mean over valid non-centre views.
  * 2025 batches: lf/calibration/disp_depth_pairs.mat: per-view corner displacement vectors (views x 88 x 2 x
    frames) and SL corner depth (88 x frames). Per view the displacement is projected on its principal axis;
    the fit shares b across views and gives each view its own a, c. (2025 pair files dropped: the parse explained
    almost none of the disparity variance, see report.)
  Field batches: each (view, 4x3 image block) gets its own a, c, so per-block field offsets cannot bias b.
Output keys: `b_free_mm`, `b_ci90_mm` (bootstrap over boards), `depth_range_mm`, `rms_*` at b = 0, -f, free.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.optimize as so

BATCHES = [
    ('20260526', 25, 'field', r'D:\BBNC\Dataset\20260526\field_calib_assets\field_calibration.mat'),
    ('20260524', 50, 'field', r'D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat'),
    ('20260526_2', 50, 'field', r'D:\BBNC\Dataset\20260526_2\field_calib_assets\field_calibration.mat'),
    ('20260604', 50, 'field', r'D:\BBNC\Dataset\20260604\field_calib_assets\field_calibration.mat'),
    ('20251031', 105, 'field', r'D:\BBNC\Dataset\20251031\noscan3\field_calib_assets\field_calibration.mat'),
    ('20251222', 105, 'field', r'D:\BBNC\Dataset\20251222\field_calib_assets\field_calibration.mat'),
]


def load(kind, path):
    """-> list of (Z, D, view_id, board_id) arrays."""
    m = sio.loadmat(path)
    if kind == 'field':
        nd = m['norm_disparitys'].astype(float); ok = m['norm_disparitys_valid'].astype(bool)
        z = m['depths_valid'].astype(float).ravel()
        nd[~ok] = np.nan
        c = int(np.argmin(np.abs(m['uv_offsets']).sum(1)))
        xy = m['impts2d_valid'][:, :, c]                       # centre-view corner position (MATLAB px)
        H, W = [int(v) for v in np.ravel(m['image_size'])]
        nbx, nby = 4, 3                                        # same 4x3 blocks as the production field
        blk = np.clip((xy[:, 0] // (W / nbx)).astype(int), 0, nbx - 1) * nby + np.clip((xy[:, 1] // (H / nby)).astype(int), 0, nby - 1)
        board = np.arange(len(z)) // 88
        Z, D, G, B = [], [], [], []
        for v in range(nd.shape[0]):
            if v == c:
                continue
            g = np.isfinite(nd[v]) & np.isfinite(z) & (z > 0)
            Z.append(z[g]); D.append(nd[v][g]); G.append(v * 100 + blk[g]); B.append(board[g])
        return np.concatenate(Z), np.concatenate(D), np.concatenate(G), np.concatenate(B), dict(stored_b=np.ravel(m['b']).tolist()[:3])
    dsp = m['disparitys'].astype(float)          # views x 88 x 2 x frames
    z = m['pointsdepth'].astype(float)            # 88 x frames
    Z, D, V, B = [], [], [], []
    for v in range(dsp.shape[0]):
        vec = dsp[v].transpose(2, 0, 1).reshape(-1, 2)
        ok = np.isfinite(vec).all(1) & (np.abs(vec).sum(1) > 0)
        if ok.sum() < 20:
            continue
        u = np.linalg.svd(vec[ok] - 0, full_matrices=False)[2][0]
        proj = vec @ u
        zz = z.T.reshape(-1); bb = np.repeat(np.arange(z.shape[1]), z.shape[0])
        g = ok & np.isfinite(zz) & (zz > 0)
        Z.append(zz[g]); D.append(proj[g]); V.append(np.full(g.sum(), v)); B.append(bb[g])
    return (np.concatenate(Z), np.concatenate(D), np.concatenate(V), np.concatenate(B),
            dict(stored_abc=[float(m['a'].item()), float(m['b'].item()), float(m['c'].item())]))


def sse(Z, D, V, b):
    """common b, per-group (a, c) by ordinary least squares; total residual sum of squares, closed form."""
    g = np.unique(V, return_inverse=True)[1]
    x = 1.0 / (Z + b)
    bc = lambda w: np.bincount(g, weights=w)
    n, sx, sy, sxx, sxy, syy = bc(np.ones_like(x)), bc(x), bc(D), bc(x * x), bc(x * D), bc(D * D)
    vxx = sxx - sx * sx / n; vxy = sxy - sx * sy / n; vyy = syy - sy * sy / n
    ok = vxx > 1e-30
    return float(np.sum(vyy[ok] - vxy[ok] ** 2 / vxx[ok]) + np.sum(vyy[~ok]))


def rel_rms(Z, D, V, b):
    """residual RMS relative to the disparity spread, so batches in different units compare."""
    return float(np.sqrt(sse(Z, D, V, b) / len(D)) / np.std(D))


def b_free(Z, D, V):
    grid = np.arange(-400, 301, 5.0)
    grid = grid[grid > -Z.min() + 50]
    s = [sse(Z, D, V, b) for b in grid]
    b0 = grid[int(np.argmin(s))]
    r = so.minimize_scalar(lambda b: sse(Z, D, V, b), bounds=(b0 - 10, b0 + 10), method='bounded')
    return float(r.x)


def main():
    out = {}
    rng = np.random.default_rng(0)
    for name, f, kind, path in BATCHES:
        if not Path(path).exists():
            print(name, 'missing', path); continue
        Z, D, V, B, meta = load(kind, path)
        bf = b_free(Z, D, V)
        boards = np.unique(B); bs = []
        for _ in range(300):
            pick = rng.choice(boards, len(boards))
            idx = np.concatenate([np.nonzero(B == p)[0] for p in pick])
            try:
                bs.append(b_free(Z[idx], D[idx], V[idx]))
            except Exception:
                pass
        ci = np.percentile(bs, [5, 95]).tolist()
        out[name] = dict(focal_mm=f, source=kind, path=path, corners=int(len(Z)), boards=int(len(boards)), views=int(len(np.unique(V))),
                         depth_range_mm=[float(Z.min()), float(Z.max())], b_free_mm=bf, b_ci90_mm=ci,
                         rel_rms_b0=rel_rms(Z, D, V, 0.0), rel_rms_bminusf=rel_rms(Z, D, V, -float(f)), rel_rms_bfree=rel_rms(Z, D, V, bf), **meta)
        o = out[name]
        print(f"{name:11s} f={f:3d} mm  Z {Z.min():6.0f}-{Z.max():6.0f}  boards {len(boards):3d}  b_free {bf:+7.1f} mm  90% [{ci[0]:+7.1f}, {ci[1]:+7.1f}]   rel rms b=0 {o['rel_rms_b0']:.5f}  b=-f {o['rel_rms_bminusf']:.5f}  free {o['rel_rms_bfree']:.5f}  {meta}")
    Path('runs/calibration/20261119_chain_closure/b_vs_focal.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
