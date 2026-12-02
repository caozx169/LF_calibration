# -*- coding: utf-8 -*-
"""b in D = a/(Z+b) + c on the Ubuntu deploy checkerboard sessions (65MP 9x9, mostly 50 mm), against PnP only.

Data: the E28 local copies (runs/calibration/20261009_deploy_history_validation/<session>/), loaded with E28's
own loader (corner order / pixel base bound by the saved per-image poses). Observer = production corners, 9 cross
views, raw prefield D. Z = corner depth from the SAVED per-image PnP pose under the session's stored K/D (what
deploy used); no SL anywhere. Each (view, 4x3 block) gets its own a, c; only b is shared, so block field offsets
cannot bias b. Capture time = per-frame `created_at` from the session raw JSON (fetched read-only).

Reported per session: b free (bootstrap over frames), depth-third hold-out MAE at b = 0 / -f / free,
corr(frame depth, capture time), and b refitted with a disparity drift linear in capture time.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import scipy.optimize as so

from scripts.calibration_validation.common.deploy_history_validation import load
from scripts.calibration_validation.common.b_vs_focal import sse

E28 = Path('runs/calibration/20261009_deploy_history_validation')
OUT = Path('runs/calibration/20261119_chain_closure/deploy_b')
SESSIONS = {'ubuntu_0703': ('camera_lf_calib_20260703_141650', 50), 'ubuntu_0704': ('camera_lf_calib_20260704_1520', 50),
            'ubuntu_0709': ('calib_checker_20260709_234312', 50), 'ubuntu_0811_refocus': ('flexiv_handeye_20260811_173648', 50),
            'ubuntu_0916': ('checker_105mm_20260916_192035', 105)}


def gather(name):
    s = load(name, E28)
    j = json.loads((E28 / name / 'source_intrinsics.json').read_text(encoding='utf-8'))
    poses = {str(x['raw_image']).replace('\\', '/').split('/')[-1].split('.')[0]: x for x in j['samples'] if x['status'] == 'ok' and 'rvec' in x}
    times = json.loads((OUT / 'created_at.json').read_text())[SESSIONS[name][0]]
    import cv2
    w, h = s['size']
    Z, D, G, F, T = [], [], [], [], []
    for fi, fr in enumerate(s['frames']):
        p = poses.get(fr['key'])
        if p is None or fr['key'] not in times:
            continue
        R = cv2.Rodrigues(np.asarray(p['rvec'], float))[0]; t = np.asarray(p['tvec_m'], float).ravel() * 1000
        z = (s['board'] @ R.T + t)[:, 2]
        tm = dt.datetime.fromisoformat(times[fr['key']]).timestamp() / 60.0
        bx = np.clip((fr['xy'][:, 0] / (w / 4)).astype(int), 0, 3); by = np.clip((fr['xy'][:, 1] / (h / 3)).astype(int), 0, 2)
        for v in range(fr['D'].shape[1]):
            if v == s['center']:
                continue
            d = fr['D'][:, v]; ok = np.isfinite(d) & np.isfinite(z)
            Z.append(z[ok]); D.append(d[ok]); G.append(v * 100 + bx[ok] * 3 + by[ok]); F.append(np.full(ok.sum(), fi)); T.append(np.full(ok.sum(), tm))
    T = np.concatenate(T)
    return np.concatenate(Z), np.concatenate(D), np.concatenate(G), np.concatenate(F), T - T.min()


def bfree(Z, D, G, lo=-400, hi=400):
    grid = np.arange(lo, hi + 1, 5.0); grid = grid[grid > -Z.min() + 50]
    b0 = grid[int(np.argmin([sse(Z, D, G, b) for b in grid]))]
    return float(so.minimize_scalar(lambda b: sse(Z, D, G, b), bounds=(b0 - 10, b0 + 10), method='bounded').x)


def holdout(Z, D, G, F, b):
    """contiguous depth thirds over frames; fit per group on two thirds, score depth MAE on the third."""
    fz = np.array([Z[F == f].mean() for f in np.unique(F)]); q = np.quantile(fz, [1 / 3, 2 / 3])
    third = np.digitize(np.array([Z[F == f].mean() for f in F]) if False else np.interp(F, np.unique(F), fz), q)
    out = []
    for k in range(3):
        tr, te = third != k, third == k
        err = []
        for g in np.unique(G[te]):
            st, se = tr & (G == g), te & (G == g)
            if st.sum() < 5 or se.sum() == 0:
                continue
            A = np.c_[1 / (Z[st] + b), np.ones(st.sum())]; a, c = np.linalg.lstsq(A, D[st], rcond=None)[0]
            err.append(np.abs(a / (D[se] - c) - b - Z[se]))
        out.append(float(np.mean(np.concatenate(err))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0); res = {}
    for name, (sess, f) in SESSIONS.items():
        Z, D, G, F, T = gather(name)
        fr = np.unique(F)
        fz = np.array([Z[F == k].mean() for k in fr]); ft = np.array([T[F == k][0] for k in fr])
        b = bfree(Z, D, G)
        bs = []
        for _ in range(200):
            pick = rng.choice(fr, len(fr)); idx = np.concatenate([np.nonzero(F == k)[0] for k in pick])
            bs.append(bfree(Z[idx], D[idx], G[idx]))
        best = min((so.minimize(lambda p: sse(Z, D - p[1] * T / max(T.max(), 1e-9), G, p[0]), [b0, 0.0], method='Nelder-Mead',
                                options=dict(xatol=0.5, fatol=1e-12, maxiter=400)) for b0 in np.arange(-300, 301, 50.0)), key=lambda r: r.fun)
        ho = {bb: holdout(Z, D, G, F, bb) for bb in (0.0, -float(f), b)}
        res[name] = dict(session=sess, focal_mm=f, frames=int(len(fr)), corners_x_views=int(len(Z)), depth_range_mm=[float(Z.min()), float(Z.max())],
                         capture_minutes=float(T.max()), corr_depth_time=float(np.corrcoef(fz, ft)[0, 1]),
                         b_free_mm=b, b_ci90_mm=np.percentile(bs, [5, 95]).tolist(), b_with_time_drift_mm=float(best.x[0]),
                         drift_px_over_session=float(best.x[1]), depth3_mae_b0=ho[0.0], depth3_mae_bminusf=ho[-float(f)], depth3_mae_bfree=ho[b])
        r = res[name]
        print(f"{name:20s} f={f:3d} frames {len(fr):3d}  Z {Z.min():5.0f}-{Z.max():5.0f}  {T.max():5.1f} min  corr(depth,time) {r['corr_depth_time']:+.2f}  "
              f"b {b:+7.1f} [{r['b_ci90_mm'][0]:+7.1f},{r['b_ci90_mm'][1]:+7.1f}]  b|drift {r['b_with_time_drift_mm']:+7.1f}  "
              f"depth3 MAE b=0 {np.round(ho[0.0],1)} b=-f {np.round(ho[-float(f)],1)} free {np.round(ho[b],1)}", flush=True)
    (OUT / 'b_deploy_sessions.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
