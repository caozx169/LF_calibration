# -*- coding: utf-8 -*-
"""Step 3 of the 20251222 chain closure: each checkpoint's own disparity->depth coef, deploy style.

Deploy (LFdisp_deploy docs/calibration/calibration_principles.md, lf_model_coef.py): the network's
disparity is converted with a coef fitted on checkerboard corners, d_model = a / Z_pnp + c (b = 0),
with Z_pnp from center-view PnP. Here: model pred_disp (legacy sign, as coef.mat) on the 44 POSTFIELD
checkerboard stacks (same field asset as the sculpture eval), bilinearly sampled at the detected
center-view corners (MATLAB 1-based -> 0-based), Z from PnP under the fixed K_ref/D_ref (iniCamPose,
same as step 1). Folds = interleaved5 roster; each fold fits on train frames, scores held-out frames.

Output keys: `a`, `c` (legacy sign, usable as coef.mat a/c with b=0), `heldout_z_mae_mm`,
`heldout_slope_mm_per_m` (per-frame mean of Z_hat - Z_pnp against depth), `train_rms_px`.
Reads source assets and downloaded npz; writes only to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.optimize as so

from scripts.calibration_validation.common.validate_pnp_sl_reference import pnp
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs
from scripts.calibration_validation.common.sl_similarity_to_pnp import OBS, SL_DIR, MODELS, INICAM

GATE = (1000.0, 2600.0)


def bilinear(img, x, y):
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
    H, W = img.shape
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
    out = np.full(len(x), np.nan)
    x0, y0, fx, fy = x0[ok], y0[ok], fx[ok], fy[ok]
    out[ok] = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
               + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return out


def fit(z, d):
    m = (z > GATE[0]) & (z < GATE[1]) & np.isfinite(d)
    A = np.c_[1 / z[m], np.ones(m.sum())]
    p0 = np.linalg.lstsq(A, d[m], rcond=None)[0]
    r = so.least_squares(lambda p: A @ p - d[m], p0, loss='soft_l1', f_scale=0.05)
    return float(r.x[0]), float(r.x[1]), float(np.sqrt(np.mean((A @ r.x - d[m]) ** 2)))


def score(per, keys, a, c):
    errs, fz, fe = [], [], []
    for k in keys:
        z, d = per[k]
        m = np.isfinite(d) & (d - c != 0)
        zh = a / (d[m] - c)
        e = zh - z[m]
        errs.append(e); fz.append(z[m].mean() / 1000); fe.append(e.mean())
    e = np.concatenate(errs); fz = np.array(fz); fe = np.array(fe)
    return dict(heldout_z_mae_mm=float(np.mean(np.abs(e))), heldout_z_mean_mm=float(e.mean()),
                heldout_slope_mm_per_m=float(np.polyfit(fz - fz.mean(), fe, 1)[0]), corners=int(len(e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz_root', type=Path, required=True, help='<root>/<model tag>/checkerboard_<id>_interp_data.npz')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    d, board, frames = load_inputs(OBS, SL_DIR, '20251222')
    frames = [f for f in frames if f['key'].startswith('checkerboard/')]
    ic = sio.loadmat(INICAM); K = ic['K'].astype(float); cam = d['camera']
    D = np.r_[np.ravel(cam['radialDistortion'])[:2], 0, 0, 0.]
    zp = {f['key']: (pnp(board, f['xy'], K, D)['xyz'][:, 2], f['xy'] - 1.0) for f in frames}
    folds = sorted([e for e in json.loads(MODELS.read_text(encoding='utf-8'))
                    if e['kd_mode'] == 'train_radial2' and e['scheme'] == 'interleaved5'], key=lambda e: e['fold'])
    out = {}
    for mdir in sorted(p for p in args.npz_root.iterdir() if p.is_dir()):
        per = {}
        for k, (z, xy) in zp.items():
            f = mdir / f"checkerboard_{k.split('/')[1]}_interp_data.npz"
            if not f.exists():
                continue
            pd = np.load(f)['pred_disp'].astype(np.float64)
            dd = bilinear(pd, xy[:, 0], xy[:, 1])
            ok = np.isfinite(z) & np.isfinite(dd)
            per[k] = (z[ok], dd[ok])
        if len(per) < 40:
            print(mdir.name, 'only', len(per), 'frames; skipped'); continue
        rows = []
        for e in folds:
            tr = [k for k in e['train_keys'] if k in per]; te = [k for k in e['test_keys'] if k in per]
            a, c, rms = fit(np.concatenate([per[k][0] for k in tr]), np.concatenate([per[k][1] for k in tr]))
            rows.append(dict(fold=int(e['fold']), a=a, c=c, train_rms_px=rms, **score(per, te, a, c)))
        a, c, rms = fit(np.concatenate([v[0] for v in per.values()]), np.concatenate([v[1] for v in per.values()]))
        out[mdir.name] = dict(a=a, c=c, b=0.0, train_rms_px=rms, frames=len(per), folds=rows,
                              heldout_z_mae_mm=float(np.mean([r['heldout_z_mae_mm'] for r in rows])),
                              heldout_slope_mm_per_m_folds=[r['heldout_slope_mm_per_m'] for r in rows],
                              a_fold_spread=float(np.ptp([r['a'] for r in rows])))
        o = out[mdir.name]
        print(f"{mdir.name:28s} a={a:9.2f} c={c:8.4f} rms={rms:.4f}px heldout MAE {o['heldout_z_mae_mm']:.2f} mm slope/fold {np.round(o['heldout_slope_mm_per_m_folds'],1)} a spread {o['a_fold_spread']:.1f}")
    (args.out / 'model_coef_vs_pnp.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
