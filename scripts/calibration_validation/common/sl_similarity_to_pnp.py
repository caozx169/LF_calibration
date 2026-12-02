# -*- coding: utf-8 -*-
"""Step 1 of the 20251222 measurement-chain closure: tie the SL scanner to the checkerboard.

The custom 1222 board (print error 1-10 um, rigid and flat) is taken as the length
standard. The reference depth is checkerboard PnP under ONE fixed K_ref/D_ref (the
stored center calibration iniCamPose, which the LFdisp evaluation also uses), so the
target does not move between candidates (deploy protocol 2026-07-04, option B).

This script fits a 7-dof similarity  X_lf = s * R @ X_sl + t  from SL corner XYZ
(scanner frame, same frame as iniCamPose pcCoord / mpdat XYZ) to the PnP corner XYZ in
the LF center-camera frame, and compares it with the 6-dof rigid fit and the stored
iniCamPose T. Folds = interleaved5 roster of extrinsic_verified/models.json; each fold
fits on its train frames and is scored on its test frames.

Output keys describe what is measured: `scale_s` (SL length per PnP length is 1/s),
`heldout_dz_*` (PnP z minus transformed-SL z on held-out corners), `heldout_slope_mm_per_m`
(OLS slope of per-frame mean dz against per-frame mean depth). A sensitivity block repeats
the fit with each fold's train-only K/D (fx moves ~1% between folds), because board scale,
fx and SL depth scale are first-order equivalent: the board fixes the first, not fx.

Reads source assets only; writes only to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

from scripts.calibration_validation.common.validate_pnp_sl_reference import pnp, orientations
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs

OBS = Path('runs/calibration/20260930_all_sl/camera_observations.json')
SL_DIR = Path('runs/calibration/20260930_all_sl/20251222/sl_native')
MODELS = Path('runs/calibration/20260930_all_sl/20251222/extrinsic_verified/models.json')
INICAM = Path(r'D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat')


def umeyama(src, dst, with_scale=True):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        S[2, 2] = -1
    R = u @ S @ vt
    s = float(np.trace(np.diag(sv) @ S) / a.var(0).sum()) if with_scale else 1.0
    return s, R, md - s * R @ ms


def fit_aniso(src, dst):
    """X_lf = diag(sxy, sxy, sz) @ R @ X_sl + t, axes of the LF camera frame. Returns (sxy, sz, R, t)."""
    import cv2, scipy.optimize as so
    s, R, t = umeyama(src, dst)

    def f(p):
        y = src @ (cv2.Rodrigues(p[:3])[0] @ R).T
        return (np.c_[p[3] * y[:, 0], p[3] * y[:, 1], p[4] * y[:, 2]] + p[5:8] - dst).ravel()
    p = so.least_squares(f, np.r_[0, 0, 0, s, s, t], loss='soft_l1', f_scale=1.0).x
    return float(p[3]), float(p[4]), cv2.Rodrigues(p[:3])[0] @ R, p[5:8]


def apply_aniso(x, sxy, sz, R, t):
    y = x @ R.T
    return np.c_[sxy * y[:, 0], sxy * y[:, 1], sz * y[:, 2]] + t


def collect(frames, board, K, D, R0, t0):
    """key -> (sl_scanner_xyz[m], pnp_lf_xyz[m]) with pairing frozen by reprojection under T0."""
    out = {}
    for f in frames:
        pose = pnp(board, f['xy'], K, D)
        o = orientations(f, R0, t0, K, D)
        m = o['mask'] & np.isfinite(pose['xyz']).all(1)
        out[f['key']] = (o['xyz'][m], pose['xyz'][m], o['rms'])
    return out


def score(pairs, keys, s, R, t, sz=None):
    """sz given -> anisotropic map with s as the lateral scale."""
    dz_all, fz, fd = [], [], []
    for k in keys:
        sl, lf = pairs[k]
        y = apply_aniso(sl, s, sz, R, t) if sz is not None else sl @ R.T * s + t
        dz = lf[:, 2] - y[:, 2]
        dz_all.append(dz); fz.append(lf[:, 2].mean()); fd.append(dz.mean())
    dz = np.concatenate(dz_all); fz = np.array(fz) / 1000; fd = np.array(fd)
    slope = float(np.polyfit(fz - fz.mean(), fd, 1)[0]) if len(fz) > 2 else float('nan')
    return dict(heldout_dz_mae_mm=float(np.mean(np.abs(dz))), heldout_dz_mean_mm=float(dz.mean()),
                heldout_frame_mean_dz_mae_mm=float(np.mean(np.abs(fd))), heldout_slope_mm_per_m=slope,
                frames=len(keys), corners=int(len(dz)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d, board, frames = load_inputs(OBS, SL_DIR, '20251222')
    frames = [f for f in frames if f['key'].startswith('checkerboard/')]
    ic = sio.loadmat(INICAM)
    K_ref = ic['K'].astype(float)
    cam = d['camera']
    D_ref = np.r_[np.ravel(cam['radialDistortion'])[:2], np.ravel(cam.get('tangentialDistortion', [0, 0]))[:2], 0.0].astype(float)
    R0, t0 = ic['R_w2c'].astype(float), ic['t_w2c'].astype(float).ravel()
    models = [e for e in json.loads(MODELS.read_text(encoding='utf-8'))
              if e['kd_mode'] == 'train_radial2' and e['scheme'] == 'interleaved5']
    models.sort(key=lambda e: e['fold'])
    keyset = {f['key'] for f in frames}
    report = dict(K_ref=K_ref.tolist(), D_ref=D_ref.tolist(), frames=len(frames))

    pairs_ref = collect(frames, board, K_ref, D_ref, R0, t0)
    report['sl_to_lf_pairing_rms_px_median'] = float(np.median([v[2] for v in pairs_ref.values()]))
    pairs = {k: v[:2] for k, v in pairs_ref.items()}

    rows = []
    for e in models:
        tr = [k for k in e['train_keys'] if k in keyset]; te = [k for k in e['test_keys'] if k in keyset]
        src = np.concatenate([pairs[k][0] for k in tr]); dst = np.concatenate([pairs[k][1] for k in tr])
        row = dict(fold=int(e['fold']))
        for name, ws in (('similarity', True), ('rigid', False)):
            s, R, t = umeyama(src, dst, ws)
            row[name] = dict(scale_s=s, **score(pairs, te, s, R, t))
        sxy, sz, R, t = fit_aniso(src, dst)
        row['anisotropic'] = dict(scale_s=sxy, scale_z=sz, **score(pairs, te, sxy, R, t, sz))
        row['stored_iniCamPose_T'] = score(pairs, te, 1.0, R0, t0)
        # fx sensitivity: same fold, PnP under this fold's train-only K/D
        Kf, Df = np.asarray(e['K'], float), np.asarray(e['D'], float)
        pf = {k: v[:2] for k, v in collect([f for f in frames if f['key'] in set(tr + te)], board, Kf, Df, R0, t0).items()}
        srcf = np.concatenate([pf[k][0] for k in tr]); dstf = np.concatenate([pf[k][1] for k in tr])
        s, R, t = umeyama(srcf, dstf, True)
        row['similarity_foldK'] = dict(fx=float(Kf[0, 0]), scale_s=s, **score(pf, te, s, R, t))
        rows.append(row)
    report['folds'] = rows

    src = np.concatenate([v[0] for v in pairs.values()]); dst = np.concatenate([v[1] for v in pairs.values()])
    s, R, t = umeyama(src, dst, True)
    sr, Rr, tr_ = umeyama(src, dst, False)
    report['all_frames'] = dict(similarity=dict(scale_s=s, R=R.tolist(), t_mm=t.tolist(), **score(pairs, list(pairs), s, R, t)),
                                rigid=dict(R=Rr.tolist(), t_mm=tr_.tolist(), **score(pairs, list(pairs), 1.0, Rr, tr_)),
                                stored_iniCamPose_T=score(pairs, list(pairs), 1.0, R0, t0))
    sxy, sz, Ra, ta = fit_aniso(src, dst)
    report['all_frames']['anisotropic'] = dict(scale_s=sxy, scale_z=sz, R=Ra.tolist(), t_mm=ta.tolist(),
                                               **score(pairs, list(pairs), sxy, Ra, ta, sz))
    # SL's own adjacent-corner spacing relative to the board (25 mm) in PnP order
    ratios = []
    for sl, lf in pairs.values():
        dl = np.linalg.norm(np.diff(lf, axis=0), axis=1); ds = np.linalg.norm(np.diff(sl, axis=0), axis=1)
        m = np.abs(dl - 25.0) < 0.5
        ratios.append(float(np.median(ds[m] / dl[m])))
    report['sl_adjacent_spacing_over_board_median'] = float(np.median(ratios))
    (args.out / 'sl_similarity_to_pnp.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    np.savez(args.out / 'sl_to_lf_similarity.npz', s=s, R=R, t=t, sxy=sxy, sz=sz, R_aniso=Ra, t_aniso=ta,
             K_ref=K_ref, D_ref=D_ref)

    def line(tag, r):
        return f"{tag:24s} s={r.get('scale_s', 1):.5f} MAE {r['heldout_dz_mae_mm']:.2f} mean {r['heldout_dz_mean_mm']:+.2f} frameMAE {r['heldout_frame_mean_dz_mae_mm']:.2f} slope {r['heldout_slope_mm_per_m']:+.2f} mm/m"
    print('pairing rms px median', report['sl_to_lf_pairing_rms_px_median'])
    for r in rows:
        print('fold', r['fold'])
        for tag in ('stored_iniCamPose_T', 'rigid', 'similarity', 'anisotropic', 'similarity_foldK'):
            print('  ', line(tag + (f" fx={r[tag]['fx']:.1f}" if tag == 'similarity_foldK' else ''), r[tag]))
    a = report['all_frames']
    print('ALL', line('aniso', a['anisotropic']), 'sz', a['anisotropic']['scale_z'], 'SL spacing ratio', report['sl_adjacent_spacing_over_board_median']); print('ALL', line('similarity', a['similarity'])); print('ALL', line('rigid', a['rigid'])); print('ALL', line('stored T', a['stored_iniCamPose_T']))


if __name__ == '__main__':
    main()
