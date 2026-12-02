# -*- coding: utf-8 -*-
"""Step 4b of the 20251222 chain closure: does the board-defined reference transfer to the pointboard?

The pointboard (dot grid, 36 frames) took no part in step 1 (SL -> checkerboard PnP map) or step 3
(model coef vs checkerboard PnP). Two observers, scored only at the dot positions (not the whole view):

  tracker : the archived center-seeded correlation tracker (E13). Its own D = a/Z + c is fitted on the
            43 checkerboard frames against PnP under K_ref (same as steps 1 and 3), then applied to the
            pointboard dots. No network anywhere in this chain.
  model   : (computed on A1003 by chain_closure_pointboard_remote; see --remote_json) model pred_disp at
            the dots with the model's step-3 coef.

Reference at each dot: _z_proj sampled at the dot, back-projected with K_ref, mapped by the step-1
SL -> PnP surface map, its z taken. Also reported against the uncorrected _z_proj.
Output keys: per observer and reference, `median_dz_mm` and `slope_mm_per_m` of per-frame mean
(Z_hat - Z_ref) against per-frame mean Z_ref, and `frame_mean_dz_mae_mm`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.optimize as so
import tifffile as tif

from scripts.calibration_validation.common.pointboard_independent_eval import (
    E13, PB_RAW, PB_MIN_VIEWS, VIEW_IDX, load_tracks, tracks_to_D, uv_page, manifest, load_archived)
from scripts.calibration_validation.common.validate_pnp_sl_reference import pnp
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs
from scripts.calibration_validation.common.sl_similarity_to_pnp import OBS, SL_DIR, INICAM

MAP = Path('runs/calibration/20261119_chain_closure/step1_sl_similarity/surface_map_sl_to_pnp.npz')
GATE = (1000.0, 2600.0)


def mean_D(tracks, uv):
    D = tracks_to_D(tracks, uv)[:, VIEW_IDX]
    nv = np.isfinite(D).sum(1)
    return np.where(nv >= PB_MIN_VIEWS - 1, np.nanmean(D, axis=1), np.nan)


def sample(img, xy):
    from scipy.ndimage import map_coordinates
    return map_coordinates(img, [xy[:, 1], xy[:, 0]], order=1, mode='nearest')


def trend(fz, fd):
    fz = np.asarray(fz) / 1000; fd = np.asarray(fd)
    return dict(frames=len(fd), median_dz_mm=float(np.median(fd)), frame_mean_dz_mae_mm=float(np.mean(np.abs(fd))),
                slope_mm_per_m=float(np.polyfit(fz - fz.mean(), fd, 1)[0]), depth_range_mm=[float(fz.min() * 1e3), float(fz.max() * 1e3)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    uv, _ = uv_page(); man = manifest()
    d, board, frames = load_inputs(OBS, SL_DIR, '20251222')
    byk = {f['key']: f for f in frames}
    ic = sio.loadmat(INICAM); K = ic['K'].astype(float)
    Dd = np.r_[np.ravel(d['camera']['radialDistortion'])[:2], 0, 0, 0.]
    zm = np.load(MAP); M, m = zm['M'], zm['m']
    out = {}
    for state in ('raw', 'img_field_pnp'):
        tr_cb, tr_pb = load_tracks('cb', state), load_tracks('pb', state)
        Dc, Zc = [], []
        for fid in man['cb_frames']:
            f = byk.get(f'checkerboard/{fid}')
            if f is None or fid not in tr_cb:
                continue
            z = pnp(board, f['xy'], K, Dd)['xyz'][:, 2]
            seeds = tr_cb[fid]['seeds'] + 1.0          # 0-based -> MATLAB, to pair with f['xy']
            cost = np.linalg.norm(seeds[:, None] - f['xy'][None], axis=2); cost[~np.isfinite(cost)] = 1e6
            r, c = so.linear_sum_assignment(cost)
            zz = np.full(len(seeds), np.nan); ok = cost[r, c] < 1.0; zz[r[ok]] = z[c[ok]]
            Dc.append(mean_D(tr_cb[fid]['tracks'], uv)); Zc.append(zz)
        Dc = np.concatenate(Dc); Zc = np.concatenate(Zc)
        g = np.isfinite(Dc) & np.isfinite(Zc) & (Zc > GATE[0]) & (Zc < GATE[1])
        A = np.c_[1 / Zc[g], np.ones(g.sum())]
        a, c = so.least_squares(lambda p: A @ p - Dc[g], np.linalg.lstsq(A, Dc[g], rcond=None)[0], loss='soft_l1', f_scale=0.05).x
        rms = float(np.sqrt(np.mean((A @ [a, c] - Dc[g]) ** 2)))
        res = dict(tracker_coef_vs_pnp=dict(a=float(a), c=float(c), rms_px=rms, corners=int(g.sum())))
        for ref in ('zproj', 'corrected'):
            fz, fd, pts = [], [], 0
            for fid in man['pb_frames']:
                e = tr_pb[fid]; seeds = e['seeds']
                zp = tif.imread(PB_RAW / f'{fid}_z_proj.tif').astype(float)
                zr = sample(zp, seeds)
                okp = np.isfinite(seeds).all(1) & (zr > GATE[0]) & (zr < GATE[1])
                if ref == 'corrected':
                    X = np.c_[(seeds[:, 0] - K[0, 2]) / K[0, 0] * zr, (seeds[:, 1] - K[1, 2]) / K[1, 1] * zr, zr]
                    zr = (X @ M.T + m)[:, 2]
                Dm = mean_D(e['tracks'], uv)
                zh = a / (Dm - c)
                k = okp & np.isfinite(zh)
                if k.sum() < 12:
                    continue
                fz.append(zr[k].mean()); fd.append((zh[k] - zr[k]).mean()); pts += int(k.sum())
            res[f'tracker_vs_{ref}'] = dict(points=pts, **trend(fz, fd))
        out[state] = res
        for ref in ('zproj', 'corrected'):
            r = res[f'tracker_vs_{ref}']
            print(f"tracker {state:14s} vs {ref:9s}: median dz {r['median_dz_mm']:+6.2f} mm, slope {r['slope_mm_per_m']:+6.2f} mm/m, frame |dz| {r['frame_mean_dz_mae_mm']:.2f} ({r['frames']} frames, {r['points']} dots, {r['depth_range_mm'][0]:.0f}-{r['depth_range_mm'][1]:.0f} mm); coef rms {res['tracker_coef_vs_pnp']['rms_px']:.4f}")
    # seeds for the remote model check
    np.savez(args.out / 'pb_seeds.npz', **{fid: load_tracks('pb', 'raw')[fid]['seeds'] for fid in man['pb_frames']})
    (args.out / 'chain_closure_pointboard_tracker.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
