"""E27: whole-frame intrinsic-model sensitivity across retained LF/SL batches.

Reuses the E01 roster, five-fold splits and corner identities. Every candidate
K/D and SL->LF rigid T is fitted on training frames. The pre-existing training-T
pixel orientation labels are frozen for all candidates, including evaluation.
PnP fits an evaluation image's pose, not its K/D. Agreement with SL is not GT.
The stored calibration and the raw images are never changed.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs
from scripts.calibration_validation.common.validate_pnp_sl_reference import dump, evaluate, project

ROOT = Path(__file__).resolve().parents[3]
CACHE = RUNS_ROOT / 'calibration/20260930_all_sl'
VARIANTS = ('radial2_anchor', 'pinhole', 'radial2_tangent', 'radial2_center_pp')
CONFLICTS = {'20241025', '20241126', '20250414', 'legacy_tmp'}


def fit_intrinsics(train, board, size, variant, baseline_K):
    objects, images = [], []
    for f in train:
        m = np.isfinite(f['xy']).all(1)
        objects.append(np.ascontiguousarray(board[m], np.float32))
        images.append(np.ascontiguousarray(f['xy'][m], np.float32))
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_USE_LU
    K0 = None
    if variant != 'radial2_tangent':
        flags |= cv2.CALIB_ZERO_TANGENT_DIST
    if variant == 'pinhole':
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    if variant == 'radial2_center_pp':
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_USE_INTRINSIC_GUESS
        K0 = np.asarray(baseline_K, float).copy()
        # Observations are MATLAB 1-based; the midpoint is (W+1)/2, (H+1)/2.
        K0[0, 2], K0[1, 2] = (size[0]+1)/2, (size[1]+1)/2
    rms, K, D, _, _ = cv2.calibrateCamera(
        objects, images, size, K0, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Nonpositive/nonfinite fitted K')
    return K, D.ravel(), float(rms)


def frozen_frame(f, label):
    perm = next(p for name, p in f['perms'] if name == label)
    return dict(f, perms=[(label, perm)])


def fit_fixed_correspondence_T(train, model, K, D):
    src, images = [], []
    for f in train:
        label = model['pairing_labels'][f['key']]
        perm = next(p for name, p in f['perms'] if name == label)
        xyz = f['sl_xyz'][perm] * [1, -1, 1]
        m = f['sl_valid'][perm] & np.isfinite(xyz).all(1) & np.isfinite(f['xy']).all(1)
        src.append(xyz[m]); images.append(f['xy'][m])
    src, images = np.concatenate(src), np.concatenate(images)
    R0 = np.asarray(model['pixel_R'], float)
    t0 = np.asarray(model['pixel_t_mm'], float)
    ok, r, t = cv2.solvePnP(
        np.ascontiguousarray(src), np.ascontiguousarray(images), K, D,
        cv2.Rodrigues(R0)[0], t0.reshape(3, 1).copy(), True,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError('Rigid training T fit failed')
    r, t = cv2.solvePnPRefineLM(src, images, K, D, r, t)
    R, t = cv2.Rodrigues(r)[0], t.ravel()
    rms = float(np.sqrt(np.mean(np.sum((project(src, R, t, K, D)-images)**2, 1))))
    return R, t, rms


def summarize_rows(rows, model_rows, original):
    df = pd.DataFrame(rows)
    results = []
    for variant in VARIANTS:
        x = df[df.variant == variant]
        if x.empty:
            continue
        result = dict(variant=variant, frames=len(x), points=int(x.points.sum()),
                      pnp_rms_px=float(x.pnp_reprojection_rms_px.mean()),
                      sl_reproj_rms_px=float(x.sl_to_lf_reprojection_rms_px.mean()),
                      ref_z_mae_mm=float(x.z_mae_mm.mean()),
                      z_bias_mm=float(x.mean_z_difference_mm.mean()),
                      z_frame_mae_p95_mm=float(x.z_mae_mm.quantile(.95)))
        if x.mean_sl_z_mm.max() > x.mean_sl_z_mm.min():
            result['slope_mm_per_m'] = float(np.polyfit(x.mean_sl_z_mm, x.mean_z_difference_mm, 1)[0]*1000)
        base = df[df.variant == 'radial2_anchor'].set_index('key')
        common = x.set_index('key').index.intersection(base.index)
        paired = x.set_index('key').loc[common]
        for col, name in [('z_mae_mm', 'ref_z'), ('pnp_reprojection_rms_px', 'pnp_pixel'),
                          ('sl_to_lf_reprojection_rms_px', 'sl_pixel')]:
            delta = (paired[col]-base.loc[common, col]).to_numpy()
            result[name+'_paired'] = dict(n=len(delta), mean_delta=float(delta.mean()),
                                          median_delta=float(np.median(delta)),
                                          improved=int((delta < 0).sum()),
                                          wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.)
        mm = [m for m in model_rows if m['variant'] == variant]
        Ks = np.asarray([m['K'] for m in mm])
        result['fx_mean_px'] = float(Ks[:, 0, 0].mean())
        result['fx_fold_cv_pct'] = float(100*Ks[:, 0, 0].std()/Ks[:, 0, 0].mean())
        result['pp_fold_std_px'] = Ks[:, :2, 2].std(0).tolist()
        result['train_intrinsic_rms_px'] = float(np.mean([m['train_rms_px'] for m in mm]))
        results.append(result)
    anchor = df[df.variant == 'radial2_anchor'].set_index('key')
    old = {r['key']: r for r in original if r['kd_mode'] == 'train_radial2'
           and r['scheme'] == 'interleaved5' and r['mode'] == 'pixel'}
    err = {}
    for col in ['z_mae_mm', 'pnp_reprojection_rms_px', 'sl_to_lf_reprojection_rms_px']:
        err[col] = max(abs(anchor.loc[k, col]-old[k][col]) for k in anchor.index)
    return results, err


def run_dataset(ds, out):
    dsout = out/ds
    dsout.mkdir(exist_ok=True)
    done = dsout/'summary.json'
    if done.exists():
        return json.loads(done.read_text(encoding='utf-8'))
    started = time.time()
    models = json.loads((CACHE/ds/'extrinsic_verified/models.json').read_text(encoding='utf-8'))
    mm = [m for m in models if m['kd_mode'] == 'train_radial2' and m['scheme'] == 'interleaved5']
    if not mm:
        result = dict(dataset=ds, status='stored_K_only', reason='No independent training-fold K; excluded from intrinsic candidate comparison')
        dump(done, result)
        return result
    d, board, frames = load_inputs(CACHE/'camera_observations.json', CACHE/ds/'sl_native', ds)
    by_key = {f['key']: f for f in frames}
    size = tuple(reversed(d['camera']['imageSizeHW']))
    old = json.loads((CACHE/ds/'extrinsic_verified/per_frame.json').read_text(encoding='utf-8'))
    rows, fitted, failures = [], [], []
    for model in mm:
        fold = model['fold']
        train = [by_key[k] for k in model['train_keys']]
        test = [by_key[k] for k in model['test_keys']]
        assert not set(model['train_keys']) & set(model['test_keys'])
        for variant in VARIANTS:
            try:
                if variant == 'radial2_anchor':
                    K, D = np.asarray(model['K']), np.asarray(model['D'])
                    R, t = np.asarray(model['pixel_R']), np.asarray(model['pixel_t_mm'])
                    rms = model['train_KD_rms_px']
                    T_rms = None
                else:
                    K, D, rms = fit_intrinsics(train, board, size, variant, model['K'])
                    R, t, T_rms = fit_fixed_correspondence_T(train, model, K, D)
                pending = []
                for f in test:
                    frozen = frozen_frame(f, model['pairing_labels'][f['key']])
                    row, pts = evaluate(frozen, board, K, D, R, t, 'pixel', fold)
                    row.update(dataset=ds, variant=variant)
                    delta = pts['pnp_xyz_lf_mm'][pts['valid_mask']]-pts['sl_xyz_lf_mm'][pts['valid_mask']]
                    row['xy_mae_mm'] = float(np.mean(np.linalg.norm(delta[:, :2], axis=1)))
                    pending.append(row)
                rows.extend(pending)
                fitted.append(dict(variant=variant, fold=fold, K=K, D=D, R=R, t=t,
                                   train_rms_px=rms, train_T_rms_px=T_rms,
                                   train_keys=model['train_keys'], test_keys=model['test_keys']))
            except Exception as exc:
                failures.append(dict(variant=variant, fold=fold, error=repr(exc)))
            dump(dsout/'models.json', fitted)
            dump(dsout/'per_frame.json', rows)
        print(f'{ds} fold {fold} complete ({time.time()-started:.1f}s)', flush=True)
    results, anchor = summarize_rows(rows, fitted, old)
    all_xy = np.concatenate([f['xy'][np.isfinite(f['xy']).all(1)] for f in frames])
    hull = cv2.convexHull(all_xy.astype(np.float32))
    result = dict(dataset=ds, status='complete' if not failures else 'partial',
                  nominal_conflict_or_duplicate_branch=ds in CONFLICTS,
                  frames=len(frames), size_hw=list(reversed(size)),
                  observed_corner_hull_fraction=float(cv2.contourArea(hull)/(size[0]*size[1])),
                  observed_center_span_fraction=[float(np.ptp([f['group_x'] for f in frames])/size[0]),
                                                 float(np.ptp([f['group_y'] for f in frames])/size[1])],
                  anchor_max_abs_difference=anchor, results=results, failures=failures,
                  seconds=time.time()-started)
    dump(done, result)
    return result


def grouped_holdouts(out):
    records = []
    for dsdir in sorted(CACHE.iterdir()):
        path = dsdir/'extrinsic_verified/per_frame.json'
        if not path.exists():
            continue
        df = pd.DataFrame(json.loads(path.read_text(encoding='utf-8')))
        for (kd, objective, scheme), x in df.groupby(['kd_mode', 'mode', 'scheme']):
            row = dict(dataset=dsdir.name, kd=kd, objective=objective, scheme=scheme,
                       n=len(x), reference_z_mae_mm=float(x.z_mae_mm.mean()),
                       pnp_rms_px=float(x.pnp_reprojection_rms_px.mean()),
                       sl_reproj_rms_px=float(x.sl_to_lf_reprojection_rms_px.mean()),
                       depth_span_mm=float(x.grouping_SL_cache_Z_mm.max()-x.grouping_SL_cache_Z_mm.min()),
                       conflict_or_duplicate_branch=dsdir.name in CONFLICTS)
            records.append(row)
    pd.DataFrame(records).to_csv(out/'grouped_holdout_summary.csv', index=False)
    return records


def finish(out, results, grouped):
    flat = []
    for r in results:
        for item in r.get('results', []):
            flat.append(dict(dataset=r['dataset'], conflict_or_duplicate_branch=r['nominal_conflict_or_duplicate_branch'],
                             **{k: v for k, v in item.items() if not isinstance(v, (list, dict))},
                             ref_z_mean_delta_mm=item['ref_z_paired']['mean_delta'],
                             ref_z_wins=item['ref_z_paired']['improved'],
                             ref_z_wilcoxon=item['ref_z_paired']['wilcoxon_p'],
                             pnp_mean_delta_px=item['pnp_pixel_paired']['mean_delta']))
    df = pd.DataFrame(flat)
    df.to_csv(out/'intrinsic_model_summary.csv', index=False)
    max_anchor = max((max(r.get('anchor_max_abs_difference', {'none': 0}).values()) for r in results), default=0)
    dump(out/'summary.json', dict(
        protocol='E01 exact five-fold roster; K/D and pixel T train-only; baseline orientation/masks frozen across variants; frame-equal metrics. SL agreement is not absolute accuracy.',
        variants=list(VARIANTS), datasets=results,
        max_baseline_reconstruction_abs_difference=max_anchor,
        grouped_holdout_rows=len(grouped),
        limits=['Same-session folds may share acquisition errors.',
                'Image-pose PnP is estimated on each held-out image; K and T do not see it.',
                'A good reprojection error does not certify metric depth or physical principal point.',
                'Nominal conflicts and legacy_tmp are not independent calibrated hardware families.']))
    if df.empty:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clean = df[~df.conflict_or_duplicate_branch]
    labels = sorted(clean.dataset.unique())
    fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for variant in VARIANTS:
        x = clean[clean.variant == variant].set_index('dataset').reindex(labels)
        axs[0].plot(range(len(labels)), x.ref_z_mae_mm, '.-', label=variant, lw=.8)
        axs[1].plot(range(len(labels)), x.pnp_rms_px, '.-', label=variant, lw=.8)
    axs[0].set(ylabel='PnP-SL held-out Z MAE (mm)', yscale='log')
    axs[1].set(ylabel='held-out PnP reprojection RMS (px)', yscale='log')
    axs[0].legend(ncol=2, fontsize=8)
    axs[1].set_xticks(range(len(labels)), labels, rotation=65, ha='right', fontsize=8)
    fig.tight_layout(); fig.savefig(out/'intrinsic_models.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--out', type=Path, default=RUNS_ROOT / 'calibration/20261009_historical_intrinsic_models')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.datasets or [p.name for p in sorted(CACHE.iterdir()) if (p/'extrinsic_verified/models.json').exists()]
    results = []
    for ds in names:
        try:
            result = run_dataset(ds, args.out)
        except Exception as exc:
            result = dict(dataset=ds, status='failed', error=repr(exc))
        results.append(result)
        dump(args.out/'progress.json', results)
        print(ds, result['status'], flush=True)
    grouped = grouped_holdouts(args.out)
    finish(args.out, results, grouped)


if __name__ == '__main__':
    main()
