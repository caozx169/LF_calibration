"""Paired pixel/3D rigid extrinsic objectives with frame and region holdouts.

Same K/D, physical correspondences and finite masks for each paired comparison.
No scale, test alignment, robust trimming, or production calibration writes.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import (
    calibrate, dump, evaluate, fit_extrinsic, orientations, pnp, project, rigid, self_check,
)


def load_inputs(observations, sl_dir, dataset='20251222'):
    data = json.loads(observations.read_text(encoding='utf8'))
    d = next(x for x in data['datasets'] if x['dataset'] == dataset)
    assert d['camera']['worldUnits'] == 'mm'
    world = np.asarray(d['camera']['worldPointsXY'], float)
    board = np.c_[world, np.zeros(len(world))]
    ny, nx = len(np.unique(world[:, 1])), len(np.unique(world[:, 0]))
    assert np.array_equal(world, np.c_[np.repeat(np.unique(world[:, 0]), ny),
                                      np.tile(np.unique(world[:, 1]), nx)])
    grid = np.arange(nx * ny).reshape(ny, nx)
    perms = [('same', grid.ravel(order='F')), ('flip_rows', grid[::-1].ravel(order='F')),
             ('flip_cols', grid[:, ::-1].ravel(order='F')),
             ('flip_both', grid[::-1, ::-1].ravel(order='F'))]
    slrows = {r['key']: r for r in json.loads((sl_dir/'summary.json').read_text())['samples']}
    frames, exclusions = [], []
    for pose in d['poses']:
        if pose.get('hasIndependentNominalSquare') is False:
            exclusions.append(dict(source=pose.get('sourceFile'), reason='physical board pitch lacks independent source'))
            continue
        if not pose['sourceMappingStatus'].startswith('verified_'):
            exclusions.append(dict(source=pose.get('sourceFile'), reason='unverified LF source identity'))
            continue
        stem = Path(pose['sourceFile']).stem
        default_set = Path(d.get('stage', {}).get('depthCacheRoot') or 'checkerboard').name
        key = pose.get('slKey', default_set + '/' + stem)
        colocated_key = Path(pose['sourceFile']).parent.name + '/' + stem
        if 'slKey' not in pose and key not in slrows and colocated_key in slrows:
            key = colocated_key
        slrow = slrows.get(key)
        if slrow is None or not slrow.get('detected') or not slrow.get('output_npz'):
            exclusions.append(dict(source=pose['sourceFile'], key=key, reason='SL absent or corner detection failed'))
            continue
        xy = np.asarray(pose['imagePointsMatlabXY'], float)
        xy[~np.asarray(pose['detectedKeypoints'], bool)] = np.nan
        with np.load(resolve_runtime_path(slrow['output_npz'])) as z:
            xyz, valid = z['xyz_cache_observed'], z['valid_bilinear_support']
            sl_shape = tuple(np.max(z['row_col'], axis=0).astype(int)+1)
        if xyz.shape != board.shape:
            exclusions.append(dict(source=pose['sourceFile'], key=key, reason='SL/LF grid sizes differ'))
            continue
        if np.sum(valid)<6 or np.sum(np.isfinite(xy).all(1))<6:
            exclusions.append(dict(source=pose['sourceFile'], key=key, reason='fewer than 6 valid SL or LF corners'))
            continue
        if sl_shape == (ny, nx):
            frame_grid = grid
        elif sl_shape == (nx, ny):
            frame_grid = np.arange(nx*ny).reshape(sl_shape).T
        else:
            exclusions.append(dict(source=pose['sourceFile'], key=key, reason='SL/LF rectangular grid dimensions differ'))
            continue
        frame_perms = [('same', frame_grid.ravel(order='F')),
                       ('flip_rows', frame_grid[::-1].ravel(order='F')),
                       ('flip_cols', frame_grid[:, ::-1].ravel(order='F')),
                       ('flip_both', frame_grid[::-1, ::-1].ravel(order='F'))]
        frames.append(dict(key=key, xy=xy, sl_xyz=xyz, sl_valid=valid, perms=frame_perms,
                           sl_detector=slrows[key]['detector'],
                           group_depth=float(np.mean(xyz[valid, 2])),
                           group_x=float(np.nanmean(xy[:, 0])),
                           group_y=float(np.nanmean(xy[:, 1]))))
    d['experiment_exclusions'] = exclusions
    return d, board, sorted(frames, key=lambda f: f['key'])


def make_splits(frames):
    indices = np.arange(len(frames))
    splits = []
    nfold = min(5, len(frames))
    base_scheme = 'interleaved5' if nfold==5 else f'leave_one_out{nfold}'
    for fold in range(nfold):
        test = indices[indices % nfold == fold]
        splits.append(dict(scheme=base_scheme, fold=fold, test=test))
    # Fixed before fitting: region groups based on observed centroid coordinates,
    # not residuals. Depth uses the SL cache reference-axis Z, not fitted LF Z.
    for scheme, field in [('depth3', 'group_depth'), ('image_x3', 'group_x'),
                          ('image_y3', 'group_y')]:
        ordered = np.array(sorted(indices, key=lambda i: (frames[i][field], frames[i]['key'])))
        for fold, test in enumerate(np.array_split(ordered, 3)):
            splits.append(dict(scheme=scheme, fold=fold, test=test))
    for split in splits:
        split['train'] = np.setdiff1d(indices, split['test'])
        assert not set(split['train']) & set(split['test'])
    return splits


def stats(rows):
    def mean(key): return float(np.mean([r[key] for r in rows]))
    def med(key): return float(np.median([r[key] for r in rows]))
    return dict(frames=len(rows), points=sum(r['points'] for r in rows),
                z_mae_frame_equal_mm=mean('z_mae_mm'), z_bias_frame_equal_mm=mean('mean_z_difference_mm'),
                xyz_distance_frame_equal_mm=mean('xyz_distance_mean_mm'),
                pixel_rms_frame_median=med('sl_to_lf_reprojection_rms_px'),
                pixel_rms_frame_p95=float(np.percentile([r['sl_to_lf_reprojection_rms_px'] for r in rows], 95)),
                normal_angle_frame_median_deg=med('plane_normal_difference_deg'),
                z_abs_frame_bias_p95_mm=float(np.percentile([abs(r['mean_z_difference_mm']) for r in rows], 95)))


def describe_results(records, models):
    diagnostics = {'note': 'Slopes describe held-out residuals only; never applied as calibration or scale correction.',
                   'interleaved': {}, 'minimum_pairing_margin_px': min(r['pairing_margin_px'] for r in records)}
    base_scheme = next(m['scheme'] for m in models if m['scheme'].startswith(('interleaved','leave_one_out')))
    diagnostics['base_scheme'] = base_scheme
    for kd in sorted({m['kd_mode'] for m in models}):
        mm = [m for m in models if m['kd_mode']==kd and m['scheme']==base_scheme]
        delta = np.array([np.asarray(m['rigid3d_t_mm'])-m['pixel_t_mm'] for m in mm])
        dd = dict(median_rigid3d_minus_pixel_translation_xyz_mm=np.median(delta, axis=0),
                  rotation_difference_range_deg=[min(m['objective_rotation_difference_deg'] for m in mm),
                                                 max(m['objective_rotation_difference_deg'] for m in mm)])
        for objective in ['pixel', 'rigid3d']:
            rr = [r for r in records if (r['kd_mode'], r['scheme'], r['mode']) == (kd, base_scheme, objective)]
            dd[objective+'_residual_Z_slope_mm_per_m'] = float(1000*np.polyfit(
                [r['grouping_SL_cache_Z_mm'] for r in rr], [r['mean_z_difference_mm'] for r in rr], 1)[0])
        diagnostics['interleaved'][kd] = dd
    base_mode = 'train_radial2' if any(r['kd_mode']=='train_radial2' for r in records) else 'storedKD_diagnostic'
    rr = [r for r in records if (r['kd_mode'], r['scheme'], r['mode']) == (base_mode, base_scheme, 'pixel')]
    diagnostics['observed_centroid_ranges'] = {key: [min(r[key] for r in rr), max(r[key] for r in rr)]
        for key in ['grouping_SL_cache_Z_mm', 'grouping_center_x', 'grouping_center_y']}
    return diagnostics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observations', type=Path, required=True)
    ap.add_argument('--sl-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--dataset', default='20251222')
    ap.add_argument('--stored-k-only', action='store_true', help='Small-sample T holdout diagnostic; stored K/D includes test images, no independent intrinsic validation')
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Use an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    checks = self_check()
    d, board, frames = load_inputs(args.observations, args.sl_dir, args.dataset)
    dump(args.output/'input_selection.json', dict(dataset=args.dataset, included_keys=[f['key'] for f in frames],
                                                excluded=d['experiment_exclusions']))
    minimum = 3 if args.stored_k_only else 8
    if len(frames)<minimum:
        raise RuntimeError(f'Only {len(frames)} paired frames: fewer than {minimum} for the selected protocol; see input_selection.json')
    size = tuple(reversed(d['camera']['imageSizeHW']))
    splits = make_splits(frames)
    schemes = list(dict.fromkeys(s['scheme'] for s in splits))
    base_scheme = schemes[0]
    records, models = [], []
    kd_modes = ['train_radial2']
    if d.get('hasVerifiedStoredIntrinsics', True) and 'K' in d['camera']:
        kd_modes.append('storedKD_diagnostic')
    if args.stored_k_only:
        if 'storedKD_diagnostic' not in kd_modes:
            raise RuntimeError('Stored-K-only diagnostic requires verified saved intrinsics')
        kd_modes = ['storedKD_diagnostic']
    for kd_mode in kd_modes:
        for split in splits:
            train = [frames[i] for i in split['train']]
            test = [frames[i] for i in split['test']]
            if kd_mode == 'train_radial2':
                K, D, kd_rms = calibrate(train, board, size, 'radial2')
            else:
                K = np.asarray(d['camera']['K'], float)
                radial = np.asarray(d['camera']['radialDistortion'],float).reshape(-1)
                tangent = np.asarray(d['camera']['tangentialDistortion'],float).reshape(-1)
                assert len(radial) in (2,3) and len(tangent)==2
                D = np.r_[radial[:2], tangent, radial[2] if len(radial)==3 else 0.]
                kd_rms = None
            Rp, tp, pixel_fit = fit_extrinsic(train, board, K, D)
            # All correspondences freeze to pixel-T 2D ordering for both objectives.
            paired = {f['key']: orientations(f, Rp, tp, K, D) for f in frames}
            poses = {f['key']: pnp(board, f['xy'], K, D) for f in frames}
            src = np.concatenate([paired[f['key']]['xyz'][paired[f['key']]['mask']] for f in train])
            dst = np.concatenate([poses[f['key']]['xyz'][paired[f['key']]['mask']] for f in train])
            uv = np.concatenate([f['xy'][paired[f['key']]['mask']] for f in train])
            Rm, tm = rigid(src, dst)
            metrics = {}
            for objective, R, t in [('pixel', Rp, tp), ('rigid3d', Rm, tm)]:
                assert abs(np.linalg.det(R)-1) < 1e-8
                metrics[objective] = dict(
                    xyz_sse_mm2=float(np.sum((src @ R.T + t-dst)**2)),
                    pixel_sse_px2=float(np.sum((project(src, R, t, K, D)-uv)**2)))
                for f in test:
                    o = paired[f['key']]
                    frozen = dict(f, perms=[(o['label'], o['perm'])])
                    row, points = evaluate(frozen, board, K, D, R, t, objective, split['fold'])
                    m = points['valid_mask']
                    assert np.array_equal(m, o['mask'])
                    delta = points['pnp_xyz_lf_mm'][m]-points['sl_xyz_lf_mm'][m]
                    row.update(kd_mode=kd_mode, scheme=split['scheme'],
                               xyz_distance_mean_mm=float(np.mean(np.linalg.norm(delta, axis=1))),
                               x_mae_mm=float(np.mean(abs(delta[:, 0]))), y_mae_mm=float(np.mean(abs(delta[:, 1]))),
                               pairing_margin_px=o['second_rms']-o['rms'],
                               grouping_SL_cache_Z_mm=f['group_depth'],
                               grouping_center_x=f['group_x'], grouping_center_y=f['group_y'])
                    records.append(row)
            assert metrics['rigid3d']['xyz_sse_mm2'] <= metrics['pixel']['xyz_sse_mm2'] + 1e-5
            assert metrics['pixel']['pixel_sse_px2'] <= metrics['rigid3d']['pixel_sse_px2'] + 1e-4
            relR = Rm @ Rp.T
            models.append(dict(kd_mode=kd_mode, scheme=split['scheme'], fold=split['fold'],
                               train_keys=[f['key'] for f in train], test_keys=[f['key'] for f in test],
                               K=K, D=D, train_KD_rms_px=kd_rms,
                               pixel_R=Rp, pixel_t_mm=tp, rigid3d_R=Rm, rigid3d_t_mm=tm,
                               objective_training_metrics=metrics,
                               objective_rotation_difference_deg=float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(relR)[0]))),
                               objective_translation_difference_mm=float(np.linalg.norm(tm-tp)),
                               pairing_labels={f['key']: paired[f['key']]['label'] for f in frames},
                               test_pairing_min_margin_px=min(paired[f['key']]['second_rms']-paired[f['key']]['rms'] for f in test)))
            print(kd_mode, split['scheme'], split['fold'], 'fx', round(K[0, 0], 2),
                  'T_delta_mm', round(np.linalg.norm(tm-tp), 3), flush=True)
            dump(args.output/'models.json', models)
            dump(args.output/'per_frame.json', records)
    summary = dict(dataset=args.dataset, unique_frames=len(frames), self_checks=checks,
                   excluded=d['experiment_exclusions'], kd_modes=kd_modes,
                   protocol='Paired K/D and correspondence masks per split. Primary K/D trained only on training frames; storedKD mode diagnostic. Pixel T from training SL XYZ to LF pixels; rigid3d Kabsch from same SL XYZ to training LF PnP XYZ. Six DOF, no scale. Both use identical frozen test correspondences and PnP.',
                   grouping='interleaved index mod5 (N<5 stored-K-only uses leave-one-out); contiguous rank thirds of native SL cache board mean Z, observed LF board center x, or y. All frames tested once per scheme. These are correlated same-session groups, not cross-session or calibrated coverage guarantees.',
                   limits='3D objective targets estimated PnP geometry, not independent truth. Reduced PnP-SL agreement error is not proof of improved absolute accuracy. Saved K/D saw all images in diagnostic mode.',
                   results=[], per_fold=[])
    for kd in kd_modes:
        for scheme in schemes:
            for objective in ['pixel', 'rigid3d']:
                rr = [r for r in records if (r['kd_mode'], r['scheme'], r['mode']) == (kd, scheme, objective)]
                assert len(rr) == len({r['key'] for r in rr}) == len(frames)
                summary['results'].append(dict(kd_mode=kd, scheme=scheme, objective=objective, **stats(rr)))
                for fold in sorted({r['fold'] for r in rr}):
                    summary['per_fold'].append(dict(kd_mode=kd, scheme=scheme, objective=objective,
                                                    fold=fold, **stats([r for r in rr if r['fold']==fold])))
    summary['diagnostics'] = describe_results(records, models)
    dump(args.output/'summary.json', summary)
    dump(args.output/'models.json', models)
    dump(args.output/'per_frame.json', records)
    with (args.output/'per_frame.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    fig, axes = plt.subplots(len(kd_modes), 3, figsize=(15, 4*len(kd_modes)), constrained_layout=True, squeeze=False)
    for i, kd in enumerate(kd_modes):
        for objective, color in [('pixel', '#2874A6'), ('rigid3d', '#B03A2E')]:
            rr = [r for r in records if r['kd_mode']==kd and r['scheme']==base_scheme and r['mode']==objective]
            axes[i, 0].scatter([r['grouping_SL_cache_Z_mm'] for r in rr], [r['mean_z_difference_mm'] for r in rr], label=objective, s=22, color=color)
            axes[i, 1].scatter([r['sl_to_lf_reprojection_rms_px'] for r in rr], [r['xyz_distance_mean_mm'] for r in rr], label=objective, s=22, color=color)
            rr = [r for r in summary['results'] if r['kd_mode']==kd and r['objective']==objective]
            axes[i, 2].plot([r['scheme'] for r in rr], [r['z_mae_frame_equal_mm'] for r in rr], 'o-', label=objective, color=color)
        axes[i, 0].set(xlabel='SL reference Z (mm)', ylabel='PnP minus SL Z bias (mm)', title=kd)
        axes[i, 0].axhline(0, color='gray', lw=.7)
        axes[i, 1].set(xlabel='SL to LF reprojection RMS (px)', ylabel='3D point distance (mm)', title=base_scheme)
        axes[i, 2].set(ylabel='Z MAE (mm)', title='Holdout by region')
        for a in axes[i]: a.grid(alpha=.2); a.legend()
    fig.savefig(args.output/'objective_comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps(summary['results']), flush=True)


if __name__ == '__main__':
    main()
