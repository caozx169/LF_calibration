"""E28: retained Ubuntu corner assets, local train-only/cross-session checks.

--fetch only READS named remote assets; compact copies go to the local --out.
Evaluation never uses saved depths_valid: per-fold K and per-image PnP are
recomputed from center corners. Production paths on both hosts stay unchanged.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

from scripts.calibration_validation.common.validate_pnp_sl_reference import dump, pnp

ROOT = Path(__file__).resolve().parents[3]
REMOTE_ROOT = '/home/caozx/LFdisp_deploy/data/sessions/'
REMOTE_PYTHON = '/home/caozx/miniconda3/envs/lfdisp/bin/python'
ASSETS = {
    'ubuntu_0703': ('camera_lf_calib_20260703_141650', 'lf_calibration_center_review',
                    'field_offset_cross5x5_20260709/field_calibration_pnp.mat'),
    'ubuntu_0704': ('camera_lf_calib_20260704_1520', 'lf_calibration_center_review',
                    'field_offset_cross5x5_20260709/field_calibration_pnp.mat'),
    'ubuntu_0709': ('calib_checker_20260709_234312', 'lf_calibration_center_review_20260710_current',
                    '../lf_geometry_20260710_current/field_calibration_pnp.mat'),
    'ubuntu_0811_refocus': ('flexiv_handeye_20260811_173648', 'lf_calibration_refocus_20260812',
                            'field_offset/field_calibration_pnp.mat'),
    'ubuntu_0916': ('checker_105mm_20260916_192035', 'lf_calibration',
                    'field_offset/field_calibration_pnp.mat'),
}


def fetch(out):
    for name, (session, deriv, field) in ASSETS.items():
        target = out/name
        target.mkdir(parents=True, exist_ok=True)
        if (target/'observations.npz').exists() and (target/'source_intrinsics.json').exists():
            continue
        remote_dir = REMOTE_ROOT+session+'/derived/'+deriv
        # Paths are fixed constants, passed as Python literals, never shell-expanded.
        remote = """
import io,base64,json
from pathlib import Path
import numpy as np
import scipy.io as sio
root=Path(REMOTE_DIR)
f=root/FIELD_NAME
m=sio.loadmat(f,simplify_cells=True)
a={k:m[k] for k in ['impts2d_valid','uv_offsets','norm_disparitys','norm_disparitys_valid','image_size','depths_valid']}
a['files']=np.asarray([str(v) for v in np.atleast_1d(m['valid_files_path'])])
buf=io.BytesIO();np.savez_compressed(buf,**a)
print(json.dumps({'field_path':str(f.resolve()),'field_mtime':f.stat().st_mtime,'field_bytes':f.stat().st_size,'npz_base64':base64.b64encode(buf.getvalue()).decode(),'intrinsics':json.loads((root/'camera_intrinsics_result.json').read_text())}))
""".replace('REMOTE_DIR', repr(remote_dir)).replace('FIELD_NAME', repr(field))
        r = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                            'Ubuntu', REMOTE_PYTHON, '-'], input=remote, encoding='utf-8',
                           capture_output=True, timeout=180, check=True)
        j = json.loads(r.stdout)
        (target/'observations.npz').write_bytes(base64.b64decode(j.pop('npz_base64')))
        dump(target/'source_intrinsics.json', j.pop('intrinsics'))
        dump(target/'source.json', dict(session=session, hostname='Ubuntu', **j))
        print('fetched', name, flush=True)


def compute_disparity(points, uv):
    center = int(np.flatnonzero((uv == 0).all(1))[0])
    delta = points-points[:, :, center:center+1]
    du, dv = uv[:, 1], uv[:, 0]
    denom = du*du+dv*dv
    denom[center] = 1
    d = (delta[:, 0]*du+delta[:, 1]*dv)/denom
    d[:, center] = np.nan
    return d, center


def curve_fit(z, D):
    zz = np.broadcast_to(np.asarray(z)[:, None], D.shape)
    ok = np.isfinite(D) & np.isfinite(zz) & (zz > 0)
    q = np.c_[1/zz[ok], np.ones(ok.sum())]
    start = np.linalg.lstsq(q, D[ok], rcond=None)[0]
    fit = least_squares(lambda ac: q@ac-D[ok], start,
                        loss='soft_l1', f_scale=.3, max_nfev=200)
    return fit.x


def blocks(xy, size):
    # Here xy are converted to zero-based OpenCV pixels when loaded.
    w, h = size
    bx = np.clip((xy[:, 0]/(w/4)).astype(int), 0, 3)
    by = np.clip((xy[:, 1]/(h/3)).astype(int), 0, 2)
    return bx, by


def fit_field(z, D, xy, size):
    bx, by = blocks(xy, size)
    off = np.zeros((4, 3, D.shape[1]))
    Dc = D.copy()
    for _ in range(2):
        a, c = curve_fit(z, Dc)
        R = Dc-(a/z[:, None]+c)
        for x in range(4):
            for y in range(3):
                m = (bx == x) & (by == y)
                if not m.any():
                    continue
                n = np.isfinite(R[m]).sum(0)
                med = np.zeros(D.shape[1])
                supported = n >= 10
                med[supported] = np.nanmedian(R[m][:, supported], axis=0)
                delta = np.where(n >= 10, np.nan_to_num(med), 0.)
                off[x, y] += delta
                Dc[m] -= delta
    return off, curve_fit(z, Dc)


def calibrate_center(frames, board, size):
    obj, im = [], []
    for f in frames:
        good = np.isfinite(f['xy']).all(1)
        obj.append(np.ascontiguousarray(board[good], np.float32))
        im.append(np.ascontiguousarray(f['xy'][good], np.float32))
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_USE_LU
    rms, K, D, _, _ = cv2.calibrateCamera(
        obj, im, tuple(size), None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))
    return K, D.ravel(), rms


def load(name, out):
    path = out/name
    j = json.loads((path/'source_intrinsics.json').read_text(encoding='utf-8'))
    a = np.load(path/'observations.npz', allow_pickle=False)
    im = a['impts2d_valid'].copy()
    uv = a['uv_offsets'].astype(float)
    D, center = compute_disparity(im, uv)
    nd = a['norm_disparitys'].reshape(len(uv), -1).T
    valid = a['norm_disparitys_valid'].reshape(len(uv), -1).T.astype(bool)
    ok = np.isfinite(D) & valid
    disparity_diff = float(np.max(np.abs(D[ok]-nd[ok])))
    assert disparity_diff < 1e-10
    files = a['files'].tolist()
    cb = j['checkerboard']
    cols, rows = cb['cols'], cb['rows']
    N = rows*cols
    assert im.shape[0] == len(files)*N, (name, im.shape, len(files), N)
    board = np.c_[np.tile(np.arange(cols), rows), np.repeat(np.arange(rows), cols), np.zeros(N)]*cb['square_mm']
    # Determine row order and 0/1-based convention from the saved per-image pose
    # using only geometry, never depth agreement or field performance.
    K = np.asarray(j['camera_intrinsics']['camera_matrix'])
    dist = np.asarray(j['camera_intrinsics']['dist_coeffs'])
    samples = {str(s['raw_image']).replace('\\', '/').split('/')[-1].split('.')[0]: s
               for s in j['samples'] if s['status'] == 'ok'}
    conventions = []
    for order in ['row', 'column']:
        b = board if order == 'row' else board.reshape(rows, cols, 3).transpose(1, 0, 2).reshape(N, 3)
        for offset in [0., 1.]:
            errors = []
            for i, f in enumerate(files):
                sample = samples.get(Path(f).stem)
                if sample is None or 'rvec' not in sample:
                    continue
                pred = cv2.projectPoints(b, np.asarray(sample['rvec']), np.asarray(sample['tvec_m'])*1000, K, dist)[0].reshape(-1, 2)
                observed = im[i*N:(i+1)*N, :, center]-offset
                e = np.linalg.norm(pred-observed, axis=1)
                errors.append(float(np.nanmedian(e)))
            conventions.append(dict(order=order, offset=offset,
                                    median_px=float(np.median(errors)) if errors else 1e9,
                                    n=len(errors)))
    chosen = min(conventions, key=lambda x: x['median_px'])
    if chosen['median_px'] > 1.:
        raise ValueError(f'Pose/field coordinate binding unresolved: {name}, {conventions}')
    if chosen['order'] == 'column':
        board = board.reshape(rows, cols, 3).transpose(1, 0, 2).reshape(N, 3)
    frame_list = []
    for i, f in enumerate(files):
        pts = im[i*N:(i+1)*N]
        xy = pts[:, :, center]-chosen['offset']
        frame_list.append(dict(key=Path(f).stem, xy=xy, D=D[i*N:(i+1)*N], fold=i % 5))
    size = j['center_view']['image_size']
    return dict(name=name, frames=frame_list, board=board, size=size, uv=uv,
                center=center, stored_K=K, stored_D=dist,
                binding_candidates=conventions, binding=chosen,
                disparity_anchor=disparity_diff, selected_by_saved_pipeline=True)


def predict(f, off, ac, size):
    a, c = ac
    d = f['D'].copy()
    if off is not None:
        bx, by = blocks(f['xy'], size)
        d -= off[bx, by]
    good = np.isfinite(d).sum(1)
    dm = np.nanmean(d, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = a/(dm-c)
    z[(good < 6) | (z <= 0) | ~np.isfinite(z)] = np.nan
    return z


def fold_run(data):
    rows, models = [], []
    frames, board = data['frames'], data['board']
    for fold in range(5):
        train = [f for f in frames if f['fold'] != fold]
        test = [f for f in frames if f['fold'] == fold]
        K, dist, rms = calibrate_center(train, board, data['size'])
        poses = {f['key']: pnp(board, f['xy'], K, dist) for f in frames}
        z = np.concatenate([poses[f['key']]['xyz'][:, 2] for f in train])
        DD = np.concatenate([f['D'] for f in train])
        xy = np.concatenate([f['xy'] for f in train])
        raw_ac = curve_fit(z, DD)
        off, field_ac = fit_field(z, DD, xy, data['size'])
        models.append(dict(fold=fold, K=K, D=dist, train_intrinsic_rms_px=rms,
                           raw_ac=raw_ac, field_ac=field_ac, off=off,
                           train_keys=[f['key'] for f in train], test_keys=[f['key'] for f in test]))
        for f in test:
            ref = poses[f['key']]['xyz'][:, 2]
            raw = predict(f, None, raw_ac, data['size'])
            corrected = predict(f, off, field_ac, data['size'])
            mask = np.isfinite(ref) & np.isfinite(raw) & np.isfinite(corrected)
            for state, pred in [('raw', raw), ('field', corrected)]:
                rows.append(dict(session=data['name'], key=f['key'], fold=fold, state=state,
                                 n=int(mask.sum()), n_ref=len(ref),
                                 n_pred_finite=int(np.isfinite(pred).sum()),
                                 pnp_rms_px=poses[f['key']]['rms'],
                                 ref_zbar=float(ref[mask].mean()),
                                 mae=float(np.mean(np.abs(pred[mask]-ref[mask]))),
                                 bias=float(np.mean(pred[mask]-ref[mask]))))
    return rows, models


def transfer(source, target, target_models):
    # Entire source-only calibration. Target reference K uses only OTHER
    # target frames (its outer training fold), never the evaluated frame.
    # Package transfer has no target disparity fit. Field-only transfer refits
    # a scalar A/C using target TRAINING disparities under the frozen source
    # field, separating reusable spatial structure from the global curve.
    sf, tf = source['frames'], target['frames']
    Ks, Ds, _ = calibrate_center(sf, source['board'], source['size'])
    zs = np.concatenate([pnp(source['board'], f['xy'], Ks, Ds)['xyz'][:, 2] for f in sf])
    DD = np.concatenate([f['D'] for f in sf])
    xy = np.concatenate([f['xy'] for f in sf])
    ac = curve_fit(zs, DD)
    off, fac = fit_field(zs, DD, xy, source['size'])
    rows = []
    for model in target_models:
        fold = model['fold']
        Kt, Dt = np.asarray(model['K']), np.asarray(model['D'])
        train = [f for f in tf if f['fold'] != fold]
        ztr = np.concatenate([pnp(target['board'], f['xy'], Kt, Dt)['xyz'][:, 2] for f in train])
        dtr = np.concatenate([f['D'] for f in train])
        xytr = np.concatenate([f['xy'] for f in train])
        bx, by = blocks(xytr, target['size'])
        transfer_ac = curve_fit(ztr, dtr-off[bx, by])
        for f in [f for f in tf if f['fold'] == fold]:
            ref = pnp(target['board'], f['xy'], Kt, Dt)['xyz'][:, 2]
            predictions = [
                ('package_frozen', 'raw', predict(f, None, ac, target['size'])),
                ('package_frozen', 'field', predict(f, off, fac, target['size'])),
                ('field_only_target_ac', 'raw', predict(f, None, model['raw_ac'], target['size'])),
                ('field_only_target_ac', 'field', predict(f, off, transfer_ac, target['size'])),
                ('field_only_target_ac', 'target_own_field', predict(f, np.asarray(model['off']), model['field_ac'], target['size'])),
            ]
            for protocol in ['package_frozen', 'field_only_target_ac']:
                selected = [(state,z) for p,state,z in predictions if p == protocol]
                m = np.isfinite(ref)
                for _, pred in selected:
                    m &= np.isfinite(pred)
                for state, pred in selected:
                    rows.append(dict(source=source['name'], target=target['name'], key=f['key'], fold=fold,
                                     protocol=protocol, state=state,
                                     n=int(m.sum()), n_ref=len(ref), n_pred_finite=int(np.isfinite(pred).sum()),
                                     mae=float(np.mean(abs(pred[m]-ref[m]))) if m.any() else None,
                                     bias=float(np.mean(pred[m]-ref[m])) if m.any() else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=RUNS_ROOT / 'calibration/20261009_deploy_history_validation')
    ap.add_argument('--fetch', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.fetch:
        fetch(args.out)
    data, failures, rows, transfers, session_models = [], [], [], [], {}
    for name in ASSETS:
        try:
            d = load(name, args.out)
            rr, mm = fold_run(d)
            rows.extend(rr); data.append(d)
            session_models[name] = mm
            dump(args.out/name/'models.json', mm)
            dump(args.out/name/'binding.json', {k:d[k] for k in ['binding_candidates', 'binding', 'disparity_anchor', 'size']})
            pd.DataFrame(rr).to_csv(args.out/name/'per_frame.csv', index=False)
            print(name, len(d['frames']), 'folds complete', flush=True)
        except Exception as exc:
            failures.append(dict(session=name, error=repr(exc)))
            print(name, repr(exc), flush=True)
    for s in data:
        for t in data:
            if s is t or s['size'] != t['size'] or not np.array_equal(s['uv'], t['uv']):
                continue
            transfers.extend(transfer(s, t, session_models[t['name']]))
    df = pd.DataFrame(rows)
    df.to_csv(args.out/'per_frame.csv', index=False)
    tdf = pd.DataFrame(transfers)
    tdf.to_csv(args.out/'cross_session_per_frame.csv', index=False)
    tsummaries = []
    if not tdf.empty:
        for (source,target,protocol), g in tdf.groupby(['source','target','protocol']):
            p = g.pivot(index='key', columns='state', values='mae')
            delta = p.field-p.raw
            tsummaries.append(dict(source=source, target=target, protocol=protocol,
                                   n=len(p), raw_mae=float(p.raw.mean()), field_mae=float(p.field.mean()),
                                   own_field_mae=float(p.target_own_field.mean()) if 'target_own_field' in p else None,
                                   wins=int((delta < 0).sum()), median_delta=float(delta.median()),
                                   wilcoxon=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.))
    pd.DataFrame(tsummaries).to_csv(args.out/'cross_session_summary.csv', index=False)
    summaries = []
    if not df.empty:
        for name, g in df.groupby('session'):
            p = g.pivot(index='key', columns='state', values='mae')
            delta = p.field-p.raw
            summaries.append(dict(session=name, n=len(p), raw_mae=float(p.raw.mean()),
                                  field_mae=float(p.field.mean()), wins=int((delta < 0).sum()),
                                  median_delta=float(delta.median()),
                                  wilcoxon=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.))
    dump(args.out/'summary.json', dict(
        scope='Five retained Ubuntu calibration sessions. No SL; independent absolute scale is not established.',
        protocol='Whole-frame five-fold K/D and field/A/C, on historically selected valid MAT frames. Mat stored depths are not used. Global center coordinate convention bound to saved per-image poses.',
        cross_session_protocol='All target references use target outer-training-fold K/PnP. package_frozen: source-only whole-session field/A/C, no target disparity adaptation. field_only_target_ac: source field frozen, target A/C refitted on its outer training fold; target-own field is paired control. Neither is independent metric ground truth.',
        sessions=summaries, cross_session=tsummaries, failures=failures,
        limits=['Existing valid-frame masks saw historical calibration residuals; new folds are conditional on that roster.',
                'Package-frozen and field-only/refit-A/C transfers answer different engineering questions.',
                'Date does not prove focus change; hardware/focus provenance remains separate.',
                'No new captures, model inference or robot operations.']))
    if not df.empty:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        for state in ['raw', 'field']:
            ax.plot([r['session'] for r in summaries], [r[state+'_mae'] for r in summaries], 'o-', label=state)
        ax.set(ylabel='held-out observer Z MAE vs fold PnP (mm)'); ax.legend()
        ax.tick_params(axis='x', labelrotation=20); fig.tight_layout()
        fig.savefig(args.out/'deploy_fold_comparison.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
