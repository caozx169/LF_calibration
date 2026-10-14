"""E30 intensity-policy comparison with common training and test corners.

The two saved V6 outputs are recalibrated independently on the same finite
training corners. The test mask intersects both states from both policies.
No input policy or calibration parameter is chosen using reference error.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import scripts.calibration_validation.common.history_model_batch as M
from scripts.calibration_validation.common.history_model_compare_lk import invert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=M.OUT)
    ap.add_argument('--report-subdir', default='comparison_intensity')
    ap.add_argument('--datasets', nargs='*')
    args = ap.parse_args()
    out = args.out/args.report_subdir
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.out/'inputs/manifest.json').read_text(encoding='utf-8'))
    eligible = [e for e in manifest['entries']
                if e['dtype'].startswith('float') and e['intensity_min_max'][1] > 1.5]
    names = sorted(set(e['dataset'] for e in eligible))
    if args.datasets:
        names = [n for n in names if n in args.datasets]
    rows, fits, statuses = [], [], []
    for ds in names:
        M.C.DATASET = ds
        refs, folds, sanity = M.C.load_references(
            M.CACHE/ds/'extrinsic_verified/models.json',
            M.CACHE/'camera_observations.json', M.CACHE/ds/'sl_native')
        requested = [e for e in eligible if e['dataset'] == ds]
        frames, missing = {}, []
        for e in requested:
            files = [args.out/folder/ds/(e['sample_id']+'.npz')
                     for folder in ['predictions', 'predictions_p999']]
            if not all(p.exists() for p in files):
                missing.append(e['key'])
                continue
            data = []
            for p in files:
                with np.load(p, allow_pickle=False) as a:
                    data.append((a['xy'].copy(), a['D_model'].copy()))
            assert np.array_equal(data[0][0], data[1][0], equal_nan=True)
            ref = refs[(folds[e['key']], e['key'])]
            assert np.array_equal(data[0][0], ref['xy'], equal_nan=True)
            frames[e['key']] = dict(key=e['key'], xy=data[0][0],
                loader_saved=data[0][1], stack_p999=data[1][1],
                h=e['shape'][1], w=e['shape'][2])
        for m in M.roster(ds):
            fold = m['fold']
            train = [frames[k] for k in m['train_keys'] if k in frames]
            test = [frames[k] for k in m['test_keys'] if k in frames]
            assert not set(f['key'] for f in train) & set(f['key'] for f in test)
            if len(train) < 5 or not test:
                continue
            xy = np.concatenate([f['xy'] for f in train])
            bx = np.concatenate([M.bid(f['xy'], f['w'], f['h'])[0] for f in train])
            by = np.concatenate([M.bid(f['xy'], f['w'], f['h'])[1] for f in train])
            common_d = np.concatenate([np.isfinite(f['loader_saved']) &
                np.isfinite(f['stack_p999']) & np.isfinite(f['xy']).all(1) for f in train])
            for tr in ['pnp', 'sl']:
                z = np.concatenate([refs[(fold, f['key'])][tr+'_z'] for f in train])
                if tr == 'sl':
                    sl_valid = np.concatenate([refs[(fold, f['key'])]['valid_mask'] for f in train])
                    z = np.where(sl_valid, z, np.nan)
                z = np.where(common_d, z, np.nan)
                calibrations = {}
                for policy in ['loader_saved', 'stack_p999']:
                    d = np.concatenate([f[policy] for f in train])
                    raw = M.fit_curve(z, d)
                    off, field = M.fit_field(z, d, xy, 1, 1, blocks=(bx, by))
                    calibrations[policy] = raw, off, field
                    fits.append(dict(dataset=ds, fold=fold, train_ref=tr, policy=policy,
                        raw_ac=raw, field_ac=field, off=off,
                        shared_training_points=int((np.isfinite(z) & (z > 0)).sum()),
                        train_keys=[f['key'] for f in train], test_keys=[f['key'] for f in test]))
                for f in test:
                    ref = refs[(fold, f['key'])]
                    bxi, byi = M.bid(f['xy'], f['w'], f['h'])
                    predictions = {}
                    for policy, (raw, off, field) in calibrations.items():
                        predictions[(policy, 'raw')] = invert(f[policy], raw)
                        predictions[(policy, 'dspace')] = invert(f[policy]-off[bxi, byi], field)
                    reference_mask = ref['valid_mask'] & np.isfinite(ref['pnp_z']) & \
                        np.isfinite(ref['sl_z']) & (ref['pnp_z'] > 0) & (ref['sl_z'] > 0) & \
                        np.isfinite(f['xy']).all(1)
                    common = reference_mask.copy()
                    for pred in predictions.values():
                        common &= np.isfinite(pred)
                    for (policy, state), pred in predictions.items():
                        other = predictions[('stack_p999' if policy == 'loader_saved' else 'loader_saved', state)]
                        for ev in ['pnp', 'sl']:
                            err = pred-ref[ev+'_z']
                            rows.append(dict(dataset=ds, key=f['key'], fold=fold,
                                train_ref=tr, eval_ref=ev, policy=policy, state=state,
                                n_reference=int(reference_mask.sum()), n_common=int(common.sum()),
                                n_invalid_inverse=int((reference_mask & np.isfinite(f[policy]) & ~np.isfinite(pred)).sum()),
                                n_missing_model_D=int((reference_mask & ~np.isfinite(f[policy])).sum()),
                                mae=float(np.mean(abs(err[common]))) if common.any() else None,
                                bias=float(np.mean(err[common])) if common.any() else None,
                                median_abs_prediction_difference_mm=float(np.median(abs(pred[common]-other[common]))) if common.any() else None,
                                median_D_p999_minus_saved=float(np.nanmedian(f['stack_p999']-f['loader_saved']))))
        statuses.append(dict(dataset=ds, requested=len(requested), paired_outputs=len(frames),
            missing=missing, reference_chain_sanity_mm=sanity,
            nominal_conflict_or_duplicate_branch=ds in M.CONFLICTS))
        print('paired intensity', ds, len(frames), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'per_frame.csv', index=False)
    summaries = []
    for (ds, tr, ev, state), g in df.groupby(['dataset', 'train_ref', 'eval_ref', 'state']) if len(df) else []:
        pivot = g.pivot(index='key', columns='policy', values='mae').dropna()
        if not len(pivot):
            continue
        delta = pivot.stack_p999-pivot.loader_saved
        a = g[g.policy == 'loader_saved']
        summaries.append(dict(dataset=ds, train_ref=tr, eval_ref=ev, state=state, n=len(pivot),
            loader_saved_mae=float(pivot.loader_saved.mean()), stack_p999_mae=float(pivot.stack_p999.mean()),
            mean_p999_minus_saved=float(delta.mean()), median_p999_minus_saved=float(delta.median()),
            p999_wins=int((delta < 0).sum()), p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
            common_points=int(a.n_common.sum()), requested_points=int(a.n_reference.sum()),
            median_of_frame_median_abs_prediction_difference_mm=float(a.median_abs_prediction_difference_mm.median())))
    pd.DataFrame(summaries).to_csv(out/'summary.csv', index=False)
    M.dump(out/'fits.json', fits)
    M.dump(out/'summary.json', dict(
        protocol='Two fixed named input policies; same source/angular grid/model; shared finite training corners; own training-fold A/C and scalar 4x3 field; test intersection of both policies times raw/dspace and both references.',
        counts=dict(eligible_frames=len(eligible), eligible_datasets=len(set(e['dataset'] for e in eligible)),
            requested_frames=sum(s['requested'] for s in statuses), requested_datasets=len(statuses),
            paired_outputs=sum(s['paired_outputs'] for s in statuses)),
        datasets=statuses, results=summaries,
        limits=['A policy changes the complete input representation, not the physical camera.',
                'The candidate was fixed from image intensity alone; no depth-based policy selection.',
                'All policies and negative results remain reported; no per-batch winner replaces production.']))


if __name__ == '__main__':
    main()
