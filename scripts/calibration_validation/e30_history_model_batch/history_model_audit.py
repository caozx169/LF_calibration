"""Check completed E30 source identity, fold separation and coverage accounting."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.calibration_validation.common.history_model_batch as M


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    out = M.OUT
    manifest = load(out/'inputs/manifest.json')
    outputs, missing = [], []
    for e in manifest['entries']:
        policies = ['loader_saved']
        if e['dtype'].startswith('float') and e['intensity_min_max'][1] > 1.5:
            policies.append('stack_p999')
        with np.load(out/'inputs'/e['input_npz'], allow_pickle=False) as a:
            original_xy = a['xy']
        for policy in policies:
            folder = 'predictions' if policy == 'loader_saved' else 'predictions_p999'
            path = out/folder/e['dataset']/(e['sample_id']+'.npz')
            if not path.exists():
                missing.append(dict(dataset=e['dataset'], key=e['key'], policy=policy))
                continue
            with np.load(path, allow_pickle=False) as a:
                assert np.array_equal(a['xy'], original_xy, equal_nan=True), path
                assert a['D_model'].shape == (len(original_xy),), path
                h, w = e['shape'][-2:]
                if 'input_shape' not in a:
                    # The human/root-verified original pilot is intentionally
                    # preserved. Its full map proves native dimensions; the
                    # separate codec anchor has the expanded metadata schema.
                    assert e.get('anchor') and policy == 'loader_saved', path
                    assert a['pred_disp'].shape == (h,w) and h%32 == w%32 == 0, path
                    finite_fraction=float(np.isfinite(a['pred_disp']).mean())
                    metadata_status='preserved_original_E10_pilot_no_expanded_metadata'
                else:
                    assert list(a['input_shape']) == e['shape'], path
                    assert list(a['right_bottom_reflect_padding']) == [(-w)%32, (-h)%32], path
                    assert str(a['intensity_branch']) == policy, path
                    if policy == 'loader_saved':
                        assert float(a['normalization_scale']) == 1, path
                    else:
                        assert np.isfinite(a['normalization_scale']) and float(a['normalization_scale']) > 0, path
                    finite_fraction=float(a['pred_finite_fraction'])
                    metadata_status='expanded_schema_verified'
                outputs.append(dict(dataset=e['dataset'], key=e['key'], policy=policy,
                    observed_xy=int(np.isfinite(original_xy).all(1).sum()),
                    model_D_finite=int(np.isfinite(a['D_model']).sum()),
                    dense_prediction_finite_fraction=finite_fraction,metadata_status=metadata_status))
    fit_counts, accounting, tails = {}, {}, []
    for name in ['', 'eval_p999', 'depth3', 'depth3_p999']:
        path = out/name
        if not (path/'fits.json').exists():
            continue
        fits = load(path/'fits.json')
        for f in fits:
            assert not set(f['train_keys']) & set(f['test_keys']), (name, f)
            assert np.asarray(f['field_train_cell_corner_count']).sum() == f['n_train_finite']
            models = load(M.CACHE/f['dataset']/'extrinsic_verified/models.json')
            scheme = 'depth3' if name.startswith('depth3') else 'interleaved5'
            roster = next(m for m in models if m['scheme'] == scheme and
                          m['kd_mode'] == 'train_radial2' and m['fold'] == f['fold'])
            assert set(f['train_keys']) <= set(roster['train_keys'])
            assert set(f['test_keys']) <= set(roster['test_keys'])
        fit_counts[name or 'primary'] = len(fits)
        df = pd.read_csv(path/'per_frame.csv')
        assert (df.n_common <= df.n_state_finite).all()
        assert (df.n_state_finite <= df.n_ref).all()
        assert (df.n_common_field_supported <= df.n_common).all()
        assert (df.n_state_finite+df.invalid_inverse+df.missing_model_disparity == df.n_ref).all()
        assert (df.groupby(['dataset', 'key', 'train_ref']).n_common.nunique() == 1).all()
        accounting[name or 'primary'] = dict(rows=len(df),
            no_common_point_rows=int((df.n_common == 0).sum()),
            missing_model_D_sum_all_rows=int(df.missing_model_disparity.sum()),
            invalid_inverse_sum_all_rows=int(df.invalid_inverse.sum()),
            identity='n_state_finite + invalid_inverse + missing_model_disparity == n_ref; row sums repeat train/eval/state and are not unique-corner counts')
        for tr in ['pnp', 'sl']:
            diagonal = df[(df.train_ref == tr) & (df.eval_ref == tr)]
            for state in ['raw', 'dspace']:
                selected = diagonal[diagonal.state == state].nlargest(8, 'state_mae')
                for r in selected.to_dict('records'):
                    tails.append(dict(protocol=name or 'primary', **r))
    for name in ['comparison', 'comparison_p999', 'comparison_intensity']:
        path = out/name
        fits = load(path/'fits.json')
        for f in fits:
            assert not set(f['train_keys']) & set(f['test_keys'])
        fd = pd.DataFrame(fits)
        grouping = fd.groupby(['dataset', 'fold', 'train_ref'])
        assert (grouping.shared_training_points.nunique() == 1).all()
        assert (grouping.size() == 2).all()
        fit_counts[name] = len(fits)
        df = pd.read_csv(path/'per_frame.csv')
        assert (df.n_common <= df.n_reference).all()
        assert (df.groupby(['dataset', 'key', 'train_ref']).n_common.nunique() == 1).all()
        accounting[name] = dict(rows=len(df), no_common_point_rows=int((df.n_common == 0).sum()))
    pd.DataFrame(outputs).to_csv(out/'output_identity_audit.csv', index=False)
    pd.DataFrame(tails).to_csv(out/'large_error_frames.csv', index=False)
    primary = pd.read_csv(out/'per_frame.csv')
    # Descriptive subset only: the calibration still uses the E30 44-frame roster.
    p = primary[(primary.dataset.astype(str) == '20251222') &
                (primary.key != 'checkerboard/00028')]
    old43 = []
    for (tr, ev, state), g in p.groupby(['train_ref', 'eval_ref', 'state']):
        old43.append(dict(train_ref=tr, eval_ref=ev, state=state, n=int(g.key.nunique()),
                         common_mae=float(g.common_mae.mean()), common_points=int(g.n_common.sum())))
    summary = dict(status='passed' if not missing else 'available_outputs_passed_with_missing_reported', outputs_checked=len(outputs),
        branch_counts=dict(Counter(r['policy'] for r in outputs)), missing=missing,
        metadata_status_counts=dict(Counter(r['metadata_status'] for r in outputs)),
        coordinate_max_difference_px=0., padding_mismatches=0,
        min_dense_prediction_finite_fraction=min(r['dense_prediction_finite_fraction'] for r in outputs),
        fit_counts=fit_counts, coverage_accounting=accounting,
        old43_descriptive_subset=dict(protocol='Exclude 00028 only at scoring; keep E30 44-frame calibration. This is not an exact E10/E11 regression.', rows=old43))
    old = pd.read_csv(out/'interim_primary5/model_summary.csv')
    new = pd.read_csv(out/'model_summary.csv')
    old['dataset'] = old.dataset.astype(str)
    new['dataset'] = new.dataset.astype(str)
    joined = old.merge(new, on=['dataset','train_ref','eval_ref'], suffixes=['_old','_new'])
    regression_max = max(float(np.max(abs(joined[k+'_old']-joined[k+'_new'])))
                         for k in ['raw_mae','dspace_mae'])
    assert regression_max == 0
    summary['interleaved_extension_regression'] = dict(rows=len(joined), max_abs_MAE_difference_mm=regression_max)
    e25 = load(M.ROOT/'runs/calibration/20261009_historical_corner_expansion/summary.json')
    sanity_by_dataset = {s['dataset']: s['reference_sanity_mae_mm'] for s in e25['family_summaries']
                         if 'reference_sanity_mae_mm' in s}
    e30 = load(out/'summary.json')
    sanity_diffs = {s['dataset']: abs(s['reference_chain_sanity_mm']-sanity_by_dataset[s['dataset']])
                    for s in e30['datasets'] if 'reference_chain_sanity_mm' in s}
    assert max(sanity_diffs.values()) < 1e-10
    summary['E25_reference_chain_regression'] = dict(datasets=len(sanity_diffs), max_abs_difference_mm=max(sanity_diffs.values()))
    M.dump(out/'audit_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
