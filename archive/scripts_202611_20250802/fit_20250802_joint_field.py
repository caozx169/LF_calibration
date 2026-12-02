"""Joint shared XY field and constrained zero-disparity-plane experiments.

Reuse the frozen53 full-nine-view corner/PnP frames and the previous objective.
Compare separate fields, one shared field, and nested shared-slope models.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

import fit_20250802_coarse_field as core

matplotlib.use('Agg')
import matplotlib.pyplot as plt


MODELS = ('curve_only', 'separate_fields', 'joint_free', 'joint_focus_slopes',
          'joint_common_slope', 'joint_common_slope_pair_C')
JOINT = MODELS[2:]
LABELS = ('No field', 'Separate fields', 'Joint free A/C', 'Joint A per state',
          'Joint common A', 'Common A + pair C')
SCOPES = ('all_observed', 'common_training_support')
G = core.GROUPS


def parameter_map(model):
    a_ids = [0, 1, 2, 3] if model == 'joint_free' else ([0, 0, 1, 1] if model == 'joint_focus_slopes' else [0]*4)
    c_ids = [0, 0, 1, 1] if model == 'joint_common_slope_pair_C' else [0, 1, 2, 3]
    na, nc = max(a_ids)+1, max(c_ids)+1
    ncurve = na+nc-1  # Pin first C temporarily; exactly one field/C gauge.
    mapping = np.zeros((core.NPAR, ncurve+192))
    for gi in range(4):
        mapping[gi*2, a_ids[gi]] = 1
        if c_ids[gi]:
            mapping[gi*2+1, na+c_ids[gi]-1] = 1
    mapping[8:, ncurve:] = np.eye(192)
    return mapping


def joint_fit(frames, train, model):
    mapping = parameter_map(model)
    q = np.sum([frames[i]['q'] for i in train], axis=0)
    b = np.sum([frames[i]['b'] for i in train], axis=0)
    qq, bb = mapping.T@q@mapping, mapping.T@b
    scale = np.sqrt(np.diag(qq))
    if np.any(scale <= 0):
        raise ValueError('Unobserved parameter in '+model)
    correlation = qq/scale[:, None]/scale[None]
    eig = linalg.eigvalsh(correlation)
    rank = int((eig > max(1., eig[-1])*1e-10).sum())
    if rank != len(eig):
        raise ValueError(f'{model} rank{rank}/{len(eig)}')
    small = linalg.solve(correlation, bb/scale, assume_a='pos')/scale
    beta = core.gauge(mapping@small, G)
    return beta, dict(model=model, parameters=len(eig), rank=rank,
        scaled_design_condition=float(np.sqrt(eig[-1]/eig[0])), train_keys=[frames[i]['key'] for i in train])


def fitted_models(frames, train, test_pairs):
    fits = {}
    fits['curve_only'] = core.fit(frames, train, 'curve')
    for model in JOINT:
        fits[model] = joint_fit(frames, train, model)
    for pair in test_pairs:
        selected = [i for i in train if frames[i]['pair'] == pair]
        fits['separate_fields/'+pair] = core.fit(frames, selected)
    return fits


def near_far_splits(frames):
    result = []
    for direction in ('near', 'far'):
        test = []
        for group in G:
            ids = sorted([i for i, f in enumerate(frames) if f['group'] == group], key=lambda i: np.mean(frames[i]['Z']))
            n = max(1, int(np.ceil(.2*len(ids))))
            test.extend(ids[:n] if direction == 'near' else ids[-n:])
        train = [i for i in range(len(frames)) if i not in test]
        assert {frames[i]['group'] for i in train} == set(G)
        result.append((direction+'_20pct_by_pose', train, sorted(test)))
    return result


def evaluate(frames, name, train, test, fits):
    all_support = core.spatial_support(frames, train)
    pair_support = {p: core.spatial_support(frames, [i for i in train if frames[i]['pair'] == p]) for p in {frames[i]['pair'] for i in test}}
    rows, betas, masks = [], [], []
    for i in test:
        frame = frames[i]
        mask = core.query_support(all_support, frame) & core.query_support(pair_support[frame['pair']], frame)
        coeff = [fits[m+'/'+frame['pair'] if m == 'separate_fields' else m][0] for m in MODELS]
        preds = [core.prediction(frame, beta) for beta in coeff]
        common_valid = {v: np.logical_and.reduce([np.isfinite(p['depths'][v]) & (p['depths'][v] > 0) for p in preds]) for v in core.DEPTH_VIEWS}
        for model, pred in zip(MODELS, preds):
            for scope, chosen in [('all_observed', np.ones(88, bool)), ('common_training_support', mask)]:
                entry = dict(experiment='loo' if name.startswith('loo/') else name, split=name,
                    key=frame['key'], group=frame['group'], pair=frame['pair'], model=model, scope=scope,
                    **core.metrics(frame, pred, chosen, common_valid))
                if chosen.any():
                    for view in core.DEPTH_VIEWS:
                        valid = chosen & common_valid[view]
                        entry[view]['signed_depth_error_mm'] = float(np.mean(pred['depths'][view][valid]-frame['Z'][valid])) if valid.any() else None
                rows.append(entry)
        betas.append(np.stack(coeff))
        masks.append(mask)
    return rows, np.stack(betas), np.stack(masks)


def summarize(rows):
    result = {}
    for experiment in dict.fromkeys(r['experiment'] for r in rows):
        result[experiment] = {}
        for scope in SCOPES:
            result[experiment][scope] = {}
            for subset_name in ('all', 'pair12', 'pair36', 'pose1', 'pose2', 'pose3', 'pose6'):
                result[experiment][scope][subset_name] = {}
                for model in MODELS:
                    selected = [r for r in rows if r['experiment'] == experiment and r['scope'] == scope
                        and r['model'] == model and r['corners'] and (subset_name == 'all'
                            or subset_name == r['pair'] or subset_name == 'pose'+str(r['group']))]
                    stats = dict(frames=len(selected), corners=sum(r['corners'] for r in selected))
                    if selected:
                        for metric in ('along_rms_px', 'perpendicular_rms_px', 'XY_normalized_rms_px'):
                            stats[metric] = float(np.mean([r[metric] for r in selected]))
                        for view in core.DEPTH_VIEWS:
                            good = [r[view] for r in selected if r[view]['common_valid_depth_MAE_mm'] is not None]
                            stats[view] = dict(frame_mean_MAE_mm=float(np.mean([r['common_valid_depth_MAE_mm'] for r in good])) if good else None,
                                frame_mean_signed_error_mm=float(np.mean([r['signed_depth_error_mm'] for r in good])) if good else None,
                                invalid_depths=sum(r[view]['invalid_depths'] for r in selected),
                                common_valid_corners=sum(r[view]['common_valid_corners'] for r in selected))
                    result[experiment][scope][subset_name][model] = stats
    return result


def paired_intervals(rows):
    rng = np.random.default_rng(20261113)
    result = []
    pairs = [('joint_free', 'separate_fields'), ('joint_focus_slopes', 'joint_free'),
             ('joint_common_slope', 'joint_free'), ('joint_common_slope_pair_C', 'joint_common_slope')]
    for scope in SCOPES:
        for subset in ('all', 'pair12', 'pair36'):
            values = {m: {r['key']: r['all8']['common_valid_depth_MAE_mm'] for r in rows
                if r['experiment'] == 'loo' and r['scope'] == scope and r['model'] == m and r['corners']
                and (subset == 'all' or r['pair'] == subset)} for m in MODELS}
            for a, b in pairs:
                keys = sorted(set(values[a]) & set(values[b]))
                delta = np.array([values[a][k]-values[b][k] for k in keys])
                draw = rng.integers(0, len(keys), (2000, len(keys)))
                result.append(dict(scope=scope, subset=subset, a=a, b=b, frames=len(keys),
                    mean_MAE_difference_mm=float(delta.mean()), bootstrap_CI95_mm=np.percentile(delta[draw].mean(1), [2.5,97.5]).tolist(),
                    a_better_frames=int((delta < 0).sum())))
    return result


def jackknife_stability(fold_beta):
    n = len(fold_beta)
    result = {}
    for mi, model in enumerate(MODELS):
        if model not in JOINT:
            continue
        result[model] = {}
        for gi, group in enumerate(G):
            a, c = fold_beta[:, mi, gi*2], fold_beta[:, mi, gi*2+1]
            z0 = -1000*a/c
            def stats(x):
                return dict(mean=float(x.mean()), min=float(x.min()), max=float(x.max()),
                    LOO_SD=float(x.std(ddof=1)), jackknife_SE=float(np.sqrt((n-1)/n*np.sum((x-x.mean())**2))))
            result[model][str(group)] = dict(A_px_m=stats(a), C_px=stats(c), algebraic_Z0_mm=stats(z0))
    return dict(meaning='Conditional leave-one-frame sensitivity/jackknife summary with fixed K/D/PnP; folds are correlated, not53 independent calibrations. Z0 depends on the fixed field gauge.', models=result)


def export_joint(out, model, beta, diagnostic, frames):
    support = core.spatial_support(frames, list(range(len(frames))))
    field = np.zeros((9, core.NY, core.NX, 2))
    field[core.SIDE] = beta[8:].reshape(8,2,core.NY,core.NX).transpose(0,2,3,1)
    groups = {}
    state_support = {}
    for group in G:
        a, c = beta[2*G.index(group):2*G.index(group)+2]
        groups[str(group)] = dict(A_px_m=float(a), C_px=float(c), algebraic_Z0_mm=float(-1000*a/c),
            model_D_equals_minus_corrected_d=dict(a_mm=float(-1000*a), b_mm=0, c=float(-c)))
    for pair in core.PAIR_GROUPS:
        s = core.spatial_support(frames, [i for i,f in enumerate(frames) if f['pair'] == pair])
        state_support[pair] = dict(frame_counts_yx=s['counts'], side_view_hull_equations=s['hulls'])
    hull_offsets = np.r_[0,np.cumsum([len(h) for h in support['hulls']])]
    np.savez_compressed(out/(model+'_field.npz'), residual_field_xy=field, correction_field_xy=-field,
        full_beta=beta, uv_xy=core.UV_ALL, node_x=np.linspace(0,1034,4), node_y=np.linspace(0,774,3),
        image_size_hw=np.array([775,1035]), support_hull_equations=np.concatenate(support['hulls']),
        support_hull_offsets=hull_offsets, pooled_support_frame_count_yx=support['counts'],
        pair12_support_frame_count_yx=state_support['pair12']['frame_counts_yx'],
        pair36_support_frame_count_yx=state_support['pair36']['frame_counts_yx'])
    core.dump(out/(model+'_field.json'), dict(model=model, diagnostic=diagnostic, groups=groups,
        equation='delta_xy=uv_xy*(A_group/Z_m+C_group)+bilinear_residual_F(side_xy)',
        corrected_disparity='D=-mean_v dot(delta_xy-F(side_xy),uv_xy)/norm(uv_xy)^2; Z_mm=a/(D-c)',
        field_axis_order='view,y_node,x_node,xy', image_size_hw=[775,1035], uv_xy=core.UV_ALL,
        node_x=np.linspace(0,1034,4), node_y=np.linspace(0,774,3),
        gauge='One fixed scalar mean over8 side views and12 nodes of dot(F,uv)/norm(uv)^2=0',
        source_flip='If source_to_canonical_flip_x: x=1034-x and reorder source9 pages[0,1,6,5,4,3,2,7,8]',
        pooled_support_frame_count_yx=support['counts'], per_focus_state_support=state_support,
        limits='9 cross views, geometric corner domain only. Pair36 right-side observations are absent; pooled support there comes from pair12 and does not validate transfer in that region. Not production field_calibration.mat.'))
    return groups


def plot(out, summary):
    fig, axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    experiments = ('loo','near_20pct_by_pose','far_20pct_by_pose')
    for ax, exp in zip(axes, experiments):
        series={p:[summary[exp]['all_observed'][p][m]['all8']['frame_mean_MAE_mm'] for m in MODELS] for p in ('pair12','pair36')}
        for pair, color, marker in [('pair12','#2563eb','o'),('pair36','#ea580c','s')]:
            y=series[pair]
            ax.plot(range(6),y,marker=marker,color=color,label=pair)
            other=series['pair36' if pair=='pair12' else 'pair12']
            for x,v in enumerate(y):ax.annotate(f'{v:.1f}',(x,v),xytext=(0,7 if v>=other[x] else -13),textcoords='offset points',ha='center',fontsize=8)
        ax.set(title=exp,xticks=np.arange(6),xticklabels=LABELS,ylabel='PnP-reference depth MAE (mm)')
        ax.set_ylim(0,max(max(v) for v in series.values())*1.14)
        ax.tick_params(axis='x',rotation=50,labelsize=8)
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Joint field and shared-slope constraints; all observed corners; fixed K/D/PnP')
    fig.savefig(out/'joint_model_comparison.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/calibration/20261113_20250802_joint_field'))
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=4):
        frames,excluded=core.prepare()
        all_ids=list(range(len(frames)))
        full=fitted_models(frames,all_ids,core.PAIR_GROUPS)
        full_groups={m:export_joint(out,m,full[m][0],full[m][1],frames) for m in JOINT}
        for m in JOINT:print('FULL',m,full[m][1]['rank'],full_groups[m],flush=True)
        splits=[('loo/'+f['key'],[j for j in all_ids if j!=i],[i]) for i,f in enumerate(frames)] + near_far_splits(frames)
        rows,diags,loo_beta,loo_masks=[],[],[],[]
        depth_beta,depth_masks,depth_test,depth_train=[],[],[],[]
        for name,train,test in splits:
            assert set(train).isdisjoint(test)
            fits=fitted_models(frames,train,{frames[i]['pair'] for i in test})
            current,beta,masks=evaluate(frames,name,train,test,fits)
            rows.extend(current)
            ranges={}
            for group in G:
                if not any(frames[i]['group']==group for i in test):
                    continue
                ranges[str(group)]={}
                for part,ids in [('train',train),('test',test)]:
                    values=np.concatenate([frames[i]['Z'] for i in ids if frames[i]['group']==group])
                    ranges[str(group)][part]=[float(values.min()),float(values.max())]
            diags.append(dict(split=name,train_keys=[frames[i]['key'] for i in train],test_keys=[frames[i]['key'] for i in test],
                models={m:v[1] for m,v in fits.items()},
                per_group_Z_ranges=ranges))
            if name.startswith('loo/'):
                loo_beta.append(beta[0]);loo_masks.append(masks[0])
            else:
                depth_beta.append(beta);depth_masks.append(masks)
                depth_test.append(test);depth_train.append(train)
            print('SPLIT',name,'train',len(train),'test',len(test),flush=True)
        loo_beta=np.stack(loo_beta);summary=summarize(rows)
        result=dict(input=str(core.INPUT),input_sha256=hashlib.sha256(core.INPUT.read_bytes()).hexdigest(),
            included_frames=len(frames),excluded_incomplete_side_views=excluded,models=MODELS,
            objective='Same53 full-nine-view frames, fixed per-corner prior K/D/PnP, delta_xy model and inverse||uv||² weights as previous coarse-field experiment. No residual pruning.',
            zero_plane_constraint='b=0. One shared A and group-specific C means d=A*(1/Z_m-1/Z0_group_m). Pair_C further ties C within1/2 and3/6.',
            parameter_counts={m:full[m][1]['parameters'] for m in JOINT},
            primary_joint_model='joint_free',
            primary_joint_asset='joint_free_field.npz: shared XY field with separate original-pose A/C; constrained branches retained as comparisons.',
            evaluation='LOO53 whole frames; joint trains on other52 across both focus states; separate field uses other same-pair frames. Near/far tests hold out nearest/farthest ceil20% frames within each original pose by frame-mean PnP Z.',
            support='Intersection of pooled training and target-pair training per-view hulls and3-frame spatial-cell support, same mask for all6 methods; different from previous cross-state transfer support mask.',
            full_joint_curves=full_groups,summary=summary,paired_LOO_intervals=paired_intervals(rows),
            parameter_stability=jackknife_stability(loo_beta),
            environment=dict(python=core.sys.version,executable=core.sys.executable,numpy=np.__version__,scipy=core.scipy.__version__),
            limitations='Conditional PnP-reference tests only; shared field right side is learned from pair12, unverified for pair36. Zero-plane roots depend on field gauge. No image warp/model-inference validation.')
        core.dump(out/'comparison.json',result);core.dump(out/'per_frame_metrics.json',rows);core.dump(out/'fold_diagnostics.json',diags)
        flat=[]
        for row in rows:
            flat.append({**{k:v for k,v in row.items() if not isinstance(v,dict)},
                **{view+'_'+k:v for view in core.DEPTH_VIEWS for k,v in row.get(view,{}).items()}})
        with (out/'per_frame_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in flat))));writer.writeheader();writer.writerows(core.clean(flat))
        np.savez_compressed(out/'loo_models_and_observations.npz',keys=np.array([f['key'] for f in frames]),models=np.array(MODELS),
            group=np.array([f['group'] for f in frames]),side_xy=np.stack([f['side'] for f in frames]),
            center_xy=np.stack([f['center'] for f in frames]),delta_xy=np.stack([f['delta'] for f in frames]),
            PnP_Z_mm=np.stack([f['Z'] for f in frames]),fold_beta=loo_beta,
            common_training_support=np.stack(loo_masks),uv_xy=core.UV)
        np.savez_compressed(out/'depth_holdout_models.npz',experiments=np.array(['near_20pct_by_pose','far_20pct_by_pose']),
            test_indices=np.array(depth_test),train_indices=np.array(depth_train),
            model_beta=np.stack(depth_beta),common_training_support=np.stack(depth_masks),models=np.array(MODELS))
        plot(out,summary)
        for exp in summary:
            print('RESULT',exp,{p:{m:summary[exp]['all_observed'][p][m]['all8'] for m in MODELS} for p in ('all','pair12','pair36')},flush=True)
        print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
