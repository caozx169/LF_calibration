"""Conditional PnP/corner coarse XY field calibration and focus-state transfer.

Each pose group retains its own A/Z_m+C. Pair12 and pair36 get independent
3-row x4-column bilinear fields on the 8 observed side views. No production
assets, raw inputs, K/D/T, network predictions or images are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy import linalg
from scipy.spatial import ConvexHull
from threadpoolctl import threadpool_limits

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'docs/calibration/evidence/20261113_20250802_disp2depth/observations.npz'
GROUPS = (1, 2, 3, 6)
PAIR_GROUPS = {'pair12': (1, 2), 'pair36': (3, 6)}
UV_ALL = np.array([[0, -2], [0, -1], [-2, 0], [-1, 0], [0, 0],
                   [1, 0], [2, 0], [0, 1], [0, 2]], dtype=float)
SIDE = np.array([0, 1, 2, 3, 5, 6, 7, 8])
UV = UV_ALL[SIDE]
NORM2 = np.sum(UV**2, axis=1)
REVERSE_U = np.array([0, 1, 6, 5, 4, 3, 2, 7, 8])
NX, NY, NN = 4, 3, 12
NPAR = 8 + 8 * 2 * NN
METHODS = ('curve_only', 'own_field', 'transferred_field')
DEPTH_VIEWS = {'all8': np.ones(8, bool), 'pm1': NORM2 == 1, 'pm2': NORM2 == 4}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def basis(xy):
    """Bilinear residual-field weights at measured side endpoints, zero based."""
    xy = np.asarray(xy, dtype=float)
    assert xy.shape[-1] == 2 and np.isfinite(xy).all()
    assert np.all((xy >= 0) & (xy <= [1034, 774]))
    t = xy / [1034., 774.] * [NX - 1, NY - 1]
    ix = np.minimum(np.floor(t[..., 0]).astype(int), NX - 2)
    iy = np.minimum(np.floor(t[..., 1]).astype(int), NY - 2)
    fx, fy = t[..., 0] - ix, t[..., 1] - iy
    out = np.zeros(xy.shape[:-1] + (NN,))
    flat = out.reshape(-1, NN)
    rows = np.arange(len(flat))
    for dx, dy, weight in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)),
                           (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
        flat[rows, ((iy+dy)*NX+ix+dx).ravel()] += weight.ravel()
    return out


def field_values(beta, weights):
    field = beta[8:].reshape(8, 2, NN)
    return np.einsum('vni,vci->vnc', weights, field)


def gauge(beta, groups):
    """One global gauge only, fixed equal weights on all8 views and12 nodes."""
    beta = beta.copy()
    field = beta[8:].reshape(8, 2, NN)
    q = np.mean(np.einsum('vci,vc->vi', field, UV) / NORM2[:, None])
    field -= q * UV[:, :, None]
    for g in groups:
        beta[2*GROUPS.index(g)+1] += q
    assert abs(np.mean(np.einsum('vci,vc->vi', field, UV) / NORM2[:, None])) < 1e-10
    return beta


def statistics(frame):
    """Per-frame quadratic sufficient statistics, weighted1/||uv||^2."""
    q, b = np.zeros((NPAR, NPAR)), np.zeros(NPAR)
    ci = np.array([2*GROUPS.index(frame['group']), 2*GROUPS.index(frame['group'])+1])
    design = np.c_[1000/frame['Z'], np.ones(len(frame['Z']))]
    q[np.ix_(ci, ci)] = 8 * design.T @ design
    projected = np.einsum('vnc,vc->vn', frame['delta'], UV) / NORM2[:, None]
    b[ci] = design.T @ projected.sum(axis=0)
    for v in range(8):
        weights = frame['weights'][v]
        for c in range(2):
            fi = np.arange(8+(v*2+c)*NN, 8+(v*2+c+1)*NN)
            q[np.ix_(fi, fi)] = weights.T @ weights / NORM2[v]
            cross = UV[v, c] / NORM2[v] * design.T @ weights
            q[np.ix_(ci, fi)] = cross
            q[np.ix_(fi, ci)] = cross.T
            b[fi] = weights.T @ frame['delta'][v, :, c] / NORM2[v]
    return q, b


def solve_scaled(q, b, ids):
    qq, bb = q[np.ix_(ids, ids)], b[ids]
    scale = np.sqrt(np.diag(qq))
    if np.any(scale <= 0):
        raise ValueError('Unobserved field/curve parameter')
    correlation = qq / scale[:, None] / scale[None]
    eigen = linalg.eigvalsh(correlation)
    rank = int(np.sum(eigen > max(eigen[-1], 1) * 1e-10))
    if rank != len(ids):
        raise ValueError(f'Unidentifiable field: rank{rank}/{len(ids)}, eigen{eigen[0]}')
    solution = linalg.solve(correlation, bb / scale, assume_a='pos') / scale
    beta = np.zeros(NPAR)
    beta[ids] = solution
    return beta, dict(parameters=len(ids), rank=rank,
        scaled_design_condition=float(np.sqrt(eigen[-1]/eigen[0])),
        minimum_scaled_normal_eigenvalue=float(eigen[0]))


def fit(frames, indices, mode='own', frozen=None):
    groups = tuple(g for g in GROUPS if any(frames[i]['group'] == g for i in indices))
    q = np.sum([frames[i]['q'] for i in indices], axis=0)
    b = np.sum([frames[i]['b'] for i in indices], axis=0)
    curve_ids = np.array([2*GROUPS.index(g)+c for g in groups for c in (0, 1)])
    if mode == 'own':
        # Temporarily pin one C; re-express the same solution at the common gauge.
        pinned = 2*GROUPS.index(groups[0])+1
        ids = np.r_[curve_ids[curve_ids != pinned], np.arange(8, NPAR)]
        beta, diag = solve_scaled(q, b, ids)
        beta = gauge(beta, groups)
    else:
        fixed = np.zeros(NPAR) if frozen is None else frozen.copy()
        fixed[:8] = 0
        beta, diag = solve_scaled(q, b-q@fixed, curve_ids)
        beta += fixed
    diag.update(mode=mode, groups=groups, train_keys=[frames[i]['key'] for i in indices])
    return beta, diag


def spatial_support(frames, indices):
    """Support is per-view training hull plus3 distinct frames in a4x3 cell."""
    hulls = []
    for v in range(8):
        xy = np.concatenate([frames[i]['side'][v] for i in indices])
        hulls.append(ConvexHull(xy).equations)
    counts = np.zeros((NY, NX), int)
    for i in indices:
        xy = frames[i]['center']
        cell = np.minimum((xy / [1035, 775] * [NX, NY]).astype(int), [NX-1, NY-1])
        for x, y in np.unique(cell, axis=0):
            counts[y, x] += 1
    return dict(hulls=hulls, counts=counts)


def query_support(support, frame):
    cell = np.minimum((frame['center'] / [1035, 775] * [NX, NY]).astype(int), [NX-1, NY-1])
    mask = support['counts'][cell[:, 1], cell[:, 0]] >= 3
    for v, eq in enumerate(support['hulls']):
        mask &= np.all(frame['side'][v] @ eq[:, :2].T + eq[:, 2] <= 1e-8, axis=1)
    return mask


def prediction(frame, beta):
    offset = field_values(beta, frame['weights'])
    A, C = beta[2*GROUPS.index(frame['group']):2*GROUPS.index(frame['group'])+2]
    d = A * 1000/frame['Z'] + C
    residual = frame['delta'] - offset - UV[:, None, :] * d[None, :, None]
    along = np.einsum('vnc,vc->vn', residual, UV) / NORM2[:, None]
    across = (residual[..., 1]*UV[:, 0, None] - residual[..., 0]*UV[:, 1, None]) / NORM2[:, None]
    corrected = np.einsum('vnc,vc->vn', frame['delta']-offset, UV) / NORM2[:, None]
    depths = {}
    for name, views in DEPTH_VIEWS.items():
        inverse_m = (corrected[views].mean(axis=0)-C)/A
        depth = np.full_like(inverse_m, np.nan)
        valid = np.isfinite(inverse_m) & (inverse_m > 0)
        depth[valid] = 1000/inverse_m[valid]
        depths[name] = depth
    return dict(field=offset, residual=residual, along=along, across=across, depths=depths)


def metrics(frame, pred, mask, shared_depth_valid):
    n = int(mask.sum())
    out = dict(corners=n, view_corner_pairs=8*n)
    if not n:
        return out
    out.update(along_rms_px=float(np.sqrt(np.mean(pred['along'][:, mask]**2))),
        perpendicular_rms_px=float(np.sqrt(np.mean(pred['across'][:, mask]**2))),
        XY_normalized_rms_px=float(np.sqrt(np.mean(np.sum(pred['residual'][:, mask]**2, axis=-1)/NORM2[:, None]))))
    for name, z in pred['depths'].items():
        valid = np.isfinite(z) & (z > 0)
        common = mask & shared_depth_valid[name]
        good = mask & valid
        out[name] = dict(invalid_depths=int((mask & ~valid).sum()),
            valid_depth_MAE_mm=float(np.mean(np.abs(z[good]-frame['Z'][good]))) if good.any() else None,
            common_valid_corners=int(common.sum()),
            common_valid_depth_MAE_mm=float(np.mean(np.abs(z[common]-frame['Z'][common]))) if common.any() else None,
            common_valid_depth_RMSE_mm=float(np.sqrt(np.mean((z[common]-frame['Z'][common])**2))) if common.any() else None)
    return out


def prepare():
    with np.load(INPUT) as raw:
        keys = raw['keys']
        selected = np.isfinite(raw['corners_source_zero_based']).all(axis=(1, 2, 3))
        canonical = raw['corners_source_zero_based'].copy()
        reflected = raw['source_to_canonical_flip_x'].astype(bool)
        for i in np.flatnonzero(reflected):
            canonical[i, :, :, 0] = 1034-canonical[i, :, :, 0]
            canonical[i] = canonical[i, REVERSE_U]
        assert np.allclose(canonical[:, 4], raw['centers_canonical_zero_based'])
        for i in np.flatnonzero(selected):
            old_delta = raw['corners_source_zero_based'][i, SIDE]-raw['corners_source_zero_based'][i, 4]
            new_delta = canonical[i, SIDE]-canonical[i, 4]
            # Joint x/u reflection preserves the averaged normalized disparity.
            old_d = np.einsum('vnc,vc->vn', old_delta, UV)/NORM2[:, None]
            new_d = np.einsum('vnc,vc->vn', new_delta, UV)/NORM2[:, None]
            assert np.allclose(old_d.mean(0), new_d.mean(0), atol=1e-12)
        frames = []
        for i in np.flatnonzero(selected):
            group = int(str(keys[i]).split('/')[0].removeprefix('checkboard_pose'))
            f = dict(key=str(keys[i]), group=group, source_flip_x=bool(reflected[i]),
                pair='pair12' if group in (1, 2) else 'pair36', center=canonical[i, 4],
                side=canonical[i, SIDE], delta=canonical[i, SIDE]-canonical[i, 4], Z=raw['PnP_Z_mm'][i])
            f['weights'] = basis(f['side'])
            f['q'], f['b'] = statistics(f)
            frames.append(f)
        excluded = keys[~selected].tolist()
    assert len(frames) == 53
    return frames, excluded


def synthetic_check():
    rng = np.random.default_rng(20261113)
    known = rng.normal(0, .08, NPAR)
    known[:8] = [-3.5, 1.2, -3.3, 1.1, 0, 0, 0, 0]
    known = gauge(known, (1, 2))
    frames = []
    for i in range(10):
        side = rng.uniform([2, 2], [1032, 772], (8, 88, 2))
        z = rng.uniform(1300, 3600, 88)
        f = dict(key=f'synthetic/{i}', group=1+i%2, Z=z, side=side, weights=basis(side))
        A, C = known[2*GROUPS.index(f['group']):2*GROUPS.index(f['group'])+2]
        f['delta'] = field_values(known, f['weights']) + UV[:, None] * (A*1000/z+C)[None, :, None]
        f['q'], f['b'] = statistics(f)
        frames.append(f)
    recovered, diag = fit(frames, list(range(10)))
    assert np.max(np.abs(recovered-known)) < 1e-9
    pred = prediction(frames[0], recovered)
    assert np.max(np.abs(pred['residual'])) < 1e-10
    assert np.max(np.abs(pred['depths']['all8']-frames[0]['Z'])) < 1e-6
    shifted = known.copy()
    shifted[1] += .4
    shifted[3] += .4
    shifted[8:] -= np.broadcast_to(.4*UV[:, :, None], (8, 2, NN)).ravel()
    assert np.allclose(prediction(frames[0], shifted)['residual'], pred['residual'], atol=1e-10)
    return dict(status='PASS', known_parameter_max_error=float(np.max(np.abs(recovered-known))),
                gauge_prediction_invariant=True, joint_rank=diag['rank'])


def aggregate(rows, by='pair'):
    result = {}
    for pair in (PAIR_GROUPS if by == 'pair' else GROUPS):
        result[pair] = {}
        for scope in ('all_observed', 'common_spatial_support'):
            result[pair][scope] = {}
            for method in METHODS:
                subset = [r for r in rows if r[by] == pair and r['method'] == method and r['scope'] == scope and r['corners']]
                stats = dict(frames=len(subset), corners=sum(r['corners'] for r in subset),
                    along_frame_mean_rms_px=float(np.mean([r['along_rms_px'] for r in subset])),
                    perpendicular_frame_mean_rms_px=float(np.mean([r['perpendicular_rms_px'] for r in subset])),
                    XY_frame_mean_rms_px=float(np.mean([r['XY_normalized_rms_px'] for r in subset])))
                for view in DEPTH_VIEWS:
                    vals = [r[view]['common_valid_depth_MAE_mm'] for r in subset if r[view]['common_valid_depth_MAE_mm'] is not None]
                    stats[view] = dict(frame_mean_MAE_mm=float(np.mean(vals)) if vals else None,
                        invalid_depths=sum(r[view]['invalid_depths'] for r in subset),
                        common_valid_corners=sum(r[view]['common_valid_corners'] for r in subset),
                        frames_with_valid_depth=len(vals))
                result[pair][scope][method] = stats
    return result


def field_agreement(full):
    """Describe field shape on a fixed pixel grid supported by both full fits."""
    y, x = np.mgrid[4:774:8, 4:1034:8]
    xy = np.c_[x.ravel(), y.ravel()]
    query = dict(center=xy, side=np.broadcast_to(xy, (8, len(xy), 2)))
    valid = query_support(full['pair12'][2], query) & query_support(full['pair36'][2], query)
    weights = basis(query['side'][:, valid])
    delta = field_values(full['pair12'][0], weights)-field_values(full['pair36'][0], weights)
    projected = np.einsum('vnc,vc->vn', delta, UV)/NORM2[:, None]
    shift = float(projected.mean())
    shape_delta = delta-UV[:, None, :]*shift
    return dict(common_grid_points=int(valid.sum()), grid_step_px=8,
        mean_projected_difference_px=shift,
        raw_XY_normalized_rms_px=float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)/NORM2[:, None]))),
        shape_XY_normalized_rms_px=float(np.sqrt(np.mean(np.sum(shape_delta**2, axis=-1)/NORM2[:, None]))),
        meaning='Descriptive full-fit field difference on shared spatial support. Shape removes one common angular constant absorbable by C; not a heldout score.')


def paired_bootstrap(rows):
    rng = np.random.default_rng(20261113)
    result = {}
    for pair in PAIR_GROUPS:
        result[pair] = {}
        for scope in ('all_observed', 'common_spatial_support'):
            data = {m: {r['key']: r for r in rows if r['pair'] == pair and r['method'] == m and r['scope'] == scope and r['corners']} for m in METHODS}
            keys = sorted(set.intersection(*(set(v) for v in data.values())))
            entries = []
            for a, b in [('own_field', 'curve_only'), ('transferred_field', 'curve_only'), ('transferred_field', 'own_field')]:
                delta = np.array([data[a][k]['all8']['common_valid_depth_MAE_mm']-data[b][k]['all8']['common_valid_depth_MAE_mm'] for k in keys])
                sample = rng.integers(0, len(keys), (2000, len(keys)))
                ci = np.percentile(delta[sample].mean(1), [2.5, 97.5])
                entries.append(dict(a=a, b=b, paired_frames=len(keys), mean_MAE_difference_mm=float(delta.mean()),
                    bootstrap_CI95_mm=ci.tolist(), a_better_frames=int((delta < 0).sum())))
            result[pair][scope] = entries
    return result


def export_fit(out, pair, beta, diagnostic, support):
    residual = np.zeros((9, NY, NX, 2))
    residual[SIDE] = beta[8:].reshape(8, 2, NY, NX).transpose(0, 2, 3, 1)
    coefficients = {}
    for g in PAIR_GROUPS[pair]:
        A, C = beta[2*GROUPS.index(g):2*GROUPS.index(g)+2]
        coefficients[str(g)] = dict(A_px_m=float(A), C_px=float(C), zero_disparity_mm=float(-1000*A/C),
            postfield_D_equals_minus_d=dict(a_mm=float(-1000*A), b_mm=0, c=float(-C)))
    hull_offsets = np.r_[0, np.cumsum([len(h) for h in support['hulls']])]
    np.savez_compressed(out/(pair+'_field.npz'), residual_field_xy=residual, correction_field_xy=-residual,
        uv_xy=UV_ALL, node_x=np.linspace(0, 1034, NX), node_y=np.linspace(0, 774, NY),
        image_size_hw=np.array([775, 1035]), full_beta=beta,
        support_hull_equations=np.concatenate(support['hulls']), support_hull_offsets=hull_offsets,
        support_frame_count_yx=support['counts'], groups=np.array(PAIR_GROUPS[pair]))
    dump(out/(pair+'_field.json'), dict(pair=pair, curves=coefficients, diagnostic=diagnostic,
        equation='measured_side_minus_center=uv_xy*(A/Z_m+C)+bilinear_residual_field(measured_side_xy)',
        correction='Add negative residual field to measured side corners; canonical image and angular coordinates',
        nodes_xy=[NX, NY], field_axis_order='view,y_node,x_node,xy', image_size_hw=[775, 1035],
        uv_xy=UV_ALL, node_x=np.linspace(0, 1034, NX), node_y=np.linspace(0, 774, NY),
        gauge='One scalar only: mean over8 side views and12 nodes of dot(F,uv)/norm(uv)^2 equals0',
        source_flip='When source_to_canonical_flip_x=True: x=1034-x and source pages reorder[0,1,6,5,4,3,2,7,8]',
        support_frame_count_yx=support['counts'], view_order_raw_pages_1based=[23,32,39,40,41,42,43,50,59],
        support_hull_equations_per_side_view=support['hulls'],
        support_rule='Hull inequalities A*xy+b<=1e-8 for each matching side view, and at least3 frames in central4x3 spatial cell; do not treat all exported nodes as supported pixels.',
        postfield_D_definition='D=-mean_v dot(delta_xy-F_v,uv_v)/norm(uv_v)^2; use exported group a,b,c only after this field correction.',
        limits='Experimental9 cross views only, fixed prior per-group K/D/PnP; field nodes are not evidence of pixel support. Not a production field_calibration.mat.'))


def plot_results(out, summary, full):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    labels = ('No field', 'Own field', 'Transferred field')
    for ax, pair in zip(axes, PAIR_GROUPS):
        x = np.arange(3)
        for dx, scope, color, label in [(-.18, 'all_observed', '#2563eb', 'All observed'),
                (.18, 'common_spatial_support', '#ea580c', 'Common spatial support')]:
            y = [summary[pair][scope][m]['all8']['frame_mean_MAE_mm'] for m in METHODS]
            ax.bar(x+dx, y, width=.35, color=color, label=label)
            for xx, yy in zip(x+dx, y):
                ax.annotate(f'{yy:.1f}', (xx, yy), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
        ax.set(title=pair+' target; whole-frame LOO', xticks=x, xticklabels=labels, ylabel='PnP-reference depth MAE (mm)')
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Coarse XY field and cross-focus transfer; fixed prior K/D/PnP')
    fig.savefig(out/'holdout_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    gx, gy = np.meshgrid(np.linspace(0, 1034, 150), np.linspace(0, 774, 113))
    xy = np.c_[gx.ravel(), gy.ravel()]
    query = dict(center=xy, side=np.broadcast_to(xy, (8, len(xy), 2)))
    weights = basis(query['side'])
    fields = [field_values(full[p][0], weights) for p in PAIR_GROUPS]
    # Evaluate actual bilinear maps; do not display node values as block fields.
    scalar = [np.mean(np.einsum('vnc,vc->vn', f, UV)/NORM2[:, None], axis=0).reshape(gx.shape) for f in fields]
    for ax, f, name in zip(axes[0], scalar, PAIR_GROUPS):
        limit = max(float(np.max(np.abs(a))) for a in scalar)
        im = ax.imshow(f, origin='upper', extent=[0, 1034, 774, 0], cmap='coolwarm', vmin=-limit, vmax=limit, aspect='auto')
        support = query_support(full[name][2], query).reshape(gx.shape)
        shade = np.zeros(gx.shape+(4,))
        shade[~support] = [.5, .5, .5, .4]
        ax.imshow(shade, origin='upper', extent=[0, 1034, 774, 0], aspect='auto')
        ax.contour(gx, gy, support.astype(float), levels=[.5], colors='black', linestyles='dashed', linewidths=.7)
        ax.set(title=name+' mean projected residual F', xlabel='Canonical x', ylabel='Canonical y')
        fig.colorbar(im, ax=ax, label='px/angular step')
    for ax, pair in zip(axes[1], PAIR_GROUPS):
        counts = full[pair][2]['counts']
        ax.imshow(counts, origin='upper', cmap='YlGnBu', aspect='auto')
        for y, x in np.ndindex(counts.shape):
            ax.text(x, y, str(counts[y,x]), ha='center', va='center')
        ax.set(title=pair+' training frames per spatial cell', xlabel='x block', ylabel='y block')
    fig.suptitle('Bilinear4x3 control nodes; gray outside dashed boundary is unverified')
    fig.savefig(out/'field_and_support.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/calibration/20261113_20250802_coarse_field'))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        checks = synthetic_check()
        frames, excluded = prepare()
        members = {p: [i for i, f in enumerate(frames) if f['pair'] == p] for p in PAIR_GROUPS}
        full = {}
        for pair, indices in members.items():
            beta, diag = fit(frames, indices)
            support = spatial_support(frames, indices)
            full[pair] = (beta, diag, support)
            export_fit(out, pair, beta, diag, support)
            print('FULL', pair, diag['rank'], 'condition', diag['scaled_design_condition'], flush=True)
        rows, diagnostics, stored, supported = [], [], [], []
        for i, frame in enumerate(frames):
            pair = frame['pair']
            other = 'pair36' if pair == 'pair12' else 'pair12'
            train = [j for j in members[pair] if j != i]
            assert frame['key'] not in full[other][1]['train_keys']
            beta0, d0 = fit(frames, train, 'curve')
            beta1, d1 = fit(frames, train)
            beta2, d2 = fit(frames, train, 'transfer', full[other][0])
            own_support = spatial_support(frames, train)
            mask = query_support(own_support, frame) & query_support(full[other][2], frame)
            predictions = [prediction(frame, b) for b in (beta0, beta1, beta2)]
            common_valid = {name: np.logical_and.reduce([np.isfinite(p['depths'][name]) & (p['depths'][name] > 0) for p in predictions]) for name in DEPTH_VIEWS}
            for method, pred in zip(METHODS, predictions):
                for scope, chosen in [('all_observed', np.ones(88, bool)), ('common_spatial_support', mask)]:
                    rows.append(dict(key=frame['key'], pair=pair, group=frame['group'], method=method, scope=scope,
                        **metrics(frame, pred, chosen, common_valid)))
            diagnostics.append(dict(test_key=frame['key'], source_pair=other,
                source_keys=full[other][1]['train_keys'], curve=d0, own=d1, transfer=d2,
                common_support_corners=int(mask.sum()), train_spatial_frame_count_yx=own_support['counts']))
            stored.append(np.stack([beta0, beta1, beta2]))
            supported.append(mask)
            print('LOO', i+1, '/53', frame['key'], 'supported', mask.sum(), flush=True)
        summary = aggregate(rows)
        result = dict(operation='Conditional PnP-reference bilinear XY field and bidirectional frozen-field transfer',
            input=str(INPUT), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
            fixed_reference='Per-corner central PnP Z with prior per-group K/D,40mm nominal squares. K/D/PnP not re-estimated in LOO.',
            model='delta_xy=uv_xy*(A_group/Z_m+C_group)+F_view(x_side,y_side); separate A/C per original pose group; field shared within pair.',
            field_basis='Bilinear4x3 control nodes, each side view independent2D; no regularization or data residual rejection.',
            objective='Sum over same88 corners and8 views of squared XY residual divided by||uv||^2. Equal frame weights.',
            gauge='One scalar equal-view/equal-node average dot(F,uv)/||uv||^2=0; same reference for every pair/fold.',
            primary_depth='all8: mean of normalized projected corrected displacement over all8 side views, then inverse group A/C; pm1/pm2 are controls.',
            spatial_support='For every side view: inside source-full and target-training convex hulls; central4x3 cell has at least3 distinct source and target-training frames. Same corner mask for all methods.',
            inverse_failures='Reported per method over original denominators; paired depth MAE uses the intersection of valid inverse depths across all3 methods.',
            excluded_for_missing_side_views=excluded, included_frames=len(frames), summary=summary,
            paired_frame_bootstrap=paired_bootstrap(rows), synthetic_checks=checks,
            full_models={p: dict(diagnostic=v[1], training_keys=v[1]['train_keys']) for p, v in full.items()},
            per_original_pose_summary=aggregate(rows, 'group'),
            full_field_agreement=field_agreement(full),
            environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                numpy=np.__version__, scipy=scipy.__version__),
            scope_limits='Internal agreement with fixed PnP reference, not absolute depth validation; observed9 cross views only; no evidence for target-right extrapolation.')
        dump(out/'comparison.json', result)
        dump(out/'per_frame_metrics.json', rows)
        dump(out/'fold_diagnostics.json', diagnostics)
        flat = []
        for row in rows:
            flat.append({**{k:v for k,v in row.items() if not isinstance(v, dict)},
                **{v+'_'+k: value for v in DEPTH_VIEWS for k, value in row.get(v, {}).items()}})
        with (out/'per_frame_metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, sorted(set().union(*(r.keys() for r in flat))))
            writer.writeheader()
            writer.writerows(clean(flat))
        np.savez_compressed(out/'heldout_models_and_observations.npz', keys=np.array([f['key'] for f in frames]),
            group=np.array([f['group'] for f in frames]), side_xy=np.stack([f['side'] for f in frames]),
            center_xy=np.stack([f['center'] for f in frames]), delta_xy=np.stack([f['delta'] for f in frames]),
            PnP_Z_mm=np.stack([f['Z'] for f in frames]), fold_beta=np.stack(stored),
            common_spatial_support=np.stack(supported), methods=np.array(METHODS), uv_xy=UV)
        plot_results(out, summary, full)
        print(json.dumps(clean(summary), ensure_ascii=False), flush=True)
        print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
