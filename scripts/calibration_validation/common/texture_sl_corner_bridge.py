"""E37 corner geometry bridge, in native pixels and LF-frame SL Z millimetres.

Canonical forward model:
    side_xy - center_xy = (A / Z_mm + C) * uv_xy + field(side_xy)
where uv_xy = uv_vu[:, ::-1]. Corrected displacement subtracts the field.
The field is [view, xy, grid_y, grid_x], with endpoint/align_corners=True
bilinear interpolation. It is a research parameterization, not a byte-level
reimplementation of production MATLAB/half-pixel field upsampling.

The archived variable's sign is NOT uniform: actual 20241013 pairs store
side-minus-center; 20241111/20241126 store center-minus-side. Packet producers
must prove each mapping from source images, rather than copy a stale script.
Production v2 stores
an offset ADDED to side-minus-center, so its fieldoffset has the opposite sign
to the field defined here. Never import either old coefficient/field blindly.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT, resolve_runtime_path
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr


PROTOCOL = dict(
    observed_delta='side_xy - center_xy, zero-based native pixel XY',
    uv_order='vu; forward displacement multiplies uv_xy=uv_vu[:,::-1]',
    depth='SL-derived Z in the LF frame, mm; archived K/T projection is frozen',
    curve='D=A/Z+C; b fixed to zero',
    field='[view,xy,grid_y,grid_x]; native pixel displacements',
    field_sample_location='observed side-view XY',
    field_interpolation='bilinear endpoint control grid, align_corners=True',
    scalar='independent per-view scalar D field times uv_xy',
    vector='independent per-view native dx/dy field',
    loss='componentwise soft_l1 in native 2D pixels, f_scale=0.3; IRLS',
    gauge='joint-curve annex only: mean projected training field is zero; externally fixed A/C: no gauge transform or zero-mean field constraint',
    split='caller-supplied point mask; never infer frames by dividing by 88',
    extrapolation='minimum-norm fitted grid; support weights reported separately',
)


def load_packet(packet):
    """Accept a mapping or an NPZ path; return validated copied NumPy arrays."""
    if isinstance(packet, (str, Path)):
        with np.load(packet, allow_pickle=False) as src:
            data = {k: src[k].copy() for k in src.files}
    else:
        data = {k: np.asarray(v).copy() for k, v in packet.items()}
    for key in ['center_xy', 'side_xy', 'depth_mm', 'uv_vu', 'valid', 'image_shape_hw']:
        if key not in data:
            raise ValueError(f'Missing packet field: {key}')
    center = np.asarray(data['center_xy'], float)
    side = np.asarray(data['side_xy'], float)
    depth = np.asarray(data['depth_mm'], float).reshape(-1)
    uv = np.asarray(data['uv_vu'], float)
    valid = np.asarray(data['valid'], bool)
    if center.shape != (len(depth), 2) or side.shape != (len(uv), len(depth), 2):
        raise ValueError(f'Coordinate shape mismatch: center={center.shape}, side={side.shape}, uv={uv.shape}, Z={depth.shape}')
    if uv.ndim != 2 or uv.shape[1] != 2 or valid.shape != side.shape[:2]:
        raise ValueError('uv_vu must be Vx2 and valid must be VxP')
    image_hw = np.asarray(data['image_shape_hw'], int).reshape(-1)
    if image_hw.shape != (2,) or np.any(image_hw < 2):
        raise ValueError('image_shape_hw must contain authoritative native H,W, both >=2')
    data.update(center_xy=center, side_xy=side, depth_mm=depth,
                uv_vu=uv, valid=valid, image_shape_hw=image_hw)
    if 'corner_frame_index' in data:
        ids = np.asarray(data['corner_frame_index']).reshape(-1)
        if len(ids) != len(depth):
            raise ValueError('corner_frame_index must have exactly P elements')
        data['corner_frame_index'] = ids
    return data


def _point_mask(mask, n):
    if mask is None:
        return np.ones(n, bool)
    mask = np.asarray(mask, bool)
    if mask.shape != (n,):
        raise ValueError(f'Point mask must be ({n},), received {mask.shape}')
    return mask


def _bilinear_basis(xy, image_shape_hw, grid_hw):
    """Return four node IDs/weights and in-image mask, with endpoint mapping."""
    ny, nx = (int(x) for x in grid_hw)
    h, w = (int(x) for x in image_shape_hw)
    if ny < 2 or nx < 2:
        raise ValueError('Control grid must be at least 2x2')
    xy = np.asarray(xy, float)
    inside = np.isfinite(xy).all(-1) & (xy[..., 0] >= 0) & (xy[..., 0] <= w-1) & \
        (xy[..., 1] >= 0) & (xy[..., 1] <= h-1)
    clean = np.where(np.isfinite(xy), xy, 0.)
    gx = np.clip(clean[..., 0]/(w-1)*(nx-1), 0, nx-1)
    gy = np.clip(clean[..., 1]/(h-1)*(ny-1), 0, ny-1)
    ix = np.minimum(np.floor(gx).astype(int), nx-2)
    iy = np.minimum(np.floor(gy).astype(int), ny-2)
    fx, fy = gx-ix, gy-iy
    ids = np.stack([iy*nx+ix, iy*nx+ix+1, (iy+1)*nx+ix, (iy+1)*nx+ix+1], -1)
    weights = np.stack([(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy], -1)
    return ids, weights, inside


def sample_field(field, side_xy, image_shape_hw):
    """Sample [V,2,ny,nx] at [V,P,2]; outside-image results are NaN."""
    field = np.asarray(field, float)
    xy = np.asarray(side_xy, float)
    if field.ndim != 4 or field.shape[1] != 2 or xy.ndim != 3 or xy.shape[0] != field.shape[0] or xy.shape[2] != 2:
        raise ValueError('Expected field Vx2xnyxnx and side_xy VxPx2')
    ids, weights, inside = _bilinear_basis(xy, image_shape_hw, field.shape[-2:])
    flat = field.reshape(field.shape[0], 2, -1)
    result = np.zeros_like(xy, dtype=float)
    for v in range(len(field)):
        for c in range(2):
            result[v, :, c] = np.sum(flat[v, c][ids[v]]*weights[v], axis=-1)
    result[~inside] = np.nan
    return result


def _valid_pairs(packet, point_mask):
    h, w = packet['image_shape_hw']
    c, s, z = packet['center_xy'], packet['side_xy'], packet['depth_mm']
    center_inside = np.isfinite(c).all(1) & (c[:, 0] >= 0) & (c[:, 0] <= w-1) & (c[:, 1] >= 0) & (c[:, 1] <= h-1)
    side_inside = np.isfinite(s).all(2) & (s[:, :, 0] >= 0) & (s[:, :, 0] <= w-1) & (s[:, :, 1] >= 0) & (s[:, :, 1] <= h-1)
    noncenter = np.isfinite(packet['uv_vu']).all(1) & (np.sum(packet['uv_vu']**2, axis=1) > 0)
    return packet['valid'] & side_inside & center_inside[None] & noncenter[:, None] & \
        (np.isfinite(z) & (z > 0) & point_mask)[None]


def _robust_linear(design, target, scale=.3, max_irls=15):
    design = design.tocsr()
    weights = np.ones(len(target))
    previous = None
    solver = None
    for iteration in range(max_irls):
        weighted = design.multiply(weights[:, None]).tocsr()
        solver = lsmr(weighted, target*weights, atol=1e-11, btol=1e-11,
                      conlim=1e12, maxiter=max(300, min(5000, design.shape[1]*8)))
        theta = solver[0]
        residual = design@theta-target
        updated = (1+(residual/scale)**2)**(-.25)
        if previous is not None and np.max(np.abs(design@(theta-previous))) < 1e-8:
            break
        weights, previous = updated, theta
    return theta, dict(irls_iterations=iteration+1, lsmr_istop=int(solver[1]),
        lsmr_iterations=int(solver[2]), lsmr_condition_estimate=float(solver[6]),
        rms_component_px=float(np.sqrt(np.mean(residual**2))),
        mae_component_px=float(np.mean(abs(residual))))


def fit_global_curve(packet, train_mask):
    """Fit the no-field global A/C once for a shared fixed-curve comparison."""
    data=load_packet(packet)
    selected=_point_mask(train_mask,len(data['depth_mm']))
    pair_valid=_valid_pairs(data,selected)
    vi,pi=np.nonzero(pair_valid)
    if len(vi)<20 or np.ptp(1000/data['depth_mm'][pi])<1e-8:
        raise ValueError('Insufficient valid training pairs or inverse-depth span')
    uv=data['uv_vu'][:,::-1][vi]
    r=np.arange(2*len(vi))
    vals=np.r_[(uv*(1000/data['depth_mm'][pi])[:,None]).reshape(-1),uv.reshape(-1)]
    design=sparse.coo_matrix((vals,(np.r_[r,r],np.r_[np.zeros(len(r),int),np.ones(len(r),int)])),shape=(len(r),2)).tocsr()
    target=(data['side_xy']-data['center_xy'][None])[vi,pi].reshape(-1)
    theta,diagnostics=_robust_linear(design,target)
    return dict(A=float(theta[0]*1000),C=float(theta[1]),b=0.,
                train_point_mask=selected,train_pair_count=len(vi),fit_diagnostics=diagnostics)


def fit_corner_calibration(packet, train_mask, grid_hw=(3, 4), field_mode='scalar', fixed_curve=None):
    """Fit only the caller's training points; return canonical A/C and field.

    Scalar mode has one scalar grid per view multiplied by that view's uv_xy.
    Vector mode has independent dx/dy grids. Their shared constant/C gauge is
    fixed AFTER joint fitting by a prediction-preserving transformation. With
    fixed_curve=(A,C), only fields are fitted and no gauge transformation moves
    the externally fixed curve. Rank diagnostics retain sampling degeneracy.
    """
    data = load_packet(packet)
    if field_mode not in ('scalar', 'vector'):
        raise ValueError('field_mode must be scalar or vector')
    ny, nx = (int(x) for x in grid_hw)
    nviews, npoints = data['side_xy'].shape[:2]
    selected = _point_mask(train_mask, npoints)
    pair_valid = _valid_pairs(data, selected)
    vi, pi = np.nonzero(pair_valid)
    if len(vi) < 20 or (fixed_curve is None and np.ptp(1000/data['depth_mm'][pi]) < 1e-8):
        raise ValueError('Insufficient valid training pairs or inverse-depth span')
    active = np.flatnonzero(pair_valid.any(1))
    local = np.full(nviews, -1, int)
    local[active] = np.arange(len(active))
    uvxy = data['uv_vu'][:, ::-1]
    obs = data['side_xy']-data['center_xy'][None]
    ids, basis, _ = _bilinear_basis(data['side_xy'][vi, pi], data['image_shape_hw'], (ny, nx))
    ngrid = ny*nx
    components = 1 if field_mode == 'scalar' else 2
    nparameters = 2+len(active)*components*ngrid
    rows, cols, vals = [], [], []
    for c in range(2):
        r = 2*np.arange(len(vi))+c
        rows += [r, r]
        cols += [np.zeros(len(vi), int), np.ones(len(vi), int)]
        vals += [uvxy[vi, c]*(1000/data['depth_mm'][pi]), uvxy[vi, c]]
        for k in range(4):
            rows.append(r)
            block = local[vi] if field_mode == 'scalar' else local[vi]*2+c
            cols.append(2+block*ngrid+ids[:, k])
            vals.append(basis[:, k]*(uvxy[vi, c] if field_mode == 'scalar' else 1.))
    design = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(len(vi)*2, nparameters)).tocsr()
    design.eliminate_zeros()
    target = obs[vi, pi].reshape(-1)
    if fixed_curve is None:
        raw, raw_diagnostics = _robust_linear(design[:, :2], target)
        theta, fit_diagnostics = _robust_linear(design, target)
        rank_design=design
        gauge_rule=PROTOCOL['gauge']
    else:
        if isinstance(fixed_curve,dict):
            fixed_curve=(fixed_curve['A'],fixed_curve['C'])
        curve=np.asarray(fixed_curve,float)
        if curve.shape!=(2,) or not np.isfinite(curve).all():
            raise ValueError('fixed_curve must contain finite (A,C)')
        raw=np.array([curve[0]/1000,curve[1]])
        target_field=target-design[:,:2]@raw
        field_theta,fit_diagnostics=_robust_linear(design[:,2:],target_field)
        theta=np.r_[raw,field_theta]
        raw_diagnostics=dict(curve_fixed=True,rms_component_px=float(np.sqrt(np.mean(target_field**2))),mae_component_px=float(np.mean(abs(target_field))))
        rank_design=design[:,2:]
        gauge_rule='external A/C fixed; no zero-mean constraint or transformation of the field'
    field = np.zeros((nviews, 2, ny, nx))
    if field_mode == 'scalar':
        scalar = theta[2:].reshape(len(active), ny, nx)
        field[active] = scalar[:, None]*uvxy[active, :, None, None]
    else:
        field[active] = theta[2:].reshape(len(active), 2, ny, nx)
    sampled_before = sample_field(field, data['side_xy'], data['image_shape_hw'])
    projected = np.sum(sampled_before[vi, pi]*uvxy[vi], axis=1)/np.sum(uvxy[vi]**2, axis=1)
    projected_training_mean=float(np.mean(projected))
    gauge_shift = projected_training_mean if fixed_curve is None else 0.
    C = float(theta[1]+gauge_shift)
    field -= gauge_shift*uvxy[:, :, None, None]
    sampled_after = sample_field(field, data['side_xy'], data['image_shape_hw'])
    before = theta[1]*uvxy[vi]+sampled_before[vi, pi]
    after = C*uvxy[vi]+sampled_after[vi, pi]
    support = np.zeros((nviews, ny*nx))
    for k in range(4):
        np.add.at(support, (vi, ids[:, k]), basis[:, k])
    gram = (rank_design.T@rank_design).toarray()
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.)
    cutoff = eigenvalues[-1]*1e-10
    positive = eigenvalues[eigenvalues > cutoff]
    expected_gauge=1 if fixed_curve is None else 0
    fit_diagnostics.update(data_design_parameters=rank_design.shape[1],
        data_design_numerical_rank=int(len(positive)),
        expected_constant_C_gauge_dimension=expected_gauge,
        additional_numerical_null_dimensions=max(0, rank_design.shape[1]-len(positive)-expected_gauge),
        rank_relative_eigenvalue_cutoff=1e-10,
        nonzero_singular_condition=float(np.sqrt(positive[-1]/positive[0])) if len(positive) else None,
        gauge_prediction_max_difference_px=float(np.max(abs(before-after))))
    binding = str(np.asarray(data.get('frame_binding_status', 'unbound')).item())
    return dict(A=float(theta[0]*1000), C=C, b=0., field=field,
        raw_A=float(raw[0]*1000), raw_C=float(raw[1]),
        grid_hw=np.array([ny, nx]), image_shape_hw=data['image_shape_hw'],
        uv_vu=data['uv_vu'], field_mode=field_mode,
        train_point_mask=selected, train_pair_mask=pair_valid,
        train_point_count=int(selected.sum()), train_valid_point_count=int(pair_valid.any(0).sum()),
        train_pair_count=int(pair_valid.sum()), active_training_views=active,
        field_node_support_weight=support.reshape(nviews, ny, nx),
        gauge_removed_projected_mean_px_per_step=gauge_shift,
        field_projected_training_mean_px_per_step=projected_training_mean-gauge_shift,
        curve_fixed=fixed_curve is not None,gauge_rule=gauge_rule,
        fit_diagnostics=fit_diagnostics, raw_fit_diagnostics=raw_diagnostics,
        frame_binding_status=binding, protocol=dict(PROTOCOL,gauge=gauge_rule))


def evaluate_corner_calibration(packet, calibration, test_mask=None):
    """Return both pointwise and per-frame SL-depth/2D metrics, retaining coverage."""
    data = load_packet(packet)
    nviews, npoints = data['side_xy'].shape[:2]
    selected = _point_mask(test_mask, npoints)
    if not np.array_equal(data['uv_vu'], calibration['uv_vu']):
        raise ValueError('Calibration and evaluation angular offsets differ')
    if not np.array_equal(data['image_shape_hw'], calibration['image_shape_hw']):
        raise ValueError('Calibration and evaluation native dimensions differ')
    valid = _valid_pairs(data, selected)
    uvxy = data['uv_vu'][:, ::-1]
    l2 = np.sum(uvxy**2, 1)
    observed = data['side_xy']-data['center_xy'][None]
    sampled = sample_field(calibration['field'], data['side_xy'], data['image_shape_hw'])
    states = {}
    for state, delta, A, C in [('raw', observed, calibration['raw_A'], calibration['raw_C']),
                              ('field', observed-sampled, calibration['A'], calibration['C'])]:
        D = np.full((nviews, npoints), np.nan)
        noncenter = l2 > 0
        D[noncenter] = np.sum(delta[noncenter]*uvxy[noncenter, None], axis=-1)/l2[noncenter, None]
        D[~valid] = np.nan
        counts = np.isfinite(D).sum(0)
        mean_D = np.divide(np.nansum(D, axis=0), counts,
                           out=np.full(npoints, np.nan), where=counts > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = A/(mean_D-C)
        z[~np.isfinite(z)|(z <= 0)] = np.nan
        with np.errstate(divide='ignore', invalid='ignore'):
            expected = (A/data['depth_mm']+C)[None, :, None]*uvxy[:, None]
        residual = delta-expected
        residual[~valid] = np.nan
        states[state] = dict(D_per_view=D, D_mean=mean_D, n_views=counts,
                             predicted_depth_mm=z, residual_xy_px=residual)
    reference_ok = selected & np.isfinite(data['depth_mm']) & (data['depth_mm'] > 0)
    common = reference_ok & np.isfinite(states['raw']['predicted_depth_mm']) & np.isfinite(states['field']['predicted_depth_mm'])
    if 'corner_frame_index' in data:
        frame_ids = data['corner_frame_index']
        frame_label = 'packet_supplied_frame_index'
    else:
        frame_ids = np.full(npoints, -1)
        frame_label = 'unbound_all_points_not_a_frame_holdout'
    per_frame = []
    for frame in np.unique(frame_ids[selected]):
        frame_mask = selected & (frame_ids == frame)
        for state, values in states.items():
            domain = frame_mask & reference_ok & np.isfinite(values['predicted_depth_mm'])
            shared = frame_mask & common
            err = values['predicted_depth_mm']-data['depth_mm']
            pair = valid & frame_mask[None]
            xyerr = values['residual_xy_px'][pair]
            norm = np.linalg.norm(xyerr, axis=1)
            per_frame.append(dict(frame_index=int(frame) if np.issubdtype(frame_ids.dtype, np.integer) else str(frame),
                state=state, n_requested_points=int(frame_mask.sum()), n_reference=int((frame_mask & reference_ok).sum()),
                n_input_pairs=int(pair.sum()), n_points_with_observations=int((frame_mask & valid.any(0)).sum()),
                n_valid_inverse=int(domain.sum()), n_common=int(shared.sum()),
                n_invalid_inverse=int((frame_mask & reference_ok & valid.any(0) & ~np.isfinite(values['predicted_depth_mm'])).sum()),
                n_missing_disparity=int((frame_mask & reference_ok & ~valid.any(0)).sum()),
                state_mae_mm=float(np.mean(abs(err[domain]))) if domain.any() else None,
                common_mae_mm=float(np.mean(abs(err[shared]))) if shared.any() else None,
                common_bias_mm=float(np.mean(err[shared])) if shared.any() else None,
                state_p95_abs_mm=float(np.percentile(abs(err[domain]), 95)) if domain.any() else None,
                state_max_abs_mm=float(np.max(abs(err[domain]))) if domain.any() else None,
                residual_component_rms_px=float(np.sqrt(np.mean(xyerr**2))) if len(xyerr) else None,
                residual_norm_mean_px=float(np.mean(norm)) if len(norm) else None,
                residual_norm_median_px=float(np.median(norm)) if len(norm) else None))
    return dict(states=states, common_point_mask=common, valid_pair_mask=valid,
        reference_depth_mm=data['depth_mm'], center_xy=data['center_xy'], side_xy=data['side_xy'],
        sampled_field_xy_px=sampled, corner_frame_index=frame_ids,
        per_frame=per_frame, frame_index_semantics=frame_label,
        frame_binding_status=calibration['frame_binding_status'],
        n_requested_points=int(selected.sum()), n_reference=int(reference_ok.sum()),
        n_valid_pairs=int(valid.sum()), n_common_points=int(common.sum()),
        limits=['Reference uses archived frozen K/T; this isolates A/C/field fitting, not full reference-chain cross-validation.',
                'Frame grouping is packet-supplied; no 88-corner inference or source-identity fabrication.',
                'Jointly fitted C/field constants are gauge coupled; a fixed external curve anchors that choice conditionally, not as an independent physical zero.'])


def _json_default(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item() if isinstance(value, np.generic) else str(value)


def audit_legacy_numeric(manifest_path, out):
    """Prove numeric packet/MAT correspondence; physical signs have image anchors."""
    from scipy.io import loadmat
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    results=[]
    for ds in manifest['datasets']:
        specification=ds['corner_packet']
        path=resolve_runtime_path(specification['path'] if isinstance(specification,dict) else specification)
        if not path.exists():
            continue
        p=load_packet(path)
        m=loadmat(ds['old_assets']['disp_depth_pairs.mat'])
        ci=p['corner_index'].astype(int);fi=p['corner_frame_index'].astype(int)
        center=m['refpoints'][ci,:,fi]-1
        stored=np.stack([m['disparitys'][v][ci,:,fi] for v in range(len(p['uv_vu']))])
        observed=p['side_xy']-p['center_xy'][None]
        errors={sign:float(np.nanmax(abs(observed-sign*stored))) for sign in [-1,1]}
        chosen=min(errors,key=errors.get)
        assert errors[chosen]<1e-9,(ds['dataset'],errors)
        uv=p['uv_vu'][:,::-1];non=np.sum(uv**2,1)>0
        D=np.sum(observed[non]*uv[non,None],axis=-1)/np.sum(uv[non]**2,1)[:,None]
        a,b,c=p['initial_a_b_c_legacy']
        prediction=a/(p['depth_mm']+b)+c
        result=dict(dataset=ds['dataset'],stored_disparity_to_side_sign=chosen,
            packet_vs_mat_center_max_px=float(np.nanmax(abs(center-p['center_xy']))),
            packet_delta_roundtrip_max_px=errors[chosen],
            initial_pair_a_b_c=p['initial_a_b_c_legacy'],
            pair_curve_same_sign_forward_mae_px=float(np.nanmean(abs(D-prediction[None]))),
            pair_curve_opposite_sign_forward_mae_px=float(np.nanmean(abs(D+prediction[None]))),
            saved_P_row3_vs_T_row3_max=float(np.max(abs(p['saved_P'][2]-p['saved_T'][2]))),
            sign_evidence='Packet roundtrip plus independently checked native image positions; numerical curve agreement alone does not identify image displacement sign.')
        if 'coef.mat' in ds['old_assets']:
            coef=loadmat(ds['old_assets']['coef.mat'])
            result['old_post_shiftmap_coef_a_b_c']=[float(coef[k].squeeze()) for k in ['a','b','c']]
        results.append(result)
    (out/'legacy_numeric_sign_audit.json').write_text(json.dumps(results,indent=2,default=_json_default),encoding='utf-8')
    return results


def run_corner_manifest(manifest_path,out,datasets=None):
    """Export independent five-fold corner baselines; K/T reference stays frozen."""
    import pandas as pd
    from scipy.stats import wilcoxon
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    out.mkdir(parents=True,exist_ok=True)
    metrics,fit_rows,coverage=[],[],[]
    for ds in manifest['datasets']:
        name=ds['dataset']
        if datasets and name not in datasets:
            continue
        specification=ds['corner_packet']
        path=resolve_runtime_path(specification['path'] if isinstance(specification,dict) else specification)
        if not path.exists():
            coverage.append(dict(dataset=name,status='missing_packet',path=str(path)))
            continue
        p=load_packet(path)
        npoints=len(p['depth_mm'])
        binding=str(np.asarray(p.get('frame_binding_status','unbound')).item())
        verified='source_file_verified' in binding
        frame_keys=np.asarray(p.get('frame_keys',[])).astype(str)
        frame_ids=np.asarray(p.get('corner_frame_index',np.full(npoints,-1)),int)
        if verified:
            if not len(frame_keys) or len(set(frame_keys))!=len(frame_keys) or np.min(frame_ids)<0 or np.max(frame_ids)>=len(frame_keys):
                raise ValueError(f'{name}: invalid supplied frame binding')
            order=np.argsort(frame_keys,kind='stable')
            fold_by_frame=np.full(len(frame_keys),-1,int)
            fold_by_frame[order]=np.arange(len(order))%5
            splits=[(fold,fold_by_frame[frame_ids]!=fold,fold_by_frame[frame_ids]==fold) for fold in range(5)]
            scheme='source_frame_sorted_lexicographic_index_mod5; archived K/T fixed'
        else:
            splits=[(-1,np.ones(npoints,bool),np.ones(npoints,bool))]
            scheme='conditional_all_corners_anchor; no asserted corner holdout'
        for fold,train,test in splits:
            curve=fit_global_curve(p,train)
            folder=out/name/f'fold_{fold}'
            folder.mkdir(parents=True,exist_ok=True)
            for regime in ['fixed_curve','joint_curve_annex']:
                fits={mode:fit_corner_calibration(p,train,field_mode=mode,
                        fixed_curve=(curve['A'],curve['C']) if regime=='fixed_curve' else None)
                      for mode in ['scalar','vector']}
                for split,mask in [('train',train),('test',test)]:
                    evaluations={mode:evaluate_corner_calibration(p,fit,mask) for mode,fit in fits.items()}
                    shared=evaluations['scalar']['common_point_mask']&evaluations['vector']['common_point_mask']
                    for mode,e in evaluations.items():
                        for row in e['per_frame']:
                            fid=row['frame_index']
                            row_mask=mask&(frame_ids==fid)&shared
                            z=e['states'][row['state']]['predicted_depth_mm']
                            err=z-p['depth_mm']
                            row.update(dataset=name,fold=fold,split=split,regime=regime,field_mode=mode,
                                frame_key=str(frame_keys[fid]) if verified else 'unbound',
                                common_four_state_points=int(row_mask.sum()),
                                common_four_state_mae_mm=float(np.mean(abs(err[row_mask]))) if row_mask.any() else None,
                                common_four_state_bias_mm=float(np.mean(err[row_mask])) if row_mask.any() else None)
                            metrics.append(row)
                        if split=='test':
                            chosen=np.flatnonzero(mask)
                            np.savez_compressed(folder/f'{regime}_{mode}_test_positions.npz',
                                point_index=chosen,center_xy=p['center_xy'][chosen],side_xy=p['side_xy'][:,chosen],
                                reference_depth_mm=p['depth_mm'][chosen],corner_frame_index=frame_ids[chosen],
                                valid_pair_mask=e['valid_pair_mask'][:,chosen],common_point_mask=e['common_point_mask'][chosen],
                                common_four_state_mask=shared[chosen],predicted_depth_raw_mm=e['states']['raw']['predicted_depth_mm'][chosen],
                                predicted_depth_field_mm=e['states']['field']['predicted_depth_mm'][chosen],
                                residual_raw_xy_px=e['states']['raw']['residual_xy_px'][:,chosen],
                                residual_field_xy_px=e['states']['field']['residual_xy_px'][:,chosen])
                for mode,fit in fits.items():
                    calibration_path=folder/f'{regime}_{mode}_calibration.npz'
                    arrays={k:fit[k] for k in ['A','C','b','raw_A','raw_C','field','uv_vu','grid_hw','image_shape_hw',
                        'train_point_mask','train_pair_mask','active_training_views','field_node_support_weight']}
                    arrays['diagnostics_json']=np.array(json.dumps(fit['fit_diagnostics'],default=_json_default))
                    arrays['gauge_rule']=np.array(fit['gauge_rule'])
                    np.savez_compressed(calibration_path,**arrays)
                    fit_rows.append(dict(dataset=name,fold=fold,regime=regime,field_mode=mode,
                        A=fit['A'],C=fit['C'],b=fit['b'],raw_A=fit['raw_A'],raw_C=fit['raw_C'],
                        calibration_npz=str(calibration_path),train_pairs=fit['train_pair_count'],
                        train_frame_keys=frame_keys[np.unique(frame_ids[train])].tolist() if verified else [],
                        test_frame_keys=frame_keys[np.unique(frame_ids[test])].tolist() if verified else [],
                        gauge_rule=fit['gauge_rule'],fit_diagnostics=fit['fit_diagnostics']))
            print('corner baseline',name,'fold',fold,flush=True)
        coverage.append(dict(dataset=name,status='completed',requested_points=npoints,
            supplied_frames=len(frame_keys),frame_binding_status=binding,scheme=scheme,folds=len(splits)))
    df=pd.DataFrame(metrics)
    df.to_csv(out/'per_frame.csv',index=False)
    results=[]
    for (name,regime,mode),group in df[df.split=='test'].groupby(['dataset','regime','field_mode']) if len(df) else []:
        pivot=group.pivot(index=['fold','frame_index'],columns='state',values='common_four_state_mae_mm').dropna()
        delta=pivot.field-pivot.raw
        field=group[group.state=='field']
        results.append(dict(dataset=name,regime=regime,field_mode=mode,n_frames=len(pivot),
            raw_mae_mm=float(pivot.raw.mean()) if len(pivot) else None,
            field_mae_mm=float(pivot.field.mean()) if len(pivot) else None,
            frame_mean_delta_mm=float(delta.mean()) if len(pivot) else None,
            wins=int((delta<0).sum()),p=float(wilcoxon(delta).pvalue) if len(pivot) and np.any(delta) else 1.,
            common_points=int(field.common_four_state_points.sum()),reference_points=int(field.n_reference.sum()),
            field_residual_component_rms_frame_mean_px=float(field.residual_component_rms_px.mean())))
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    summary=dict(protocol=PROTOCOL,reference='Archived K/T held fixed, independent sorted native corner-source frames modulo5; texture sources have separate independent folds.',
        datasets=coverage,fits=fit_rows,results=results,
        limits=['This is corner A/C/field holdout conditional on historical frozen K/T and SL reference.',
            'The raw curve is shared and fixed in the main scalar/vector comparison; joint A/C+field is an annex.',
            'Field/C constant is not an independently identified physical parameter; joint gauge is only a representative.',
            'Historical MAT disparity signs differ by dataset; packet conversion is verified from native images.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=_json_default),encoding='utf-8')
    return summary


def synthetic_checks(out):
    """Known native XY/uv displacement, field gauge, units, train-only invariants."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    h, w = 407, 609
    uv = np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]], float)
    n = 1200
    center = rng.uniform([30,30], [w-31,h-31], (n,2))
    z = rng.uniform(700,2200,n)
    A, C = -3600., 2.2
    scalar = np.zeros((len(uv), 3, 4))
    yy, xx = np.meshgrid(np.linspace(-1,1,3), np.linspace(-1,1,4), indexing='ij')
    for v in range(len(uv)):
        scalar[v] = .08*xx-.04*yy+.01*(v-3)
    true_field = scalar[:,None]*uv[:,::-1,None,None]
    # Generate side positions satisfying field evaluated at the OBSERVED side.
    side = center[None]+(A/z+C)[None,:,None]*uv[:,None,::-1]
    for _ in range(12):
        side = center[None]+(A/z+C)[None,:,None]*uv[:,None,::-1]+sample_field(true_field,side,[h,w])
    packet = dict(center_xy=center, side_xy=side, depth_mm=z, uv_vu=uv,
        valid=np.ones((len(uv),n),bool), image_shape_hw=np.array([h,w]),
        corner_frame_index=np.arange(n)%12, frame_binding_status='synthetic_known')
    train = np.arange(n)%5 != 0
    results = {}
    for mode in ['scalar','vector']:
        fit = fit_corner_calibration(packet,train,field_mode=mode)
        evaluated = evaluate_corner_calibration(packet,fit,~train)
        test = evaluated['common_point_mask']
        dz = evaluated['states']['field']['predicted_depth_mm'][test]-z[test]
        results[mode] = dict(A=fit['A'], C=fit['C'], max_test_depth_error_mm=float(np.max(abs(dz))),
            max_test_residual_xy_px=float(np.nanmax(abs(evaluated['states']['field']['residual_xy_px']))),
            gauge_prediction_max_difference_px=fit['fit_diagnostics']['gauge_prediction_max_difference_px'],
            numerical_rank=fit['fit_diagnostics']['data_design_numerical_rank'],
            n_parameters=fit['fit_diagnostics']['data_design_parameters'])
        assert abs(fit['A']-A) < .05 and np.max(abs(dz)) < .05, results
        altered = {k: np.asarray(v).copy() for k,v in packet.items()}
        altered['depth_mm'][~train] *= 9
        altered['side_xy'][:,~train] += 11
        fit2 = fit_corner_calibration(altered,train,field_mode=mode)
        assert np.array_equal(fit['field'],fit2['field']) and fit['A'] == fit2['A'] and fit['C'] == fit2['C']
        results[mode]['heldout_mutation_training_change'] = 0.
        fixed=fit_corner_calibration(packet,train,field_mode=mode,fixed_curve=(A,C))
        fixed_eval=evaluate_corner_calibration(packet,fixed,~train)
        fixed_ok=fixed_eval['common_point_mask']
        fixed_error=fixed_eval['states']['field']['predicted_depth_mm'][fixed_ok]-z[fixed_ok]
        assert fixed['A']==A and fixed['C']==C and np.max(abs(fixed_error))<.05
        results[mode]['fixed_curve_max_test_depth_error_mm']=float(np.max(abs(fixed_error)))
        results[mode]['fixed_curve_unchanged']=True
    uvxy=uv[:,::-1]
    perp=np.c_[-uvxy[:,1],uvxy[:,0]]/np.linalg.norm(uvxy,axis=1)[:,None]
    vector_field=true_field+perp[:,:,None,None]*(.07*xx+.05*yy+.02)[None,None]
    vector_side=center[None]+(A/z+C)[None,:,None]*uvxy[:,None]
    for _ in range(12):
        vector_side=center[None]+(A/z+C)[None,:,None]*uvxy[:,None]+sample_field(vector_field,vector_side,[h,w])
    vector_packet=dict(packet,side_xy=vector_side)
    vector_results={}
    for mode in ['scalar','vector']:
        f=fit_corner_calibration(vector_packet,train,field_mode=mode,fixed_curve=(A,C))
        e=evaluate_corner_calibration(vector_packet,f,~train)
        residual=e['states']['field']['residual_xy_px']
        vector_results[mode]=float(np.sqrt(np.nanmean(residual**2)))
    assert vector_results['vector']<1e-7 and vector_results['scalar']>.001
    results['known_orthogonal_field_test_residual_rms_px']=vector_results
    scaled_packet=dict(packet,depth_mm=z*1000)
    scaled=fit_corner_calibration(scaled_packet,train,field_mode='vector',fixed_curve=(A*1000,C))
    original=fit_corner_calibration(packet,train,field_mode='vector',fixed_curve=(A,C))
    results['depth_unit_rescale_field_max_difference_px']=float(np.max(abs(scaled['field']-original['field'])))
    assert results['depth_unit_rescale_field_max_difference_px']<1e-8
    constant = np.zeros((1,2,3,4));constant[:,0]=.25;constant[:,1]=-.4
    corners = np.array([[[0,0],[w-1,0],[0,h-1],[w-1,h-1],[(w-1)/2,(h-1)/2]]],float)
    sampled = sample_field(constant,corners,[h,w])
    assert np.allclose(sampled, [.25,-.4], atol=1e-14)
    results['endpoint_constant_field_max_error_px']=float(np.max(abs(sampled-np.array([.25,-.4]))))
    gradient=constant.copy()
    gradient[0,0]=np.linspace(0,(w-1)*.001,4)[None,:]
    gradient[0,1]=np.linspace(0,(h-1)*-.002,3)[:,None]
    expected=corners*np.array([.001,-.002])
    results['endpoint_linear_field_max_error_px']=float(np.max(abs(sample_field(gradient,corners,[h,w])-expected)))
    assert results['endpoint_linear_field_max_error_px']<1e-13
    (out/'synthetic_checks.json').write_text(json.dumps(results,indent=2,default=_json_default),encoding='utf-8')
    return results


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--datasets',nargs='*')
    ap.add_argument('--out',type=Path,default=RUNS_ROOT / 'calibration/20261009_texture_sl_e37/corner')
    args=ap.parse_args()
    if args.self_test:
        print(json.dumps(synthetic_checks(args.out),indent=2,default=_json_default))
    elif args.manifest:
        audit_legacy_numeric(args.manifest,args.out)
        result=run_corner_manifest(args.manifest,args.out,args.datasets)
        print(json.dumps(result['results'],indent=2,default=_json_default))
    else:
        ap.error('Import the functions, use --self-test, or use --manifest for corner baselines.')


if __name__=='__main__':
    main()
