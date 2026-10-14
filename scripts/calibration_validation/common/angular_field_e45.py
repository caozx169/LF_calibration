"""E45 angularly coupled endpoint fields on frozen historical observations.

The public fit_angular_field accepts the ordinary corner bridge packet, not a
specific observer. Actual encoded E41/E43 and archived MAT observers must be
reported separately by callers. All coordinates are native zero-based XY.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from algorithms.robust_linear import fast_robust_linear
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
import scripts.calibration_validation.common.mla_refine_eval_e40 as e40
import scripts.calibration_validation.common.mla_geometry_holdouts_e43 as e43
from scripts.calibration_validation.common.flatfield_scene_e39 import dump,write_csv

ROOT=RUNS_ROOT / 'calibration/20261011_angular_field_e45/geometry'
MODES=('curve','angular_linear','angular_quadratic','independent_xy')
ANGULAR_MODES=('angular_linear','angular_quadratic')
PROTOCOLS=('index5','depth3')
GRID=(3,4)
METRICS=('mae_mm','bias_mm','forward_component_rms_native_px',
    'forward_component_rms_px_per_step','transverse_rms_px_per_step','median_view_MAD_px_per_step')


def angular_features(uv_vu,mode):
    uv=np.asarray(uv_vu,float)
    if uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all():raise ValueError('uv_vu must be finite Vx2')
    ux,uy=uv[:,1],uv[:,0]
    if mode=='angular_linear':return np.stack([ux,uy],1),('ux','uy')
    if mode=='angular_quadratic':return np.stack([ux,uy,ux**2,uy**2],1),('ux','uy','ux_squared','uy_squared')
    raise ValueError('mode must be angular_linear or angular_quadratic')


def _view_mask(mask,nviews):
    if mask is None:return np.ones(nviews,bool)
    mask=np.asarray(mask,bool)
    if mask.shape!=(nviews,) or not mask.any():raise ValueError('Nonempty V-element training view mask required')
    return mask


def _fit_with_phi(packet,train_mask,phi,phi_names,mode,view_train_mask=None):
    data=bridge.load_packet(packet);nviews,npoints=data['side_xy'].shape[:2]
    train=bridge._point_mask(train_mask,npoints);views=_view_mask(view_train_mask,nviews)
    phi=np.asarray(phi,float)
    if phi.ndim!=2 or phi.shape[0]!=nviews or not np.isfinite(phi).all():raise ValueError('Finite VxK angular basis required')
    pair=bridge._valid_pairs(data,train)&views[:,None]
    vi,pi=np.nonzero(pair)
    if len(vi)<20 or np.ptp(1000/data['depth_mm'][pi])<1e-8:raise ValueError('Insufficient training pair/depth support')
    ny,nx=GRID;ngrid=ny*nx;nk=phi.shape[1];uvxy=data['uv_vu'][:,::-1]
    ids,weights,_=bridge._bilinear_basis(data['side_xy'][vi,pi],data['image_shape_hw'],GRID)
    rows=[];cols=[];values=[]
    for component in range(2):
        rr=2*np.arange(len(vi))+component
        rows.extend([rr,rr]);cols.extend([np.zeros(len(vi),int),np.ones(len(vi),int)])
        values.extend([uvxy[vi,component]*(1000/data['depth_mm'][pi]),uvxy[vi,component]])
        for k in range(nk):
            for corner in range(4):
                rows.append(rr);cols.append(2+(2*k+component)*ngrid+ids[:,corner])
                values.append(phi[vi,k]*weights[:,corner])
    design=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
        shape=(2*len(vi),2+nk*2*ngrid)).tocsr();design.eliminate_zeros()
    target=(data['side_xy']-data['center_xy'][None])[vi,pi].reshape(-1)
    # Explicit opt-in to the same small Gram-SVD IRLS backend as E43. There is
    # no automatic fallback or different regularization for the angular fits.
    theta,diagnostics=fast_robust_linear(design,target,scale=.3,max_irls=15)
    coefficients=theta[2:].reshape(nk,2,ny,nx)
    field=np.einsum('vk,kcyx->vcyx',phi,coefficients)
    sampled_before=bridge.sample_field(field,data['side_xy'],data['image_shape_hw'])
    projected=np.sum(sampled_before[vi,pi]*uvxy[vi],1)/np.sum(uvxy[vi]**2,1)
    gauge_shift=float(projected.mean());C=float(theta[1]+gauge_shift)
    if mode=='independent_basis_anchor':
        # Private identity-basis parity anchor; only complete views are used.
        coefficients=coefficients-gauge_shift*uvxy[:,:,None,None]
    else:
        # First two angular columns are ux,uy. This constant-node transform is
        # exactly F'(uv,x)=F(uv,x)-g*uv, C'=C+g at all spatial/UV positions.
        coefficients=coefficients.copy()
        coefficients[0,0]-=gauge_shift;coefficients[1,1]-=gauge_shift
    corrected_field=np.einsum('vk,kcyx->vcyx',phi,coefficients)
    sampled_after=bridge.sample_field(corrected_field,data['side_xy'],data['image_shape_hw'])
    before=theta[1]*uvxy[vi]+sampled_before[vi,pi]
    after=C*uvxy[vi]+sampled_after[vi,pi]
    gauge_difference=float(np.max(abs(before-after)))
    support=np.zeros((nviews,ngrid));angular_support=np.zeros((nk,ngrid))
    for corner in range(4):
        np.add.at(support,(vi,ids[:,corner]),weights[:,corner])
        for k in range(nk):np.add.at(angular_support[k],ids[:,corner],abs(phi[vi,k])*weights[:,corner])
    gram=(design.T@design).toarray();eigenvalues=np.maximum(np.linalg.eigvalsh(gram),0.)
    cutoff=eigenvalues[-1]*1e-10;positive=eigenvalues[eigenvalues>cutoff]
    diagnostics.update(data_design_parameters=design.shape[1],data_design_numerical_rank=int(len(positive)),
        expected_constant_C_gauge_dimension=1,additional_numerical_null_dimensions=max(0,design.shape[1]-len(positive)-1),
        rank_relative_eigenvalue_cutoff=1e-10,
        nonzero_singular_condition=float(np.sqrt(positive[-1]/positive[0])) if len(positive) else None,
        gauge_prediction_max_difference_px=gauge_difference,
        angular_basis_training_rank=int(np.linalg.matrix_rank(phi[views])))
    training_field=sampled_after[vi,pi]
    canonical_mean=float(np.mean(np.sum(training_field*uvxy[vi],1)/np.sum(uvxy[vi]**2,1)))
    return dict(A=float(theta[0]*1000),C=C,b=0.,field=corrected_field,
        angular_coefficients=coefficients,angular_phi=phi,angular_feature_names=np.asarray(phi_names),
        field_mode=mode,grid_hw=np.array(GRID),uv_vu=data['uv_vu'],image_shape_hw=data['image_shape_hw'],
        train_point_mask=train,train_pair_mask=pair,view_train_mask=views,
        train_point_count=int(train.sum()),train_valid_point_count=int(pair.any(0).sum()),train_pair_count=int(pair.sum()),
        active_training_views=np.flatnonzero(pair.any(1)),field_node_support_weight=support.reshape(nviews,ny,nx),
        angular_node_absolute_support_weight=angular_support.reshape(nk,ny,nx),fit_diagnostics=diagnostics,
        gauge_removed_projected_mean_px_per_step=gauge_shift,field_projected_training_mean_px_per_step=canonical_mean,
        gauge_rule='C plus training projected field mean; subtract identical constant uv field; prediction-preserving representative',
        frame_binding_status=str(np.asarray(data.get('frame_binding_status','unbound')).item()),
        protocol=dict(native_pixel_coordinates='XY0; actual observed side XY; endpoint bilinear align_corners=True',
            curve='D=A/Z_mm+C,b=0',loss='componentwise softL1 scale .3 nativepx; explicit Gram-SVD opt-in',
            angular_basis='original integer uvXY, no per-view normalization',gauge_is_physical_truth=False))


def fit_angular_field(packet,train_mask,mode,view_train_mask=None):
    """Fit A/C plus an angularly coupled 3x4 XY field on training pairs only.

    Modes are ``angular_linear`` (ux,uy;50 nominal parameters) and
    ``angular_quadratic`` (ux,uy,ux²,uy²;98). Each angular coefficient has its
    own X/Y spatial grid. The cross-only aperture cannot observe ux*uy, so it is
    omitted. Optional view training masks affect pairs, never relax the
    caller's shared point eligibility. Returned fields cover every declared
    view via the chosen angular parameterization, including held-out rings.
    """
    data=bridge.load_packet(packet);phi,names=angular_features(data['uv_vu'],mode)
    return _fit_with_phi(data,train_mask,phi,names,mode,view_train_mask)


def _synthetic_packet(mode,seed=450,n=800):
    rng=np.random.default_rng(seed);uv=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]],float)
    center=rng.uniform([12,12],[688,488],(n,2));z=rng.uniform(650,2000,n)
    phi,_=angular_features(uv,mode);coefficient=rng.normal(0,.025,(phi.shape[1],2,3,4))
    field=np.einsum('vk,kcyx->vcyx',phi,coefficient);A=-3200.;C=1.1
    base=center[None]+(A/z+C)[None,:,None]*uv[:,None,::-1]
    side=base.copy()
    for _ in range(12):side=base+bridge.sample_field(field,side,[500,700])
    packet=dict(center_xy=center,side_xy=side,depth_mm=z,uv_vu=uv,
        valid=np.ones((8,n),bool),image_shape_hw=np.array([500,700]),corner_frame_index=np.arange(n)//50)
    return packet,dict(A=A,C=C,field=field,coefficient=coefficient)


def selfcheck(out):
    threadpool_limits(1);bridge._robust_linear=fast_robust_linear
    records=[]
    for mode in ANGULAR_MODES:
        packet,truth=_synthetic_packet(mode);train=np.arange(len(packet['depth_mm']))<600
        for ring in ['all','inner','outer']:
            radius=np.max(abs(packet['uv_vu']),axis=1)
            views=np.ones(8,bool) if ring=='all' else radius==(1 if ring=='inner' else 2)
            fit=fit_angular_field(packet,train,mode,views);geometry=e40.geometry(packet,fit)
            test=~train;maximum=float(np.max(abs(geometry['residual_native_xy'][:,test])))
            if maximum>1e-5 or abs(fit['A']-truth['A'])>.01:raise AssertionError((mode,ring,'known-field prediction',maximum,fit['A']))
            if fit['fit_diagnostics']['gauge_prediction_max_difference_px']>1e-12:raise AssertionError('Gauge changes training predictions')
            changed=dict(packet,side_xy=packet['side_xy'].copy(),depth_mm=packet['depth_mm'].copy(),center_xy=packet['center_xy'].copy())
            changed['side_xy'][:,test]+=25;changed['center_xy'][test]-=25;changed['depth_mm'][test]*=1.7
            other=fit_angular_field(changed,train,mode,views)
            mutation=max(float(np.max(abs(np.asarray(fit[k])-np.asarray(other[k])))) for k in ['A','C','field','angular_coefficients'])
            if mutation!=0:raise AssertionError('Test samples affect fit')
            view_mutation=0.
            if not views.all():
                changed_views=dict(packet,side_xy=packet['side_xy'].copy())
                changed_views['side_xy'][~views]+=37.
                other_views=fit_angular_field(changed_views,train,mode,views)
                view_mutation=max(float(np.max(abs(np.asarray(fit[k])-np.asarray(other_views[k])))) for k in ['A','C','field','angular_coefficients'])
                if view_mutation!=0:raise AssertionError('Held-out angular-view coordinates affect fit')
            records.append(dict(mode=mode,train_ring=ring,heldout_native_component_max_abs_px=maximum,
                A_abs_error=abs(fit['A']-truth['A']),gauge_preservation_max_abs_px=fit['fit_diagnostics']['gauge_prediction_max_difference_px'],
                field_projected_training_mean=fit['field_projected_training_mean_px_per_step'],test_mutation_parameter_max_abs_difference=mutation,
                heldout_view_mutation_parameter_max_abs_difference=view_mutation,
                numerical_rank=fit['fit_diagnostics']['data_design_numerical_rank'],parameters=fit['fit_diagnostics']['data_design_parameters']))
    packet,_=_synthetic_packet('angular_quadratic');train=np.arange(len(packet['depth_mm']))<600
    free=_fit_with_phi(packet,train,np.eye(8),tuple('view'+str(i) for i in range(8)),'independent_basis_anchor')
    original=bridge.fit_corner_calibration(packet,train,grid_hw=GRID,field_mode='vector')
    maximum=max(float(np.max(abs(np.asarray(free[k])-np.asarray(original[k])))) for k in ['A','C','field'])
    if maximum!=0:raise AssertionError(('Full independent-design parity is not exact',maximum))
    result=dict(status='passed',known_field_records=records,independent_full_design_parameter_max_difference=maximum,
        absent_cross_term_confirmed=bool(np.all(packet['uv_vu'][:,0]*packet['uv_vu'][:,1]==0)),
        no_scene_reference_or_RAW_read=True,solver='explicit fast_robust_linear Gram-SVD')
    dump(out/'selfcheck.json',result);print(json.dumps(result),flush=True)


def fit_model(packet,train,mode,view_train_mask):
    views=_view_mask(view_train_mask,len(packet['uv_vu']))
    if mode in ANGULAR_MODES:return fit_angular_field(packet,train,mode,views)
    masked=dict(packet,valid=np.asarray(packet['valid'])&views[:,None])
    if mode=='curve':
        fit=bridge.fit_global_curve(masked,train)
        fit.update(field=np.zeros((len(views),2,*GRID)),field_mode='curve',view_train_mask=views,
            grid_hw=np.array(GRID),uv_vu=packet['uv_vu'],image_shape_hw=packet['image_shape_hw'])
        fit['fit_diagnostics'].update(data_design_parameters=2,data_design_numerical_rank=2,
            expected_constant_C_gauge_dimension=0,additional_numerical_null_dimensions=0)
        return fit
    if mode=='independent_xy':
        if not views.all():raise ValueError('Unobserved independent-view fields are unidentifiable; cannot predict by zero fill')
        fit=bridge.fit_corner_calibration(packet,train,grid_hw=GRID,field_mode='vector');fit['view_train_mask']=views
        return fit
    raise ValueError(mode)


def evaluation_geometry(record,fit,test_views):
    """Restrict both disparity aggregation and XY metrics to held-out views."""
    test_views=np.asarray(test_views,bool)
    packet=dict(record,side_xy=record['side_xy'][test_views],valid=record['valid'][test_views],uv_vu=record['uv_vu'][test_views])
    calibration=dict(fit,field=fit['field'][test_views])
    return e40.geometry(packet,calibration)


def score_record(dataset,experiment,protocol,fold,record,fits,train_views,test_views,support,hull,out):
    names=list(fits);values={mode:evaluation_geometry(record,fit,test_views) for mode,fit in fits.items()}
    cov=e43.coverage_for(record,support,hull);eligible=cov['input_eligible_mask'];z=record['depth_mm']
    inverse=np.stack([values[m]['inverse_valid'] for m in names]);common=eligible&np.all(inverse,axis=0)
    role='heldout_checker' if record['set_type']=='checker' else 'ordinary_mixed_scene_perfold_diagnostic'
    rows=[];paired=[]
    for mode in names:
        value=values[mode];fit=fits[mode];own=eligible&value['inverse_valid']
        full_observed=e40.score_geometry(value,z,eligible,own)
        for domain,observation_mask,depth_mask in [('own_positive_inverse',eligible,own),('all_models_common_positive_inverse',common,common)]:
            metrics=e40.score_geometry(value,z,observation_mask,depth_mask);delta=value['predicted_depth_mm'][depth_mask]-z[depth_mask]
            row=dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,key=record['key'],set_type=record['set_type'],
                split_role=role,model=mode,depth_support=domain,requested_points=len(z),input_eligible_points=int(eligible.sum()),
                inverse_failures=int(np.sum(eligible&~value['inverse_valid'])),all_models_common_points=int(common.sum()),
                train_views=int(train_views.sum()),evaluation_views=int(test_views.sum()),
                A=fit['A'],C=fit['C'],nominal_parameters=int(fit['fit_diagnostics']['data_design_parameters']),
                numerical_rank=int(fit['fit_diagnostics']['data_design_numerical_rank']),
                positive_prediction_max_mm=float(np.max(value['predicted_depth_mm'][depth_mask])) if depth_mask.any() else None,
                positive_prediction_all_eligible_max_mm=float(np.max(value['predicted_depth_mm'][own])) if own.any() else None,
                absolute_depth_error_p95_mm=float(np.percentile(abs(delta),95)) if len(delta) else None,
                absolute_depth_error_max_mm=float(np.max(abs(delta))) if len(delta) else None,
                forward_all_input_eligible_rms_native_px=full_observed['forward_component_rms_native_px'],
                forward_all_input_eligible_rms_px_per_step=full_observed['forward_component_rms_px_per_step'],
                test_outside_center_hull_points=cov['test_outside_center_hull_points'],
                test_outside_training_Z_points=cov['test_outside_training_Z_points'],**metrics)
            rows.append(row)
    contrasts=[(m,'curve') for m in names if m!='curve']
    if 'independent_xy' in names:contrasts += [(m,'independent_xy') for m in ANGULAR_MODES]
    else:contrasts.append(('angular_quadratic','angular_linear'))
    for target,baseline in contrasts:
        a=e40.score_geometry(values[target],z,common,common);b=e40.score_geometry(values[baseline],z,common,common)
        p=dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,key=record['key'],set_type=record['set_type'],split_role=role,
            target_model=target,baseline_model=baseline,requested_points=len(z),common_points=int(common.sum()))
        for metric in METRICS:
            p['target_'+metric]=a[metric];p['baseline_'+metric]=b[metric]
            p['delta_'+metric]=a[metric]-b[metric] if a[metric] is not None and b[metric] is not None else None
        paired.append(p)
    folder=out/dataset/experiment/protocol/f'fold{fold}'/'details'/record['group']
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(record['key'].rsplit('/',1)[1]+'.npz'),reference_Z_mm=z,physical_index=record['physical_index'],
        model_names=np.asarray(names),input_eligible_mask=eligible,all_models_common_mask=common,inverse_valid=inverse,
        predicted_depth_mm=np.stack([values[m]['predicted_depth_mm'] for m in names]),
        D_per_view=np.stack([values[m]['D_per_view'] for m in names]),
        residual_native_xy=np.stack([values[m]['residual_native_xy'] for m in names]),
        residual_per_step_xy=np.stack([values[m]['residual_per_step_xy'] for m in names]),
        transverse_per_step=np.stack([values[m]['transverse_per_step'] for m in names]),
        uv_vu=record['uv_vu'],train_view_mask=train_views,test_view_mask=test_views,
        Z_below_training_mask=cov['Z_below_training_mask'],Z_above_training_mask=cov['Z_above_training_mask'])
    coverage=dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,key=record['key'],set_type=record['set_type'],split_role=role,
        **{k:v for k,v in cov.items() if not k.endswith('_mask')},all_models_common_points=int(common.sum()))
    for m in names:coverage[m+'_inverse_failures']=int(np.sum(eligible&~values[m]['inverse_valid']))
    return rows,paired,coverage


def index5_regression(dataset,out,rows):
    oldroot=e43.ROOT/dataset;maximum=0.;mask_errors=0;arrays=0;missing=[]
    for fold in range(5):
        current=out/dataset/'main'/'index5'/f'fold{fold}'/'fits.npz';reference=oldroot/'index5'/f'fold{fold}'/'fits.npz'
        if not current.exists() or not reference.exists():missing.append(fold);continue
        with np.load(current) as a,np.load(reference) as b:
            mask_errors+=int(not np.array_equal(a['train_point_mask'],b['train_point_mask']))
            for mode,state in [('curve','curve'),('independent_xy','field')]:
                for parameter in ['A','C','field']:
                    maximum=max(maximum,float(np.max(abs(a[mode+'__'+parameter]-b[state+'__'+parameter]))));arrays+=1
    with (oldroot/'per_frame.csv').open(encoding='utf-8-sig',newline='') as f:
        old={(r['key'],r['state']):r for r in csv.DictReader(f) if r['set_type']=='checker' and r['protocol']=='index5' and r['depth_support']=='state_positive_inverse'}
    metric_error=0.;count_errors=0;compared=0
    for row in rows:
        if row['experiment']!='main' or row['protocol']!='index5' or row['set_type']!='checker' or row['depth_support']!='own_positive_inverse' or row['model'] not in ['curve','independent_xy']:continue
        state='field' if row['model']=='independent_xy' else 'curve';previous=old.get((row['key'],state))
        if previous is None:missing.append(row['key']+'/'+state);continue
        for metric in METRICS:
            if row[metric] is not None and previous[metric]!='':metric_error=max(metric_error,abs(row[metric]-float(previous[metric])))
            elif (row[metric] is None)!=(previous[metric]==''):count_errors+=1
        for field in ['requested_points','input_eligible_points','inverse_failures','n_depth_points']:
            count_errors+=int(row[field]!=int(previous[field]))
        compared+=1
    result=dict(dataset=dataset,status='passed' if maximum==0 and mask_errors==0 and metric_error==0 and count_errors==0 and not missing and compared==len(old) else 'failed',
        compared_parameter_arrays=arrays,parameter_max_difference=maximum,training_mask_mismatches=mask_errors,
        checker_metric_rows=compared,expected_checker_metric_rows=len(old),metric_max_difference=metric_error,
        metric_coverage_mismatches=count_errors,missing=missing,
        scope='E43 exact index5 curve/full independent XY, own-state support, all8 actual views and archived common training pointmask')
    dump(out/dataset/'index5_regression.json',result);return result


def _compact_fit(fit):
    compact={k:v for k,v in fit.items() if k not in ['field','angular_coefficients','angular_phi','train_point_mask','train_pair_mask','protocol']}
    if 'protocol' in fit:compact['fit_protocol']=fit['protocol']
    return compact


def run(args):
    out=args.out;threadpool_limits(1);bridge._robust_linear=fast_robust_linear
    allrows=[];allpairs=[];allcoverage=[];metadata=[];failures=[];anchors=[];expected={}
    for dataset in args.datasets:
        packet,common,records,checkers,keys,_=e43.load_data(dataset);expected[dataset]=keys
        groups=e40.load(e43.ROOT/dataset/'groups_prefit.json')
        for protocol in PROTOCOLS:
            if set(groups['groups'][protocol])!=set(keys):raise ValueError('E43 frozen group/source keys differ')
        dump(out/dataset/'groups_prefit.json',groups)
        radius=np.max(abs(packet['uv_vu']),axis=1)
        if set(radius)!={1,2} or len(radius)!=8:raise ValueError('This preregistered real experiment requires core9 cross ±1/±2')
        settings=[('main','index5',np.ones(8,bool),np.ones(8,bool),MODES),('main','depth3',np.ones(8,bool),np.ones(8,bool),MODES)]
        if not args.main_only:settings += [('inner_to_outer','index5',radius==1,radius==2,MODES[:3]),('outer_to_inner','index5',radius==2,radius==1,MODES[:3])]
        rows=[];pairs=[];coverage=[]
        for experiment,protocol,train_views,test_views,modes in settings:
            assignment=groups['groups'][protocol]
            for fold in sorted(set(assignment.values())):
                train_keys=[k for k in keys if assignment[k]!=fold];test_keys=[k for k in keys if assignment[k]==fold]
                train=np.array([assignment[keys[int(i)]]!=fold for i in packet['corner_frame_index']])&common
                folder=out/dataset/experiment/protocol/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
                try:
                    if train.sum()<100 or len(train_keys)<3:raise ValueError('Insufficient shared point/frame support')
                    fits={m:fit_model(packet,train,m,train_views) for m in modes};support,hull=e43.support_data(packet,train)
                except Exception as exc:
                    failure=dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,train_keys=train_keys,test_keys=test_keys,
                        train_points=int(train.sum()),error=repr(exc),action='Explicit failedfold retained, no fallback')
                    failures.append(failure);dump(folder/'failure.json',failure);continue
                arrays=dict(train_point_mask=train,frozen_common_training_point_mask=common,uv_vu=packet['uv_vu'],train_view_mask=train_views,test_view_mask=test_views)
                for m,fit in fits.items():
                    for parameter in ['A','C','field','angular_coefficients','angular_phi','train_pair_mask']:
                        if parameter in fit:arrays[m+'__'+parameter]=np.asarray(fit[parameter])
                    metadata.append(dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,model=m,
                        train_keys=train_keys,test_keys=test_keys,no_test_or_scene_in_fit=True,train_test_intersection=sorted(set(train_keys)&set(test_keys)),
                        **_compact_fit(fit)))
                np.savez_compressed(folder/'fits.npz',**arrays)
                dump(folder/'fit_info.json',dict(dataset=dataset,experiment=experiment,protocol=protocol,fold=fold,train_keys=train_keys,test_keys=test_keys,
                    train_common_points=int(train.sum()),train_view_indices=np.flatnonzero(train_views),test_view_indices=np.flatnonzero(test_views),
                    excluded_unidentifiable_models=[] if experiment=='main' else ['independent_xy: unobserved per-view coefficients; no zero-filled predictions'],
                    models={m:_compact_fit(f) for m,f in fits.items()},support=support))
                for record in records:
                    if record['set_type']=='checker' and record['key'] not in test_keys:continue
                    rr,pp,cc=score_record(dataset,experiment,protocol,fold,record,fits,train_views,test_views,support,hull,out)
                    rows.extend(rr);pairs.extend(pp);coverage.append(cc)
                print('E45',dataset,experiment,protocol,fold,'train',int(train.sum()),'models',len(fits),flush=True)
        write_csv(out/dataset/'per_frame.csv',rows);write_csv(out/dataset/'paired_frame.csv',pairs);write_csv(out/dataset/'coverage.csv',coverage)
        anchor=index5_regression(dataset,out,rows);anchors.append(anchor)
        allrows.extend(rows);allpairs.extend(pairs);allcoverage.extend(coverage)
        del packet,records,checkers;gc.collect()
    write_csv(out/'per_frame.csv',allrows);write_csv(out/'paired_frame.csv',allpairs);write_csv(out/'coverage.csv',allcoverage)
    dump(out/'fit_metadata.json',metadata);dump(out/'fit_failures.json',failures);dump(out/'expected_checker_keys.json',expected)
    summarize_saved(out,allrows,allpairs,allcoverage,metadata,failures,anchors,expected,args.datasets)


def _summary_results(rows):
    result=[]
    for identity in sorted({(r['dataset'],r['experiment'],r['protocol'],r['model'],r['depth_support']) for r in rows if r['set_type']=='checker'}):
        dataset,experiment,protocol,model,domain=identity
        chosen=[r for r in rows if (r['dataset'],r['experiment'],r['protocol'],r['model'],r['depth_support'])==identity and r['set_type']=='checker']
        item=dict(dataset=dataset,experiment=experiment,protocol=protocol,model=model,depth_support=domain,checker_frames=len(chosen),
            scored_frames=sum(r['n_depth_points']>0 for r in chosen),zero_scored_frame_keys=[r['key'] for r in chosen if not r['n_depth_points']],
            requested_points=sum(r['requested_points'] for r in chosen),input_eligible_points=sum(r['input_eligible_points'] for r in chosen),
            depth_points=sum(r['n_depth_points'] for r in chosen),inverse_failures=sum(r['inverse_failures'] for r in chosen),
            maximum_positive_prediction_mm=max((r['positive_prediction_all_eligible_max_mm'] for r in chosen if r['positive_prediction_all_eligible_max_mm'] is not None),default=None),
            numerical_rank_range=[min(r['numerical_rank'] for r in chosen),max(r['numerical_rank'] for r in chosen)],
            nominal_parameters=chosen[0]['nominal_parameters'],evaluation_views=chosen[0]['evaluation_views'])
        for metric in METRICS+('forward_all_input_eligible_rms_native_px','forward_all_input_eligible_rms_px_per_step'):
            values=[r[metric] for r in chosen if r[metric] is not None];item[metric]=float(np.mean(values)) if values else None
        result.append(item)
    return result


def validate_points(out,rows,metadata,failures,expected):
    grouped={}
    for row in rows:grouped.setdefault((row['dataset'],row['experiment'],row['protocol'],row['fold'],row['key']),[]).append(row)
    maxmetric=0.;errors=0;count=0;unit_error=0.
    for (dataset,experiment,protocol,fold,key),items in grouped.items():
        path=out/dataset/experiment/protocol/f'fold{fold}'/'details'/key.rsplit('/',1)[0]/(key.rsplit('/',1)[1]+'.npz')
        with np.load(path,allow_pickle=False) as p:
            eligible=p['input_eligible_mask'];inverse=p['inverse_valid'];common=eligible&np.all(inverse,0);names=p['model_names'].astype(str).tolist();z=p['reference_Z_mm']
            errors+=int(not np.array_equal(common,p['all_models_common_mask']))
            errors+=int(not np.array_equal(inverse,np.isfinite(p['predicted_depth_mm'])&(p['predicted_depth_mm']>0)))
            norms=np.linalg.norm(p['uv_vu'][p['test_view_mask']],axis=1)
            normalized=p['residual_native_xy']/norms[None,:,None,None]
            finite=np.isfinite(normalized)&np.isfinite(p['residual_per_step_xy'])
            if finite.any():unit_error=max(unit_error,float(np.max(abs(normalized[finite]-p['residual_per_step_xy'][finite]))))
            for row in items:
                i=names.index(row['model']);own=eligible&inverse[i]
                obs,depth=(common,common) if row['depth_support']=='all_models_common_positive_inverse' else (eligible,own)
                values=dict(predicted_depth_mm=p['predicted_depth_mm'][i],D_per_view=p['D_per_view'][i],residual_native_xy=p['residual_native_xy'][i],
                    residual_per_step_xy=p['residual_per_step_xy'][i],transverse_per_step=p['transverse_per_step'][i])
                metrics=e40.score_geometry(values,z,obs,depth)
                errors+=int(row['n_depth_points']!=int(depth.sum()) or row['n_observation_points']!=int(obs.sum()) or row['inverse_failures']!=int(np.sum(eligible&~inverse[i])))
                for metric in METRICS:
                    if metrics[metric] is not None and row[metric] is not None:maxmetric=max(maxmetric,abs(metrics[metric]-row[metric]))
                    elif (metrics[metric] is None)!=(row[metric] is None):errors+=1
                count+=1
    overlaps=sum(len(m['train_test_intersection']) for m in metadata);missing=[];duplicates=0
    combinations=sorted({(r['dataset'],r['experiment'],r['protocol'],r['model']) for r in rows})
    for dataset,experiment,protocol,model in combinations:
        selected=[r['key'] for r in rows if (r['dataset'],r['experiment'],r['protocol'],r['model'])==(dataset,experiment,protocol,model) and r['set_type']=='checker' and r['depth_support']=='own_positive_inverse']
        duplicates+=len(selected)-len(set(selected));absent=sorted(set(expected[dataset])-set(selected))
        if absent:missing.append(dict(dataset=dataset,experiment=experiment,protocol=protocol,model=model,keys=absent))
    training_pairs_checked=0;training_pair_mask_errors=0;cached={}
    for fit in metadata:
        path=out/fit['dataset']/fit['experiment']/fit['protocol']/f"fold{fit['fold']}"/'fits.npz'
        if str(path) not in cached:
            with np.load(path,allow_pickle=False) as p:cached[str(path)]={k:p[k].copy() for k in p.files if 'mask' in k}
        p=cached[str(path)];key=fit['model']+'__train_pair_mask'
        if key not in p:continue
        pair=p[key];selected=p['train_point_mask'];views=p['train_view_mask']
        training_pair_mask_errors+=int(pair[:,~selected].any() or pair[~views].any())
        training_pairs_checked+=1
    result=dict(status='passed' if errors==0 and maxmetric==0 and unit_error==0 and training_pair_mask_errors==0 and overlaps==0 and duplicates==0 and not missing and not failures else 'has_failures',
        recomputed_point_packets=len(grouped),recomputed_frame_rows=count,metric_max_difference=maxmetric,mask_inverse_count_errors=errors,
        native_to_per_angular_step_max_difference=unit_error,training_pair_masks_checked=training_pairs_checked,
        training_pair_uses_excluded_frame_or_view_errors=training_pair_mask_errors,
        train_test_source_overlaps=overlaps,duplicate_primary_checker_keys=duplicates,missing_primary_checker_keys=missing,fit_failures=failures,
        heldout_ring_depth_uses_only_test_view_disparities=True,ordinary_mixed_scene_repeated_folds_not_independent=True)
    dump(out/'point_validation.json',result);return result


def summarize_saved(out,rows,pairs,coverage,metadata,failures,anchors,expected,datasets):
    results=_summary_results(rows);paired=[]
    identities=sorted({(r['dataset'],r['experiment'],r['protocol'],r['target_model'],r['baseline_model']) for r in pairs if r['set_type']=='checker'})
    for identity in identities:
        selected=[r for r in pairs if (r['dataset'],r['experiment'],r['protocol'],r['target_model'],r['baseline_model'])==identity and r['set_type']=='checker']
        for metric in METRICS:
            values=np.array([r['delta_'+metric] for r in selected if r['delta_'+metric] is not None])
            paired.append(dict(zip(['dataset','experiment','protocol','target_model','baseline_model'],identity),metric=metric,
                paired_checker_frames=len(values),wins=int((values<0).sum()),ties=int((values==0).sum()),
                mean_delta=float(np.mean(values)) if len(values) else None,median_delta=float(np.median(values)) if len(values) else None,
                nominal_frame_Wilcoxon_p=float(wilcoxon(values).pvalue) if len(values) and np.any(values) else (1. if len(values) else None)))
    unique={(r['dataset'],r['key'],r['set_type']) for r in rows};checks=validate_points(out,rows,metadata,failures,expected)
    summary=dict(requested_datasets=datasets,protocol=dict(models=list(MODES),spatial_grid=list(GRID),nominal_parameters=dict(curve=2,angular_linear=50,angular_quadratic=98,independent_xy=194),
        observer='E41 ideal/current actual encoded_uint8 core9; checker cornerSubPix and ordinary/mixed-scene LK; unchanged E43 masks/physical IDs',
        reference='Fixed inherited K/T/referenceZ/nominal board; no reference refit',
        main_holdouts=list(PROTOCOLS),angular_holdouts='index5 frame heldout AND train ±1/test ±2; reverse; original all8 point eligibility kept',
        independent_xy_ring='unobserved view field coefficients not identified; excluded, never zero-filled as prediction',
        angular_basis='phi(uvXY)=[ux,uy] or[ux,uy,ux²,uy²]; cross-only uv has ux*uy=0; no diagonal extrapolation claim',
        loss='componentwise softL1 scale.3nativepx, same explicit Gram-SVD opt-in for every model',
        support='own: all8-eligible observation metrics, own positive inverse depth; allmodels: same allmodel positive inverse points for XY and Z',
        tails='No hugepositive Z clipping; positive max/invalid inverse and requestedpoint denominators retained',
        inference='checker source frames once perprotocol/experiment; real folded diagnostics only; exploratory unadjusted frame p-values'),
        counts=dict(unique_source_frames=len(unique),unique_checker_source_frames=sum(k[2]=='checker' for k in unique),
            unique_ordinary_mixed_scene_source_frames=sum(k[2]=='real' for k in unique),actual_model_fits=len(metadata),
            expected_main_model_fits=len(datasets)*8*4,expected_ring_model_fits=0 if not any(r['experiment']!='main' for r in rows) else len(datasets)*10*3),
        results=results,paired_checker=paired,fit_failures=failures,index5_regression=anchors,point_validation=checks,
        no_RAW_extraction=True,no_inference=True,no_original_or_production_writes=True)
    dump(out/'summary.json',summary);write_csv(out/'all_results.csv',results);write_csv(out/'paired_checker.csv',paired)
    dump(out/'validation.json',dict(status='passed' if checks['status']=='passed' and all(a['status']=='passed' for a in anchors) else 'has_failures',index5_regression=anchors,points=checks))
    collapse_scene_diagnostics(out,rows,pairs)
    plot_summary(summary,out)


def collapse_scene_diagnostics(out,rows,pairs):
    """Keep repeated scene fits diagnostic; collapse source frame before mean."""
    groups={}
    for row in rows:
        if row['set_type']!='real':continue
        identity=tuple(row[k] for k in ['dataset','experiment','protocol','key','model','depth_support']);groups.setdefault(identity,[]).append(row)
    collapsed=[]
    for identity,selected in sorted(groups.items()):
        item=dict(zip(['dataset','experiment','protocol','key','model','depth_support'],identity),fit_evaluations=len(selected),
            requested_points=selected[0]['requested_points'],zero_depth_fit_rows=sum(not r['n_depth_points'] for r in selected),
            maximum_positive_prediction_mm=max((r['positive_prediction_all_eligible_max_mm'] for r in selected if r['positive_prediction_all_eligible_max_mm'] is not None),default=None))
        for metric in METRICS:
            values=[r[metric] for r in selected if r[metric] is not None];item[metric]=float(np.mean(values)) if values else None
        collapsed.append(item)
    write_csv(out/'scene_source_frame_collapsed.csv',collapsed)
    group={}
    for row in collapsed:
        identity=tuple(row[k] for k in ['dataset','experiment','protocol','model','depth_support']);group.setdefault(identity,[]).append(row)
    result=[]
    for identity,selected in sorted(group.items()):
        item=dict(zip(['dataset','experiment','protocol','model','depth_support'],identity),source_frames=len(selected),
            repeated_fit_evaluations=sum(r['fit_evaluations'] for r in selected),no_repeated_fit_inference=True)
        for metric in METRICS:
            values=[r[metric] for r in selected if r[metric] is not None];item[metric]=float(np.mean(values)) if values else None
        result.append(item)
    write_csv(out/'scene_diagnostic_results.csv',result);dump(out/'scene_diagnostic_summary.json',dict(results=result,
        aggregation='first average within actual ordinary/mixed-scene source frame, then average source frames; no per-fold p-values'))


def plot_summary(summary,out):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    datasets=summary['requested_datasets'];colors=dict(curve='#777777',angular_linear='#267aa3',angular_quadratic='#bd7c30',independent_xy='#9b4746')
    experiments=[('main','index5'),('main','depth3'),('inner_to_outer','index5'),('outer_to_inner','index5')]
    fig,axes=plt.subplots(2,len(experiments),figsize=(15,7),squeeze=False)
    for col,(experiment,protocol) in enumerate(experiments):
        for row,metric in enumerate(['mae_mm','forward_component_rms_px_per_step']):
            ax=axes[row,col]
            for mode in MODES:
                values=[]
                for dataset in datasets:
                    record=next((r for r in summary['results'] if (r['dataset'],r['experiment'],r['protocol'],r['model'],r['depth_support'])==
                        (dataset,experiment,protocol,mode,'all_models_common_positive_inverse')),None)
                    values.append(record[metric] if record and record[metric] is not None else np.nan)
                if np.isfinite(values).any():ax.plot(range(len(datasets)),values,'o-',color=colors[mode],label=mode)
            ax.set_xticks(range(len(datasets)),[d[4:] for d in datasets],rotation=30);ax.set_title(experiment+' / '+protocol)
            ax.set_yscale('log');ax.grid(alpha=.2)
            if col==0:ax.set_ylabel('Checker frame-mean Z MAE (mm)' if row==0 else 'Forward component RMS (px/angular step)')
    axes[0,0].legend(fontsize=7);fig.suptitle('Frozen encoded observations; all-model positive common support; tails retained')
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'geometry_and_ring_summary.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--selfcheck',action='store_true');parser.add_argument('--datasets',nargs='+',default=list(e40.DATASETS))
    parser.add_argument('--main-only',action='store_true');parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.selfcheck:selfcheck(args.out)
    elif args.validate_only:
        string_fields={'dataset','experiment','protocol','key','set_type','split_role','model','depth_support'};rows=[]
        with (args.out/'per_frame.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                for key,value in list(row.items()):
                    if key in string_fields:continue
                    if value=='':row[key]=None;continue
                    try:row[key]=int(value)
                    except ValueError:row[key]=float(value)
                rows.append(row)
        check=validate_points(args.out,rows,e40.load(args.out/'fit_metadata.json'),e40.load(args.out/'fit_failures.json'),e40.load(args.out/'expected_checker_keys.json'))
        summary=e40.load(args.out/'summary.json');summary['point_validation']=check;dump(args.out/'summary.json',summary)
        dump(args.out/'validation.json',dict(status='passed' if check['status']=='passed' and all(a['status']=='passed' for a in summary['index5_regression']) else 'has_failures',
            index5_regression=summary['index5_regression'],points=check));print(json.dumps(check),flush=True)
    else:run(args)


if __name__=='__main__':main()
