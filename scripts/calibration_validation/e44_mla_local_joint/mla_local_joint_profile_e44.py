"""E44 actual-observation discrete alpha profile, selection strictly train-only.

Frozen three-grid actual encoded observations, reference K/T/Z and E43 splits.
No RAW extraction, coordinate blending, ordinary/mixed-scene fitting or production writes.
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
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from algorithms.robust_linear import fast_robust_linear
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
import scripts.calibration_validation.common.mla_refine_eval_e40 as e40
from scripts.calibration_validation.common.flatfield_scene_e39 import dump,write_csv

ROOT=RUNS_ROOT / 'calibration/20261010_mla_local_joint_e44'
OUT=ROOT/'joint'
E43=RUNS_ROOT / 'calibration/20261010_mla_holdouts_e43'
NAMES=('ideal_current','local_half_current','local_full_current')
ALPHAS=np.array([0.,.5,1.])
GAMMAS=(0.,.1,1.)
SCHEMES=('index5','depth3','fov3')
STATES=('curve','field')
METRICS=('mae_mm','bias_mm','forward_component_rms_native_px','forward_component_rms_px_per_step',
    'transverse_rms_px_per_step','median_view_MAD_px_per_step')
PROTOCOL=dict(alpha_values=ALPHAS.tolist(),gamma_values=list(GAMMAS),protocols=list(SCHEMES),
    estimator='same standard robust componentwise nativepixelsoftL1 scale.3 A/C and8view2D3x4 jointfield; candidateactualsideXY interpolation',
    train_support='all3candidate/all8side common checkerpoint eligibility,positivefiniteZ and finite inside-image coordinates',
    geometry_profile_loss='mean 2*(sqrt(1+(nativeXYresidual/.3)^2)-1), no scale-squared multiplier',
    white_prior='explicitWhite-source metadata, normalized componentwise scale.05native rawpx, sameWhite mask for allalpha',
    score='Lgeom+gamma*Lwhite, curve/field independently; exact ties prefer smalleralpha',
    split='E43 groups_prefit reused without regrouping; fixedarchivedreferenceZ/K/T and physicalID',
    primary='eachheldoutcheckerframe once perprotocol; realperfold repeated diagnostics only',
    support='own mixed-profile curve+fieldpositive support; all3alpha x2statecommon; pairwisebaselinecommon',
    failure='fewer100common trainingpoints/3frames or fitfailure: explicitfailedfold,no fallback',
    boundary='discreteprofile,not continuousalphaoptimization or uniquephysicalMLA-centeridentification; no hugepositiveZclipping')


def normalized_soft_l1(residual,scale):
    r=np.asarray(residual,float)
    if not np.isfinite(r).all() or not r.size:raise ValueError('Nonempty finite residual components required')
    return float(np.mean(2*(np.sqrt(1+(r/scale)**2)-1)))


def point_eligibility(record):
    z=np.asarray(record['depth_mm']);c=np.asarray(record['center_xy']);s=np.asarray(record['side_xy']);h,w=record['image_shape_hw']
    center=np.isfinite(c).all(-1)&(c[:,0]>=0)&(c[:,0]<=w-1)&(c[:,1]>=0)&(c[:,1]<=h-1)
    side=np.isfinite(s).all(-1)&(s[...,0]>=0)&(s[...,0]<=w-1)&(s[...,1]>=0)&(s[...,1]<=h-1)
    return np.all(record['valid']&side,axis=0)&center&np.isfinite(z)&(z>0)


def choose_profile(geometry_loss,white_loss,gamma):
    geom=np.asarray(geometry_loss,float);prior=np.asarray(white_loss,float)
    if geom.shape!=(3,) or prior.shape!=(3,) or not np.isfinite(geom).all() or not np.isfinite(prior).all():
        raise ValueError('Three successful finite candidates required; no partial-grid fallback')
    score=geom+gamma*prior
    index=min(range(3),key=lambda i:(float(score[i]),float(ALPHAS[i])))
    return index,score


def load_white_prior(dataset,spec):
    """Read an explicitly registered scalar objective, never a scene result."""
    path=spec.get('white_metadata_path')
    if path is None:
        # Deterministic source binding is allowed only for the historically
        # confirmed1031reuse1222; generator may instead supply an explicitpath.
        source=spec.get('white_source_dataset','20251222' if dataset=='20251031' else dataset)
        path=ROOT/'white'/source/'metadata.json'
    path=Path(path)
    if not path.is_absolute():path=(ROOT/'candidate_manifest.json').parent/path
    metadata=e40.load(path)
    values=metadata.get('white_prior_losses')
    if values is None:raise ValueError(f'White metadata lacks explicit white_prior_losses: {path}')
    byname={row['name']:row for row in values}
    if set(byname)!=set(NAMES):raise ValueError('White prior candidate names differ')
    losses=[]
    for name,alpha in zip(NAMES,ALPHAS):
        row=byname[name]
        if float(row['alpha'])!=alpha or float(row['scale_raw_px'])!=.05:
            raise ValueError('White prior alpha/normalization scale differs from preregistered protocol')
        value=float(row['component_soft_l1_mean'])
        if not np.isfinite(value) or value<0 or int(row['valid_cells'])<1:raise ValueError('White prior needs finite nonnegative loss and support')
        losses.append(value)
    if len({int(byname[n]['valid_cells']) for n in NAMES})!=1:raise ValueError('White priors must share the same cellmask count')
    return np.array(losses),dict(path=str(path.resolve()),entries=values,
        source_dataset=metadata.get('dataset',spec.get('white_source_dataset')),
        equal_white_mask_counts_verified=True,shared_white_support_declared_by_generator=True)


def load_data(dataset,root,spec):
    source,corners,keys,uv=e40.source_roster(dataset)
    center=int(np.flatnonzero(np.all(uv==0,axis=1))[0]);sides=np.flatnonzero(np.any(uv!=0,axis=1))
    names=[r['name'] for r in spec['candidates']]
    if tuple(names)!=NAMES:raise ValueError('E44 candidate names/order must be explicit alpha0/.5/1')
    records=[];checkers=[]
    for frame in source:
        path=e40.packet_path(root,dataset,frame['key'])
        if not path.exists():raise FileNotFoundError(f'Complete E44 source roster required: {path}')
        with np.load(path,allow_pickle=False) as saved:p={k:saved[k].copy() for k in saved.files}
        if p['variants'].astype(str).tolist()!=names or str(p['dataset'])!=dataset or str(p['key'])!=frame['key']:
            raise ValueError('Candidate/source packet identity differs')
        if not np.array_equal(p['uv_vu'],uv) or int(p['variant_order_version'])<2 or str(p['observer_domain'])!='encoded_uint8_cornerSubPix_and_LK':
            raise ValueError('Candidate core9/order/observer domain differs')
        checker=frame['set_type']=='checker'
        z=p['corner_depth_mm'] if checker else p['depth_mm']
        physical=p['corner_index'] if checker else p['source_feature_index']
        if checker:
            pointrows=corners['corner_frame_index']==keys.index(frame['key'])
            if not np.array_equal(z,corners['depth_mm'][pointrows]) or not np.array_equal(physical,corners['corner_index'][pointrows]):
                raise ValueError('Frozen physical corner/referenceZ identities differ')
        candidate=[]
        for vi,name in enumerate(names):
            r=dict(center_xy=p['corner_xy'][vi,center] if checker else p['center_xy'][vi],
                side_xy=p['corner_xy'][vi,sides] if checker else p['side_xy'][vi,sides],
                valid=(p['corner_valid'][vi,sides]&p['corner_valid'][vi,center][None]) if checker else p['valid'][vi,sides],
                depth_mm=z,uv_vu=uv[sides],image_shape_hw=p['image_shape_hw'])
            r['center_detection_or_transport_failures']=int(np.sum(~p['corner_valid'][vi,center])) if checker else int(np.sum(~p['center_transport_valid'][vi]))
            r['any_side_detection_failures']=int(np.sum(~np.all(r['valid'],axis=0)))
            r['invalid_reference_points']=int(np.sum(~np.isfinite(z)|(z<=0)))
            r['eligible']=point_eligibility(r);candidate.append(r)
        record=dict(dataset=dataset,key=frame['key'],set_type=frame['set_type'],group=frame['group'],
            candidates=candidate,physical_index=physical,reference_Z_mm=z)
        records.append(record)
        if checker:checkers.append(record)
    if {r['key'] for r in checkers}!=set(keys):raise ValueError('Checker source manifest incomplete')
    packets=[]
    for vi,name in enumerate(names):
        selected=[r['candidates'][vi] for r in checkers]
        packet=dict(center_xy=np.concatenate([r['center_xy'] for r in selected]),side_xy=np.concatenate([r['side_xy'] for r in selected],axis=1),
            valid=np.concatenate([r['valid'] for r in selected],axis=1),depth_mm=np.concatenate([r['depth_mm'] for r in selected]),
            uv_vu=uv[sides],image_shape_hw=selected[0]['image_shape_hw'],
            corner_frame_index=np.concatenate([np.full(len(r['reference_Z_mm']),keys.index(r['key']),int) for r in checkers]),
            frame_binding_status=np.array('E44source_verified_frozenphysicalcornerID_referenceZ'))
        packets.append(packet)
    common=np.logical_and.reduce([point_eligibility(p) for p in packets])
    rootgroups=e40.load(E43/dataset/'groups_prefit.json')
    for scheme in SCHEMES:
        if set(rootgroups['groups'][scheme])!=set(keys):raise ValueError('E43 split assignment source roster differs')
    return packets,common,records,keys,rootgroups


def fit_fold(packets,train,train_keys,white_loss):
    if int(np.sum(train))<100 or len(train_keys)<3:raise ValueError('Insufficient shared training points/frames')
    fits={};losses=np.zeros((3,2));metadata=[]
    for vi,(name,p) in enumerate(zip(NAMES,packets)):
        try:curve=bridge.fit_global_curve(p,train)
        except Exception as exc:raise RuntimeError(f'{name}/curve failed: {exc!r}') from exc
        try:field=bridge.fit_corner_calibration(p,train,grid_hw=(3,4),field_mode='vector')
        except Exception as exc:raise RuntimeError(f'{name}/field failed: {exc!r}') from exc
        values=[dict(curve,field=np.zeros_like(field['field'])),field]
        for si,(state,fit) in enumerate(zip(STATES,values)):
            geometry=e40.geometry(p,fit)
            losses[vi,si]=normalized_soft_l1(geometry['residual_native_xy'][:,train],.3)
            fits[vi,si]=fit
            metadata.append(dict(variant=name,alpha=ALPHAS[vi],state=state,training_geometry_loss=losses[vi,si],white_prior_loss=white_loss[vi],
                train_common_points=int(np.sum(train)),train_residual_components=int(8*np.sum(train)*2),A=fit['A'],C=fit['C'],
                field_fit_diagnostics=fit.get('fit_diagnostics'),field_node_support_weight=fit.get('field_node_support_weight')))
    selected={};profiles=[]
    for gamma in GAMMAS:
        selected[gamma]=[]
        for si,state in enumerate(STATES):
            vi,score=choose_profile(losses[:,si],white_loss,gamma);selected[gamma].append(vi)
            profiles.append(dict(gamma=gamma,state=state,selected_index=vi,selected_alpha=ALPHAS[vi],selected_variant=NAMES[vi],
                geometry_losses=losses[:,si],white_losses=white_loss,joint_scores=score,
                selection_rule='train-onlyminimum;exacttiesloweralpha;no test or real information'))
    return fits,losses,selected,metadata,profiles


def model_name(gamma):return 'profile_gamma'+str(gamma).replace('.','p')


def evaluate_record(record,fits,selected,dataset,scheme,fold,out):
    z=record['reference_Z_mm'];n=len(z);eligible=np.stack([r['eligible'] for r in record['candidates']])
    values={(vi,si):e40.geometry(record['candidates'][vi],fits[vi,si]) for vi in range(3) for si in range(2)}
    inverse=np.stack([[values[vi,si]['inverse_valid'] for si in range(2)] for vi in range(3)])
    allobs=np.all(eligible,axis=0);allcommon=allobs&np.all(inverse,axis=(0,1))
    role='heldout_checker' if record['set_type']=='checker' else 'independent_real_perfold_diagnostic'
    methods=[(name,[vi,vi],False) for vi,name in enumerate(NAMES)]+[(model_name(g),selected[g],True) for g in GAMMAS]
    rows=[];paired=[];coverage=[]
    for name,indices,isprofile in methods:
        obs=eligible[indices[0]]&eligible[indices[1]]
        own=obs&inverse[indices[0],0]&inverse[indices[1],1]
        baseline_obs=eligible[0];baseline_depth=baseline_obs&inverse[0,0]&inverse[0,1]
        pair_obs=obs&baseline_obs;pair_depth=own&baseline_depth
        for si,state in enumerate(STATES):
            vi=indices[si];value=values[vi,si];fit=fits[vi,si]
            for support,observation_mask,depth_mask in [('own_support',obs,own),('all_alphas_common',allobs,allcommon)]:
                metrics=e40.score_geometry(value,z,observation_mask,depth_mask)
                dz=value['predicted_depth_mm'][depth_mask]-z[depth_mask]
                row=dict(dataset=dataset,protocol=scheme,fold=fold,key=record['key'],group=record['group'],set_type=record['set_type'],split_role=role,
                    method=name,is_selected_profile=isprofile,state=state,selected_alpha=ALPHAS[vi],actual_variant=NAMES[vi],support=support,
                    A=fit['A'],C=fit['C'],requested_points=n,input_eligible_points=int(eligible[vi].sum()),
                    own_inverse_failures=int(np.sum(eligible[vi]&~inverse[vi,si])),
                    positive_prediction_max_mm=float(np.max(value['predicted_depth_mm'][depth_mask])) if depth_mask.any() else None,
                    absolute_depth_error_p95_mm=float(np.percentile(abs(dz),95)) if len(dz) else None,
                    absolute_depth_error_max_mm=float(np.max(abs(dz))) if len(dz) else None,**metrics)
                rows.append(row)
            coverage.append(dict(dataset=dataset,protocol=scheme,fold=fold,key=record['key'],set_type=record['set_type'],split_role=role,method=name,state=state,
                selected_alpha=ALPHAS[vi],requested_points=n,input_eligible_points=int(eligible[vi].sum()),
                input_failures=int(n-np.sum(eligible[vi])),state_positive_inverse_points=int(np.sum(eligible[vi]&inverse[vi,si])),
                own_curve_field_shared_positive_points=int(own.sum()),allalpha_curvefield_shared_positive_points=int(allcommon.sum()),
                inverse_failures=int(np.sum(eligible[vi]&~inverse[vi,si])),
                state_positive_prediction_max_mm=float(np.max(value['predicted_depth_mm'][eligible[vi]&inverse[vi,si]])) if np.any(eligible[vi]&inverse[vi,si]) else None,
                center_detection_or_transport_failures=record['candidates'][vi]['center_detection_or_transport_failures'],
                any_side_detection_failures=record['candidates'][vi]['any_side_detection_failures'],
                invalid_reference_points=record['candidates'][vi]['invalid_reference_points']))
            if name==NAMES[0]:continue
            for support,om,dm in [('all_alphas_common',allobs,allcommon),('pairwise_baseline_common',pair_obs,pair_depth)]:
                base=e40.score_geometry(values[0,si],z,om,dm);target=e40.score_geometry(value,z,om,dm)
                comparison=dict(dataset=dataset,protocol=scheme,fold=fold,key=record['key'],set_type=record['set_type'],split_role=role,
                    method=name,state=state,selected_alpha=ALPHAS[vi],support=support,requested_points=n,
                    common_observation_points=int(om.sum()),common_depth_points=int(dm.sum()))
                for metric in METRICS:
                    comparison['baseline_'+metric]=base[metric];comparison['target_'+metric]=target[metric]
                    comparison['delta_'+metric]=target[metric]-base[metric] if target[metric] is not None and base[metric] is not None else None
                paired.append(comparison)
    dest=out/dataset/scheme/f'fold{fold}'/'details'/record['group']/(record['key'].rsplit('/',1)[1]+'.npz')
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,reference_Z_mm=z,physical_index=record['physical_index'],eligible=eligible,inverse_valid=inverse,
        all_observation_common_mask=allobs,all_depth_common_mask=allcommon,
        predicted_depth_mm=np.stack([[values[vi,si]['predicted_depth_mm'] for si in range(2)] for vi in range(3)]),
        D_per_view=np.stack([[values[vi,si]['D_per_view'] for si in range(2)] for vi in range(3)]),
        selected_profile_indices=np.array([selected[g] for g in GAMMAS]),alpha_values=ALPHAS,gamma_values=np.array(GAMMAS))
    return rows,paired,coverage


def summarize_rows(rows,paired,profiles,failures,datasets):
    result=[]
    keys=sorted({(r['dataset'],r['protocol'],r['method'],r['state'],r['support']) for r in rows if r['set_type']=='checker'})
    for dataset,scheme,method,state,support in keys:
        chosen=[r for r in rows if (r['dataset'],r['protocol'],r['method'],r['state'],r['support'])==(dataset,scheme,method,state,support) and r['set_type']=='checker']
        item=dict(dataset=dataset,protocol=scheme,method=method,state=state,support=support,checker_frames=len(chosen),
            depth_scored_frames=sum(r['n_depth_points']>0 for r in chosen),requested_points=sum(r['requested_points'] for r in chosen),
            depth_points=sum(r['n_depth_points'] for r in chosen),zero_depth_frames=[r['key'] for r in chosen if not r['n_depth_points']],
            maximum_positive_prediction_mm=max((r['positive_prediction_max_mm'] for r in chosen if r['positive_prediction_max_mm'] is not None),default=None),
            selected_alpha_frame_counts=dict(Counter(str(r['selected_alpha']) for r in chosen)))
        for metric in METRICS:
            values=[r[metric] for r in chosen if r[metric] is not None];item[metric]=float(np.mean(values)) if values else None
        result.append(item)
    contrasts=[]
    pkeys=sorted({(r['dataset'],r['protocol'],r['method'],r['state'],r['support']) for r in paired if r['set_type']=='checker'})
    for dataset,scheme,method,state,support in pkeys:
        chosen=[r for r in paired if (r['dataset'],r['protocol'],r['method'],r['state'],r['support'])==(dataset,scheme,method,state,support) and r['set_type']=='checker']
        for metric in METRICS:
            values=np.array([r['delta_'+metric] for r in chosen if r['delta_'+metric] is not None])
            contrasts.append(dict(dataset=dataset,protocol=scheme,method=method,state=state,support=support,metric=metric,
                paired_checker_frames=len(values),wins=int(np.sum(values<0)),ties=int(np.sum(values==0)),
                mean_delta=float(np.mean(values)) if len(values) else None,median_delta=float(np.median(values)) if len(values) else None,
                nominal_frame_Wilcoxon_p=float(wilcoxon(values).pvalue) if len(values) and np.any(values) else (1. if len(values) else None)))
    return dict(protocol=PROTOCOL,requested_datasets=datasets,results=result,paired_checker=contrasts,
        selection_profiles=profiles,fit_failures=failures,
        statistical_unit='Primarycheckerframes counted once perprotocol/method/state/support;realframefoldrows diagnostic only;exploratoryunadjustedframep-values',
        no_scene_or_test_fit=True,no_RAW_reextraction=True,no_production_writes=True)


def regression(dataset,out,packets,common,records,keys):
    path=ROOT/'eval'/dataset/'fits.npz'
    if not path.exists():return dict(dataset=dataset,status='pending_standard_reference',path=str(path))
    old=np.load(path);mask_errors=int(not np.array_equal(old['training_common_point_mask'],common));maxparam=0.;tested=0
    missing=[]
    for fold in range(5):
        current_path=out/dataset/'index5'/f'fold{fold}'/'fits.npz'
        if not current_path.exists():missing.append(fold);continue
        fits=np.load(current_path)
        for name in NAMES:
            for state in STATES:
                prefix=name+'__fold'+str(fold)+'__'+state;key=name+'__'+state
                for parameter in ['A','C','field']:
                    maxparam=max(maxparam,float(np.max(abs(fits[key+'__'+parameter]-old[prefix+'__'+parameter]))));tested+=1
    metric_error=0.;count_errors=0;checked=0;missing_rows=[]
    reference_rows=ROOT/'eval'/dataset/'per_frame.csv'
    current_rows=out/dataset/'per_frame.csv'
    if reference_rows.exists() and current_rows.exists():
        oldrows=list(csv.DictReader(reference_rows.open(encoding='utf-8-sig')))
        oldmap={(r['key'],r['variant'],r['state'],('all_alphas_common' if r['support']=='all_candidates_common' else 'own_support')):r
            for r in oldrows if r['set_type']=='checker' and r['support'] in ['own_support','all_candidates_common'] and r['variant'] in NAMES}
        newrows=list(csv.DictReader(current_rows.open(encoding='utf-8-sig')))
        for row in newrows:
            if row['protocol']!='index5' or row['set_type']!='checker' or row['method'] not in NAMES:continue
            identity=(row['key'],row['method'],row['state'],row['support'])
            if identity not in oldmap:missing_rows.append(identity);continue
            previous=oldmap[identity];checked+=1
            for metric in METRICS:
                if row[metric] and previous[metric]:metric_error=max(metric_error,abs(float(row[metric])-float(previous[metric])))
                elif bool(row[metric])!=bool(previous[metric]):count_errors+=1
            for new,oldkey in [('requested_points','n_requested'),('input_eligible_points','n_eligible'),('own_inverse_failures','invalid_inverse'),('n_depth_points','n_depth_points')]:
                count_errors+=int(int(row[new])!=int(previous[oldkey]))
    else:missing_rows.append('standard_or_current_perframe_reference_missing')
    passed=maxparam==0 and mask_errors==0 and metric_error==0 and count_errors==0 and not missing and not missing_rows and checked==len(keys)*12
    return dict(dataset=dataset,status='passed' if passed else 'failed',compared_parameter_arrays=tested,
        common_training_mask_mismatch=mask_errors,max_parameter_difference=maxparam,
        checker_metric_rows_checked=checked,expected_checker_metric_rows=len(keys)*12,max_metric_difference=metric_error,
        metric_or_coverage_count_mismatches=count_errors,missing_fit_folds=missing,missing_metric_rows=missing_rows,
        scope='independentstandardE44index5 fixedalpha coefficients/metrics/coverage, exactsameparameterization andcommontrainingmask')


def validate_saved(rows,out,profiles,failures,expected):
    grouped={}
    for row in rows:grouped.setdefault((row['dataset'],row['protocol'],row['fold'],row['key']),[]).append(row)
    errors=0;maxmetric=0.;checked=0
    for (dataset,scheme,fold,key),items in grouped.items():
        path=out/dataset/scheme/f'fold{fold}'/'details'/key.rsplit('/',1)[0]/(key.rsplit('/',1)[1]+'.npz')
        with np.load(path,allow_pickle=False) as p:
            z=p['reference_Z_mm'];eligible=p['eligible'];inverse=p['inverse_valid'];pred=p['predicted_depth_mm'];D=p['D_per_view'];selection=p['selected_profile_indices']
            allobs=np.all(eligible,axis=0);allcommon=allobs&np.all(inverse,axis=(0,1))
            errors+=int(not np.array_equal(allobs,p['all_observation_common_mask']) or not np.array_equal(allcommon,p['all_depth_common_mask']))
            for row in items:
                if row['method'] in NAMES:vi=NAMES.index(row['method']);indices=[vi,vi]
                else:indices=selection[[model_name(g) for g in GAMMAS].index(row['method'])]
                si=STATES.index(row['state']);vi=int(indices[si])
                ownobs=eligible[int(indices[0])]&eligible[int(indices[1])]
                owndepth=ownobs&inverse[int(indices[0]),0]&inverse[int(indices[1]),1]
                obs,depth=(allobs,allcommon) if row['support']=='all_alphas_common' else (ownobs,owndepth)
                errors+=int(row['n_observation_points']!=int(obs.sum()) or row['n_depth_points']!=int(depth.sum()) or
                    row['own_inverse_failures']!=int(np.sum(eligible[vi]&~inverse[vi,si])) or row['selected_alpha']!=ALPHAS[vi])
                if depth.any():
                    delta=pred[vi,si,depth]-z[depth]
                    maxmetric=max(maxmetric,abs(float(np.mean(abs(delta)))-row['mae_mm']),abs(float(np.mean(delta))-row['bias_mm']))
                if obs.any():
                    ds=D[vi,si][:,obs];mad=float(np.median(np.median(abs(ds-np.median(ds,axis=0)[None]),axis=0)))
                    maxmetric=max(maxmetric,abs(mad-row['median_view_MAD_px_per_step']))
                checked+=1
    overlaps=sum(len(set(p['train_keys'])&set(p['test_keys'])) for p in profiles)
    duplicates=0;missing=[]
    for dataset,keys in expected.items():
        for scheme in SCHEMES:
            for method in list(NAMES)+[model_name(g) for g in GAMMAS]:
                selected=[r['key'] for r in rows if r['dataset']==dataset and r['protocol']==scheme and r['method']==method and r['state']=='curve' and r['support']=='own_support' and r['set_type']=='checker']
                duplicates+=len(selected)-len(set(selected))
                absent=sorted(set(keys)-set(selected))
                if absent:missing.append(dict(dataset=dataset,protocol=scheme,method=method,keys=absent))
    result=dict(status='passed' if errors==0 and maxmetric==0 and overlaps==0 and duplicates==0 and not missing and not failures else 'has_failures',
        recomputed_saved_point_packets=len(grouped),recomputed_frame_rows=checked,mask_inverse_or_selection_count_errors=errors,
        MAE_bias_viewMAD_max_absolute_recalculation_difference=maxmetric,train_test_source_overlaps=overlaps,
        duplicate_primary_checker_keys=duplicates,missing_primary_checker_frames=missing,fit_failures=failures,
        actual_geometry_fit_and_field_sampling='eachalphaactualsidecoordinates; no blendedpositions',real_diagnostic_not_independent=True)
    dump(out/'point_validation.json',result)
    return result


def plot_results(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    profiles=summary['selection_profiles'];folds=sorted({(p['dataset'],p['protocol'],p['fold']) for p in profiles})
    matrix=np.empty((len(folds),6))
    for i,(dataset,scheme,fold) in enumerate(folds):
        for si,state in enumerate(STATES):
            for gi,gamma in enumerate(GAMMAS):
                r=next(p for p in profiles if (p['dataset'],p['protocol'],p['fold'],p['state'],p['gamma'])==(dataset,scheme,fold,state,gamma))
                matrix[i,si*3+gi]=r['selected_alpha']
    fig,ax=plt.subplots(figsize=(8,max(5,len(folds)*.18)))
    cmap=ListedColormap(['#d9e7f4','#68a3be','#164761']);norm=BoundaryNorm([-.25,.25,.75,1.25],3)
    image=ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto')
    ax.set_xticks(range(6),['curve γ0','curve γ.1','curve γ1','field γ0','field γ.1','field γ1'])
    ax.set_yticks(range(len(folds)),[d.replace('2026','').replace('2025','')+' '+s+' f'+str(f) for d,s,f in folds],fontsize=7)
    ax.set_title('Training-only selected alpha; each choice frozen for the whole fold')
    fig.colorbar(image,ax=ax,ticks=[0,.5,1],label='discrete White template amplitude alpha')
    fig.tight_layout();fig.savefig(out/'selected_alpha_by_fold.png',dpi=150);plt.close(fig)
    datasets=summary['requested_datasets'];methods=list(NAMES)+[model_name(g) for g in GAMMAS]
    fig,axes=plt.subplots(3,len(datasets),figsize=(3.3*len(datasets),8.5),squeeze=False)
    for row,scheme in enumerate(SCHEMES):
        for col,dataset in enumerate(datasets):
            ax=axes[row,col]
            for state,color in [('curve','#3a73ac'),('field','#ac4a32')]:
                values=[]
                for method in methods:
                    r=next((r for r in summary['results'] if (r['dataset'],r['protocol'],r['method'],r['state'],r['support'])==(dataset,scheme,method,state,'all_alphas_common')),None)
                    values.append(r['mae_mm'] if r and r['mae_mm'] is not None else np.nan)
                ax.plot(range(6),values,'o-',color=color,label=state)
            ax.set_xticks(range(6),['α0','α.5','α1','γ0','γ.1','γ1'],fontsize=8);ax.set_yscale('log');ax.grid(alpha=.2)
            ax.set_title(dataset.replace('2026','').replace('2025','')+' '+scheme,fontsize=10)
            if col==0:ax.set_ylabel('held-out frame-mean MAE (mm), log scale')
    axes[0,0].legend(fontsize=8);fig.suptitle('Identical all-alpha/curve/field point support; positive depth tails retained',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'heldout_same_support.png',dpi=150);plt.close(fig)


def finalize_saved(out):
    """Read-only aggregation of completed fits; no alpha selection or refitting."""
    import pandas as pd
    rows=pd.read_csv(out/'per_frame.csv',dtype={'dataset':str});paired=pd.read_csv(out/'paired_frame.csv',dtype={'dataset':str})
    coverage=pd.read_csv(out/'coverage.csv',dtype={'dataset':str});summary=e40.load(out/'summary.json')
    real=rows[rows.set_type=='real'].copy();realpairs=paired[paired.set_type=='real'].copy()
    identity=['dataset','protocol','key','method','state','support']
    frame_rows=[]
    for key,group in real.groupby(identity,sort=True):
        item=dict(zip(identity,key));item.update(source_frame_fold_evaluations=len(group),
            requested_points=int(group.requested_points.iloc[0]),
            mean_depth_points_per_fit=float(group.n_depth_points.mean()),
            minimum_depth_points_across_fits=int(group.n_depth_points.min()),
            zero_depth_fit_rows=int((group.n_depth_points==0).sum()),
            maximum_positive_prediction_mm=float(group.positive_prediction_max_mm.max()))
        for metric in METRICS:item[metric]=float(group[metric].mean()) if group[metric].notna().any() else None
        frame_rows.append(item)
    write_csv(out/'real_source_frame_collapsed.csv',frame_rows)
    real_results=[]
    frame_table=pd.DataFrame(frame_rows)
    for key,group in frame_table.groupby(['dataset','protocol','method','state','support'],sort=True):
        item=dict(zip(['dataset','protocol','method','state','support'],key));item.update(
            unique_real_source_frames=len(group),frame_fold_evaluations=int(group.source_frame_fold_evaluations.sum()),
            requested_unique_source_points=int(group.requested_points.sum()),
            mean_depth_points_per_source_fit=float(group.mean_depth_points_per_fit.mean()),
            source_frames_with_any_zero_depth_fit=int((group.zero_depth_fit_rows>0).sum()),
            maximum_positive_prediction_mm=float(group.maximum_positive_prediction_mm.max()),
            aggregation='first average the frozen-fit evaluations within each ordinary/mixed-scene source frame, then average source frames; diagnostic only')
        for metric in METRICS:item[metric]=float(group[metric].mean()) if group[metric].notna().any() else None
        real_results.append(item)
    write_csv(out/'real_diagnostic_results.csv',real_results)
    real_pair_frames=[]
    for key,group in realpairs.groupby(identity,sort=True):
        item=dict(zip(identity,key));item['source_frame_fold_evaluations']=len(group)
        for metric in METRICS:
            values=group['delta_'+metric];item['delta_'+metric]=float(values.mean()) if values.notna().any() else None
        real_pair_frames.append(item)
    write_csv(out/'real_source_frame_paired_collapsed.csv',real_pair_frames)
    real_pair_summary=[];pair_table=pd.DataFrame(real_pair_frames)
    for key,group in pair_table.groupby(['dataset','protocol','method','state','support'],sort=True):
        for metric in METRICS:
            values=group['delta_'+metric].dropna().to_numpy()
            item=dict(zip(['dataset','protocol','method','state','support'],key));item.update(metric=metric,
                unique_real_source_frames=len(group),scored_source_frames=len(values),
                mean_delta=float(np.mean(values)) if len(values) else None,
                median_delta=float(np.median(values)) if len(values) else None,
                source_frame_wins=int(np.sum(values<0)),source_frame_ties=int(np.sum(values==0)),
                inference='diagnostic; no p value from repeated frame-fold rows')
            real_pair_summary.append(item)
    write_csv(out/'real_paired_diagnostic.csv',real_pair_summary)
    objective=[]
    for row in summary['selection_profiles']:
        if row['gamma']!=0:continue
        geom=np.asarray(row['geometry_losses']);white=np.asarray(row['white_losses'])
        # A diagnostic breakpoint of the preregistered affine score, never a
        # new gamma tuned to held-out metrics.
        ratios=[max(0.,float((geom[2]-geom[i])/(white[i]-white[2]))) for i in [0,1]]
        objective.append(dict(dataset=row['dataset'],protocol=row['protocol'],fold=row['fold'],state=row['state'],
            geometry_loss_alpha0=geom[0],geometry_loss_alpha_half=geom[1],geometry_loss_alpha1=geom[2],
            white_loss_alpha0=white[0],white_loss_alpha_half=white[1],white_loss_alpha1=white[2],
            geometry_loss_range=float(np.ptp(geom)),full_template_score_break_even_gamma=max(ratios),
            breakpoint_scope='training-objective diagnostic only; fixed gamma .1/1 were declared before scoring'))
    write_csv(out/'training_objective_separation.csv',objective)
    matchkeys=['dataset','protocol','fold','key','state','support']
    full=rows[rows.method=='local_full_current'];checks=[]
    for name in ['profile_gamma0p1','profile_gamma1p0']:
        profile=rows[rows.method==name];joined=profile.merge(full,on=matchkeys,suffixes=('_profile','_full'),validate='one_to_one')
        maximum=0.;errors=0
        for metric in list(METRICS)+['n_observation_points','n_depth_points','A','C']:
            x=joined[metric+'_profile'];y=joined[metric+'_full']
            errors+=int((x.isna()!=y.isna()).sum())
            delta=(x-y).abs().dropna();maximum=max(maximum,float(delta.max()) if len(delta) else 0.)
        checks.append(dict(method=name,compared_frame_rows=len(joined),expected_frame_rows=len(profile),
            numerical_max_difference=maximum,missing_value_mismatches=errors,
            passed=len(joined)==len(profile) and maximum==0 and errors==0))
    countrows=rows[['dataset','key','set_type']].drop_duplicates()
    checker_coverage=[]
    c=coverage[(coverage.set_type=='checker')&(coverage.protocol=='index5')&(coverage.state=='curve')]
    for (dataset,method),group in c.groupby(['dataset','method'],sort=True):
        checker_coverage.append(dict(dataset=dataset,method=method,source_frames=len(group),
            requested_points=int(group.requested_points.sum()),input_eligible_points=int(group.input_eligible_points.sum()),
            allalpha_curvefield_common_points=int(group.allalpha_curvefield_shared_positive_points.sum()),
            center_detection_failures=int(group.center_detection_or_transport_failures.sum()),
            any_side_detection_failures=int(group.any_side_detection_failures.sum()),
            invalid_reference_points=int(group.invalid_reference_points.sum()),inverse_failures=int(group.inverse_failures.sum())))
    write_csv(out/'checker_source_coverage.csv',checker_coverage)
    supplement=dict(unique_source_frames=len(countrows),unique_checker_source_frames=int((countrows.set_type=='checker').sum()),
        unique_real_source_frames=int((countrows.set_type=='real').sum()),
        source_frame_counts=countrows.groupby(['dataset','set_type']).size().rename('frames').reset_index().to_dict('records'),
        real_results=real_results,real_paired=real_pair_summary,checker_source_coverage=checker_coverage,
        training_objective_separation=objective,weighted_profile_full_identity=checks,
        inference='ordinary/mixed-scene frame-fold rows collapsed to source frames before diagnostic summaries; checker inference remains the saved primary result',
        no_refit_or_new_selection=True)
    dump(out/'diagnostic_summary.json',supplement)
    summary['diagnostic_summary_path']=str((out/'diagnostic_summary.json').resolve())
    summary['counts'].update(unique_source_frames=len(countrows),unique_real_source_frames=int((countrows.set_type=='real').sum()))
    summary['weighted_profile_full_identity']=checks
    dump(out/'summary.json',summary)
    plot_profile_deltas(summary,out)
    print(json.dumps(dict(unique_source_frames=len(countrows),unique_real_source_frames=int((countrows.set_type=='real').sum()),
        full_template_max_training_break_even_gamma=max(row['full_template_score_break_even_gamma'] for row in objective),
        weighted_profile_full_identity=checks)),flush=True)


def plot_profile_deltas(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    datasets=summary['requested_datasets'];fig,axes=plt.subplots(2,3,figsize=(13,6.3),sharey=True)
    x=np.arange(len(datasets))
    for si,state in enumerate(STATES):
        for pi,scheme in enumerate(SCHEMES):
            ax=axes[si,pi]
            for method,offset,color,label in [('profile_gamma0p0',-.18,'#3277a5','geometry only γ0'),
                    ('profile_gamma0p1',.18,'#c26b3c','White-weighted γ.1 = fixed α1')]:
                delta=[]
                for dataset in datasets:
                    row=next(r for r in summary['paired_checker'] if
                        (r['dataset'],r['protocol'],r['state'],r['method'],r['support'],r['metric'])==
                        (dataset,scheme,state,method,'all_alphas_common','mae_mm'))
                    delta.append(row['mean_delta'])
                bars=ax.bar(x+offset,delta,.34,color=color,label=label)
                for bar,value in zip(bars,delta):
                    ax.annotate(f'{value:+.3f}',(bar.get_x()+bar.get_width()/2,value),
                        xytext=(0,(3 if offset<0 else 12) if value>=0 else (-10 if offset<0 else -19)),
                        textcoords='offset points',ha='center',fontsize=7)
            ax.axhline(0,color='#333333',lw=.8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            ax.set_ylim(-.55,.85)
            ax.set_xticks(x,['1031','1222','0524','0526','0526_2']);ax.set_title(state+' / '+scheme)
            if pi==0:ax.set_ylabel('paired frame-mean ΔMAE (mm)')
    axes[0,0].legend(fontsize=7,loc='upper left');fig.suptitle('Training-selected profile minus ideal baseline; identical points, negative improves')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/'profile_samepoint_delta.png',dpi=160);plt.close(fig)


def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True);threadpool_limits(1);bridge._robust_linear=fast_robust_linear
    specs=e40.candidate_specs(args.root/'candidate_manifest.json',args.datasets)
    rows=[];paired=[];coverage=[];profiles=[];fitsmeta=[];failures=[];anchors=[];expected={}
    for dataset in args.datasets:
        packets,common,records,keys,groups=load_data(dataset,args.root,specs[dataset]);white,whiteinfo=load_white_prior(dataset,specs[dataset])
        expected[dataset]=keys
        dump(out/dataset/'groups_prefit.json',groups);dump(out/dataset/'white_prior.json',whiteinfo)
        dsrows=[];dspaired=[];dscov=[]
        for scheme in SCHEMES:
            assignment=groups['groups'][scheme]
            for fold in sorted(set(assignment.values())):
                train_keys=[k for k in keys if assignment[k]!=fold];test_keys=[k for k in keys if assignment[k]==fold]
                train=np.array([assignment[keys[int(i)]]!=fold for i in packets[0]['corner_frame_index']])&common
                folder=out/dataset/scheme/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
                try:fits,losses,selected,info,selection=fit_fold(packets,train,train_keys,white)
                except Exception as exc:
                    failure=dict(dataset=dataset,protocol=scheme,fold=fold,train_keys=train_keys,test_keys=test_keys,
                        train_points=int(train.sum()),error=repr(exc),action='fixedgridprofilefoldfailed;no alpha/statefallback')
                    failures.append(failure);dump(folder/'failure.json',failure);continue
                arrays=dict(train_point_mask=train,training_common_point_mask=common,uv_vu=packets[0]['uv_vu'],
                    training_geometry_loss=losses,white_prior_losses=white,selected_profile_indices=np.array([selected[g] for g in GAMMAS]))
                for vi,name in enumerate(NAMES):
                    for si,state in enumerate(STATES):
                        for parameter in ['A','C','field']:arrays[name+'__'+state+'__'+parameter]=np.asarray(fits[vi,si][parameter])
                np.savez_compressed(folder/'fits.npz',**arrays)
                enriched=[dict(dataset=dataset,protocol=scheme,fold=fold,train_keys=train_keys,test_keys=test_keys,**p) for p in selection]
                profiles.extend(enriched)
                for item in info:fitsmeta.append(dict(dataset=dataset,protocol=scheme,fold=fold,train_keys=train_keys,test_keys=test_keys,**item))
                dump(folder/'fit_info.json',dict(fits=info,profiles=enriched,no_test_or_real_in_fit=True,train_keys=train_keys,test_keys=test_keys))
                for record in records:
                    if record['set_type']=='checker' and record['key'] not in test_keys:continue
                    rr,pp,cc=evaluate_record(record,fits,selected,dataset,scheme,fold,out);dsrows.extend(rr);dspaired.extend(pp);dscov.extend(cc)
                print('E44profile',dataset,scheme,fold,'train',int(train.sum()),'selected',selected,flush=True)
        write_csv(out/dataset/'per_frame.csv',dsrows);write_csv(out/dataset/'paired_frame.csv',dspaired);write_csv(out/dataset/'coverage.csv',dscov)
        anchor=regression(dataset,out,packets,common,records,keys);anchors.append(anchor);dump(out/dataset/'index5_regression.json',anchor)
        rows.extend(dsrows);paired.extend(dspaired);coverage.extend(dscov)
        del packets,records;gc.collect()
    write_csv(out/'per_frame.csv',rows);write_csv(out/'paired_frame.csv',paired);write_csv(out/'coverage.csv',coverage)
    dump(out/'fit_metadata.json',fitsmeta);dump(out/'selection_profiles.json',profiles)
    summary=summarize_rows(rows,paired,profiles,failures,args.datasets);summary['standard_index5_regression']=anchors
    summary['counts']=dict(requested_datasets=len(args.datasets),expected_split_folds=len(args.datasets)*11,
        successful_split_folds=len(profiles)//6,geometry_fits=len(fitsmeta),selection_choices=len(profiles),
        primary_checker_source_frames=sum(map(len,expected.values())),primary_checker_frame_rows=sum(r['set_type']=='checker' for r in rows),
        real_perfold_diagnostic_frame_rows=sum(r['set_type']=='real' for r in rows))
    summary['point_validation']=validate_saved(rows,out,profiles,failures,expected)
    dump(out/'summary.json',summary)
    write_csv(out/'all_results.csv',summary['results']);write_csv(out/'paired_checker.csv',summary['paired_checker'])
    plot_results(summary,out)
    finalize_saved(out)


def selfcheck(out):
    bridge._robust_linear=fast_robust_linear;threadpool_limits(1)
    loss=normalized_soft_l1(np.array([.3]),.3)
    if loss!=float(2*(np.sqrt(2)-1)):raise AssertionError('normalized loss differs')
    tie=choose_profile([1,1,1],[2,2,2],1)[0]
    if tie!=0:raise AssertionError('alpha tie-break differs')
    rng=np.random.default_rng(440);n=210;uv=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]],float)
    center=rng.uniform([10,10],[690,490],(n,2));z=rng.uniform(600,1600,n);train=np.arange(n)<150
    packets=[]
    for alpha in ALPHAS:
        side=center[None]+(-2400/z+1)[None,:,None]*uv[:,None,::-1]
        side=side+alpha*np.array([.02,-.01])+rng.normal(0,.001,side.shape)
        packets.append(dict(center_xy=center.copy(),side_xy=side,depth_mm=z.copy(),uv_vu=uv,valid=np.ones((8,n),bool),
            image_shape_hw=np.array([500,700]),corner_frame_index=np.arange(n)//30))
    fit0,loss0,selection0,_,_=fit_fold(packets,train,['a','b','c','d','e'],np.array([2.,1.,.5]))
    changed=[dict(p,center_xy=p['center_xy'].copy(),side_xy=p['side_xy'].copy(),depth_mm=p['depth_mm'].copy()) for p in packets]
    for p in changed:p['side_xy'][:,~train]+=113;p['center_xy'][~train]-=75;p['depth_mm'][~train]*=7
    fit1,loss1,selection1,_,_=fit_fold(changed,train,['a','b','c','d','e'],np.array([2.,1.,.5]))
    maximum=max(float(np.max(abs(np.asarray(fit0[k][param])-np.asarray(fit1[k][param])))) for k in fit0 for param in ['A','C','field'])
    if maximum!=0 or not np.array_equal(loss0,loss1) or selection0!=selection1:raise AssertionError('test mutation influenced training profile')
    result=dict(normalized_loss_anchor=loss,lower_alpha_tie_index=tie,test_mutation_parameter_max_difference=maximum,
        train_loss_identical=bool(np.array_equal(loss0,loss1)),selection_identical=selection0==selection1,
        actual_side_coordinates_used=True,no_coordinates_blended=True)
    dump(out/'selfcheck.json',result);print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--datasets',nargs='+',default=list(e40.DATASETS));parser.add_argument('--selfcheck',action='store_true')
    parser.add_argument('--anchors-only',action='store_true')
    parser.add_argument('--finalize-only',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.selfcheck:selfcheck(args.out)
    elif args.finalize_only:finalize_saved(args.out)
    elif args.anchors_only:
        specs=e40.candidate_specs(args.root/'candidate_manifest.json',args.datasets);anchors=[]
        for dataset in args.datasets:
            packets,common,records,keys,_=load_data(dataset,args.root,specs[dataset]);anchor=regression(dataset,args.out,packets,common,records,keys)
            anchors.append(anchor);dump(args.out/dataset/'index5_regression.json',anchor)
        summary=e40.load(args.out/'summary.json');summary['standard_index5_regression']=anchors;dump(args.out/'summary.json',summary)
        print(json.dumps(anchors),flush=True)
    else:run(args)


if __name__=='__main__':main()
