"""Bounded probe of the EXISTING production paraboloid MLA branch.

The original process_full_image(paraboloid) runs only on small synthetic/anchor
images. Real White uses165declaredcells and exactly the source batch formula.
Failed source results return coarse coordinates; these are NEVER estimates.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import cv2
import numpy as np
from loguru import logger

REPO=Path(__file__).resolve().parents[3]
from algorithms.raw_calib.mla_calibration import (process_full_image,calc_parabolic_template,detect_peaks_nms)
from scripts.calibration_validation.common.mla_local_refine_e40 import render_integrated,read_image,dump,csvwrite,q

ROOT=RUNS_ROOT / 'calibration/20261010_mla_phase_e42'
OUT=ROOT/'paraboloid'
E41=RUNS_ROOT / 'calibration/20261010_mla_components_e41/exposure/v2_nms9'
DATASETS=['20251222','20260319','20260524','20260526','20260526_2']
PROTOCOL=dict(
    method='existing mla_calibration.process_full_image(refine_method=paraboloid,refine_size=11), defaultcontrast2/relativeRMSE.15',
    coarse='original9x9 parabolic template radius4, NCC>.5, original full9x9NMS; nearest declared identity within4rawpx',
    source_formula='unweighted11x11 quadratic least squares; negative-definite Hessian, vertex abs<=6.5, range>=2, relativeRMSE<=.15; sourcefloat32vertex/output rounding',
    synthetic='actual production process_full_image on243E40area-integrated9x9phase x3scenario images; only actual central-cell output matched',
    real='exact165cell_indices from E42 white_validation.npz; each source middle of three fixed exposure labels; no all-lenslet refinement',
    failure='success=False sourcecoarsefallback discarded; canonicalcenterNaN,fullrequesteddenominatorretained; no threshold adjustment',
    support='own production+identity coverage and circle-common coverage separately; rawDN saturation/contrast preserved, no extra flatfield',
    coordinates='native raw XY0,declaredcellidentity unchanged; compare image-defined circle/paraboloid centers, not opticaltruth',
    boundary='11x11 quadratic dome is a different intensity-shape model from circle edge, continuous-circle resampling, or integrated pupil model',
)


def batch_formula(patches,coarse_xy):
    """Source-equivalent algebra and float32 xp/yp/fx/fy storage semantics."""
    patches=np.asarray(patches,np.float32);coarse=np.asarray(coarse_xy)
    n=len(patches);yy,xx=np.mgrid[-5:6,-5:6];x=xx.flatten();y=yy.flatten()
    A=np.column_stack([x*x,y*y,x*y,x,y,np.ones_like(x)]);pinv=np.linalg.pinv(A)
    z=patches.reshape(n,-1);coeff=z@pinv.T
    a,b,c,d,e=coeff[:,:5].T;denom=4*a*b-c*c
    hessian=(a<0)&(b<0)&(denom>0);spread=z.max(1)-z.min(1);contrast=spread>=2
    active=hessian&contrast;xp=np.zeros(n,np.float32);yp=np.zeros(n,np.float32)
    xp[active]=(c[active]*e[active]-2*b[active]*d[active])/denom[active]
    yp[active]=(c[active]*d[active]-2*a[active]*e[active])/denom[active]
    boundary=(abs(xp)<=6.5)&(abs(yp)<=6.5)
    fit=coeff@A.T;relative=np.sqrt(np.mean((z-fit)**2,axis=1))/np.maximum(spread,1e-6)
    residual=relative<=.15;finite=np.isfinite(z).all(1)
    success=active&boundary&residual&finite
    # fx_all/fy_all in process_full_image are float32, including addition of
    # integer raw positions. Preserve this rather than silently improving dtype.
    center=np.column_stack([np.asarray(coarse[:,0]+xp,np.float32),np.asarray(coarse[:,1]+yp,np.float32)]).astype(float)
    center[~success]=np.nan
    reason=np.full(n,'valid',dtype='U28')
    reason[~residual]='relative_RMSE';reason[~boundary]='vertex_boundary'
    reason[~hessian]='not_negative_Hessian';reason[~contrast]='low_contrast';reason[~finite]='nonfinite'
    return dict(center=center,success=success,reason=reason,relative_rmse=relative,contrast_range=spread,
        hessian_ok=hessian,contrast_ok=contrast,boundary_ok=boundary,residual_ok=residual,
        coefficients=coeff,vertex_xy=np.c_[xp,yp])


def choose_declared_output(results,seed):
    candidates=[]
    for r in results:
        distance=np.linalg.norm(np.asarray(r[:2])-seed)
        if distance<=4:candidates.append((distance,r))
    if not candidates:return None
    return min(candidates,key=lambda r:r[0])[1]


def diagnostics_for_output(image,result):
    if result is None:return None
    x,y=np.asarray(result[:2],int)
    patch=image[y-5:y+6,x-5:x+6]
    return batch_formula(patch[None],np.array([[x,y]]))


def synthetic_probe():
    rows=[];anchor_errors=[];success_mismatch=0
    logger.disable('algorithms.raw_calib.mla_calibration')
    for scenario in ['disk','gradient','cat_eye']:
        for py in np.linspace(-.45,.45,9):
            for px in np.linspace(-.45,.45,9):
                image,truth,aperture,intensity=render_integrated((px,py),scenario)
                seed=truth+[.2,-.16]
                actual=process_full_image(image,refine_method='paraboloid')
                selected=choose_declared_output(actual,seed)
                item=dict(scenario=scenario,phase_x=float(px),phase_y=float(py),method='production_paraboloid',
                    requested=1,declared_coarse_found=selected is not None,source_success=False,valid=False,
                    reason='no_declared_NCC_peak',center_x=None,center_y=None,parent_center_error_px=None,
                    aperture_center_error_px=None,intensity_center_error_px=None,relative_rmse=None)
                if selected is not None:
                    d=diagnostics_for_output(image,selected);success=bool(selected[5]);calculated=bool(d['success'][0])
                    success_mismatch+=success!=calculated
                    identity=success and np.linalg.norm(np.asarray(selected[2:4])-seed)<4
                    item.update(coarse_x=int(selected[0]),coarse_y=int(selected[1]),source_success=success,valid=identity,
                        reason='valid' if identity else ('declared_identity_radius' if success else str(d['reason'][0])),
                        relative_rmse=float(d['relative_rmse'][0]),hessian_ok=bool(d['hessian_ok'][0]),
                        contrast_ok=bool(d['contrast_ok'][0]),vertex_boundary_ok=bool(d['boundary_ok'][0]))
                    if success:anchor_errors.append(float(np.max(abs(d['center'][0]-selected[2:4]))))
                    if identity:
                        center=np.asarray(selected[2:4]);item.update(center_x=float(center[0]),center_y=float(center[1]),
                            parent_center_error_px=float(np.linalg.norm(center-truth)),
                            aperture_center_error_px=float(np.linalg.norm(center-aperture)),intensity_center_error_px=float(np.linalg.norm(center-intensity)))
                rows.append(item)
    # A broad isolated smooth spot verifies the success path even when the
    # dense9px neighboring-pupil benchmark rejects every11px quadratic patch.
    yy,xx=np.indices((39,39),dtype=float);truth=np.array([19.23,18.81])
    image=(10+180*np.exp(-((xx-truth[0])**2+(yy-truth[1])**2)/(2*5.0**2))).astype(np.float32)
    actual=process_full_image(image,refine_method='paraboloid');selected=choose_declared_output(actual,truth)
    if selected is None:raise AssertionError('smooth isolated positive anchor not detected')
    calculated=diagnostics_for_output(image,selected)
    positive=dict(source_success=bool(selected[5]),batch_success=bool(calculated['success'][0]),
        source_center=np.asarray(selected[2:4]) if selected[5] else None,
        batch_center=calculated['center'][0] if calculated['success'][0] else None,
        relative_rmse=float(calculated['relative_rmse'][0]),
        center_error_raw_px=float(np.linalg.norm(np.asarray(selected[2:4])-truth)) if selected[5] else None,
        comparison='separate isolated Gaussian sigma5, not one of the243dense-MLA benchmark cases')
    if not selected[5] or not calculated['success'][0]:raise AssertionError('positive-path source anchor failed')
    positive['source_batch_max_abs_difference_raw_px']=float(np.max(abs(calculated['center'][0]-selected[2:4])))
    anchor_errors.append(positive['source_batch_max_abs_difference_raw_px'])
    if success_mismatch or max(anchor_errors,default=0)>0:raise AssertionError('source quadratic numerical anchor mismatch')
    prior=list(csv.DictReader((ROOT/'synthetic/per_phase.csv').open(encoding='utf-8-sig')))
    comparison=[]
    for scenario in ['disk','gradient','cat_eye']:
        selected=[r for r in rows if r['scenario']==scenario]
        comparison.append(dict(scenario=scenario,method='production_paraboloid',requested=len(selected),
            valid=sum(r['valid'] for r in selected),error=q([r['parent_center_error_px'] for r in selected if r['valid']]),
            failures=dict(Counter(r['reason'] for r in selected if not r['valid']))))
        for method in sorted(set(r['method'] for r in prior)):
            same=[r for r in prior if r['scenario']==scenario and r['method']==method]
            valid=[r for r in same if r['valid']=='True']
            comparison.append(dict(scenario=scenario,method=method,requested=len(same),valid=len(valid),
                error=q([float(r['parent_center_error_px']) for r in valid]),
                comparison_source='existingE42syntheticper_phase.csv, same renderer/phases; no new fit, own support'))
    csvwrite(OUT/'synthetic_per_phase.csv',rows)
    result=dict(protocol=PROTOCOL,requested_cases=len(rows),comparison=comparison,isolated_smooth_positive_control=positive,
        anchors=dict(source_vs_batch_success_mismatch=success_mismatch,max_success_center_difference_raw_px=max(anchor_errors,default=0)))
    dump(OUT/'synthetic_summary.json',result)
    print(json.dumps(dict(synthetic=[r for r in comparison if r['method']=='production_paraboloid'],positive=positive),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x),flush=True)
    return result


def declared_coarse(correlation,seeds):
    n=len(seeds);coarse=np.full((n,2),np.nan);scores=np.full(n,np.nan);reason=np.full(n,'no_declared_NCC_peak',dtype='U32')
    h,w=correlation.shape
    for k,seed in enumerate(seeds):
        x0,y0=np.floor(seed-8).astype(int);x1,y1=np.ceil(seed).astype(int)
        x0=max(0,x0);y0=max(0,y0);x1=min(w-1,x1);y1=min(h-1,y1)
        ex0=max(0,x0-4);ey0=max(0,y0-4);ex1=min(w,x1+5);ey1=min(h,y1+5)
        py,px=detect_peaks_nms(correlation[ey0:ey1,ex0:ex1],.5,9)
        px=px+ex0;py=py+ey0
        allowed=(px>=x0)&(px<=x1)&(py>=y0)&(py<=y1)
        centers=np.c_[px+4,py+4]
        distance=np.linalg.norm(centers-seed,axis=1)
        index=np.flatnonzero(allowed&(distance<=4))
        if not len(index):continue
        selected=index[np.argmin(distance[index])];coarse[k]=centers[selected];scores[k]=correlation[py[selected],px[selected]];reason[k]='coarse_found'
    return coarse,scores,reason


def real_probe(dataset):
    path=E41/dataset;metadata=json.loads((path/'metadata.json').read_text());source=np.load(path/'observations.npz')
    validation=np.load(ROOT/'white'/dataset/'white_validation.npz')
    ids=validation['cell_indices'];rc=source['cell_rc'][ids];seeds=source['seeds_xy'][ids]
    if len(ids)!=165 or not np.array_equal(rc,validation['cell_rc']):raise AssertionError('White fixed identity anchor failed')
    exposure=metadata['source_white_exposures'][1];image=read_image(exposure['path'])
    template=calc_parabolic_template(9,4.)
    correlation=cv2.matchTemplate(np.asarray(image,np.float32),template,cv2.TM_CCOEFF_NORMED)
    coarse,scores,reasons=declared_coarse(correlation,seeds);del correlation
    found=np.isfinite(coarse).all(1);indices=np.flatnonzero(found)
    patches=np.stack([np.asarray(image[int(coarse[j,1])-5:int(coarse[j,1])+6,int(coarse[j,0])-5:int(coarse[j,0])+6],np.float32) for j in indices]) if len(indices) else np.empty((0,11,11),np.float32)
    fitted=batch_formula(patches,coarse[indices]);centers=np.full((165,2),np.nan);valid=np.zeros(165,bool);source_success=np.zeros(165,bool)
    residual=np.full(165,np.nan);contrast=np.full(165,np.nan);peak=np.full(165,np.nan);saturated=np.zeros(165,bool)
    hess=np.zeros(165,bool);boundary=np.zeros(165,bool)
    source_success[indices]=fitted['success'];residual[indices]=fitted['relative_rmse'];contrast[indices]=fitted['contrast_range']
    peak[indices]=patches.max((1,2));saturated[indices]=np.any(patches>=250,axis=(1,2));hess[indices]=fitted['hessian_ok'];boundary[indices]=fitted['boundary_ok']
    identity=fitted['success']&(np.linalg.norm(fitted['center']-seeds[indices],axis=1)<4)
    valid[indices]=identity;centers[indices[identity]]=fitted['center'][identity]
    reasons[indices]=fitted['reason'];reasons[indices[fitted['success']&~identity]]='declared_identity_radius'
    circle=source['xy'][1,ids];circlevalid=source['valid'][1,ids];circlecoarse=source['coarse_xy'][1,ids]
    common=valid&circlevalid;bothcoarse=found&np.isfinite(circlecoarse).all(1)
    # Real source-process replay on at most five tiny17x17 ROIs. Compare in
    # exactly the same LOCAL coordinates to avoid confounding globalfloat32
    # coordinate rounding with a numerical formula implementation mismatch.
    anchors=[]
    for j in indices[::max(1,len(indices)//5)][:5]:
        cx,cy=coarse[j].astype(int);left,top=cx-8,cy-8;roi=np.asarray(image[top:top+17,left:left+17],np.float32)
        chosen=choose_declared_output(process_full_image(roi,refine_method='paraboloid'),seeds[j]-[left,top])
        if chosen is None:anchors.append(dict(index=int(j),found=False));continue
        local=diagnostics_for_output(roi,chosen);suc=bool(chosen[5]);same=suc==bool(local['success'][0])
        delta=float(np.max(abs(np.asarray(chosen[2:4])-local['center'][0]))) if suc else None
        if not same or (delta is not None and delta>0):raise AssertionError('real ROI source formula anchor failed')
        anchors.append(dict(index=int(j),found=True,source_success=suc,batch_success=bool(local['success'][0]),max_success_center_difference_local_px=delta))
    np.savez_compressed(OUT/f'{dataset}_white.npz',cell_indices=ids,cell_rc=rc,seeds_xy=seeds,coarse_xy=coarse,ncc=scores,
        center_xy=centers,valid=valid,source_success=source_success,reason=reasons,relative_rmse=residual,
        contrast_range=contrast,peak=peak,saturated=saturated,hessian_ok=hess,boundary_ok=boundary,
        circle_xy=circle,circle_valid=circlevalid,circle_coarse_xy=circlecoarse,common=common)
    rows=[]
    for j in range(165):
        rows.append(dict(dataset=dataset,source_index=int(ids[j]),row=int(rc[j,0]),col=int(rc[j,1]),exposure_label=exposure['label'],
            coarse_found=bool(found[j]),source_success=bool(source_success[j]),valid=bool(valid[j]),reason=str(reasons[j]),
            coarse_x=coarse[j,0],coarse_y=coarse[j,1],center_x=centers[j,0],center_y=centers[j,1],
            ncc_score=scores[j],relative_rmse=residual[j],contrast_range=contrast[j],peak_dn=peak[j],saturated=bool(saturated[j]),
            negative_hessian=bool(hess[j]),vertex_boundary=bool(boundary[j]),circle_valid=bool(circlevalid[j]),
            common=bool(common[j]),paraboloid_minus_circle_distance_px=float(np.linalg.norm(centers[j]-circle[j])) if common[j] else None))
    result=dict(dataset=dataset,protocol=PROTOCOL,exposure=exposure,raw_shape=list(image.shape),requested=165,
        found_coarse=int(found.sum()),source_success=int(source_success.sum()),valid=int(valid.sum()),
        failures=dict(Counter(reasons[~valid].tolist())),all_found_relative_rmse=q(residual),
        hessian_failed=int(np.sum(found&~hess)),residual_failed=int(np.sum(found&(residual>.15))),
        circle_valid=int(circlevalid.sum()),common=int(common.sum()),
        difference_to_circle_not_truth_px=q(np.linalg.norm(centers[common]-circle[common],axis=1)),
        same_actual_coarse=int(np.sum(bothcoarse&np.all(coarse==circlecoarse,axis=1))),
        different_actual_coarse=int(np.sum(bothcoarse&np.any(coarse!=circlecoarse,axis=1))),
        source_ROI_formula_anchors=anchors,exact_identity_indices_match=True,
        production_saturation_policy='paraboloid default has no saturation threshold; saturation flagged; circle-common comparison keepscirclequalification')
    dump(OUT/f'{dataset}_summary.json',result)
    print(json.dumps(dict(dataset=dataset,requested=165,found=result['found_coarse'],valid=result['valid'],reasons=result['failures'],
        rmse=result['all_found_relative_rmse'],common=result['common'])),flush=True)
    return result,rows


def main():
    OUT.mkdir(parents=True,exist_ok=True);started=time.perf_counter();synthetic=synthetic_probe();real=[];rows=[]
    for dataset in DATASETS:
        result,records=real_probe(dataset);real.append(result);rows.extend(records)
    csvwrite(OUT/'white_per_cell.csv',rows)
    summary=dict(protocol=PROTOCOL,synthetic=synthetic,white=real,counts=dict(synthetic_requested=243,white_requested=825,
        white_valid=sum(r['valid'] for r in real),white_circle_common=sum(r['common'] for r in real)),seconds=time.perf_counter()-started,
        no_new_grid_generated=True,no_scene_scores_read=True,no_production_changes=True)
    dump(OUT/'summary.json',summary);print(json.dumps(dict(completed=True,counts=summary['counts'],seconds=summary['seconds'])),flush=True)


def validate_saved():
    summary=json.loads((OUT/'summary.json').read_text());rows=[];anchor_rows=[]
    for d in summary['white']:
        packet=np.load(OUT/f"{d['dataset']}_white.npz")
        invalid_center_all_nan=bool(np.isnan(packet['center_xy'][~packet['valid']]).all())
        valid_center_finite=bool(np.isfinite(packet['center_xy'][packet['valid']]).all())
        if not invalid_center_all_nan or not valid_center_finite:raise AssertionError('failed paraboloid fallback was exposed as a center')
        anchor_rows.extend(dict(dataset=d['dataset'],**r) for r in d['source_ROI_formula_anchors'])
        rows.append(dict(dataset=d['dataset'],requested=len(packet['valid']),valid=int(packet['valid'].sum()),
            invalid_center_all_nan=invalid_center_all_nan,valid_center_finite=valid_center_finite,
            exact165identity_match=d['exact_identity_indices_match']))
    validation=dict(white=rows,source_roi_formula_anchors=anchor_rows,
        synthetic=summary['synthetic']['anchors'],isolated_positive_control=summary['synthetic']['isolated_smooth_positive_control'],
        no_new_grid_generated=True,no_scene_scores_read=True,no_production_changes=True)
    dump(OUT/'validation.json',validation)
    csvwrite(OUT/'method_comparison.csv',summary['synthetic']['comparison'])
    return validation


if __name__=='__main__':main();validate_saved()
