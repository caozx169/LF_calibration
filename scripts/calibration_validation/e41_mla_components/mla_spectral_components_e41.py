"""E41 fixed-index NCC/circle controls with frozen Fourier components.

Raw/production assets are read-only. Coordinates: observations XY0, full grids
YX0. All candidates are registered before downstream scene evaluation.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import tifffile

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic
from algorithms.raw_calib.mla_grid_components import (ncc_map,refine_indexed_circles,
    fit_indexed_affine,fit_indexed_fixed_basis,affine_grid_yx0)

OUT=RUNS_ROOT / 'calibration/20261010_mla_components_e41/spectral'
SPECTRAL=RUNS_ROOT / 'calibration/20261010_mla_refinement_e40/grid'
DATASETS=['20251222','20260319','20260524','20260526','20260526_2']
NAMES=['ncc_circle_affine_current','spectral_seed_circle_current','spectral_basis_circle_current']
PROTOCOL=dict(
    data='existing White response slope; one whole native-image NCC correlation per dataset, shared by both seed grids',
    sample='61x81 unique saved-grid row/column identities, evenly sampled from index3 to dimension-4,4941cells',
    seeds='savedideal vs E40 frozen spectral_v3 grids; same raw native XY0 and cell identities',
    coarse='production9x9 circular template radius4, normalized NCC>0.5; whole-image-equivalent9x9NMS with complete local halo, nearest declared seed within Euclidean4rawpx',
    refinement='unchanged production algebraic gradient-weighted circle11 around selected integer coarse position',
    coverage='failures remain invalid observations; no seed fallback; global model generates complete grid after fitting',
    affine='ordinary unweighted indexed affine, no robust or scene-error weighting',
    fixed_basis='same savedideal-seed center observations and valid mask as affine control, frozen E40 reciprocal-derived basis, mean translation only',
    output='same fullgrid shape and indices as savedideal, YX0 native raw pixels; no resize/flip/crop',
    nms_diagnostic='selected peak independently tested against actual full9x9NMS neighborhood; no changed candidate or observation selection',
    limitations='bounded sampled recalibration, not original all-lenslet process_full_image reproduction; image circles are not optical-center truth',
)


def write_json(path,value):
    def encode(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
        if isinstance(x,Path):return str(x.resolve())
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,default=encode,allow_nan=False),encoding='utf8')


def stats(x):
    x=np.asarray(x,float).ravel();x=x[np.isfinite(x)]
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),
        rms=float(np.sqrt(np.mean(x*x))),max=float(np.max(x))) if len(x) else dict(n=0)


def indexed_sample(shape):
    h,w=shape[:2]
    rows=np.rint(np.linspace(3,h-4,61)).astype(int)
    cols=np.rint(np.linspace(3,w-4,81)).astype(int)
    rr,cc=np.meshgrid(rows,cols,indexing='ij')
    rc=np.stack([rr.ravel(),cc.ravel()],-1)
    if len(np.unique(rc,axis=0))!=4941:raise ValueError('not4941distinct fixedcellidentities')
    return rc


def full_nms_check(correlation,observation):
    finite=np.isfinite(observation['coarse_xy']).all(1)
    matches=np.zeros(len(finite),bool)
    score_gaps=np.full(len(finite),np.nan)
    global3matches=np.zeros(len(finite),bool)
    for j in np.flatnonzero(finite):
        x,y=observation['coarse_xy'][j].astype(int)-4
        for radius,target in [(4,matches),(1,global3matches)]:
            patch=correlation[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
            target[j]=bool(correlation[y,x]>=np.max(patch))
        score_gaps[j]=float(np.max(correlation[max(0,y-4):y+5,max(0,x-4):x+5])-correlation[y,x])
    return dict(selected_coarse=int(finite.sum()),full9_nms_match=int(matches.sum()),
        full9_nms_mismatch=int(np.sum(finite&~matches)),global3_match=int(global3matches.sum()),
        score_gap_to_full9_max=stats(score_gaps),full9_nms_matches=matches,
        interpretation='full9x9NMS halo equals globalNMS; nearest declared identity selection is independently verified')


def observation_summary(observation,seeds,ideal,correlation):
    v=observation['valid']
    finite=np.isfinite(observation['coarse_xy']).all(1)
    return dict(requested=len(v),valid=int(v.sum()),invalid=int((~v).sum()),
        reasons=dict(Counter(observation['reason'].tolist())),
        coarse_displacement_to_seed_raw_px=stats(np.linalg.norm(observation['coarse_xy'][finite]-seeds[finite],axis=1)),
        refined_displacement_to_seed_raw_px=stats(np.linalg.norm(observation['xy'][v]-seeds[v],axis=1)),
        refined_displacement_to_savedideal_raw_px=stats(np.linalg.norm(observation['xy'][v]-ideal[v],axis=1)),
        ncc_score=stats(observation['ncc_score']),fitted_circle_radius_raw_px=stats(observation['radius']),
        nms=full_nms_check(correlation,observation))


def synthetic_validation():
    results=[]
    for shift in [(0,0),(.3,-.2),(-.25,.35),(.45,.45)]:
        y,x=np.indices((31,31),dtype=float)
        truth=np.array([15.,15.])+shift
        distance=np.sqrt((x-truth[0])**2+(y-truth[1])**2)
        image=(5+200/(1+np.exp((distance-3.2)/.35))).astype(np.float32)
        correlation=ncc_map(image)
        obs=refine_indexed_circles(image,truth[None,:],correlation=correlation)
        anchor=None
        if obs['valid'][0]:
            cx,cy=obs['coarse_xy'][0].astype(int)
            patch=image[cy-5:cy+6,cx-5:cx+6]
            px,py,radius,ok=fit_circle_algebraic(patch)
            anchor=float(np.max(abs(obs['xy'][0]-[cx-5+px,cy-5+py])))
        results.append(dict(known_shift_xy=shift,valid=bool(obs['valid'][0]),
            observed_center_xy=obs['xy'][0].tolist() if obs['valid'][0] else None,
            center_error_raw_px=float(np.linalg.norm(obs['xy'][0]-truth)) if obs['valid'][0] else None,
            production_circle_max_abs_difference_raw_px=anchor))
    rc=np.stack(np.meshgrid(np.arange(4,35),np.arange(3,43),indexing='ij'),-1).reshape(-1,2)
    basis=np.array([[9.0112,.006],[-.004,9.0146]])
    coeff=np.vstack([[8.23,8.41],basis.T])
    xy=np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@coeff
    valid=np.ones(len(rc),bool)
    recovered=fit_indexed_affine(rc,xy,valid)
    fixed=fit_indexed_fixed_basis(rc,xy,valid,basis)
    # A real periodic image validates indexed identities as well as exact fit
    # algebra. The production circle error here is retained, not forced to zero.
    yy,xx=np.indices((340,410),dtype=float)
    frac=(np.stack([xx,yy],-1)-coeff[0])@np.linalg.inv(basis).T
    frac-=np.round(frac)
    local=frac@basis.T;distance=np.linalg.norm(local,axis=-1)
    image=(5+180/(1+np.exp((distance-3.2)/.35))).astype(np.float32)
    obs=refine_indexed_circles(image,xy+[.31,-.27],correlation=ncc_map(image))
    eligible=obs['valid']
    inverse=(obs['xy'][eligible]-coeff[0])@np.linalg.inv(basis).T
    inferred=np.rint(inverse).astype(int)
    identity_mismatch=int(np.sum(np.any(inferred!=rc[eligible,::-1],axis=1)))
    grid_fit=fit_indexed_affine(rc,obs['xy'],eligible)
    validation=dict(isolated_production_circle_cases=results,
        exact_affine_coeff_max_abs_difference=float(np.max(abs(recovered-coeff))),
        exact_fixedbasis_coeff_max_abs_difference=float(np.max(abs(fixed-coeff))),
        periodic_known_grid=dict(requested=len(rc),valid=int(eligible.sum()),identity_mismatch=identity_mismatch,
            observation_error_raw_px=stats(np.linalg.norm(obs['xy'][eligible]-xy[eligible],axis=1)),
            fitted_grid_position_error_raw_px=stats(np.linalg.norm(np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@(grid_fit-coeff),axis=1))),
        caveat='synthetic errors characterize reused circle model; not independent optical-axis precision')
    if not all(r['valid'] and r['production_circle_max_abs_difference_raw_px']==0 for r in results):
        raise AssertionError('production circle numerical anchor failed')
    if validation['exact_affine_coeff_max_abs_difference']>1e-8 or validation['exact_fixedbasis_coeff_max_abs_difference']>1e-8 or identity_mismatch:
        raise AssertionError('indexed grid algebra/identity anchor failed')
    return validation


def register(dataset,candidates):
    path=OUT/'candidate_index.json'
    value=json.loads(path.read_text()) if path.exists() else dict(datasets=[])
    value['datasets']=[d for d in value['datasets'] if d['dataset']!=dataset]
    value['datasets'].append(dict(dataset=dataset,candidates=candidates))
    value['datasets'].sort(key=lambda d:DATASETS.index(d['dataset']))
    value.update(protocol=PROTOCOL,reuse={'20251031':'20251222'},registered_utc=datetime.now(timezone.utc).isoformat())
    write_json(path,value)


def run_dataset(dataset):
    begun=time.perf_counter()
    asset=Path(load_config('configs.dataset_'+dataset)['paths']['raw_calib']['asset_dir'])
    ideal=np.load(asset/'mla_centers_ideal.npy')
    spectral=np.load(SPECTRAL/f'{dataset}_mla_centers_spectral_v3.npy')
    spectral_meta=json.loads((SPECTRAL/f'{dataset}_spectral_metadata_v3.json').read_text())
    if ideal.shape!=spectral.shape:raise ValueError('source identity shape mismatch')
    image=tifffile.memmap(asset/'slope_map.tif',mode='r')
    rc=indexed_sample(ideal.shape)
    ideal_xy=np.asarray(ideal[rc[:,0],rc[:,1],::-1],float)
    spectral_xy=np.asarray(spectral[rc[:,0],rc[:,1],::-1],float)
    clock=time.perf_counter();correlation=ncc_map(image)
    ncc_seconds=time.perf_counter()-clock
    clock=time.perf_counter()
    control=refine_indexed_circles(image,ideal_xy,correlation=correlation)
    control_seconds=time.perf_counter()-clock
    clock=time.perf_counter()
    shifted=refine_indexed_circles(image,spectral_xy,correlation=correlation)
    spectral_seconds=time.perf_counter()-clock
    first=observation_summary(control,ideal_xy,ideal_xy,correlation)
    second=observation_summary(shifted,spectral_xy,ideal_xy,correlation)
    both=np.isfinite(control['coarse_xy']).all(1)&np.isfinite(shifted['coarse_xy']).all(1)
    same=np.zeros(len(rc),bool)
    same[both]=np.all(control['coarse_xy'][both]==shifted['coarse_xy'][both],axis=1)
    common=control['valid']&shifted['valid']
    pairs=dict(requested=len(rc),both_coarse=int(both.sum()),same_coarse=int(same.sum()),
        different_coarse=int(np.sum(both&~same)),common_refined=int(common.sum()),
        valid_mask_difference=int(np.sum(control['valid']!=shifted['valid'])),
        same_center_raw_px=stats(np.linalg.norm(control['xy'][common]-shifted['xy'][common],axis=1)))
    old=OUT/f'{dataset}_observations.npz'
    pilot_parity={}
    if old.exists():
        pilot=np.load(old)
        for label,item in [('control',control),('spectral',shifted)]:
            pilot_parity[label]=dict(valid_mask_difference=int(np.sum(pilot[label+'_valid']!=item['valid'])),
                coarse_equal_including_nan=bool(np.array_equal(pilot[label+'_coarse_xy'],item['coarse_xy'],equal_nan=True)),
                refined_equal_including_nan=bool(np.array_equal(pilot[label+'_xy'],item['xy'],equal_nan=True)))
    np.savez_compressed(OUT/f'{dataset}_observations_v2.npz',cell_row_col=rc,
        savedideal_seed_xy=ideal_xy,spectral_seed_xy=spectral_xy,
        control_xy=control['xy'],control_valid=control['valid'],control_coarse_xy=control['coarse_xy'],
        control_ncc_score=control['ncc_score'],control_reason=control['reason'],
        spectral_xy=shifted['xy'],spectral_valid=shifted['valid'],spectral_coarse_xy=shifted['coarse_xy'],
        spectral_ncc_score=shifted['ncc_score'],spectral_reason=shifted['reason'],same_coarse=same,
        control_full9nms=first['nms']['full9_nms_matches'],spectral_full9nms=second['nms']['full9_nms_matches'])
    # Heavy correlation array released before generating all full-size grids.
    del correlation
    coefficients=[fit_indexed_affine(rc,control['xy'],control['valid']),
        fit_indexed_affine(rc,shifted['xy'],shifted['valid']),
        fit_indexed_fixed_basis(rc,control['xy'],control['valid'],np.asarray(spectral_meta['estimated_basis_xy']))]
    candidates=[];summaries=[]
    for name,coeff,obs in zip(NAMES,coefficients,[control,shifted,control]):
        path=OUT/f'{dataset}_{name}_v2.npy';metadata_path=OUT/f'{dataset}_{name}_metadata_v2.json'
        if path.exists():raise FileExistsError('candidate arrays immutable: '+str(path))
        grid=affine_grid_yx0(coeff,ideal.shape)
        if grid.shape!=ideal.shape or not np.isfinite(grid).all():raise AssertionError('candidate full grid invalid')
        valid=obs['valid'];prediction=np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@coeff
        grid_delta=np.linalg.norm(grid.astype(float)-ideal.astype(float),axis=-1)
        metadata=dict(dataset=dataset,name=name,registered_utc=datetime.now(timezone.utc).isoformat(),
            role='candidate_frozen_before_scene_scores',protocol=PROTOCOL,grid_yx0_path=path,
            shape=list(grid.shape),dtype=str(grid.dtype),source_slope=asset/'slope_map.tif',
            source_savedideal=asset/'mla_centers_ideal.npy',source_spectral_grid=SPECTRAL/f'{dataset}_mla_centers_spectral_v3.npy',
            sampled_cells=len(rc),valid_observations=int(valid.sum()),cell_row_col_path=OUT/f'{dataset}_observations_v2.npz',
            affine_xy_coeff=coeff,basis_xy=coeff[1:].T,
            sample_fit_residual_raw_px=stats(np.linalg.norm(prediction[valid]-obs['xy'][valid],axis=1)),
            fullgrid_delta_to_savedideal_raw_px=stats(grid_delta),
            same_observations_as_control=name in [NAMES[0],NAMES[2]],
            fixed_basis_exact_max_abs_difference=float(np.max(abs(coeff[1:].T-np.asarray(spectral_meta['estimated_basis_xy'])))) if name==NAMES[2] else None)
        np.save(path,grid);write_json(metadata_path,metadata)
        candidates.append(dict(name=name,grid_yx0_path=str(path.resolve()),nan_fill='reject',role='candidate',metadata_path=str(metadata_path.resolve())))
        summaries.append(metadata)
    report=dict(dataset=dataset,protocol=PROTOCOL,counts=dict(requested=4941,control_valid=first['valid'],spectral_valid=second['valid']),
        control_observations=first,spectral_observations=second,paired=pairs,candidates=summaries,
        old_local3nms_pilot_parity=pilot_parity,
        timings_seconds=dict(whole_ncc=ncc_seconds,control_refine=control_seconds,spectral_refine=spectral_seconds,total=time.perf_counter()-begun))
    write_json(OUT/f'{dataset}_summary.json',report)
    register(dataset,candidates)
    print(json.dumps(dict(dataset=dataset,timings=report['timings_seconds'],counts=report['counts'],paired=pairs,
        full9nms_mismatch=[first['nms']['full9_nms_mismatch'],second['nms']['full9_nms_mismatch']]),ensure_ascii=False),flush=True)
    return report


def summarize():
    reports=[]
    for dataset in DATASETS:
        path=OUT/f'{dataset}_summary.json'
        if path.exists():reports.append(json.loads(path.read_text()))
    write_json(OUT/'summary.json',dict(protocol=PROTOCOL,datasets=reports,
        counts=dict(datasets=len(reports),candidates=3*len(reports),requested_cells=4941*len(reports)),
        synthetic=json.loads((OUT/'synthetic_validation.json').read_text())))
    rows=[]
    for report in reports:
        for cand in report['candidates']:
            coeff=np.asarray(cand['affine_xy_coeff']);basis=coeff[1:].T
            rows.append(dict(dataset=report['dataset'],name=cand['name'],valid_observations=cand['valid_observations'],
                delta_grid_median_raw_px=cand['fullgrid_delta_to_savedideal_raw_px']['median'],
                delta_grid_max_raw_px=cand['fullgrid_delta_to_savedideal_raw_px']['max'],
                sample_fit_residual_rms_raw_px=cand['sample_fit_residual_raw_px']['rms'],
                column_pitch_raw_px=float(np.linalg.norm(basis[:,0])),row_pitch_raw_px=float(np.linalg.norm(basis[:,1])),
                center_intercept_x=coeff[0,0],center_intercept_y=coeff[0,1]))
    if rows:
        with (OUT/'candidate_summary.csv').open('w',newline='',encoding='utf8') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def validate_frozen():
    index=json.loads((OUT/'candidate_index.json').read_text())
    rows=[];datasets=[]
    for item in index['datasets']:
        dataset=item['dataset']; report=json.loads((OUT/f'{dataset}_summary.json').read_text())
        packet=np.load(OUT/f'{dataset}_observations_v2.npz')
        asset=Path(load_config('configs.dataset_'+dataset)['paths']['raw_calib']['asset_dir'])
        ideal=np.load(asset/'mla_centers_ideal.npy')
        image=tifffile.memmap(asset/'slope_map.tif',mode='r')
        rc=packet['cell_row_col'];coef=fit_indexed_affine(rc,packet['savedideal_seed_xy'],np.ones(len(rc),bool))
        production_difference=[];identity=[]
        for label in ['control','spectral']:
            valid=packet[label+'_valid'];xy=packet[label+'_xy']
            inferred=np.rint((xy[valid]-coef[0])@np.linalg.inv(coef[1:])).astype(int)
            identity.append(dict(method=label,valid=int(valid.sum()),identity_mismatches=int(np.sum(np.any(inferred!=rc[valid,::-1],axis=1)))))
            selected=np.flatnonzero(valid)[::37]
            difference=[]
            for j in selected:
                cx,cy=packet[label+'_coarse_xy'][j].astype(int)
                px,py,radius,success=fit_circle_algebraic(np.asarray(image[cy-5:cy+6,cx-5:cx+6],np.float32))
                if not success:raise AssertionError('independent production patch failure')
                difference.append(float(np.max(abs(xy[j]-[cx-5+px,cy-5+py]))))
            production_difference.append(dict(method=label,cells=len(selected),max_abs_difference_raw_px=max(difference)))
        eligibility_diff=np.flatnonzero(packet['control_valid']!=packet['spectral_valid'])
        entries=[]
        for j in eligibility_diff:
            xy=packet['control_xy'][j]
            entries.append(dict(row_col=rc[j],control_reason=str(packet['control_reason'][j]),
                spectral_reason=str(packet['spectral_reason'][j]),
                refined_distance_to_control_seed_raw_px=float(np.linalg.norm(xy-packet['savedideal_seed_xy'][j])),
                refined_distance_to_spectral_seed_raw_px=float(np.linalg.norm(xy-packet['spectral_seed_xy'][j]))))
        for cand in item['candidates']:
            path=Path(resolve_runtime_path(cand['grid_yx0_path'])); metadata=json.loads(Path(resolve_runtime_path(cand['metadata_path'])).read_text())
            grid=np.load(path);newcoeff=np.asarray(metadata['affine_xy_coeff'])
            oldpath=OUT/f"{dataset}_{cand['name']}.npy"
            entry=dict(dataset=dataset,name=cand['name'],shape_equal=grid.shape==ideal.shape,
                all_finite=bool(np.isfinite(grid).all()),coefficient_reconstruction_equal=bool(np.array_equal(grid,affine_grid_yx0(newcoeff,ideal.shape))),
                old_local3pilot_grid_equal=bool(np.array_equal(grid,np.load(oldpath))) if oldpath.exists() else None,
                same_observations_as_control=metadata['same_observations_as_control'],fixed_basis_maxdifference=metadata['fixed_basis_exact_max_abs_difference'])
            rows.append(entry)
        datasets.append(dict(dataset=dataset,integer_cell_identity=identity,
            production_circle_patch_replays=production_difference,seed_qualification_differences=entries,
            all_candidate_slope_only_inputs=True))
    checks=dict(protocol=PROTOCOL,candidate_count=len(rows),candidates=rows,datasets=datasets)
    if not all(r['shape_equal'] and r['all_finite'] and r['coefficient_reconstruction_equal'] for r in rows):
        raise AssertionError('frozen grid checks failed')
    if any(d['identity_mismatches'] for r in datasets for d in r['integer_cell_identity']):
        raise AssertionError('integer cell identity mismatch')
    if any(d['max_abs_difference_raw_px'] for r in datasets for d in r['production_circle_patch_replays']):
        raise AssertionError('production circle replay numeric mismatch')
    write_json(OUT/'validation.json',checks)
    return checks


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reports=json.loads((OUT/'summary.json').read_text())['datasets']
    labels=[r['dataset'].replace('2026','').replace('2025','') for r in reports]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    colors=['#3467aa','#ba732c','#2b8e68']
    for j,name in enumerate(NAMES):
        values=[[c for c in r['candidates'] if c['name']==name][0] for r in reports]
        x=np.arange(len(values))+(j-1)*.25
        axes[0].bar(x,[v['fullgrid_delta_to_savedideal_raw_px']['median'] for v in values],width=.23,color=colors[j])
        axes[1].bar(x,[v['sample_fit_residual_raw_px']['rms'] for v in values],width=.23,color=colors[j])
        axes[2].bar(x,[v['valid_observations'] for v in values],width=.23,color=colors[j],label=name.replace('_current',''))
    for ax in axes:
        ax.set_xticks(range(len(labels)),labels);ax.grid(axis='y',alpha=.2)
    axes[0].set_title('Full-grid candidate minus saved ideal');axes[0].set_ylabel('median native raw-pixel displacement')
    axes[1].set_title('Fit to White circle observations');axes[1].set_ylabel('RMS raw px; image residual, not truth')
    axes[2].set_title('Fixed sample support (requested4941)');axes[2].set_ylabel('valid image-defined centers');axes[2].set_ylim(4750,5000)
    fig.legend(*axes[2].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=9)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(OUT/'components_summary.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=DATASETS)
    parser.add_argument('--synthetic-only',action='store_true');parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.summary_only:summarize();validate_frozen();plots();return
    for pilot_meta in OUT.glob('*_metadata.json'):
        pilot=json.loads(pilot_meta.read_text());pilot['role']='obsolete_local3nms_pilot_not_for_scene'
        pilot['withdrawal']='v2 recomputes with whole-image-equivalent9x9NMS halo'
        write_json(pilot_meta,pilot)
    validation=synthetic_validation();write_json(OUT/'synthetic_validation.json',validation)
    print(json.dumps(dict(synthetic=validation)),flush=True)
    if not args.synthetic_only:
        for dataset in args.datasets:run_dataset(dataset)
        summarize();validate_frozen();plots()


if __name__=='__main__':main()
