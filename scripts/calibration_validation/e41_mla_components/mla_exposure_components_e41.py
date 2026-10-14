"""E41 fixed-index multi-exposure circle aggregation, source/production read-only.

Reuses ncc_map/refine_indexed_circles and the affine/fixed-basis fit components.
All parameters are predeclared White-only. New arrays are immutable candidates;
validation never rewrites a registered array or consumes scene scores.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config,raw_asset_paths
from algorithms.raw_calib.mla_grid_components import (
    ncc_map,refine_indexed_circles,fit_indexed_affine,
    fit_indexed_fixed_basis,affine_grid_yx0)
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic
from scripts.calibration_validation.common.mla_local_refine_e40 import sample_grid,selected_exposures,read_image,render_integrated,dump,csvwrite,q

BASE=RUNS_ROOT / 'calibration/20261010_mla_components_e41/exposure'
OUT=BASE/"v2_nms9"
GRID=RUNS_ROOT / 'calibration/20261010_mla_refinement_e40/grid'
DATES=("20251222","20260319","20260524","20260526","20260526_2")
NAMES=("exposure_robust_affine_current","exposure_robust_spectral_current")
PROTOCOL=dict(
    identities="Fixed61x81 savedideal grid cells, raw XY0 observations/nativeYX0 exported grids, no reindex/flip/crop",
    exposures="Existing White exposure labels nearest central45/110/185DN selected by E40, no scene/error selection",
    observer="Shared library ncc_map9px binarydisk radius4; refine_indexed_circles NCC>.5, full9x9NMS with4px halo, declared cell search4px, existing circle11, qualify_dn=True",
    per_exposure_qualification="finite11x11, contrast>2DN, peak>10 and<250DN; failures kept, no fallback to seed",
    aggregation="Coordinatewise median valid centers; at least2 exposure observations per cell; radialMAD=median norm(xy-medianxy)",
    quality_weight="median(valid NCC)^2 / (1+(radialMAD/.05rawpx)^2), no scene/depth weighting",
    affine="Component robust affine, fixed6IRLS softL1 residualscale.1px; declared grid indices preserved",
    spectral="E40 frozenv3 two-vector basis unchanged; component robust translation only, same aggregate/weights as affine",
    spatial_validation="Five fixed(row+2*col)%5 folds on valid aggregated cells, training only fit coefficients/translation",
    exposure_validation="Leave one of three White levels out, median aggregate the other2 with at least2valid, recompute train-only quality and coefficients",
    boundary="Exposure/space residuals target the current image center proxy, not optical truth. Spectral basis uses stored all-White slope, so exposure leaveout is conditional on that frozen basis and identities.",
)


def candidate_index():
    rows=[]
    for date in DATES:
        candidates=[]
        for name in NAMES:
            path=OUT/date/(name+"_grid_yx0.npy")
            candidates.append(dict(name=name,grid_yx0_path=str(path),nan_fill="reject",role="candidate",
                                   metadata_path=str(OUT/date/"metadata.json"),status="ready" if path.exists() else "pending",
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None))
        rows.append(dict(dataset=date,candidates=candidates))
    index=dict(datasets=rows,protocol=PROTOCOL,version="v2_nms9",reuse={"20251031":"20251222"},scene_scores_used=False)
    dump(OUT/"candidate_index.json",index);dump(BASE/"candidate_index.json",index)


def aggregate(xy,valid,ncc):
    observations=np.where(valid[...,None],xy,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        median=np.nanmedian(observations,axis=0)
        radial=np.linalg.norm(observations-median[None],axis=-1)
        mad=np.nanmedian(radial,axis=0)
        score=np.nanmedian(np.where(valid,ncc,np.nan),axis=0)
    count=valid.sum(0)
    usable=(count>=2)&np.isfinite(median).all(1)&np.isfinite(mad)&np.isfinite(score)
    weight=np.zeros(len(median))
    weight[usable]=np.clip(score[usable],0,1)**2/(1+(mad[usable]/.05)**2)
    median[~usable]=np.nan
    return dict(xy=median,valid=usable,weight=weight,count=count,mad=mad,ncc=score)


def fit_both(rc,aggregation,basis,train=None):
    valid=aggregation["valid"] if train is None else aggregation["valid"]&train
    return {
        NAMES[0]:fit_indexed_affine(rc,aggregation["xy"],valid,aggregation["weight"],robust=True),
        NAMES[1]:fit_indexed_fixed_basis(rc,aggregation["xy"],valid,basis,aggregation["weight"],robust=True),
    }


def predict(coeff,rc):
    return np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@coeff


def observations(date,folder):
    config=load_config("configs.dataset_"+date);assets=raw_asset_paths(config)
    ideal=np.load(assets["mla_centers_ideal"])
    seeds,rc=sample_grid(ideal,nr=61,nc=81)
    exposure=selected_exposures(date)
    xy=[];valid=[];ncc=[];coarse=[];radii=[];reasons=[];timing=[]
    for e in exposure:
        start=time.time();image=read_image(e["path"])
        t=time.time();correlation=ncc_map(image);ncc_time=time.time()-t
        t=time.time();result=refine_indexed_circles(image,seeds,correlation=correlation,search_radius=4,qualify_dn=True);refine_time=time.time()-t
        xy.append(result["xy"]);valid.append(result["valid"]);ncc.append(result["ncc_score"]);coarse.append(result["coarse_xy"])
        radii.append(result["radius"]);reasons.append(result["reason"])
        timing.append(dict(label=e["label"],path=e["path"],requested=len(seeds),valid=int(result["valid"].sum()),
                           ncc_seconds=ncc_time,refine_seconds=refine_time,total_seconds=time.time()-start,
                           reasons={str(s):int(np.sum(result["reason"]==s)) for s in np.unique(result["reason"])}))
        print(json.dumps(dict(dataset=date,exposure=e["label"],valid=int(result["valid"].sum()),requested=len(seeds),seconds=time.time()-start)),flush=True)
        del image,correlation;gc.collect()
    arrays=dict(cell_rc=rc,seeds_xy=seeds,xy=np.array(xy),valid=np.array(valid),ncc=np.array(ncc),
                coarse_xy=np.array(coarse),radius=np.array(radii),reason=np.array(reasons),exposure_labels=np.array([e["label"] for e in exposure]))
    np.savez_compressed(folder/"observations.npz",**arrays)
    return ideal,assets,arrays,exposure,timing


def create(date):
    start=time.time();folder=OUT/date;folder.mkdir(parents=True,exist_ok=True)
    if any((folder/(name+"_grid_yx0.npy")).exists() for name in NAMES):
        raise FileExistsError("Immutable registered candidate exists. Use validation; changes require another explicit version.")
    ideal,assets,a,exposure,timing=observations(date,folder)
    summary_path=GRID/(date+"_spectral_metadata_v3.json")
    spectral=json.loads(summary_path.read_text(encoding="utf8"));basis=np.asarray(spectral["estimated_basis_xy"],float)
    aggregation=aggregate(a["xy"],a["valid"],a["ncc"])
    coefficients=fit_both(a["cell_rc"],aggregation,basis)
    models={}
    for name,coeff in coefficients.items():
        grid=affine_grid_yx0(coeff,ideal.shape)
        if grid.shape!=ideal.shape or not np.isfinite(grid).all():raise ValueError("Invalid fullgrid")
        dx=np.diff(grid,axis=1);dy=np.diff(grid,axis=0)
        determinant=dx[:-1,:,1]*dy[:,:-1,0]-dx[:-1,:,0]*dy[:,:-1,1]
        if np.any(determinant<=0):raise ValueError("Indexed grid orientation changed")
        path=folder/(name+"_grid_yx0.npy");np.save(path,grid)
        v=aggregation["valid"]
        models[name]=dict(grid_yx0_path=str(path),coeff_xy=coeff,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          indexed_fit_residual_px=q(np.linalg.norm(predict(coeff,a["cell_rc"])[v]-aggregation["xy"][v],axis=-1)),
                          displacement_vs_savedideal_px=q(np.linalg.norm(grid.astype(float)-ideal,axis=-1)),
                          min_index_jacobian=float(determinant.min()),geometry_all_finite=True)
    np.savez_compressed(folder/"aggregation.npz",**aggregation,cell_rc=a["cell_rc"])
    rows=[]
    for i,rc in enumerate(a["cell_rc"]):
        rows.append(dict(dataset=date,row=int(rc[0]),col=int(rc[1]),observations_valid=int(aggregation["count"][i]),
                         aggregation_valid=bool(aggregation["valid"][i]),center_x=float(aggregation["xy"][i,0]),center_y=float(aggregation["xy"][i,1]),
                         radial_MAD_px=float(aggregation["mad"][i]),median_NCC=float(aggregation["ncc"][i]),quality_weight=float(aggregation["weight"][i])))
    csvwrite(folder/"aggregate_cells.csv",rows)
    metadata=dict(dataset=date,status="ready_validation_pending",protocol=PROTOCOL,source_white_exposures=exposure,
                  raw_slope_for_frozen_spectral_basis=str(assets["slope_map"]),spectral_metadata_path=str(summary_path),fixed_spectral_basis_xy=basis,
                  requested_cells=len(a["cell_rc"]),per_exposure_valid=a["valid"].sum(1).tolist(),
                  aggregated_valid=int(aggregation["valid"].sum()),lost_fewer_than2=int(np.sum(aggregation["count"]<2)),
                  count_distribution={str(n):int(np.sum(aggregation["count"]==n)) for n in range(len(exposure)+1)},
                  aggregated_radial_MAD_px=q(aggregation["mad"][aggregation["valid"]]),quality_weight=q(aggregation["weight"][aggregation["valid"]]),
                  detector_timing=timing,models=models,total_candidate_generation_seconds=time.time()-start,
                  whole_grid_interpretation="All fullgrid coordinates are declaredglobal-model predictions, not separately measured lenslet centers; sparse failures are never replaced with the seed.")
    dump(folder/"metadata.json",metadata);candidate_index()
    print(json.dumps(dict(dataset=date,ready=True,aggregated_valid=metadata["aggregated_valid"],requested=metadata["requested_cells"],seconds=time.time()-start)),flush=True)
    return metadata


def validate(date):
    folder=OUT/date;meta=json.loads((folder/"metadata.json").read_text());a=np.load(folder/"observations.npz")
    b=np.asarray(meta["fixed_spectral_basis_xy"]);rc=a["cell_rc"]
    full=aggregate(a["xy"],a["valid"],a["ncc"])
    spatial=[];exposure=[];repeat=[]
    for fold in range(5):
        test=(rc[:,0]+2*rc[:,1])%5==fold
        coef=fit_both(rc,full,b,~test);common=test&full["valid"]
        for name,c in coef.items():
            spatial.append(dict(dataset=date,name=name,fold=fold,train_cells=int((~test&full["valid"]).sum()),test_common_cells=int(common.sum()),
                                heldout_aggregate_proxy_error_px=q(np.linalg.norm(predict(c,rc)[common]-full["xy"][common],axis=-1))))
    for heldout in range(len(a["xy"])):
        train=np.arange(len(a["xy"]))!=heldout
        ag=aggregate(a["xy"][train],a["valid"][train],a["ncc"][train])
        common=ag["valid"]&a["valid"][heldout]
        coef=fit_both(rc,ag,b)
        for name,c in coef.items():
            frozen=np.asarray(meta["models"][name]["coeff_xy"])
            exposure.append(dict(dataset=date,name=name,test_label=float(a["exposure_labels"][heldout]),
                                 train_labels=a["exposure_labels"][train].tolist(),train_cells=int(ag["valid"].sum()),
                                 requested_test=len(common),test_common_cells=int(common.sum()),
                                 heldout_exposure_proxy_error_px=q(np.linalg.norm(predict(c,rc)[common]-a["xy"][heldout,common],axis=-1)),
                                 train2_model_minus_frozen3_model_on_all_roster_px=q(np.linalg.norm(predict(c,rc)-predict(frozen,rc),axis=-1)),
                                 boundary="Heldout exposure did not enter aggregation/weights/model fit. Spectralbasis remains frozenallWhite-conditioned; proxy target is NCC/circle, not optical truth."))
    all_common=a["valid"].all(0)
    for i in range(len(a["xy"])):
        for j in range(i+1,len(a["xy"])):
            changed=np.any(a["coarse_xy"][j]!=a["coarse_xy"][i],axis=1)
            distance=np.linalg.norm(a["xy"][j]-a["xy"][i],axis=1)
            repeat.append(dict(labels=[float(a["exposure_labels"][i]),float(a["exposure_labels"][j])],common=int(all_common.sum()),requested=len(all_common),
                               current_NCC_circle_repeatability_px=q(distance[all_common]),
                               same_integer_coarse_repeatability_px=q(distance[all_common&~changed]),
                               changed_integer_coarse_repeatability_px=q(distance[all_common&changed]),
                               integer_coarse_position_change_fraction=float(np.mean(changed[all_common])) if all_common.any() else None,
                               partition_boundary="Same physical cell identity and shared qualifications; subgroup conditions on observed coarse peak, diagnostic only, never used to remove test points or choose candidates."))
    anchors=[]
    config=load_config("configs.dataset_"+date);ideal=np.load(raw_asset_paths(config)["mla_centers_ideal"])
    for name,model in meta["models"].items():
        path=Path(resolve_runtime_path(model["grid_yx0_path"]));h=hashlib.sha256(path.read_bytes()).hexdigest()
        if h!=model["sha256"]:raise ValueError("Frozen arraychanged")
        c=np.asarray(model["coeff_xy"]);grid=np.load(path)
        if grid.shape!=ideal.shape or not np.isfinite(grid).all():raise ValueError("Grid contractbroken")
        if name==NAMES[1] and np.max(abs(c[1:].T-b))>1e-12:raise ValueError("Fixedbasis changed")
        anchors.append(dict(name=name,frozen_hash_unchanged=True,shape=list(grid.shape),basis_fixed_exactly=name==NAMES[1]))
    result=dict(dataset=date,spatial_leaveout=spatial,exposure_leaveout=exposure,raw_exposure_pairs=repeat,
                per_exposure_qualified_count=a["valid"].sum(1).tolist(),all_three_exposure_common=int(all_common.sum()),
                frozen_grid_checks=anchors,boundary=PROTOCOL["boundary"])
    dump(folder/"validation.json",result);meta.update(status="completed",validation_path=str(folder/"validation.json"));dump(folder/"metadata.json",meta)
    print(json.dumps(dict(dataset=date,validated=True,common_all_exposures=int(all_common.sum()))),flush=True)
    return result


def synthetic():
    rows=[];aggregate_rows=[];anchors=[]
    for scenario in ("disk","gradient","cat_eye"):
        for px in np.linspace(-.45,.45,9):
          for py in np.linspace(-.45,.45,9):
            xy=[];valid=[];score=[]
            for scale in (.3,.6,1.,1.8):
                image,truth,area,intensity=render_integrated((px,py),scenario,scale)
                seed=truth+[.2,-.16]
                corr=ncc_map(image)
                r=refine_indexed_circles(image,[seed],correlation=corr,qualify_dn=True)
                ok=bool(r["valid"][0]);center=r["xy"][0]
                xy.append(center);valid.append(ok);score.append(r["ncc_score"][0])
                exact=None
                if ok:
                    x,y=r["coarse_xy"][0].astype(int)
                    cx,cy,_,accepted=fit_circle_algebraic(image[y-5:y+6,x-5:x+6])
                    exact=float(np.max(abs(center-([x-5+cx,y-5+cy]))))
                    if not accepted or exact!=0:raise ValueError("Productioncircle replaydiffers")
                rows.append(dict(scenario=scenario,phase_x=px,phase_y=py,exposure_scale=scale,valid=ok,reason=str(r["reason"][0]),
                                 ncc_score=float(r["ncc_score"][0]),coarse_x=float(r["coarse_xy"][0,0]),coarse_y=float(r["coarse_xy"][0,1]),
                                 error_to_parent_px=float(np.linalg.norm(center-truth)) if ok else None,
                                 error_to_area_centroid_px=float(np.linalg.norm(center-area)) if ok else None,
                                 error_to_intensity_centroid_px=float(np.linalg.norm(center-intensity)) if ok else None,
                                 production_circle_replay_max_abs_px=exact))
            ag=aggregate(np.array(xy)[:,None],np.array(valid)[:,None],np.array(score)[:,None]);ok=bool(ag["valid"][0])
            aggregate_rows.append(dict(scenario=scenario,phase_x=px,phase_y=py,valid=ok,valid_exposures=int(ag["count"][0]),
                                       aggregate_error_to_parent_px=float(np.linalg.norm(ag["xy"][0]-truth)) if ok else None,
                                       radial_MAD_px=float(ag["mad"][0]),quality_weight=float(ag["weight"][0])))
    # Independent coefficient/basis/YX anchor on an exactdeclared lattice.
    rc=np.array([(r,c) for r in range(6) for c in range(8)])
    coeff=np.array([[14.25,20.75],[9.01,.013],[-.009,9.02]])
    xy=predict(coeff,rc);valid=np.ones(len(rc),bool)
    affine=fit_indexed_affine(rc,xy,valid,robust=True)
    basis=coeff[1:].T;fixed=fit_indexed_fixed_basis(rc,xy,valid,basis,robust=True)
    grid=affine_grid_yx0(fixed,(6,8,2))
    if np.max(abs(affine-coeff))>1e-11 or np.max(abs(fixed-coeff))>1e-11:raise ValueError("Fitanchors failed")
    anchors=dict(exact_affine_coeff_max_abs=float(np.max(abs(affine-coeff))),exact_fixed_basis_coeff_max_abs=float(np.max(abs(fixed-coeff))),
                 fixed_basis_changed_max_abs=float(np.max(abs(fixed[1:].T-basis))),
                 yx_export_vs_known_max_raw_px=float(np.max(abs(grid[rc[:,0],rc[:,1],::-1]-xy))),
                 production_circle_max_abs_raw_px=max(r["production_circle_replay_max_abs_px"] or 0 for r in rows))
    summary=[]
    for scenario in ("disk","gradient","cat_eye"):
        rr=[r for r in rows if r["scenario"]==scenario];ar=[r for r in aggregate_rows if r["scenario"]==scenario]
        summary.append(dict(scenario=scenario,requested_phase_exposure=len(rr),qualified_phase_exposure=sum(r["valid"] for r in rr),
                            requested_aggregate_phases=len(ar),qualified_aggregate_phases=sum(r["valid"] for r in ar),
                            current_individual_error_to_parent_px=q([r["error_to_parent_px"] for r in rr if r["valid"]]),
                            aggregated_error_to_parent_px=q([r["aggregate_error_to_parent_px"] for r in ar if r["valid"]]),
                            aggregate_MAD_px=q([r["radial_MAD_px"] for r in ar if r["valid"]])))
    out=OUT/"synthetic";out.mkdir(exist_ok=True)
    dump(out/"summary.json",dict(scenarios=summary,anchors=anchors,
        protocol="Existing area-integrated E40 parent-aperture model; current indexedNCC integer coarse/currentcircle11;81phasesx4exposurelevels percase; at least2valid aggregate. No clipped-phase or saturated-case suppression from denominators.",
        boundary="Noiseless intensityscaling cannot remove shared estimator/pixelphase/clipped-pupil bias. Syntheticcircle centers are not absolute references for real hardware."))
    csvwrite(out/"phase_exposure_cases.csv",rows);csvwrite(out/"aggregate_phase_cases.csv",aggregate_rows)
    print(json.dumps(dict(synthetic_complete=True,scenarios=summary,anchors=anchors)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("candidates","validate","synthetic","all"),default="all")
    p.add_argument("--datasets",nargs="+",choices=DATES,default=list(DATES))
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);threadpool_limits(1)
    dump(BASE/"pilot3x3_status.json",dict(status="superseded_pilot_not_formal",boundary="Earlier root-level first4source arrays were generated with3x3localNMS before the component library update. Retained without overwrite. Formal candidates are only v2_nms9 paths in current candidate_index.json."))
    if args.phase in ("candidates","all"):
        candidate_index();results=[create(d) for d in args.datasets];dump(OUT/"generation_summary.json",dict(protocol=PROTOCOL,datasets=results,source_assets_mutated=False))
    if args.phase in ("validate","all"):
        results=[validate(d) for d in args.datasets];dump(OUT/"validation_summary.json",dict(datasets=results,protocol=PROTOCOL))
    if args.phase in ("synthetic","all"):synthetic()


if __name__=="__main__":main()
