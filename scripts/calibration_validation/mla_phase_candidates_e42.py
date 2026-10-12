"""E42 White-only continuous-center candidates and known-pupil experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_contracts import load_config, raw_asset_paths
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic
from algorithms.raw_calib.mla_grid_components import ncc_map, fit_indexed_affine, affine_grid_yx0
from algorithms.raw_calib.mla_continuous import subpixel_ncc_peak, continuous_circle, integrated_pupil
from mla_local_refine_e40 import dump, csvwrite, q, read_image, render_integrated, selected_exposures

ROOT = REPO / "tmp/calibration/20261010_mla_phase_e42"
E41 = REPO / "tmp/calibration/20261010_mla_components_e41"
SOURCES = ("20251222", "20260319", "20260524", "20260526", "20260526_2")
DATASETS = ("20251031", "20251222", "20260524", "20260526", "20260526_2")
METHODS = ("continuous_ncc_circle_current", "iterated_circle_current", "integrated_pupil_current")
NAMES = ("ideal_current", "ncc_circle_affine_current") + METHODS


def estimates(image, seed, coarse, correlation):
    peak, ok = subpixel_ncc_peak(correlation, coarse)
    failed = dict(xy=np.full(2, np.nan), valid=False, reason="NCC_quadratic")
    result=[continuous_circle(image, peak, iterations=1) if ok else failed,
            continuous_circle(image, peak, iterations=16, damping=.5) if ok else failed,
            integrated_pupil(image, coarse, seed)]
    for r in result:
        if r["valid"] and np.linalg.norm(r["xy"]-seed)>=4:
            r.update(xy=np.full(2,np.nan),valid=False,reason="original_cell_identity_radius")
    return result


def synthetic():
    out = ROOT / "synthetic"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario in ("disk", "gradient", "cat_eye"):
        for py in np.linspace(-.45, .45, 9):
            for px in np.linspace(-.45, .45, 9):
                image, truth, aperture, intensity = render_integrated((px, py), scenario)
                corr = ncc_map(image)
                # A nearby seed identifies the central pupil; it is not a fitted center.
                from algorithms.raw_calib.mla_grid_components import refine_indexed_circles
                old = refine_indexed_circles(image, (truth+[.2, -.16])[None], correlation=corr)
                coarse = old["coarse_xy"][0]
                result = [dict(xy=old["xy"][0], valid=old["valid"][0])] + estimates(image, truth+[.2, -.16], coarse, corr)
                for name, r in zip(("production_circle",)+METHODS, result):
                    rows.append(dict(scenario=scenario, phase_x=float(px), phase_y=float(py), method=name,
                                     valid=bool(r["valid"]), parent_center_error_px=float(np.linalg.norm(r["xy"]-truth)) if r["valid"] else None,
                                     aperture_center_error_px=float(np.linalg.norm(r["xy"]-aperture)) if r["valid"] else None,
                                     intensity_center_error_px=float(np.linalg.norm(r["xy"]-intensity)) if r["valid"] else None,
                                     bound=r.get("bound"), iterations=r.get("iterations",r.get("evaluations")),
                                     converged=r.get("converged"), last_step_px=r.get("last_step_px")))
    csvwrite(out/"per_phase.csv", rows)
    summary=[]
    for scenario in ("disk", "gradient", "cat_eye"):
        for name in ("production_circle",)+METHODS:
            chosen=[r for r in rows if r["scenario"]==scenario and r["method"]==name]
            summary.append(dict(scenario=scenario, method=name, requested=len(chosen), valid=sum(r["valid"] for r in chosen),
                                error=q([r["parent_center_error_px"] for r in chosen if r["valid"]]),
                                nonconverged=sum(r["converged"] is False for r in chosen) if name=="iterated_circle_current" else None,
                                bound=sum(r["bound"] is True for r in chosen)))
    dump(out/"summary.json",dict(results=summary, model="E40 integrated blurred 3x3 neighboring pupils; known parent/aperture/intensity centers kept distinct", scene_scores_used=False))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def synthetic_common():
    """Add fixed-phase common-support scores without rerunning any observer."""
    import csv
    path=ROOT/"synthetic/summary.json"
    s=json.loads(path.read_text(encoding="utf-8"))
    with path.with_name("per_phase.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    results=[]
    for scenario in ("disk","gradient","cat_eye"):
        chosen=[r for r in rows if r["scenario"]==scenario]
        keys={(r["phase_x"],r["phase_y"]) for r in chosen}
        common={k for k in keys if all(r["valid"]=="True" for r in chosen if (r["phase_x"],r["phase_y"])==k)}
        for name in ("production_circle",)+METHODS:
            selected=[r for r in chosen if r["method"]==name and (r["phase_x"],r["phase_y"]) in common]
            results.append(dict(scenario=scenario,method=name,requested_phases=len(keys),common_phases=len(common),
                                parent_error=q([float(r["parent_center_error_px"]) for r in selected])))
    s["all_methods_common_results"]=results
    dump(path,s)


def source(date):
    out = ROOT / "white" / date; out.mkdir(parents=True, exist_ok=True)
    assets = raw_asset_paths(load_config("configs.dataset_"+date))
    ideal = np.load(assets["mla_centers_ideal"])
    archive = np.load(E41/"spectral"/(date+"_observations_v2.npz"), allow_pickle=False)
    if not np.array_equal(archive["cell_row_col"],
                          np.load(E41/"exposure/v2_nms9"/date/"observations.npz",allow_pickle=False)["cell_rc"]):
        raise ValueError("Slope and exposure cell identities differ")
    image = read_image(assets["slope_map"])
    exposure_archive = np.load(E41/"exposure/v2_nms9"/date/"observations.npz",allow_pickle=False)
    rc = exposure_archive["cell_rc"]; seeds = exposure_archive["seeds_xy"]
    # E41 source-slope control is the common coarse/circle observation for all new methods.
    coarse = archive["control_coarse_xy"]; source_valid = archive["control_valid"]
    old_xy = archive["control_xy"]
    corr = ncc_map(image)
    xy = np.full((len(METHODS),len(rc),2),np.nan); valid=np.zeros((len(METHODS),len(rc)),bool)
    diagnostics=[]; start=time.perf_counter()
    for i in np.flatnonzero(source_valid):
        values=estimates(image,seeds[i],coarse[i],corr)
        for m,r in enumerate(values):
            valid[m,i]=r["valid"]; xy[m,i]=r["xy"]
            diagnostics.append(dict(cell_index=int(i),method=METHODS[m],valid=bool(r["valid"]),reason=r["reason"],
                                    bound=r.get("bound"),iterations=r.get("iterations",r.get("evaluations")),
                                    converged=r.get("converged"),last_step_px=r.get("last_step_px"),normalized_RMS=r.get("normalized_RMS")))
        if i%1000==0: print(date,int(i),len(rc),round(time.perf_counter()-start,1),flush=True)
    shared=source_valid & valid.all(0)
    coeff0=fit_indexed_affine(rc,old_xy,shared)
    control=affine_grid_yx0(coeff0,ideal.shape)
    np.save(out/"ncc_circle_affine_current.npy",control)
    candidates=[dict(name="ncc_circle_affine_current",grid_yx0_path=str(out/"ncc_circle_affine_current.npy"),nan_fill="reject",role="control")]
    stats=[]
    for m,name in enumerate(METHODS):
        coeff=fit_indexed_affine(rc,xy[m],shared)
        grid=affine_grid_yx0(coeff,ideal.shape); path=out/(name+".npy");np.save(path,grid)
        candidates.append(dict(name=name,grid_yx0_path=str(path),nan_fill="reject",role="candidate"))
        stats.append(dict(name=name,source_control_valid=int(source_valid.sum()),own_valid=int(valid[m].sum()),shared_valid=int(shared.sum()),coeff=coeff,
                          full_grid_difference_to_control_px=q(np.linalg.norm(np.asarray(grid,float)-control,axis=-1))))
    np.savez_compressed(out/"observations.npz",cell_rc=rc,seeds_xy=seeds,coarse_xy=coarse,source_valid=source_valid,old_xy=old_xy,xy=xy,valid=valid,shared=shared)
    csvwrite(out/"diagnostics.csv",diagnostics)
    dump(out/"summary.json",dict(dataset=date,candidates=candidates,statistics=stats,control_coeff=coeff0,seconds=time.perf_counter()-start,
        fitting="same shared Whitecell mask for old and3new observers; ordinary affine, no scene selection",source_slope=assets["slope_map"],scene_scores_used=False))
    print(date,"complete",int(shared.sum()),round(time.perf_counter()-start,1),flush=True)


def register():
    entries=[]
    for date in DATASETS:
        white="20251222" if date=="20251031" else date
        source=json.loads((ROOT/"white"/white/"summary.json").read_text(encoding="utf-8"))
        assets=raw_asset_paths(load_config("configs.dataset_"+date))
        candidates=[dict(name=NAMES[0],grid_yx0_path=str(assets["mla_centers_ideal"]),nan_fill="reject",role="baseline")]+source["candidates"]
        entries.append(dict(dataset=date,white_source=white,baseline=NAMES[0],candidates=candidates))
    dump(ROOT/"candidate_manifest.json",dict(schema="E40_lattice_candidates_v1",experiment="E42",coordinate_order="YX",coordinate_base=0,datasets=entries,
        scope="White-only continuous observers, same shared cell mask for matched old-circle affine control; source-bound389 RAW/core9;0319White only",scene_scores_used=False))


def qualify_saved(date):
    """Before first registration, apply the declared original-cell radius to cached fits."""
    if (ROOT/"candidate_manifest.json").exists():raise RuntimeError("Cannot change a registered experiment")
    out=ROOT/"white"/date
    with np.load(out/"observations.npz",allow_pickle=False) as a:
        data={k:a[k].copy() for k in a.files}
    removed=data["valid"] & (np.linalg.norm(data["xy"]-data["seeds_xy"][None],axis=-1)>=4)
    data["valid"][removed]=False;data["xy"][removed]=np.nan
    data["shared"]=data["source_valid"]&data["valid"].all(0)
    s=json.loads((out/"summary.json").read_text(encoding="utf-8"))
    control_coeff=fit_indexed_affine(data["cell_rc"],data["old_xy"],data["shared"])
    control=affine_grid_yx0(control_coeff,np.load(out/"ncc_circle_affine_current.npy").shape)
    np.save(out/"ncc_circle_affine_current.npy",control);s["control_coeff"]=control_coeff
    for m,name in enumerate(METHODS):
        coeff=fit_indexed_affine(data["cell_rc"],data["xy"][m],data["shared"])
        grid=affine_grid_yx0(coeff,control.shape);np.save(out/(name+".npy"),grid)
        s["statistics"][m].update(own_valid=int(data["valid"][m].sum()),shared_valid=int(data["shared"].sum()),coeff=coeff,
                                  full_grid_difference_to_control_px=q(np.linalg.norm(np.asarray(grid,float)-control,axis=-1)))
    np.savez_compressed(out/"observations.npz",**data)
    import csv
    with (out/"diagnostics.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    for row in rows:
        m=METHODS.index(row["method"]);i=int(row["cell_index"])
        if removed[m,i]:row.update(valid=False,reason="original_cell_identity_radius")
    csvwrite(out/"diagnostics.csv",rows)
    s["pre_registration_original_identity_radius_removed"]=removed.sum(1)
    dump(out/"summary.json",s)
    print(date,"original-cell radius removals",removed.sum(1).tolist(),flush=True)


def white_validate(date):
    """Fixed 11x15 cells across three real White levels; no grid changes."""
    folder=ROOT/"white"/date
    with np.load(E41/"exposure/v2_nms9"/date/"observations.npz",allow_pickle=False) as a:
        rc=a["cell_rc"].copy();seeds=a["seeds_xy"].copy();coarse=a["coarse_xy"].copy();old_xy=a["xy"].copy();old_valid=a["valid"].copy()
    rr,cc=np.meshgrid(np.rint(np.linspace(0,60,11)).astype(int),np.rint(np.linspace(0,80,15)).astype(int),indexing="ij")
    ids=(rr*81+cc).ravel()
    if len(np.unique(ids))!=165:raise ValueError("White validation needs165fixedcells")
    xy=np.full((4,3,len(ids),2),np.nan);valid=np.zeros((4,3,len(ids)),bool)
    xy[0]=old_xy[:,ids];valid[0]=old_valid[:,ids]
    rows=[];exposures=selected_exposures(date)
    for e,source in enumerate(exposures):
        image=read_image(source["path"]);corr=ncc_map(image)
        for j,i in enumerate(ids):
            if not old_valid[e,i]:continue
            for m,result in enumerate(estimates(image,seeds[i],coarse[e,i],corr),1):
                xy[m,e,j]=result["xy"];valid[m,e,j]=result["valid"]
                rows.append(dict(method=METHODS[m-1],cell_index=int(i),exposure_label=source["label"],valid=bool(result["valid"]),
                                 bound=result.get("bound"),converged=result.get("converged"),last_step_px=result.get("last_step_px")))
        print(date,"White validation",source["label"],flush=True)
    shared=valid.all((0,1));pairs=[]
    for first,second in ((0,1),(0,2),(1,2)):
        changed=np.any(coarse[first,ids]!=coarse[second,ids],axis=1)
        for m,name in enumerate(("production_circle",)+METHODS):
            own=valid[m,first]&valid[m,second]
            for support,mask in (("own",own),("all_methods_all3_common",shared)):
                for group,subset in (("all",mask),("same_coarse",mask&~changed),("changed_coarse",mask&changed)):
                    delta=np.linalg.norm(xy[m,second,subset]-xy[m,first,subset],axis=1)
                    pairs.append(dict(method=name,first_label=exposures[first]["label"],second_label=exposures[second]["label"],
                                      support=support,group=group,**q(delta)))
    np.savez_compressed(folder/"white_validation.npz",cell_indices=ids,cell_rc=rc[ids],xy=xy,valid=valid,all3_all_methods_common=shared)
    csvwrite(folder/"white_repeatability.csv",pairs);csvwrite(folder/"white_validation_diagnostics.csv",rows)
    dump(folder/"white_validation.json",dict(dataset=date,requested_cells=165,all3_all_methods_common=int(shared.sum()),
        per_method_exposure_valid=valid.sum(2),results=pairs,exposure_paths=exposures,
        scope="fixed11x15 source cells, existing averaged exposure images; image-center repeatability, not temporalnoise/opticaltruth; frozen grids never modified"))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--phase",choices=("synthetic","synthetic-common","source","qualify","register","white-validate"),required=True)
    p.add_argument("--datasets",nargs="+",default=list(SOURCES));args=p.parse_args()
    cv2.setNumThreads(2);threadpool_limits(1);ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=="synthetic":synthetic()
    elif args.phase=="synthetic-common":synthetic_common()
    elif args.phase=="source":
        for d in args.datasets:source(d)
    elif args.phase=="qualify":
        for d in args.datasets:qualify_saved(d)
    elif args.phase=="white-validate":
        for d in args.datasets:white_validate(d)
    else:register()


if __name__=="__main__":main()
