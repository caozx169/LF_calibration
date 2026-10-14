"""E41 solver reuse:25 actual encoded core9 field problems, three repeats.

Original sparse LSMR and the opt-in reusable Gram implementation keep the
same E40 all-candidate common checker training mask, objective and field gauge.
Performance and all-source forward/inverse comparisons are measured separately.
No old experiment output or original/production data is modified.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from algorithms.robust_linear import fast_robust_linear,lsmr_robust_linear
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
import scripts.calibration_validation.common.mla_refine_eval_e40 as e40
from scripts.calibration_validation.common.flatfield_scene_e39 import dump,write_csv

ROOT=RUNS_ROOT / 'calibration/20261010_mla_components_e41'
E40=e40.ROOT
SOLVERS={"lsmr_reference":lsmr_robust_linear,"gram_component":fast_robust_linear}


def data_for(dataset):
    source,corners,keys,uv=e40.source_roster(dataset)
    names=[c["name"] for c in e40.candidate_specs(E40/"candidate_manifest.json",[dataset])[dataset]["candidates"]]
    vi=names.index("ideal_current");center=int(np.flatnonzero(np.all(uv==0,axis=1))[0]);sides=np.flatnonzero(np.any(uv!=0,axis=1))
    records=[];checkers=[];common=[];frameids=[]
    for f in source:
        with np.load(e40.packet_path(E40,dataset,f["key"]),allow_pickle=False) as p:
            if p["variants"].astype(str).tolist()!=names or int(p["variant_order_version"])<2 or not np.array_equal(p["uv_vu"],uv):raise ValueError("E40 authoritative candidate/core9 source differs")
            checker=f["set_type"]=="checker"
            xy=p["corner_xy"][vi,center].copy() if checker else p["center_xy"][vi].copy()
            side=p["corner_xy"][vi,sides].copy() if checker else p["side_xy"][vi,sides].copy()
            valid=(p["corner_valid"][vi,sides]&p["corner_valid"][vi,center][None]).copy() if checker else p["valid"][vi,sides].copy()
            z=p["corner_depth_mm"].copy() if checker else p["depth_mm"].copy()
            record=dict(dataset=dataset,key=f["key"],set_type=f["set_type"],center_xy=xy,side_xy=side,valid=valid,
                depth_mm=z,uv_vu=uv[sides].copy(),image_shape_hw=p["image_shape_hw"].copy())
            records.append(record)
            if checker:
                joint=np.all(p["corner_valid"][:,sides]&p["corner_valid"][:,center,None],axis=(0,1))&np.isfinite(z)&(z>0)
                checkers.append(record);common.append(joint);frameids.extend([keys.index(f["key"])]*len(z))
    packet=dict(center_xy=np.concatenate([r["center_xy"] for r in checkers]),side_xy=np.concatenate([r["side_xy"] for r in checkers],axis=1),
        valid=np.concatenate([r["valid"] for r in checkers],axis=1),depth_mm=np.concatenate([r["depth_mm"] for r in checkers]),
        uv_vu=uv[sides],image_shape_hw=records[0]["image_shape_hw"],corner_frame_index=np.array(frameids),
        frame_binding_status=np.array("E40_source_file_verified_common_corner_mask"))
    common=np.concatenate(common)
    with np.load(E40/"eval"/dataset/"fits.npz",allow_pickle=False) as p:
        if not np.array_equal(common,p["training_common_point_mask"]):raise ValueError("Actual E40 formal common training support differs")
        oldfits={k:p[k].copy() for k in p.files if k.startswith("ideal_current__")}
    return packet,common,records,keys,oldfits


def fit_with(packet,train,solver):
    previous=bridge._robust_linear
    try:
        bridge._robust_linear=solver
        started=time.perf_counter()
        fitted=bridge.fit_corner_calibration(packet,train,grid_hw=(3,4),field_mode="vector")
        elapsed=time.perf_counter()-started
        return fitted,elapsed
    finally:bridge._robust_linear=previous


def compare_records(dataset,fold,records,keys,reference,candidate):
    rows=[]
    for record in records:
        valid=np.all(record["valid"],axis=0)&np.isfinite(record["depth_mm"])&(record["depth_mm"]>0)
        first=e40.geometry(record,reference);second=e40.geometry(record,candidate)
        common=valid&first["inverse_valid"]&second["inverse_valid"]
        uvxy=record["uv_vu"][:,::-1]
        # Zero/invalid reference points are retained in the requested count and
        # already excluded explicitly from the same observation qualification.
        with np.errstate(divide="ignore",invalid="ignore"):
            forward1=(reference["A"]/record["depth_mm"]+reference["C"])[None,:,None]*uvxy[:,None]+bridge.sample_field(reference["field"],record["side_xy"],record["image_shape_hw"])
            forward2=(candidate["A"]/record["depth_mm"]+candidate["C"])[None,:,None]*uvxy[:,None]+bridge.sample_field(candidate["field"],record["side_xy"],record["image_shape_hw"])
        z1=first["predicted_depth_mm"];z2=second["predicted_depth_mm"];z=record["depth_mm"]
        role="independent_scene" if record["set_type"]=="real" else ("heldout_checker" if keys.index(record["key"])%5==fold else "training_checker_diagnostic")
        mae1=float(np.mean(abs(z1[common]-z[common]))) if common.any() else None
        mae2=float(np.mean(abs(z2[common]-z[common]))) if common.any() else None
        row=dict(dataset=dataset,fold=fold,key=record["key"],set_type=record["set_type"],split_role=role,
            requested_points=len(z),eligible_all8_points=int(valid.sum()),common_positive_inverse_points=int(common.sum()),
            reference_inverse_failures=int(np.sum(valid&~first["inverse_valid"])),gram_inverse_failures=int(np.sum(valid&~second["inverse_valid"])),
            positive_inverse_mask_disagreements=int(np.sum(valid&(first["inverse_valid"]!=second["inverse_valid"]))),
            maximum_native_forward_difference_px=float(np.max(abs(forward2[:,valid]-forward1[:,valid]))) if valid.any() else None,
            maximum_D_difference_px_per_step=float(np.max(abs(second["D_per_view"][:,valid]-first["D_per_view"][:,valid]))) if valid.any() else None,
            maximum_positive_inverse_Z_difference_mm=float(np.max(abs(z2[common]-z1[common]))) if common.any() else None,
            median_positive_inverse_Z_difference_mm=float(np.median(abs(z2[common]-z1[common]))) if common.any() else None,
            reference_frame_MAE_mm=mae1,gram_frame_MAE_mm=mae2,
            frame_MAE_gram_minus_reference_mm=mae2-mae1 if mae1 is not None else None,
            minimum_abs_reference_inverse_denominator_px_per_step=float(np.min(abs(reference["A"]/z1[valid]))) if valid.any() else None,
            minimum_abs_gram_inverse_denominator_px_per_step=float(np.min(abs(candidate["A"]/z2[valid]))) if valid.any() else None)
        rows.append(row)
    return rows


def extraction_regression(out):
    """Direct opt-in/reference extraction regression on one known sparse model."""
    from scripts.calibration_validation.common.flatfield_scene_e39 import fast_robust_linear as oldfast
    original=bridge._robust_linear
    rng=np.random.default_rng(41);X=sparse.csr_matrix(rng.normal(size=(80,6)));theta=rng.normal(size=6)
    y=X@theta+rng.normal(0,.01,80);y[::17]+=1
    rows=[]
    for name,component,previous in (("gram_component",fast_robust_linear,oldfast),("lsmr_reference",lsmr_robust_linear,original)):
        current,info=component(X,y);old,_=previous(X,y)
        rows.append(dict(solver=name,coefficient_max_abs_difference=float(np.max(abs(current-old))),
            forward_max_abs_difference=float(np.max(abs(X@(current-old)))),diagnostics=info))
    report=dict(status="passed" if all(r["coefficient_max_abs_difference"]==0 for r in rows) else "failed",rows=rows,
        boundary="Component extraction regression on a prescribed small sparse example; actual25 source comparisons below remain necessary.")
    dump(out/"component_extraction_regression.json",report)
    if report["status"]!="passed":raise AssertionError("Extracted backend changed old arithmetic")


def run(args):
    out=Path(args.root)/"solver";out.mkdir(parents=True,exist_ok=True);threadpool_limits(1)
    extraction_regression(out);timings=[];comparisons=[];fit_rows=[];began=time.perf_counter()
    for di,dataset in enumerate(args.datasets):
        packet,common,records,keys,oldfits=data_for(dataset)
        for fold in args.folds:
            train=common&(packet["corner_frame_index"]%5!=fold)
            if train.sum()<100:raise ValueError("Too few actual E40 joint train corners")
            warmups={};fits={};repeat_fits={name:[] for name in SOLVERS}
            # Per-problem warmup is measured separately, never in headline timing.
            for name,solver in SOLVERS.items():
                fit,elapsed=fit_with(packet,train,solver);warmups[name]=elapsed
                timings.append(dict(dataset=dataset,fold=fold,solver=name,phase="warmup",repeat=-1,order=len(warmups)-1,
                    wall_seconds=elapsed,train_common_checker_points=int(train.sum()),IRLS_iterations=fit["fit_diagnostics"]["irls_iterations"]))
            for repeat in range(args.repeats):
                order=list(SOLVERS)
                if (di+fold+repeat)%2:order.reverse()
                for position,name in enumerate(order):
                    fit,elapsed=fit_with(packet,train,SOLVERS[name]);fits[name]=fit;repeat_fits[name].append(fit)
                    timings.append(dict(dataset=dataset,fold=fold,solver=name,phase="timed",repeat=repeat,order=position,
                        wall_seconds=elapsed,train_common_checker_points=int(train.sum()),IRLS_iterations=fit["fit_diagnostics"]["irls_iterations"]))
            ref=fits["lsmr_reference"];fast=fits["gram_component"]
            prefix="ideal_current__fold"+str(fold)+"__field"
            regression=dict(A_difference=float(fast["A"]-float(oldfits[prefix+"__A"])),C_difference=float(fast["C"]-float(oldfits[prefix+"__C"])),
                field_max_abs_difference_px=float(np.max(abs(fast["field"]-oldfits[prefix+"__field"]))))
            folder=out/dataset/f"fold{fold}";folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/"fits.npz",**{name+"__"+key:(fitted[key] if key=="field" else np.array(fitted[key]))
                for name,fitted in fits.items() for key in ("A","C","field")},train_point_mask=train,uv_vu=packet["uv_vu"])
            repeat_error={name:max(float(np.max(abs(fitted["field"]-repeated["field"]))) for repeated in repeat_fits[name]) for name,fitted in fits.items()}
            row=dict(dataset=dataset,fold=fold,training_checker_frames=len([k for i,k in enumerate(keys) if i%5!=fold]),
                heldout_checker_frames=len([k for i,k in enumerate(keys) if i%5==fold]),train_common_checker_points=int(train.sum()),
                reference_A=ref["A"],reference_C=ref["C"],gram_A=fast["A"],gram_C=fast["C"],
                gram_minus_reference_A=fast["A"]-ref["A"],gram_minus_reference_C=fast["C"]-ref["C"],
                reference_diagnostics=ref["fit_diagnostics"],gram_diagnostics=fast["fit_diagnostics"],
                unchanged_E40_gram_parameter_regression=regression,repeat_field_max_abs_difference=repeat_error,
                warmup_wall_seconds=warmups,timing_repeats=args.repeats,
                train_keys=[k for i,k in enumerate(keys) if i%5!=fold],test_keys=[k for i,k in enumerate(keys) if i%5==fold])
            for name in SOLVERS:
                ts=[t["wall_seconds"] for t in timings if t["dataset"]==dataset and t["fold"]==fold and t["solver"]==name and t["phase"]=="timed"]
                row[name+"_median_seconds"]=float(np.median(ts));row[name+"_range_seconds"]=[min(ts),max(ts)]
            row["median_reference_over_gram_speed_ratio"]=row["lsmr_reference_median_seconds"]/row["gram_component_median_seconds"]
            fit_rows.append(row);comparisons.extend(compare_records(dataset,fold,records,keys,ref,fast))
            dump(folder/"fit_info.json",row);write_csv(out/"timings.csv",timings);write_csv(out/"per_frame_comparisons.csv",comparisons)
            dump(out/"progress.json",dict(completed_problems=len(fit_rows),requested_problems=len(args.datasets)*len(args.folds),last_problem=row,
                elapsed_seconds=time.perf_counter()-began))
            print("E41 solver",dataset,"fold",fold,"LSMR",round(row["lsmr_reference_median_seconds"],4),"Gram",round(row["gram_component_median_seconds"],4),"ratio",round(row["median_reference_over_gram_speed_ratio"],2),flush=True)
        del packet,records,oldfits;gc.collect()
    summary=dict(actual_field_problems=len(fit_rows),expected_field_problems=len(args.datasets)*len(args.folds),timing_repeats=args.repeats,
        per_problem_timing_rows=timings,fit_rows=fit_rows,
        source_observation_frame_comparisons=len(comparisons),datasets=args.datasets,folds=args.folds,
        objective="Same componentwise soft-L1 IRLS scale0.3,15 iterations,1e-8 prediction stopping. Joint A/C+full8-view2D3x4field, unchanged endpoint bilinear gauge. E40all-candidate common checker training mask; only numerical backend changes.",
        timing="Whole fit_corner_calibration including both rawcurve2column and joint194column solves, design/setup/gauge/support/rank overhead. Eachproblem warms eachbackend separately,3 measured runs alternate order; CPUthreadpool1; data loading/prediction comparison excluded.",
        limits="Same numerical objective is not a promise of bit equality. Gram squares conditioning; field/curve gauge means raw coefficient differences must be assessed via predictions. Comparisons cover eachfold on every same-batch checker/real packet; trainingchecker rows are diagnostics and are labeled. This is not a replacement of productionMATLAB GA's different objective.",
        production_or_original_writes=False)
    finite=[r for r in comparisons if r["maximum_native_forward_difference_px"] is not None]
    depths=[r for r in comparisons if r["maximum_positive_inverse_Z_difference_mm"] is not None]
    summary.update(maximum_all_source_forward_difference_px=max(r["maximum_native_forward_difference_px"] for r in finite),
        maximum_all_source_D_difference_px_per_step=max(r["maximum_D_difference_px_per_step"] for r in finite),
        total_positive_inverse_mask_disagreements=sum(r["positive_inverse_mask_disagreements"] for r in comparisons),
        maximum_common_positive_inverse_Z_difference_mm=max(r["maximum_positive_inverse_Z_difference_mm"] for r in depths),
        maximum_absolute_frame_MAE_difference_mm=max(abs(r["frame_MAE_gram_minus_reference_mm"]) for r in depths),
        median_per_problem_speed_ratio=float(np.median([r["median_reference_over_gram_speed_ratio"] for r in fit_rows])),
        unstable_cases=[r for r in comparisons if r["positive_inverse_mask_disagreements"] or
            (r["maximum_native_forward_difference_px"] is not None and r["maximum_native_forward_difference_px"]>.001) or
            (r["frame_MAE_gram_minus_reference_mm"] is not None and abs(r["frame_MAE_gram_minus_reference_mm"])>.01)],
        diagnostic_thresholds="Report cases with anypositive-mask disagreement, maxforward>.001px, orabsframeMAEdiff>.01mm; thresholds only route numerical diagnostics, do not select solver or discardframes")
    dump(out/"summary.json",summary)
    print({k:summary[k] for k in ["actual_field_problems","maximum_all_source_forward_difference_px","total_positive_inverse_mask_disagreements","maximum_common_positive_inverse_Z_difference_mm","maximum_absolute_frame_MAE_difference_mm","median_per_problem_speed_ratio"]},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--datasets",nargs="+",default=list(e40.DATASETS))
    p.add_argument("--folds",nargs="+",type=int,default=list(range(5)))
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    if args.repeats<1 or any(f not in range(5) for f in args.folds):raise ValueError("Positive repeats and originalfive fold IDs required")
    run(args)


if __name__=="__main__":main()
