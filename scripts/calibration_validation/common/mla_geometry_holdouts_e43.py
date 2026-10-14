"""E43: fixed-reference encoded ideal/current curve/field domain holdouts.

Only checker training composition changes. Source frame/physical IDs, encoded
core9 observations, SL Z, archived K/T and 8-view2D3x4 complexity stay frozen.
The E41 formal common training eligibility is retained for regression parity.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay,QhullError
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from algorithms.robust_linear import fast_robust_linear
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
import scripts.calibration_validation.common.mla_refine_eval_e40 as e40
from scripts.calibration_validation.common.flatfield_scene_e39 import dump,write_csv

ROOT=RUNS_ROOT / 'calibration/20261010_mla_holdouts_e43'
E41=RUNS_ROOT / 'calibration/20261010_mla_components_e41'
PROTOCOLS=("index5","depth3","fov3")


def load_data(dataset):
    source,corners,keys,uv=e40.source_roster(dataset)
    spec=e40.candidate_specs(E41/"candidate_manifest.json",[dataset])[dataset]
    names=[c["name"] for c in spec["candidates"]];vi=names.index("ideal_current")
    center=int(np.flatnonzero(np.all(uv==0,axis=1))[0]);sides=np.flatnonzero(np.any(uv!=0,axis=1))
    records=[];checkers=[];ids=[]
    for f in source:
        with np.load(e40.packet_path(E41,dataset,f["key"]),allow_pickle=False) as p:
            if p["variants"].astype(str).tolist()!=names or not np.array_equal(p["uv_vu"],uv):raise ValueError("Frozen E41 candidate/core9 identity differs")
            checker=f["set_type"]=="checker"
            xy=p["corner_xy"][vi,center].copy() if checker else p["center_xy"][vi].copy()
            side=p["corner_xy"][vi,sides].copy() if checker else p["side_xy"][vi,sides].copy()
            valid=(p["corner_valid"][vi,sides]&p["corner_valid"][vi,center][None]).copy() if checker else p["valid"][vi,sides].copy()
            z=p["corner_depth_mm"].copy() if checker else p["depth_mm"].copy()
            physical=p["corner_index"].copy() if checker else p["source_feature_index"].copy()
            if checker:
                rows=corners["corner_frame_index"]==keys.index(f["key"])
                if not np.array_equal(physical,corners["corner_index"][rows]) or not np.array_equal(z,corners["depth_mm"][rows]):raise ValueError("Physical corner/Z identities changed")
            record=dict(dataset=dataset,key=f["key"],set_type=f["set_type"],group=f["group"],center_xy=xy,side_xy=side,valid=valid,
                depth_mm=z,physical_index=physical,uv_vu=uv[sides],image_shape_hw=p["image_shape_hw"].copy())
            records.append(record)
            if checker:checkers.append(record);ids.extend([keys.index(f["key"])]*len(z))
    packet=dict(center_xy=np.concatenate([r["center_xy"] for r in checkers]),side_xy=np.concatenate([r["side_xy"] for r in checkers],axis=1),
        valid=np.concatenate([r["valid"] for r in checkers],axis=1),depth_mm=np.concatenate([r["depth_mm"] for r in checkers]),
        uv_vu=uv[sides],image_shape_hw=records[0]["image_shape_hw"],corner_frame_index=np.asarray(ids),
        frame_binding_status=np.array("E41_source_file_verified_physical_corner_ID_frozen_reference"))
    with np.load(E41/"eval"/dataset/"fits.npz",allow_pickle=False) as p:
        common=p["training_common_point_mask"].copy()
        original={k:p[k].copy() for k in p.files if k.startswith("ideal_current__")}
    if common.shape!=(len(packet["depth_mm"]),):raise ValueError("Frozen E41 joint train support differs")
    return packet,common,records,checkers,keys,original


def group_definitions(dataset,checkers,keys):
    descriptors=[]
    for r in checkers:
        h,w=r["image_shape_hw"];inside=np.isfinite(r["center_xy"]).all(1)
        board_center=np.median(r["center_xy"][inside],axis=0)
        positive=np.isfinite(r["depth_mm"])&(r["depth_mm"]>0)
        if not positive.any() or not inside.any():raise ValueError("No source geometry to define independent holdout groups")
        descriptors.append(dict(key=r["key"],source_frame_index=keys.index(r["key"]),median_reference_Z_mm=float(np.median(r["depth_mm"][positive])),
            baseline_encoded_board_center_xy0=board_center,actual_image_center_xy0=[(w-1)/2,(h-1)/2],
            board_center_FOV_radius_px=float(np.linalg.norm(board_center-np.array([(w-1)/2,(h-1)/2])))))
    groups={"index5":{k:i%5 for i,k in enumerate(keys)}}
    for scheme,quantity in (("depth3","median_reference_Z_mm"),("fov3","board_center_FOV_radius_px")):
        ordered=sorted(descriptors,key=lambda r:(r[quantity],r["key"]))
        split=np.array_split(np.arange(len(ordered)),3)
        groups[scheme]={ordered[int(index)]["key"]:gi for gi,indices in enumerate(split) for index in indices}
    for r in descriptors:r["heldout_group_by_protocol"]={scheme:groups[scheme][r["key"]] for scheme in PROTOCOLS}
    return dict(dataset=dataset,descriptors=descriptors,groups=groups,
        grouping="Before anyfit: originalindexmod5, or rank-balanced thirds of fixed per-frame sourceZ median / encoded board-center distance to actual image center; sourcekey breaks ties. Full group heldout.",
        FOV_definition="Distance in native LFpixels from median baselineencoded center-corner XY0 to[(W-1)/2,(H-1)/2]; notboard-internal radius.",
        reference_scope="Archived sourceZ andK/T fixed; known nominal board/SL/reference uncertainties not resolved by these splits",
        hardware_scope="1031/1222 same earliercamera/optics butmirror/scanning condition differs;0524 historical installation-problem small-array branch;0526/0526_2 reassembled65MP with different25/50mm optics. No general spatial-calibration failure inference.")


def support_data(packet,train):
    selected=packet["center_xy"][train];z=packet["depth_mm"][train];h,w=packet["image_shape_hw"]
    counts=np.zeros((3,4),int)
    iy=np.minimum((selected[:,1]/h*3).astype(int),2);ix=np.minimum((selected[:,0]/w*4).astype(int),3)
    inside=(iy>=0)&(ix>=0)&(iy<3)&(ix<4);np.add.at(counts,(iy[inside],ix[inside]),1)
    hull=None;status="available"
    try:hull=Delaunay(selected)
    except QhullError:status="unavailable_degenerate_train_center_hull"
    span=[float(z.min()),float(z.max())] if len(z) else [None,None]
    return dict(block_corner_counts=counts,train_reference_Z_range_mm=span,hull_status=status,
        center_train_bbox_xy0=[selected.min(0),selected.max(0)] if len(selected) else None),hull


def coverage_for(record,support,hull):
    z=record["depth_mm"];eligible=np.all(record["valid"],axis=0)&np.isfinite(z)&(z>0)
    xy=record["center_xy"];h,w=record["image_shape_hw"]
    blocks=np.zeros((3,4),int)
    if eligible.any():
        p=xy[eligible];iy=np.clip((p[:,1]/h*3).astype(int),0,2);ix=np.clip((p[:,0]/w*4).astype(int),0,3);np.add.at(blocks,(iy,ix),1)
    outside=None
    if hull is not None:outside=np.zeros(len(z),bool);outside[eligible]=hull.find_simplex(xy[eligible])<0
    lo,hi=support["train_reference_Z_range_mm"]
    below=eligible&(z<lo);above=eligible&(z>hi)
    return dict(input_eligible_mask=eligible,outside_hull_mask=outside,Z_below_training_mask=below,Z_above_training_mask=above,
        test_block_counts=blocks,requested_points=len(z),input_eligible_points=int(eligible.sum()),
        test_outside_center_hull_points=int(outside.sum()) if outside is not None else None,
        test_below_training_Z_points=int(below.sum()),test_above_training_Z_points=int(above.sum()),
        test_outside_training_Z_points=int((below|above).sum()))


def score_frame(dataset,scheme,fold,record,fits,support,hull,role,out):
    values={state:e40.geometry(record,fit) for state,fit in fits.items()}
    cov=coverage_for(record,support,hull);eligible=cov["input_eligible_mask"]
    common=eligible&values["curve"]["inverse_valid"]&values["field"]["inverse_valid"]
    rows=[]
    for state,value in values.items():
        own=eligible&value["inverse_valid"]
        for domain,mask in (("state_positive_inverse",own),("curve_field_common_positive_inverse",common)):
            metrics=e40.score_geometry(value,record["depth_mm"],eligible,mask)
            pred=value["predicted_depth_mm"];delta=pred[mask]-record["depth_mm"][mask]
            rows.append(dict(dataset=dataset,protocol=scheme,fold=fold,key=record["key"],set_type=record["set_type"],split_role=role,state=state,depth_support=domain,
                A=fits[state]["A"],C=fits[state]["C"],requested_points=len(eligible),input_eligible_points=int(eligible.sum()),
                inverse_failures=int(np.sum(eligible&~value["inverse_valid"])),
                positive_prediction_max_mm=float(np.max(pred[mask])) if mask.any() else None,
                absolute_depth_error_p95_mm=float(np.percentile(abs(delta),95)) if len(delta) else None,
                absolute_depth_error_max_mm=float(np.max(abs(delta))) if len(delta) else None,
                test_outside_center_hull_points=cov["test_outside_center_hull_points"],test_outside_training_Z_points=cov["test_outside_training_Z_points"],
                **metrics))
    dest=out/dataset/scheme/f"fold{fold}"/"details"/record["group"]/(record["key"].rsplit("/",1)[1]+".npz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    save=dict(reference_Z_mm=record["depth_mm"],physical_index=record["physical_index"],center_xy=record["center_xy"],
        input_eligible_mask=eligible,common_positive_inverse_mask=common,
        predicted_depth_mm=np.stack([values[s]["predicted_depth_mm"] for s in ("curve","field")]),
        inverse_valid=np.stack([values[s]["inverse_valid"] for s in ("curve","field")]),
        D_per_view=np.stack([values[s]["D_per_view"] for s in ("curve","field")]),
        Z_below_training_mask=cov["Z_below_training_mask"],Z_above_training_mask=cov["Z_above_training_mask"])
    if cov["outside_hull_mask"] is not None:save["outside_train_center_hull_mask"]=cov["outside_hull_mask"]
    np.savez_compressed(dest,**save)
    coverage=dict(dataset=dataset,protocol=scheme,fold=fold,key=record["key"],set_type=record["set_type"],split_role=role,
        **{k:v for k,v in cov.items() if not k.endswith("_mask")},
        common_positive_inverse_points=int(common.sum()),curve_inverse_failures=int(np.sum(eligible&~values["curve"]["inverse_valid"])),
        field_inverse_failures=int(np.sum(eligible&~values["field"]["inverse_valid"])))
    return rows,coverage


def regression(dataset,rows,models,oldfits):
    with (E41/"eval"/dataset/"per_frame.csv").open(encoding="utf-8-sig",newline="") as f:
        old=[r for r in csv.DictReader(f) if r["variant"]=="ideal_current" and r["support"]=="own_support" and r["set_type"]=="checker"]
    oldmap={(r["key"],r["state"]):r for r in old}
    current=[r for r in rows if r["protocol"]=="index5" and r["set_type"]=="checker" and r["depth_support"]=="curve_field_common_positive_inverse"]
    maximum=0.;count_errors=0
    metrics=("mae_mm","bias_mm","forward_component_rms_native_px","forward_component_rms_px_per_step","transverse_rms_px_per_step","median_view_MAD_px_per_step")
    for r in current:
        previous=oldmap[r["key"],r["state"]]
        for k in metrics:
            if r[k] is not None and previous[k]!="":maximum=max(maximum,abs(r[k]-float(previous[k])))
            elif (r[k] is None)!=(previous[k]==""):count_errors+=1
        count_errors+=int(r["n_depth_points"]!=int(previous["n_depth_points"]) or r["input_eligible_points"]!=int(previous["n_eligible"]) or r["inverse_failures"]!=int(previous["invalid_inverse"]))
    parameter_error=0.
    for key,fit in models.items():
        scheme,fold,state=key
        if scheme!="index5":continue
        prefix="ideal_current__fold"+str(fold)+"__"+state
        parameter_error=max(parameter_error,abs(fit["A"]-float(oldfits[prefix+"__A"])),abs(fit["C"]-float(oldfits[prefix+"__C"])),
            float(np.max(abs(fit["field"]-oldfits[prefix+"__field"]))))
    return dict(dataset=dataset,index5_checked_checker_state_rows=len(current),expected_checker_state_rows=len(old),
        maximum_metric_difference=maximum,coverage_count_mismatches=count_errors,maximum_AC_field_parameter_difference=parameter_error,
        status="passed" if maximum==0 and count_errors==0 and parameter_error==0 and len(current)==len(old) else "failed")


def summarize(rows,failures):
    results=[]
    for ds,scheme,state,domain in sorted({(r["dataset"],r["protocol"],r["state"],r["depth_support"]) for r in rows if r["split_role"]=="heldout_checker"}):
        chosen=[r for r in rows if (r["dataset"],r["protocol"],r["state"],r["depth_support"])==(ds,scheme,state,domain) and r["split_role"]=="heldout_checker"]
        result=dict(dataset=ds,protocol=scheme,state=state,depth_support=domain,checker_frames=len(chosen),
            zero_positive_inverse_frames=[r["key"] for r in chosen if r["n_depth_points"]==0],
            requested_points=sum(r["requested_points"] for r in chosen),input_eligible_points=sum(r["input_eligible_points"] for r in chosen),
            depth_scored_points=sum(r["n_depth_points"] for r in chosen),inverse_failures=sum(r["inverse_failures"] for r in chosen))
        for metric in ("mae_mm","bias_mm","forward_component_rms_native_px","forward_component_rms_px_per_step","transverse_rms_px_per_step","median_view_MAD_px_per_step"):
            values=[r[metric] for r in chosen if r[metric] is not None];result[metric]=float(np.mean(values)) if values else None
        result["maximum_positive_prediction_mm"]=max((r["positive_prediction_max_mm"] for r in chosen if r["positive_prediction_max_mm"] is not None),default=None)
        result["maximum_absolute_depth_error_mm"]=max((r["absolute_depth_error_max_mm"] for r in chosen if r["absolute_depth_error_max_mm"] is not None),default=None)
        results.append(result)
    return dict(results=results,fit_failures=failures,statistical_unit="Primaryheldoutchecker eachframe once perprotocol; real fold×frame rows diagnostic only, not pooled independent samples",
        boundary="Fixed inherited referenceZ/K/T, same encoded observer/nominal board, same model complexity. Split generalization tests cannot identify optical center truth, intrinsic vsSL scale, orgeneral spatial-calibration efficacy. No hugepositive depth clipping.")


def finalize(rows,coverage,models,anchors,failures,datasets,out):
    """Summarize paired frames/support and independently re-read saved points."""
    from scipy.stats import wilcoxon
    paired=[];differences=[];support_rows=[];group_results=[]
    for dataset in datasets:
        for scheme in PROTOCOLS:
            chosen=[r for r in rows if r["dataset"]==dataset and r["protocol"]==scheme and r["split_role"]=="heldout_checker"
                and r["depth_support"]=="curve_field_common_positive_inverse"]
            curve={r["key"]:r for r in chosen if r["state"]=="curve"};field={r["key"]:r for r in chosen if r["state"]=="field"}
            delta=[]
            for key in sorted(set(curve)&set(field)):
                if curve[key]["mae_mm"] is None or field[key]["mae_mm"] is None:continue
                value=field[key]["mae_mm"]-curve[key]["mae_mm"];delta.append(value)
                differences.append(dict(dataset=dataset,protocol=scheme,key=key,fold=field[key]["fold"],field_minus_curve_MAE_mm=value,
                    curve_MAE_mm=curve[key]["mae_mm"],field_MAE_mm=field[key]["mae_mm"],depth_points=field[key]["n_depth_points"],
                    test_outside_training_Z_points=field[key]["test_outside_training_Z_points"],test_outside_center_hull_points=field[key]["test_outside_center_hull_points"]))
            delta=np.array(delta)
            paired.append(dict(dataset=dataset,protocol=scheme,checker_frame_pairs=len(delta),field_better_frames=int(np.sum(delta<0)),ties=int(np.sum(delta==0)),
                mean_field_minus_curve_MAE_mm=float(np.mean(delta)) if len(delta) else None,
                median_field_minus_curve_MAE_mm=float(np.median(delta)) if len(delta) else None,
                nominal_frame_Wilcoxon_p=float(wilcoxon(delta).pvalue) if len(delta) and np.any(delta) else None))
            cov=[r for r in coverage if r["dataset"]==dataset and r["protocol"]==scheme and r["split_role"]=="heldout_checker"]
            n=sum(r["input_eligible_points"] for r in cov)
            support_rows.append(dict(dataset=dataset,protocol=scheme,checker_frames=len(cov),input_eligible_points=n,
                outside_train_center_hull_points=sum(r["test_outside_center_hull_points"] or 0 for r in cov),
                outside_train_reference_Z_points=sum(r["test_outside_training_Z_points"] for r in cov),
                outside_train_center_hull_fraction=sum(r["test_outside_center_hull_points"] or 0 for r in cov)/n if n else None,
                outside_train_reference_Z_fraction=sum(r["test_outside_training_Z_points"] for r in cov)/n if n else None))
            for fold in sorted({r["fold"] for r in chosen}):
                for state in ("curve","field"):
                    ff=[r for r in chosen if r["fold"]==fold and r["state"]==state]
                    cc=[r for r in cov if r["fold"]==fold];points=sum(r["input_eligible_points"] for r in cc)
                    group_results.append(dict(dataset=dataset,protocol=scheme,fold=fold,state=state,checker_frames=len(ff),
                        frame_mean_MAE_mm=float(np.mean([r["mae_mm"] for r in ff if r["mae_mm"] is not None])) if any(r["mae_mm"] is not None for r in ff) else None,
                        input_points=points,Z_outside_train_points=sum(r["test_outside_training_Z_points"] for r in cc),
                        outside_train_center_hull_points=sum(r["test_outside_center_hull_points"] or 0 for r in cc)))
    validation=[]
    for dataset in datasets:
        dsrows=[r for r in rows if r["dataset"]==dataset];bykey={}
        for r in dsrows:bykey.setdefault((r["protocol"],r["fold"],r["key"]),[]).append(r)
        maxerr=0.;counterr=0;checked=0
        for (scheme,fold,key),rr in bykey.items():
            path=out/dataset/scheme/f"fold{fold}"/"details"/key.rsplit("/",1)[0]/(key.rsplit("/",1)[1]+".npz")
            with np.load(path,allow_pickle=False) as p:
                eligible=p["input_eligible_mask"];expected_common=eligible&np.all(p["inverse_valid"],axis=0)
                if not np.array_equal(expected_common,p["common_positive_inverse_mask"]):counterr+=1
                for r in rr:
                    state=("curve","field").index(r["state"])
                    mask=(eligible&p["inverse_valid"][state]) if r["depth_support"]=="state_positive_inverse" else expected_common
                    counterr+=int(r["n_depth_points"]!=int(mask.sum()) or r["inverse_failures"]!=int(np.sum(eligible&~p["inverse_valid"][state])))
                    if mask.any():
                        dz=p["predicted_depth_mm"][state,mask]-p["reference_Z_mm"][mask]
                        maxerr=max(maxerr,abs(float(np.mean(abs(dz)))-r["mae_mm"]),abs(float(np.mean(dz))-r["bias_mm"]))
                    checked+=1
        overlap=sum(len(set(r["train_keys"])&set(r["test_keys"])) for r in models if r["dataset"]==dataset)
        unique_errors=0
        for scheme in PROTOCOLS:
            rr=[r for r in dsrows if r["protocol"]==scheme and r["split_role"]=="heldout_checker" and r["state"]=="curve" and r["depth_support"]=="state_positive_inverse"]
            unique_errors+=len(rr)-len({r["key"] for r in rr})
        validation.append(dict(dataset=dataset,saved_detail_packets_recomputed=len(bykey),frame_rows_recomputed=checked,MAE_bias_max_abs_recalculation_mm=maxerr,
            mask_or_inverse_count_errors=counterr,train_test_source_overlaps=overlap,duplicate_primary_checker_frames=unique_errors,
            status="passed" if maxerr==0 and counterr==0 and overlap==0 and unique_errors==0 else "failed"))
    summary=summarize(rows,failures);summary.update(index5_regression=anchors,fit_metadata=models,paired_checker=paired,training_test_support=support_rows,
        heldout_group_results=group_results,requested_datasets=datasets,protocols=list(PROTOCOLS),actual_split_fits=len(models),expected_split_fits=len(datasets)*11,
        independent_point_packet_validation=validation,original_or_production_writes=False)
    write_csv(out/"paired_checker.csv",paired);write_csv(out/"paired_checker_per_frame.csv",differences)
    write_csv(out/"training_test_support.csv",support_rows);write_csv(out/"heldout_group_results.csv",group_results)
    dump(out/"summary.json",summary)
    dump(out/"validation.json",dict(status="passed" if all(a["status"]=="passed" for a in anchors) and all(r["status"]=="passed" for r in validation) and not failures else "has_failures",
        index5_regression=anchors,independent_point_packet_validation=validation,fit_failures=failures,actual_split_fits=len(models),
        primary_checker_rows=sum(r["split_role"]=="heldout_checker" for r in rows),independent_scene_perfold_diagnostic_rows=sum(r["split_role"]!="heldout_checker" for r in rows)))
    plot_summary(summary,out)
    return summary


def run(args):
    out=Path(args.root);out.mkdir(parents=True,exist_ok=True);threadpool_limits(1);bridge._robust_linear=fast_robust_linear
    all_rows=[];all_coverage=[];fits_metadata=[];failures=[];anchors=[]
    for dataset in args.datasets:
        packet,common,records,checkers,keys,oldfits=load_data(dataset)
        groups=group_definitions(dataset,checkers,keys)
        dump(out/dataset/"groups_prefit.json",groups)  # Always before any fit in this batch.
        models={};rows=[];coverage=[]
        for scheme in PROTOCOLS:
            assignment=groups["groups"][scheme]
            for fold in sorted(set(assignment.values())):
                train_keys=[k for k in keys if assignment[k]!=fold];test_keys=[k for k in keys if assignment[k]==fold]
                selected=np.array([assignment[keys[int(i)]]!=fold for i in packet["corner_frame_index"]])&common
                try:
                    if selected.sum()<100 or len(train_keys)<3:raise ValueError("Insufficient frozen training corner/frame support")
                    curve=bridge.fit_global_curve(packet,selected)
                    field=bridge.fit_corner_calibration(packet,selected,grid_hw=(3,4),field_mode="vector")
                    fits=dict(curve=dict(curve,field=np.zeros_like(field["field"])),field=field)
                    support,hull=support_data(packet,selected)
                except Exception as exc:
                    failures.append(dict(dataset=dataset,protocol=scheme,fold=fold,train_keys=train_keys,test_keys=test_keys,error=repr(exc),
                        action="No fallback or higher field complexity; failed testfold remains missing evaluation counted in manifest"));continue
                folder=out/dataset/scheme/f"fold{fold}";folder.mkdir(parents=True,exist_ok=True)
                save={}
                for state,fit in fits.items():
                    models[scheme,fold,state]=fit
                    for k in ("A","C","field"):save[state+"__"+k]=fit[k]
                np.savez_compressed(folder/"fits.npz",**save,train_point_mask=selected,uv_vu=packet["uv_vu"])
                info=dict(dataset=dataset,protocol=scheme,fold=fold,train_keys=train_keys,test_keys=test_keys,
                    train_common_corners=int(selected.sum()),support=support,
                    curve_A=curve["A"],curve_C=curve["C"],field_A=field["A"],field_C=field["C"],
                    field_fit_diagnostics=field["fit_diagnostics"],field_node_support_weight=field["field_node_support_weight"],
                    no_test_or_real_in_fit=True,train_test_intersection=sorted(set(train_keys)&set(test_keys)))
                fits_metadata.append(info);dump(folder/"fit_info.json",info)
                for record in records:
                    if record["set_type"]=="checker" and record["key"] not in test_keys:continue
                    role="heldout_checker" if record["set_type"]=="checker" else "independent_scene_perfold_diagnostic"
                    rr,cov=score_frame(dataset,scheme,fold,record,fits,support,hull,role,out);rows.extend(rr);coverage.append(cov)
                print("E43",dataset,scheme,"fold",fold,"train",int(selected.sum()),"test",len(test_keys),flush=True)
        anchor=regression(dataset,rows,models,oldfits);anchors.append(anchor);dump(out/dataset/"index5_regression.json",anchor)
        all_rows.extend(rows);all_coverage.extend(coverage)
        write_csv(out/dataset/"per_frame.csv",rows);write_csv(out/dataset/"coverage.csv",coverage)
        dump(out/dataset/"summary.json",summarize(rows,[r for r in failures if r["dataset"]==dataset]))
        del packet,records,models;gc.collect()
    write_csv(out/"per_frame.csv",all_rows);write_csv(out/"coverage.csv",all_coverage)
    finalize(all_rows,all_coverage,fits_metadata,anchors,failures,args.datasets,out)


def summary_only(args):
    rows=[];coverage=[];models=[];anchors=[];failures=[]
    for dataset in args.datasets:
        for filename,target in (("per_frame.csv",rows),("coverage.csv",coverage)):
            with (args.root/dataset/filename).open(encoding="utf-8-sig",newline="") as f:
                for row in csv.DictReader(f):
                    for key,value in list(row.items()):
                        if key in ("dataset","protocol","key","set_type","split_role","state","depth_support"):continue
                        if value=="":row[key]=None;continue
                        try:row[key]=int(value)
                        except ValueError:
                            try:row[key]=float(value)
                            except ValueError:pass
                    target.append(row)
        anchors.append(e40.load(args.root/dataset/"index5_regression.json"))
        for path in sorted((args.root/dataset).glob("*/fold*/fit_info.json")):models.append(e40.load(path))
        failures.extend(e40.load(args.root/dataset/"summary.json")["fit_failures"])
    return finalize(rows,coverage,models,anchors,failures,args.datasets,args.root)


def plot_summary(summary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records=[r for r in summary["results"] if r["depth_support"]=="curve_field_common_positive_inverse"]
    ds=summary["requested_datasets"];fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    lookup={(r["dataset"],r["protocol"],r["state"]):r for r in records}
    for ax,metric,title in zip(axes,["mae_mm","forward_component_rms_native_px","inverse_failures"],["Heldoutchecker Z MAE (mm)","Native forward RMS (px)","Invalid positive inverses"]):
        for scheme,color in [("index5","#4a83b2"),("depth3","#d18039"),("fov3","#559459")]:
            for state,ls in [("curve","--"),("field","-")]:
                values=[lookup.get((d,scheme,state),{}).get(metric,np.nan) for d in ds]
                ax.plot(range(len(ds)),values,ls+"o",color=color,label=scheme+"/"+state)
        ax.set_xticks(range(len(ds)),[d[4:] for d in ds],rotation=35);ax.set_title(title);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,ncol=2);fig.suptitle("Fixed-reference domain holdouts; each checker scored once; real diagnoses separate")
    fig.tight_layout();fig.savefig(out/"holdout_summary.png",dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--datasets",nargs="+",default=list(e40.DATASETS))
    p.add_argument("--summary-only",action="store_true",help="Recompute summaries/support/validation from existing outputs without fitting")
    args=p.parse_args()
    if args.summary_only:summary_only(args)
    else:run(args)


if __name__=="__main__":main()
