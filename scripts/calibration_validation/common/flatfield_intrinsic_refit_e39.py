"""E39 D: train-only K(radial2)/SL->LF rigid T after RAW frontend changes.

Frame and physical corner identities come from source-bound E38 packets, not
pooled coordinate matching. Existing SL native corner observations and their
verified, fold-stable identity permutations are reused without choosing signs
or permutations from E39 depth errors. K/T are fitted only on training frames;
test images fit only their board pose. Original E01/E38 outputs stay unchanged.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO=Path(__file__).resolve().parents[3]
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs
from scripts.calibration_validation.common.validate_pnp_sl_reference import calibrate,evaluate,fit_extrinsic,pnp,clean,self_check

ROOT=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39'
OUT=ROOT/"sources/intrinsic_refit"
E38=RUNS_ROOT / 'calibration/20261009_natural_texture_e38/inputs'
OLD=RUNS_ROOT / 'calibration/20260930_all_sl'
DATASETS=("20251031","20251222","20260524","20260526","20260526_2")
PRIORITY=("ideal__current","local__current","smooth__current","ideal__none",
          "ideal__full","ideal__bias_current","ideal__cap2_all")


def load_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(list,dict,np.ndarray)) else v for k,v in row.items()})


def path_key(path):return str(Path(path).resolve()).casefold()


def source_inputs(dataset,out=OUT):
    """Recover reference geometry by exact declared public-image path."""
    d,board,oldframes=load_inputs(OLD/"camera_observations.json",OLD/dataset/"sl_native",dataset)
    with np.load(E38/dataset/"corner_packet.npz",allow_pickle=False) as src:
        packet={key:src[key].copy() for key in src.files}
    manifest=load_json(E38/"manifest.json")
    source_frames={path_key(f["views_path"]):f["key"] for f in manifest["frames"] if f["dataset"]==dataset and f["set_type"]=="checker"}
    aliases={}
    for pose in d["poses"]:
        source=path_key(pose["sourceFile"])
        if source not in source_frames:continue
        # For these5 batches SL key is explicit or the verified source folder.
        slkey=pose.get("slKey",Path(pose["sourceFile"]).parent.name+"/"+Path(pose["sourceFile"]).stem)
        aliases[slkey]=dict(canonical_key=source_frames[source],source_file=str(pose["sourceFile"]))
    model_list=load_json(OLD/dataset/"extrinsic_verified/models.json")
    models=[m for m in model_list if m["kd_mode"]=="train_radial2" and m["scheme"]=="interleaved5"]
    if len(models)!=5:raise ValueError("Five original identity-verification models required")
    by_reference={}
    identity_rows=[]
    for frame in oldframes:
        if frame["key"] not in aliases:raise ValueError("Existing SL frame lacks an exact declared public-path alias")
        binding=aliases[frame["key"]];key=binding["canonical_key"]
        labels={m["pairing_labels"][frame["key"]] for m in models if frame["key"] in m["pairing_labels"]}
        if len(labels)!=1:raise ValueError("Historical SL grid identity is not fold-stable")
        label=next(iter(labels));perm=next(p for name,p in frame["perms"] if name==label)
        if key in by_reference:raise ValueError("Duplicate physical source identity")
        by_reference[key]=dict(frame,key=key,perms=[(label,perm)],reference_legacy_key=frame["key"])
        identity_rows.append(dict(key=key,legacy_SL_key=frame["key"],source_file=binding["source_file"],
            frozen_SL_grid_orientation=label,orientation_verified_folds=5))
    keys=packet["frame_keys"].astype(str).tolist()
    if len(keys)!=len(set(keys)):raise ValueError("Source packet frame keys are not unique")
    xy_by_key={};id_by_key={};errors=[];point_counts=[]
    for i,key in enumerate(keys):
        rows=np.flatnonzero(packet["corner_frame_index"]==i)
        ids=packet["corner_index"][rows].astype(int)
        if len(set(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=len(board)):
            raise ValueError("Physical corner IDs are not unique in the nominal board")
        xy=np.full((len(board),2),np.nan)
        xy[ids]=packet["center_xy"][rows]+1. # Existing reference tools use MATLAB XY1.
        xy_by_key[key]=xy;id_by_key[key]=ids;point_counts.append(len(ids))
        if key in by_reference:
            oldxy=by_reference[key]["xy"]
            mask=np.isfinite(oldxy).all(1)&np.isfinite(xy).all(1)
            error=np.linalg.norm(oldxy[mask]-xy[mask],axis=1)
            errors.extend(error.tolist())
    maximum=float(max(errors)) if errors else None
    if maximum is None or maximum!=0:raise ValueError("E38 physical-ID center coordinates do not match old source reference exactly")
    x,y=np.unique(board[:,0]),np.unique(board[:,1])
    expected=np.c_[np.repeat(x,len(y)),np.tile(y,len(x)),np.zeros(len(board))]
    if not np.array_equal(board,expected):raise ValueError("Board is not saved MATLAB column-major physical order")
    report=dict(dataset=dataset,requested_frame_keys=keys,requested_frames=len(keys),
        reference_SL_frames=sum(key in by_reference for key in keys),
        missing_independent_SL_keys=[key for key in keys if key not in by_reference],
        physical_board_points=len(board),board_grid_ny_nx=[len(y),len(x)],
        nominal_board_step_x_mm=np.unique(np.diff(x)),nominal_board_step_y_mm=np.unique(np.diff(y)),
        board_order="saved MATLAB column-major worldPoints; corner_index is a physical point ID",
        source_center_XY0_plus1_vs_existing_reference_max_abs_norm_px=maximum,
        bound_point_count_per_frame=point_counts,aliases=identity_rows,
        reference_exclusions=d.get("experiment_exclusions",[]),
        image_shape_hw=d["camera"]["imageSizeHW"],
        boundary="Nominal saved board size, not independent metrology; native SL corner observations are a reference chain, not ground truth; frozen grid orientations are inherited verified identity evidence and never selected using E39 depth error")
    dump(Path(out)/dataset/"input_identity.json",report)
    return d,board,packet,keys,xy_by_key,id_by_key,by_reference,report


def observations(dataset,keys,raw_xy,id_by_key,board,variants,root=ROOT):
    arrays={"stored_public":{k:raw_xy[k].copy() for k in keys}}
    for variant in variants:arrays[variant]={}
    missing=[];coverage=[];center_id=None;identity_max=0
    for key in keys:
        group,stem=key.rsplit("/",1)
        path=Path(root)/"scene"/dataset/group/(stem+"_observations.npz")
        if not path.exists():missing.append(key);continue
        with np.load(path,allow_pickle=False) as src:
            pack={k:src[k].copy() for k in src.files}
        # The first main extraction wrote correct arrays under mismatched labels
        # after column 2. Repaired packages explicitly reorder every variant axis.
        # A file path or a successful numerical fit cannot detect that failure.
        version=np.asarray(pack.get("variant_order_version",0))
        if version.size!=1 or int(version.reshape(-1)[0])<2:
            raise ValueError(f"Observation variant order is unverified/version1: {path}")
        if str(pack["dataset"])!=dataset or str(pack["key"])!=key:
            raise ValueError("Observation path and declared source identity differ")
        centers=np.flatnonzero(np.sum(pack["uv_vu"]**2,1)==0)
        if len(centers)!=1:raise ValueError("One explicit UV0 center required")
        center=int(centers[0]);center_id=center
        ids=np.asarray(pack["corner_index"],int)
        if not np.array_equal(ids,id_by_key[key]):raise ValueError("Observation physical IDs differ from source packet")
        names=pack["variants"].astype(str).tolist()
        if len(names)!=len(set(names)) or len(names)!=pack["corner_xy"].shape[0] or len(names)!=pack["corner_valid"].shape[0]:
            raise ValueError("Observation variant labels and array axes differ")
        h,w=pack["image_shape_hw"]
        for variant in variants:
            if variant not in names:raise ValueError(f"Missing declared observation variant: {variant}")
            vi=names.index(variant);xy0=np.asarray(pack["corner_xy"][vi,center],float)
            valid=np.asarray(pack["corner_valid"][vi,center],bool)&np.isfinite(xy0).all(1)
            valid&=(xy0[:,0]>=0)&(xy0[:,0]<=w-1)&(xy0[:,1]>=0)&(xy0[:,1]<=h-1)
            xy=np.full((len(board),2),np.nan);xy[ids[valid]]=xy0[valid]+1.
            arrays[variant][key]=xy
            delta=xy-raw_xy[key]
            finite=np.isfinite(delta).all(1)
            identity_max=max(identity_max,float(np.max(abs(delta[finite]))) if finite.any() else 0)
            coverage.append(dict(dataset=dataset,key=key,variant=variant,requested_physical_points=len(ids),
                center_points_valid=int(valid.sum()),center_failed_points=int((~valid).sum()),
                center_no_depth_error_selection=True,scene_observation_path=str(path),
                variant_order_version=int(version.reshape(-1)[0]),
                center_shift_mean_norm_px=float(np.mean(np.linalg.norm(delta[finite],axis=1))) if finite.any() else None))
    return arrays,missing,coverage,center_id


def frame_for(key,xy,reference=None):
    if reference is None:return dict(key=key,xy=xy)
    return dict(reference,xy=xy)


def aggregate(rows):
    results=[]
    for condition,protocol,variant in sorted({(r.get("calibration_condition","trainfold_refit"),r["protocol"],r["variant"]) for r in rows}):
        subset=[r for r in rows if (r.get("calibration_condition","trainfold_refit"),r["protocol"],r["variant"])==(condition,protocol,variant)]
        zrows=[r for r in subset if r.get("z_mae_mm") is not None]
        prows=[r for r in subset if r.get("pnp_reprojection_rms_px") is not None]
        results.append(dict(calibration_condition=condition,protocol=protocol,variant=variant,heldout_test_frames=len(subset),
            heldout_pnp_frames=len(prows),heldout_reference_Z_frames=len(zrows),
            reference_points=sum(r["points"] for r in zrows),
            frame_mean_Z_MAE_mm=float(np.mean([r["z_mae_mm"] for r in zrows])) if zrows else None,
            frame_mean_Z_bias_mm=float(np.mean([r["mean_z_difference_mm"] for r in zrows])) if zrows else None,
            frame_mean_PnP_reprojection_RMS_px=float(np.mean([r["pnp_reprojection_rms_px"] for r in prows])) if prows else None,
            frame_mean_SL_reprojection_RMS_px=float(np.mean([r["sl_to_lf_reprojection_rms_px"] for r in zrows])) if zrows else None))
    return results


def frozen_existing_diagnostic(d,board,arrays,keys,common,refs,dataset):
    """Same image points with archived K/D/T; not independent calibration CV."""
    K=np.asarray(d["camera"]["K"],float)
    K_source="verified saved camera-parameter K"
    if K.shape!=(3,3):
        K=np.asarray(d["savedK"],float)
        K_source="explicit savedK matrix; camera-parameter intrinsic object absent/unverified (1031 inheritedK)"
    if K.shape!=(3,3) or not np.isfinite(K).all():raise ValueError("No usable explicit archived K matrix")
    radial=np.asarray(d["camera"]["radialDistortion"],float).ravel()
    tangent=np.asarray(d["camera"]["tangentialDistortion"],float).ravel()
    if len(radial)==0 and len(tangent)==0:
        D=np.zeros(5)
        distortion_status="No verified archived D; explicit pinhole diagnostic matching savedP projection, not a claim physical distortion is zero"
    elif len(radial) in (2,3) and len(tangent)==2:
        D=np.r_[radial[:2],tangent,radial[2] if len(radial)==3 else 0.]
        distortion_status="Archived radial/tangential values retained"
    else:raise ValueError("Unsupported archived distortion contract")
    T=np.asarray(d["savedSLReferenceToLF"],float);R,t=T[:3,:3],T[:3,3]
    if abs(np.linalg.det(R)-1)>1e-6:raise ValueError("Archived transform is not proper rigid")
    rows=[];failures=[]
    for protocol in ["own_support","common_support"]:
        for variant,xy_by_key in arrays.items():
            for i,key in enumerate(keys):
                xy=xy_by_key[key].copy()
                if protocol=="common_support":xy[~common[key]]=np.nan
                ncenter=int(np.isfinite(xy).all(1).sum())
                base=dict(dataset=dataset,calibration_condition="frozen_existing_KDT_diagnostic",protocol=protocol,
                    variant=variant,fold=i%5,key=key,center_points=ncenter,SL_reference_available=key in refs)
                if ncenter<6:
                    rows.append(dict(base,status="center_support_below6",points=0));continue
                try:
                    if key not in refs:
                        pose=pnp(board,xy,K,D)
                        rows.append(dict(base,status="PnP_only_SL_reference_missing",points=0,pnp_reprojection_rms_px=pose["rms"]));continue
                    row,_=evaluate(frame_for(key,xy,refs[key]),board,K,D,R,t,"pixel",i%5)
                    rows.append(dict(row,**base,status="paired_reference"))
                except Exception as exc:
                    failures.append(dict(base,stage="frozen_existing_diagnostic",error=repr(exc)))
                    rows.append(dict(base,status="frozen_diagnostic_failure",points=0))
    return rows,failures,dict(K=K,D=D,R=R,t_mm=t,K_source=K_source,distortion_status=distortion_status,
        source="camera_observations saved camera K/D and savedSLReferenceToLF; pcCoord=[SDK X,-SDK Y,1500-SDKZ]",
        scope="Archived whole-session geometry, diagnostic only; no claim it excludes evaluation images. Verified saved D is retained; if absent, explicit pinhole D0 is a conditional diagnostic. Distinguish from E38 dense P=K*T pinhole projection.")


def run_dataset(dataset,variants=PRIORITY,out=OUT,root=ROOT,prepare_only=False):
    out=Path(out);dest=out/dataset;dest.mkdir(parents=True,exist_ok=True)
    d,board,packet,keys,raw_xy,ids,refs,identity=source_inputs(dataset,out)
    arrays,missing,coverage,center=observations(dataset,keys,raw_xy,ids,board,variants,root)
    write_csv(dest/"center_coverage.csv",coverage)
    readiness=dict(dataset=dataset,requested_frames=len(keys),ready_frames=len(keys)-len(missing),missing_observation_keys=missing,
        variants=["stored_public"]+list(variants),center_UV0_index=center,source_identity=identity,
        minimum_observation_variant_order_version=min((r["variant_order_version"] for r in coverage),default=None))
    dump(dest/"readiness.json",readiness)
    if prepare_only or missing:
        print(json.dumps(dict(dataset=dataset,ready=readiness["ready_frames"],requested=len(keys),missing=len(missing)),indent=2))
        return readiness
    common={key:np.logical_and.reduce([np.isfinite(source[key]).all(1) for source in arrays.values()]) for key in keys}
    rows=[];models=[];failures=[]
    size=tuple(reversed(d["camera"]["imageSizeHW"]))
    for protocol in ["own_support","common_support"]:
        for variant,xy_by_key in arrays.items():
            if protocol=="common_support":
                source={key:np.where(common[key][:,None],xy_by_key[key],np.nan) for key in keys}
            else:source={key:value.copy() for key,value in xy_by_key.items()}
            for fold in range(5):
                train_keys=[key for i,key in enumerate(keys) if i%5!=fold]
                test_keys=[key for i,key in enumerate(keys) if i%5==fold]
                if set(train_keys)&set(test_keys):raise AssertionError("Training/test source key overlap")
                train_intrinsic=[frame_for(key,source[key]) for key in train_keys if np.isfinite(source[key]).all(1).sum()>=6]
                train_T=[frame_for(key,source[key],refs[key]) for key in train_keys if key in refs and np.isfinite(source[key]).all(1).sum()>=6]
                try:
                    if len(train_intrinsic)<3 or len(train_T)<3:raise ValueError("Fewer than3 training frames for K or rigidT")
                    K,D,kd_rms=calibrate(train_intrinsic,board,size,"radial2")
                    R,t,Tdiag=fit_extrinsic(train_T,board,K,D)
                    models.append(dict(dataset=dataset,calibration_condition="trainfold_refit",protocol=protocol,variant=variant,fold=fold,
                        K=K,D=D,R=R,t_mm=t,train_intrinsic_RMS_px=kd_rms,train_T_diagnostic=Tdiag,
                        requested_train_keys=train_keys,train_intrinsic_keys=[f["key"] for f in train_intrinsic],
                        train_T_keys=[f["key"] for f in train_T],test_keys=test_keys,
                        train_test_intersection=[]))
                    for key in test_keys:
                        xy=source[key];ncenter=int(np.isfinite(xy).all(1).sum())
                        base=dict(dataset=dataset,calibration_condition="trainfold_refit",protocol=protocol,variant=variant,fold=fold,key=key,
                            center_points=ncenter,SL_reference_available=key in refs)
                        if ncenter<6:
                            rows.append(dict(base,status="center_support_below6",points=0));continue
                        if key not in refs:
                            pose=pnp(board,xy,K,D)
                            rows.append(dict(base,status="PnP_only_SL_reference_missing",points=0,pnp_reprojection_rms_px=pose["rms"]));continue
                        frozen=frame_for(key,xy,refs[key])
                        try:
                            row,points=evaluate(frozen,board,K,D,R,t,"pixel",fold)
                            row.update(base,status="paired_reference")
                            rows.append(row)
                            filename=dest/protocol/variant/f"fold{fold}"/(key.replace("/","__")+".npz")
                            filename.parent.mkdir(parents=True,exist_ok=True)
                            np.savez_compressed(filename,**{k:v for k,v in points.items() if k!="key"},
                                physical_corner_index=np.arange(len(board)))
                        except Exception as exc:
                            failures.append(dict(base,stage="heldout_reference_evaluation",error=repr(exc)))
                            rows.append(dict(base,status="heldout_evaluation_failure",points=0))
                except Exception as exc:
                    failures.append(dict(dataset=dataset,protocol=protocol,variant=variant,fold=fold,
                        stage="train_intrinsic_or_T",error=repr(exc),train_keys=train_keys,test_keys=test_keys))
                dump(dest/"models.json",models);dump(dest/"per_frame.json",rows);dump(dest/"failures.json",failures)
            print(f"{dataset} {protocol} {variant} refit complete",flush=True)
    frozen_rows,frozen_failures,frozen_model=frozen_existing_diagnostic(d,board,arrays,keys,common,refs,dataset)
    rows.extend(frozen_rows);failures.extend(frozen_failures)
    dump(dest/"frozen_existing_model.json",frozen_model)
    dump(dest/"per_frame.json",rows);dump(dest/"failures.json",failures)
    results=aggregate(rows)
    summary=dict(dataset=dataset,status="complete" if not failures else "partial",requested_frames=len(keys),
        minimum_observation_variant_order_version=readiness["minimum_observation_variant_order_version"],
        independent_SL_reference_frames=identity["reference_SL_frames"],variants=list(arrays),protocols=["own_support","common_support"],
        primary_scope="Own support: each frontend train/test valid center points. Common support: all selected frontends plus stored_public share the same physical corner mask per frame in K/T and heldout pose/evaluation.",
        fold_scope="E38 source-bound frame_keys index modulo5 retained, including missing-SL frames for K; six-point center qualification;K(radial2) and rigidT training only; test-only board pose PnP",
        physical_identity_scope="Independent SL grid labels frozen from5 mutually agreeing pre-existing pixel models; no E39 test depth/permutation search",
        reference_scope="PnP-SL agreement/reprojection, not physical ground-truth error; nominal board size kept unchanged; no scale fit",
        observer_domains="E39 checker points use source-bound cornerSubPix on unclipped float/scale, E39 sceneLK uses clipped/rounded uint8, and stored_public is the earlier productionMAT observer. This controlled comparison does not claim all are the same encoded production observer.",
        sensor_badmask_control="Same archived local-MLA/angular-index bad mask across lattice/gain variants; sensor bad pixels are not independently relocated/calibrated per new lattice.",
        frozen_existing_scope=frozen_model["scope"],
        results=results,failures=failures,source_identity=identity,coverage=coverage,
        self_checks=self_check(),production_or_original_writes=False)
    dump(dest/"summary.json",summary);write_csv(dest/"per_frame.csv",rows);write_csv(dest/"results.csv",results)
    print(json.dumps(dict(dataset=dataset,status=summary["status"],rows=len(rows),models=len(models),failures=len(failures)),indent=2));return summary


def summarize_study(out=OUT):
    out=Path(out);summaries=[];rows=[];models=[];validation_rows=[]
    for dataset in DATASETS:
        path=out/dataset/"summary.json"
        if not path.exists():continue
        summary=load_json(path)
        if summary.get("minimum_observation_variant_order_version",0)<2:continue
        summaries.append(summary)
        source_rows=load_json(path.with_name("per_frame.json"));source_models=load_json(path.with_name("models.json"))
        rows.extend(source_rows);models.extend(source_models)
        checked=0;mae_error=0.;mask_error=0
        for row in source_rows:
            if row.get("calibration_condition")!="trainfold_refit" or row.get("z_mae_mm") is None:continue
            filename=out/dataset/row["protocol"]/row["variant"]/f"fold{row['fold']}"/(row["key"].replace("/","__")+".npz")
            with np.load(filename,allow_pickle=False) as point:
                mask=point["valid_mask"]
                dz=point["pnp_xyz_lf_mm"][mask,2]-point["sl_xyz_lf_mm"][mask,2]
                value=float(np.mean(abs(dz)))
                mae_error=max(mae_error,abs(value-row["z_mae_mm"]))
                mask_error=max(mask_error,abs(int(mask.sum())-row["points"]))
            checked+=1
        affected=[m for m in source_models if set(m["train_intrinsic_keys"])&set(m["test_keys"]) or set(m["train_T_keys"])&set(m["test_keys"])]
        max_R_error=max(abs(np.linalg.det(np.asarray(m["R"]))-1) for m in source_models)
        validation_rows.append(dict(dataset=dataset,model_count=len(source_models),source_train_test_overlaps=len(affected),
            saved_point_packets_recomputed=checked,maximum_Z_MAE_recalculation_difference_mm=mae_error,
            maximum_reference_mask_count_difference=int(mask_error),maximum_proper_rotation_determinant_difference=float(max_R_error),
            source_identity_max_norm_px=summary["source_identity"]["source_center_XY0_plus1_vs_existing_reference_max_abs_norm_px"],
            missing_independent_SL_count=summary["requested_frames"]-summary["independent_SL_reference_frames"]))
    if not summaries:raise ValueError("No completed D results available")
    results=[dict(dataset=s["dataset"],**r) for s in summaries for r in s["results"]]
    paired=[];parameter_changes=[];coverage_summary=[]
    metrics=("z_mae_mm","sl_to_lf_reprojection_rms_px","pnp_reprojection_rms_px")
    for summary in summaries:
        dataset=summary["dataset"]
        coverage_summary.append(dict(dataset=dataset,requested_frames=summary["requested_frames"],
            requested_physical_center_points=sum(summary["source_identity"]["bound_point_count_per_frame"]),
            common_support_center_points=sum(r["center_points"] for r in rows if r["dataset"]==dataset
                and r.get("calibration_condition")=="trainfold_refit" and r["protocol"]=="common_support" and r["variant"]=="ideal__current"),
            branch_own_center_counts={v:sum(r["center_points_valid"] for r in summary["coverage"] if r["variant"]==v) for v in summary["variants"] if v!="stored_public"},
            observation_corner_failures=[r for r in summary["coverage"] if r["center_failed_points"]],
            independent_SL_frames=summary["independent_SL_reference_frames"],
            missing_independent_SL_keys=summary["source_identity"]["missing_independent_SL_keys"],
            boundary="Center support qualification uses finite/in-image observer flags, not depth-error selection. NativeSL point coverage is independently recorded in each evaluation packet."))
        for condition in ("trainfold_refit","frozen_existing_KDT_diagnostic"):
            source={r["key"]:r for r in rows if r["dataset"]==dataset and r.get("calibration_condition")==condition
                    and r["protocol"]=="common_support" and r["variant"]=="ideal__current"}
            for variant in summary["variants"]:
                if variant=="ideal__current":continue
                target={r["key"]:r for r in rows if r["dataset"]==dataset and r.get("calibration_condition")==condition
                        and r["protocol"]=="common_support" and r["variant"]==variant}
                for metric in metrics:
                    keys=sorted(k for k in set(source)&set(target) if source[k].get(metric) is not None and target[k].get(metric) is not None)
                    if not keys:continue
                    delta=np.array([target[k][metric]-source[k][metric] for k in keys])
                    paired.append(dict(dataset=dataset,calibration_condition=condition,protocol="common_support",
                        variant=variant,baseline="ideal__current",metric=metric,frames=len(keys),
                        mean_variant_minus_baseline=float(np.mean(delta)),median_variant_minus_baseline=float(np.median(delta)),
                        variant_better_frames=int(np.sum(delta<0)),equal_frames=int(np.sum(delta==0)),
                        boundary="Descriptive paired-frame comparison of prespecified candidates; no post-hoc winner is selected"))
        baseline={m["fold"]:m for m in models if m["dataset"]==dataset and m["protocol"]=="common_support" and m["variant"]=="ideal__current"}
        for model in models:
            if model["dataset"]!=dataset or model["protocol"]!="common_support":continue
            ref=baseline[model["fold"]];K=np.asarray(model["K"]);K0=np.asarray(ref["K"])
            parameter_changes.append(dict(dataset=dataset,variant=model["variant"],fold=model["fold"],
                fx_px=float(K[0,0]),fy_px=float(K[1,1]),cx_px=float(K[0,2]),cy_px=float(K[1,2]),
                fx_change_vs_ideal_current_pct=float((K[0,0]/K0[0,0]-1)*100),
                fy_change_vs_ideal_current_pct=float((K[1,1]/K0[1,1]-1)*100),
                tz_change_vs_ideal_current_mm=float(model["t_mm"][2]-ref["t_mm"][2]),
                boundary="Parameters move together under train-only refitting; changes alone do not identify physical focal/lattice error"))
    study=dict(datasets=[s["dataset"] for s in summaries],pending_datasets=[d for d in DATASETS if d not in {s["dataset"] for s in summaries}],
        requested_source_frames=sum(s["requested_frames"] for s in summaries),
        independent_SL_reference_frames=sum(s["independent_SL_reference_frames"] for s in summaries),
        results=results,validation=validation_rows,paired_frontend_comparisons=paired,intrinsic_parameter_changes=parameter_changes,
        minimum_observation_variant_order_version=min(s["minimum_observation_variant_order_version"] for s in summaries),
        failures=[f for s in summaries for f in s["failures"]],
        observer_domains="Unclipped-float cornerSubPix controls vs earlier productionMAT baseline; distinct from encoded-uint8 sceneLK",
        boundaries=["Frozen-existing KDT is whole-session diagnostic, not train-only calibration;1031 uses explicit inherited savedK and D0 because no verified cameraParameters D was archived",
            "Refit mode trains K(radial2) and rigidT only on training frame identities; K can use frames without independent SL, T/evaluation require direct nativeSL corners",
            "Own/common supports are separate; common physical corner masks include all7 selected frontend branches plusstored_public; nominal board sizes fixed, no scale fit",
            "Reprojection and PnP-SL differences may trade off; neither reference is certified metric truth; no general physical lattice or spatial-calibration conclusion from one candidate"])
    dump(out/"study_summary.json",study);write_csv(out/"all_results.csv",results)
    write_csv(out/"paired_frontend_comparisons.csv",paired);write_csv(out/"intrinsic_parameter_changes.csv",parameter_changes)
    dump(out/"coverage_summary.json",coverage_summary)
    refit_comparison=[]
    for result in results:
        if result["protocol"]!="common_support":continue
        row=dict(result)
        if result["calibration_condition"]=="trainfold_refit":
            fits=[m for m in models if m["dataset"]==result["dataset"] and m["protocol"]=="common_support" and m["variant"]==result["variant"]]
            row.update(fx_fold_mean_px=float(np.mean([m["K"][0][0] for m in fits])),fx_fold_std_px=float(np.std([m["K"][0][0] for m in fits])),
                fy_fold_mean_px=float(np.mean([m["K"][1][1] for m in fits])),tz_fold_mean_mm=float(np.mean([m["t_mm"][2] for m in fits])))
        else:
            frozen=load_json(out/result["dataset"]/"frozen_existing_model.json")
            row.update(fx_fold_mean_px=frozen["K"][0][0],fx_fold_std_px=0.,fy_fold_mean_px=frozen["K"][1][1],tz_fold_mean_mm=frozen["t_mm"][2])
        refit_comparison.append(row)
    write_csv(out/"frontend_refit_comparison.csv",refit_comparison)
    good=all(v["source_train_test_overlaps"]==0 and v["maximum_Z_MAE_recalculation_difference_mm"]==0 and v["maximum_reference_mask_count_difference"]==0
             and v["maximum_proper_rotation_determinant_difference"]<1e-8 and v["source_identity_max_norm_px"]==0 for v in validation_rows)
    dump(out/"validation.json",dict(status="passed" if good else "failed",datasets=validation_rows,
        minimum_observation_variant_order_version=study["minimum_observation_variant_order_version"],
        total_trainfold_KT_models=sum(v["model_count"] for v in validation_rows),
        total_saved_point_packets_recomputed=sum(v["saved_point_packets_recomputed"] for v in validation_rows),
        expected_point_packets_if_every_branch_has_SL_evaluation=sum(s["independent_SL_reference_frames"]*len(s["variants"])*len(s["protocols"]) for s in summaries),
        pending_datasets=study["pending_datasets"],reported_failures=len(study["failures"]),reference_scope=study["boundaries"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=[r for r in results if r["calibration_condition"]=="trainfold_refit" and r["protocol"]=="common_support"]
    lookup={(r["dataset"],r["variant"]):r for r in selected}
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.8))
    datasets=study["datasets"]
    for ax,metric,title in zip(axes,["frame_mean_Z_MAE_mm","frame_mean_SL_reprojection_RMS_px","frame_mean_PnP_reprojection_RMS_px"],
          ["PnP-SL Z MAE","SL-to-LF reprojection RMS","Board PnP reprojection RMS"]):
        for variant,label,color in [("local__current","local / ideal current","#3e84b8"),("smooth__current","smooth / ideal current","#da8353")]:
            values=[lookup[(ds,variant)][metric]/lookup[(ds,"ideal__current")][metric] for ds in datasets]
            ax.plot(np.arange(len(datasets)),values,"-o",label=label,color=color)
        ax.axhline(1,color="gray",linewidth=.8,linestyle="--")
        ax.set_xticks(np.arange(len(datasets)),[d[-4:] if d[-2:]!="_2" else "0526_2" for d in datasets],rotation=35)
        ax.set_ylabel("Ratio to same-batch ideal/current");ax.set_title(title);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Train-only radial2 K / rigid T, common physical corner support; reference agreement is not GT",fontsize=11)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(out/"refit_tradeoffs.png",dpi=145);plt.close(fig)
    print(json.dumps(dict(datasets=study["datasets"],pending=study["pending_datasets"],status="passed" if good else "failed"),indent=2))
    return study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",default=list(DATASETS))
    parser.add_argument("--variants",nargs="+",default=list(PRIORITY))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--summary-only",action="store_true")
    args=parser.parse_args();cv2.setNumThreads(3)
    if args.summary_only:summarize_study(args.out);return
    began=time.time();results=[]
    for dataset in args.datasets:
        results.append(run_dataset(dataset,args.variants,args.out,args.root,args.prepare_only))
    dump(args.out/"run_status.json",dict(datasets=[r["dataset"] for r in results],elapsed_seconds=time.time()-began,
        completed=[r["dataset"] for r in results if r.get("status") in ("complete","partial")],
        awaiting_observations=[r["dataset"] for r in results if "missing_observation_keys" in r],
        source_or_production_writes=False))


if __name__=="__main__":main()
