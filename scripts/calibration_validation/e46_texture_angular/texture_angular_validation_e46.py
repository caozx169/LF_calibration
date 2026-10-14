"""Read-only saved-fit QA for E46's original E38 MAT/LK texture protocol.

No solve_joint, optimizer, RAW extraction, image warp or production write.
All geometry arithmetic is independently queried from saved native fields.
Photo sampling is deterministically replayed; bounded score spot checks use
the existing forward query kernel and independently evaluate nuisance scores.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

import argparse
import csv
import gc
from pathlib import Path
import sys

import numpy as np
import tifffile
import torch
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
import scripts.calibration_validation.common.texture_angular_e46 as main
from scripts.calibration_validation.common.natural_texture_experiment import read_selected
from scripts.calibration_validation.common.texture_sl_experiment import sampled_images,photo_scores
from scripts.calibration_validation.common.flatfield_scene_e39 import dump

ROOT=main.ROOT/"texture_cpu"
PHOTO_METRICS=("charbonnier","affine_l1","raw_l1","ncc","gain","bias","query_coverage")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def field_at(field,xy,hw):
    """Independent native XY0 endpoint bilinear query; outside-image is NaN."""
    h,w=hw;nv,_,ny,nx=field.shape;xy=np.asarray(xy,float)
    inside=np.isfinite(xy).all(-1)&(xy[...,0]>=0)&(xy[...,0]<=w-1)&(xy[...,1]>=0)&(xy[...,1]<=h-1)
    clean=np.where(np.isfinite(xy),xy,0.)
    gx=np.clip(clean[...,0]/(w-1)*(nx-1),0,nx-1);gy=np.clip(clean[...,1]/(h-1)*(ny-1),0,ny-1)
    ix=np.minimum(np.floor(gx).astype(int),nx-2);iy=np.minimum(np.floor(gy).astype(int),ny-2)
    fx=gx-ix;fy=gy-iy
    node=np.stack((iy*nx+ix,iy*nx+ix+1,(iy+1)*nx+ix,(iy+1)*nx+ix+1),-1)
    weight=np.stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy),-1)
    result=np.empty_like(xy)
    for view in range(nv):
        for c in range(2):result[view,:,c]=np.sum(field[view,c].reshape(-1)[node[view]]*weight[view],axis=-1)
    result[~inside]=np.nan
    return result


def independent_geometry(packet,fit,preserve_source_subtraction=True):
    uv=np.asarray(packet["uv_vu"],float)[:,::-1];norm=np.linalg.norm(uv,axis=1)
    side=np.asarray(packet["side_xy"],float);center=np.asarray(packet["center_xy"],float)
    # The stored source-coordinate dtype is part of the saved scoring contract.
    # E38 LK can retain float32 arrays; subtract before promoting, exactly as
    # the original native pipeline does. Early promotion is kept as a separate
    # diagnostic below, never hidden by a relaxed acceptance threshold.
    observed=np.asarray(packet["side_xy"]-packet["center_xy"][None],float) if preserve_source_subtraction else side-center[None]
    corrected=observed-field_at(fit["field"],side,packet["image_shape_hw"])
    d=np.sum(corrected*uv[:,None],axis=-1)/(norm**2)[:,None]
    with np.errstate(divide="ignore",invalid="ignore"):
        z=fit["A"]/(np.mean(d,axis=0)-fit["C"])
        forward=corrected-(fit["A"]/packet["depth_mm"]+fit["C"])[None,:,None]*uv[:,None]
    cross=np.stack((-uv[:,1],uv[:,0]),-1)/norm[:,None]
    transverse=np.sum(corrected*cross[:,None],axis=-1)/norm[:,None]
    return dict(z=z,inverse_valid=np.isfinite(z)&(z>0),d=d,forward=forward,perstep=forward/norm[:,None,None],transverse=transverse)


def eligible(packet):
    h,w=packet["image_shape_hw"];c=packet["center_xy"];s=packet["side_xy"];z=packet["depth_mm"]
    ci=np.isfinite(c).all(-1)&(c[:,0]>=0)&(c[:,0]<=w-1)&(c[:,1]>=0)&(c[:,1]<=h-1)
    si=np.isfinite(s).all(-1)&(s[...,0]>=0)&(s[...,0]<=w-1)&(s[...,1]>=0)&(s[...,1]<=h-1)
    return ci&np.all(packet["valid"]&si,axis=0)&np.isfinite(z)&(z>0)


def metrics(values,z,obs,depth):
    error=values["z"][depth]-z[depth];d=values["d"][:,obs]
    return dict(n_observation_points=int(obs.sum()),n_depth_points=int(depth.sum()),n_common=int(depth.sum()),
        mae_mm=float(np.mean(abs(error))) if len(error) else None,bias_mm=float(np.mean(error)) if len(error) else None,
        forward_component_rms_native_px=float(np.sqrt(np.mean(values["forward"][:,obs]**2))) if obs.any() else None,
        forward_component_rms_px_per_step=float(np.sqrt(np.mean(values["perstep"][:,obs]**2))) if obs.any() else None,
        transverse_rms_px_per_step=float(np.sqrt(np.mean(values["transverse"][:,obs]**2))) if obs.any() else None,
        median_view_MAD_px_per_step=float(np.median(np.median(abs(d-np.median(d,axis=0)[None]),axis=0))) if obs.any() else None)


def photo_numpy(sampled,ref,valid):
    """E38 scores: side intensity regressed on center intensity, fixed support."""
    sampled=np.asarray(sampled,float);ref=np.asarray(ref,float);mask=np.asarray(valid,float)[:,None]
    count=np.maximum(mask.sum(-1),1);r=ref[:,None]
    sm=(sampled*mask).sum(-1)/count;rm=(r*mask).sum(-1)/count
    sc=(sampled-sm[...,None])*mask;rc=(r-rm[...,None])*mask
    gain=(sc*rc).sum(-1)/(np.sum(rc**2,axis=-1)+1e-8);bias=sm-gain*rm
    residual=sampled-gain[...,None]*r-bias[...,None]
    result=dict(charbonnier=((np.sqrt(residual**2+1e-6)-.001)*mask).sum(-1)/count,
        affine_l1=(abs(residual)*mask).sum(-1)/count,raw_l1=(abs(sampled-r)*mask).sum(-1)/count,
        ncc=(sc*rc).sum(-1)/np.sqrt(np.sum(sc**2,-1)*np.sum(rc**2,-1)+1e-12),gain=gain,bias=bias)
    return {k:v.mean(-1) for k,v in result.items()}


def arithmetic_anchors():
    rng=np.random.default_rng(4601);uv=np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]],float)
    center=rng.uniform([20,20],[300,220],(70,2));z=rng.uniform(700,1800,70)
    field=rng.normal(scale=.03,size=(8,2,3,4));A=-2100.;C=1.1
    base=center[None]+(A/z+C)[None,:,None]*uv[:,::-1,None].transpose(0,2,1);side=base.copy()
    for _ in range(12):side=base+field_at(field,side,(240,320))
    packet=dict(center_xy=center,side_xy=side,depth_mm=z,uv_vu=uv,valid=np.ones((8,70),bool),image_shape_hw=np.array([240,320]))
    fit=dict(A=A,C=C,field=field);value=independent_geometry(packet,fit);old=main.engine.geometry(packet,fit)
    x=rng.uniform(0,1,(2,8,80)).astype(np.float32);ref=rng.uniform(0,1,(2,80)).astype(np.float32);valid=np.ones((2,80),bool);valid[:,70:]=False
    direct=photo_numpy(x,ref,valid)
    torch_photo=photo_scores(torch.as_tensor(x),torch.as_tensor(ref),torch.as_tensor(valid))
    photo_difference=max(float(np.max(abs(direct[k]-torch_photo[k].mean(-1).numpy()))) for k in direct)
    anchor=dict(known_field_forward_max_native_px=float(np.max(abs(value["forward"]))),known_inverse_Z_max_abs_mm=float(np.max(abs(value["z"]-z))),
        geometry_vs_existing_query_max_abs_px=float(np.max(abs(value["d"]-old["D_per_view"]))),
        independent_affine_photo_formula_vs_float32_max_abs=photo_difference,
        scope="Known nativeXY/UV/depth/field and masked affine-nuisance formulas only; no fitting or optimizer")
    anchor["status"]="passed" if anchor["known_field_forward_max_native_px"]<1e-10 and anchor["known_inverse_Z_max_abs_mm"]<1e-7 and anchor["geometry_vs_existing_query_max_abs_px"]<1e-12 and photo_difference<1e-6 else "failed"
    return anchor


def photo_source_records(frames,selected):
    """Replay seed38 in original full-family order, retaining no large stacks."""
    rng=np.random.default_rng(38);records=[];examples={};maxpoints=1152
    for index,frame in enumerate(frames):
        with tifffile.TiffFile(resolve_runtime_path(frame["views_path"])) as tif:
            center=tif.pages[int(frame["center_page_zero"])].asarray().astype(np.float32)
        center*=float(frame["intensity_scale"])
        z=tifffile.imread(frame["depth_path"]).astype(np.float32);h,w=frame["shape_hw"]
        if center.shape!=(h,w) or z.shape!=(h,w):raise ValueError("Photo source image/Z domain changed")
        positive=np.isfinite(z)&(z>0)
        valid=positive&(center>.03)&(center<.97)
        clean=np.where(positive,z,np.median(z[positive]));zy,zx=np.gradient(clean)
        valid&=np.hypot(zx,zy)<20;valid[:24]=valid[-24:]=False;valid[:,:24]=valid[:,-24:]=False
        gy,gx=np.gradient(center);gradient=np.hypot(gx,gy)
        if valid.sum()<64:raise ValueError("Replayed photo source no longer meets fixed support")
        valid&=gradient>=np.percentile(gradient[valid],75)
        locations=[];counts=[]
        for iy in range(3):
            for ix in range(4):
                y0,y1=round(iy*h/3),round((iy+1)*h/3);x0,x1=round(ix*w/4),round((ix+1)*w/4)
                yy,xx=np.where(valid[y0:y1,x0:x1]);n=min(len(xx),96)
                picked=rng.choice(len(xx),n,replace=False)
                locations.append(np.stack((xx[picked]+x0,yy[picked]+y0),-1));counts.append(n)
        xy=np.concatenate(locations).astype(np.float32);n=len(xy);xi,yi=xy.astype(int).T
        zz=z[yi,xi];reference=center[yi,xi];pad=maxpoints-n
        record=dict(key=frame["key"],n=n,cell_counts=counts)
        records.append(record)
        if index in selected:
            examples[index]=dict(xy=np.pad(xy,((0,pad),(0,0))),z=np.pad(zz,(0,pad),constant_values=float(np.median(zz))),
                ref=np.pad(reference,(0,pad)),valid=np.arange(maxpoints)<n)
    return records,examples


def photo_spots(frames,records,examples,fits_by_fold,fold_by_key,csv_index):
    maxima={k:0. for k in PHOTO_METRICS};relative_max={k:0. for k in PHOTO_METRICS}
    count=0;coverage_pair_difference=0.;examples_out=[]
    for i,record in sorted(examples.items()):
        frame=frames[i];fold=fold_by_key[frame["key"]]
        images,center=read_selected(frame);uv=np.asarray(frame["uv_offsets_vu"],np.float32)
        sides=np.flatnonzero(np.any(uv!=0,axis=1));h,w=frame["shape_hw"]
        data={k:torch.as_tensor(record[k][None]) for k in ("xy","z","ref","valid")}
        data.update(images=torch.as_tensor(images[sides][None].copy()),uv=torch.as_tensor(uv[sides,::-1].copy()),shape_hw=(h,w))
        for name,fit in fits_by_fold[fold].items():
            with torch.no_grad():sampled,query=sampled_images(data,torch.as_tensor(fit["field"],dtype=torch.float32),float(fit["A"]),float(fit["C"]))
            scores=photo_numpy(sampled.numpy(),record["ref"][None],record["valid"][None])
            query=query.numpy();inside=(query[...,0]>=1)&(query[...,0]<=w-2)&(query[...,1]>=1)&(query[...,1]<=h-2)
            scores["query_coverage"]=(inside&record["valid"][None,None]).sum(-1).mean(-1)/record["valid"].sum()
            target=csv_index[frame["key"],name]
            for key in PHOTO_METRICS:
                actual=float(scores[key][0]);saved=float(target[key]);difference=abs(actual-saved)
                maxima[key]=max(maxima[key],difference);relative_max[key]=max(relative_max[key],difference/max(1,abs(saved)))
                if key=="query_coverage":coverage_pair_difference=max(coverage_pair_difference,difference*records[i]["n"]*8)
            count+=1
        examples_out.append(dict(key=frame["key"],fold=fold,source_set=frame["set"],points=records[i]["n"]))
        del images,data;gc.collect()
    passed=all(relative_max[k]<=5e-5 for k in PHOTO_METRICS if k!="query_coverage") and coverage_pair_difference<=1.01
    return dict(status="passed" if passed else "failed",sampled_source_frames=len(examples),method_score_rows_checked=count,
        max_abs_difference_by_metric=maxima,max_normalized_difference_by_metric=relative_max,
        query_coverage_max_equivalent_viewpoint_count_difference=coverage_pair_difference,
        selected_examples=examples_out,selection="First heldout source in each actualset per fold, fixed before reading score errors",
        scope="Exact declared sampler seed38/full-sourceorder replay; existingCPUforward query only, independentfloat64 affine-nuisance metrics. FP32 GPU/CPU tolerance5e-5, coverage<=1viewpoint. Not full trainingobjective or all-image photovalue rerun")


def validate_dataset(args,dataset):
    packet,frames,keys,key_fold,real_fold=main.source_data(dataset)
    expected_fold={f["key"]:(key_fold[f["key"]] if f["set_type"]=="checker" else real_fold[f["key"]]) for f in frames}
    rows=read_csv(args.root/dataset/"per_frame.csv");photos=read_csv(args.root/dataset/"photo_per_frame.csv");coverage=read_csv(args.root/dataset/"coverage.csv")
    row_index={(r["key"],r["method"],r["support"]):r for r in rows}
    photo_index={(r["key"],r["method"]):r for r in photos};cover_index={(r["key"],r["method"]):r for r in coverage}
    counts=int(len(row_index)!=len(rows) or len(photo_index)!=len(photos) or len(cover_index)!=len(coverage))
    maxima=dict(source_coordinates_px=0.,referenceZ_mm=0.,D_px_perstep=0.,predictedZ_mm=0.,predictedZ_relative=0.,metrics=0.,linear_angular_span_px=0.)
    fits_by_fold={};metadata=[];overlaps=0;training_support_errors=0;angular_checks=0
    all_common=eligible(packet);phi=packet["uv_vu"][:,::-1]
    for fold in range(5):
        folder=args.root/dataset/f"fold{fold}";info=main.engine.load(folder/"fit_info.json")
        with np.load(folder/"fits.npz",allow_pickle=False) as a:
            names=sorted({key.split("__")[0] for key in a.files})
            if set(names)!=set(main.METHODS):raise ValueError("Expected complete nine saved methods")
            fits_by_fold[fold]={name:dict(A=float(a[name+"__A"]),C=float(a[name+"__C"]),field=a[name+"__field"].copy()) for name in names}
        train=np.array([key_fold[keys[int(fi)]]!=fold for fi in packet["corner_frame_index"]])&all_common
        train_photo=[i for i,f in enumerate(frames) if expected_fold[f["key"]]!=fold]
        test_photo=[i for i,f in enumerate(frames) if expected_fold[f["key"]]==fold]
        with np.load(folder/"training_support.npz",allow_pickle=False) as a:
            training_support_errors+=int(not np.array_equal(a["train_corner_mask"],train) or not np.array_equal(a["common_corner_mask"],all_common) or
                not np.array_equal(a["corner_frame_index"],packet["corner_frame_index"]) or a["frame_keys"].astype(str).tolist()!=keys or
                not np.array_equal(a["train_photo_indices"],train_photo) or not np.array_equal(a["test_photo_indices"],test_photo) or
                not np.array_equal(a["angular_basis_xy"],phi))
        wanted_train=[keys[i] for i in np.unique(packet["corner_frame_index"][train])];wanted_test=[k for k in keys if key_fold[k]==fold]
        training_support_errors+=int(info["train_corner_keys"]!=wanted_train or info["test_corner_keys"]!=wanted_test or
            info["train_photo_keys"]!=[frames[i]["key"] for i in train_photo] or info["test_photo_keys"]!=[frames[i]["key"] for i in test_photo] or
            info["methods"]!=list(main.METHODS) or info["photo_points_per_cell"]!=96 or info["photo_sampling_seed"]!=38 or
            not np.array_equal(info["angular_phi_xy"],phi))
        overlaps+=len(set(info["train_corner_keys"])&set(info["test_corner_keys"]))+len(set(info["train_photo_keys"])&set(info["test_photo_keys"]))
        for name,fit in fits_by_fold[fold].items():
            if fit["field"].shape!=(8,2,3,4) or not np.isfinite(fit["field"]).all():raise ValueError("Invalid saved native field")
            if name.startswith("linear_"):
                flat=fit["field"].reshape(8,-1);reconstructed=phi@np.linalg.lstsq(phi,flat,rcond=None)[0]
                maxima["linear_angular_span_px"]=max(maxima["linear_angular_span_px"],float(np.max(abs(reconstructed-flat))));angular_checks+=1
        for name in main.OPTIMIZERS:
            trace=info["traces"][name]
            if not 0<=trace["best_iteration"]<=180 or not np.isfinite(trace["training_objective"]):counts+=1
            counts+=int(trace["training_objective"]>min(t["objective"] for t in trace["trace"])+1e-7)
        metadata.append(info)
    packets=0;metric_rows=0
    actual_paths=set((args.root/dataset/"details").glob("*/*.npz"))
    wanted_paths={args.root/dataset/"details"/f["set"]/(f["key"].rsplit("/",1)[-1]+".npz") for f in frames}
    counts+=len(actual_paths^wanted_paths)
    for frame in frames:
        key=frame["key"];fold=expected_fold[key];source=main.record_packet(dataset,frame,packet,keys)
        path=args.root/dataset/"details"/frame["set"]/(key.rsplit("/",1)[-1]+".npz")
        with np.load(path,allow_pickle=False) as a:
            if a["methods"].astype(str).tolist()!=list(main.METHODS) or int(a["fold"])!=fold:counts+=1
            for field,origin in (("center_xy","center_xy"),("side_xy","side_xy"),("reference_Z_mm","depth_mm")):
                x=a[field];y=source[origin];finite=np.isfinite(x)&np.isfinite(y)
                counts+=int(not np.array_equal(np.isfinite(x),np.isfinite(y)))
                category="referenceZ_mm" if field=="reference_Z_mm" else "source_coordinates_px"
                if finite.any():maxima[category]=max(maxima[category],float(np.max(abs(x[finite]-y[finite]))))
            counts+=int(not np.array_equal(a["physical_index"],source["physical_index"]) or not np.array_equal(a["valid"],source["valid"]) or
                not np.array_equal(a["uv_vu"],source["uv_vu"]) or not np.array_equal(a["image_shape_hw"],source["image_shape_hw"]))
            obs=eligible(source);values={name:independent_geometry(source,fits_by_fold[fold][name]) for name in main.METHODS}
            inv=np.stack([values[name]["inverse_valid"] for name in main.METHODS]);common=obs&inv.all(0)
            counts+=int(not np.array_equal(obs,a["eligible_mask"]) or not np.array_equal(inv,a["inverse_valid"]) or not np.array_equal(common,a["all_positive_inverse_mask"]))
            for mi,name in enumerate(main.METHODS):
                value=values[name];cr=cover_index[key,name]
                counts+=int(int(cr["requested_points"])!=len(obs) or int(cr["input_eligible_points"])!=int(obs.sum()) or int(cr["own_positive_inverse_points"])!=int((obs&inv[mi]).sum()) or
                    int(cr["all_methods_common_positive_inverse_points"])!=int(common.sum()) or int(cr["inverse_failures"])!=int(np.sum(obs&~inv[mi])))
                for field,category in (("D_per_view","D_px_perstep"),("predicted_depth_mm","predictedZ_mm")):
                    actual=value["d"] if field=="D_per_view" else value["z"];saved=a[field][mi];finite=np.isfinite(actual)&np.isfinite(saved)
                    counts+=int(not np.array_equal(np.isfinite(actual),np.isfinite(saved)))
                    if finite.any():
                        difference=abs(actual[finite]-saved[finite]);maxima[category]=max(maxima[category],float(np.max(difference)))
                        if field=="predicted_depth_mm":maxima["predictedZ_relative"]=max(maxima["predictedZ_relative"],float(np.max(difference/np.maximum(1,abs(saved[finite])))))
                for support,mask in (("own_support",obs&inv[mi]),("all_methods_common",common)):
                    row=row_index[key,name,support];scores=metrics(value,source["depth_mm"],obs,mask)
                    for metric,number in scores.items():
                        if metric.startswith("n_"):counts+=int(int(row[metric])!=number)
                        elif number is None:counts+=int(row[metric]!="")
                        else:maxima["metrics"]=max(maxima["metrics"],abs(float(row[metric])-number))
                    counts+=int(int(row["fold"])!=fold);metric_rows+=1
            packets+=1
    selected=set()
    for fold in range(5):
        for group in sorted({f["set"] for f in frames}):
            options=[i for i,f in enumerate(frames) if f["set"]==group and expected_fold[f["key"]]==fold]
            if options:selected.add(options[0])
    photo_records,examples=photo_source_records(frames,selected)
    for f,r in zip(frames,photo_records):
        for name in main.METHODS:
            row=photo_index[f["key"],name]
            counts+=int(int(row["points"])!=r["n"] or int(row["fold"])!=expected_fold[f["key"]] or not 0<=float(row["query_coverage"])<=1)
    for fold,info in enumerate(metadata):
        wanted=sum(r["n"] for f,r in zip(frames,photo_records) if expected_fold[f["key"]]!=fold)*8
        for name,(_,_,weight) in main.OPTIMIZERS.items():
            item=info["traces"][name]["final_training_query_coverage"]
            if weight:counts+=int(item["requested_view_pixel_pairs"]!=wanted or not 0<=item["outside_count"]<=wanted)
            else:counts+=int(item is not None)
    spots=photo_spots(frames,photo_records,examples,fits_by_fold,expected_fold,photo_index)
    expected_rows=len(frames)*len(main.METHODS)*2
    counts+=int(len(rows)!=expected_rows or len(photos)!=len(frames)*len(main.METHODS) or len(coverage)!=len(photos))
    passed=(counts==0 and overlaps==0 and training_support_errors==0 and maxima["source_coordinates_px"]==0 and maxima["referenceZ_mm"]==0 and
        maxima["D_px_perstep"]<=1e-10 and maxima["predictedZ_relative"]<=1e-9 and maxima["metrics"]<=1e-6 and maxima["linear_angular_span_px"]<=1e-6 and spots["status"]=="passed")
    return dict(dataset=dataset,status="passed" if passed else "failed",source_frames=len(frames),saved_details_checked=packets,split_fits=5,method_parameter_sets=45,
        geometry_rows_checked=metric_rows,photo_rows_with_same_source_count_checked=len(photos),coverage_rows_checked=len(coverage),angular_linear_fields_checked=angular_checks,
        numeric_max_abs_differences=maxima,mask_identity_count_errors=counts,train_test_source_overlaps=overlaps,training_support_metadata_errors=training_support_errors,
        photo_source_counts=[dict(key=r["key"],points=r["n"],cell_counts=r["cell_counts"]) for r in photo_records],photo_spot_checks=spots,
        source_scope="Original E38MAT physical corners / independentLK and prefieldTIF, frozenZ; no E45encoded comparison",no_optimization_or_RAW_extraction=True)


def precision_diagnostic(args):
    """Attribute strict all-point differences without re-reading image stacks."""
    reports=[]
    for dataset in args.datasets:
        packet,frames,keys,key_fold,real_fold=main.source_data(dataset)
        fits={}
        for fold in range(5):
            with np.load(args.root/dataset/f"fold{fold}"/"fits.npz",allow_pickle=False) as a:
                fits[fold]={name:dict(A=float(a[name+"__A"]),C=float(a[name+"__C"]),field=a[name+"__field"].copy()) for name in main.METHODS}
        maximum=dict(native_dtype_formula_vs_saved_D_px=0.,float64_formula_vs_independent_D_px=0.,
            float64_minus_native_all_D_px=0.,float64_minus_native_eligible_D_px=0.,float64_minus_native_ineligible_D_px=0.,
            float64_minus_native_all_Z_mm=0.,float64_minus_native_eligible_Z_mm=0.,float64_minus_native_ineligible_Z_mm=0.,
            endpoint_subtraction_roundoff_px=0.,endpoint_subtraction_roundoff_ULP=0.)
        affected=[];source_dtypes=set();observed_dtypes=set()
        for frame in frames:
            key=frame["key"];fold=key_fold[key] if frame["set_type"]=="checker" else real_fold[key]
            source=main.record_packet(dataset,frame,packet,keys);obs=eligible(source)
            as64=dict(source,center_xy=source["center_xy"].astype(float),side_xy=source["side_xy"].astype(float))
            native_observed=source["side_xy"]-source["center_xy"][None]
            double_observed=as64["side_xy"]-as64["center_xy"][None]
            source_dtypes.add((str(source["center_xy"].dtype),str(source["side_xy"].dtype)));observed_dtypes.add(str(native_observed.dtype))
            finite=np.isfinite(native_observed)&np.isfinite(double_observed)
            if finite.any():
                delta=np.abs(native_observed[finite].astype(float)-double_observed[finite]);ulp=np.abs(np.spacing(native_observed[finite]).astype(float))
                maximum["endpoint_subtraction_roundoff_px"]=max(maximum["endpoint_subtraction_roundoff_px"],float(np.max(delta)))
                maximum["endpoint_subtraction_roundoff_ULP"]=max(maximum["endpoint_subtraction_roundoff_ULP"],float(np.max(delta/np.maximum(ulp,np.finfo(float).tiny))))
            path=args.root/dataset/"details"/frame["set"]/(key.rsplit("/",1)[-1]+".npz")
            with np.load(path,allow_pickle=False) as saved:
                for mi,name in enumerate(main.METHODS):
                    native=main.engine.geometry(source,fits[fold][name]);promoted=main.engine.geometry(as64,fits[fold][name]);direct=independent_geometry(source,fits[fold][name],preserve_source_subtraction=False)
                    for label,x,y in (("native_dtype_formula_vs_saved_D_px",native["D_per_view"],saved["D_per_view"][mi]),
                        ("float64_formula_vs_independent_D_px",promoted["D_per_view"],direct["d"]),
                        ("float64_minus_native_all_D_px",direct["d"],native["D_per_view"]),
                        ("float64_minus_native_eligible_D_px",direct["d"][:,obs],native["D_per_view"][:,obs]),
                        ("float64_minus_native_ineligible_D_px",direct["d"][:,~obs],native["D_per_view"][:,~obs]),
                        ("float64_minus_native_all_Z_mm",direct["z"],native["predicted_depth_mm"]),
                        ("float64_minus_native_eligible_Z_mm",direct["z"][obs],native["predicted_depth_mm"][obs]),
                        ("float64_minus_native_ineligible_Z_mm",direct["z"][~obs],native["predicted_depth_mm"][~obs])):
                        valid=np.isfinite(x)&np.isfinite(y)
                        if valid.any():maximum[label]=max(maximum[label],float(np.max(abs(x[valid]-y[valid]))))
                    delta=abs(direct["d"]-native["D_per_view"]);changed=np.any(delta>1e-10,axis=0)
                    if changed.any():affected.append(dict(key=key,method=name,source_dtype=str(source["side_xy"].dtype),
                        affected_points=int(changed.sum()),affected_eligible_points=int(np.sum(changed&obs)),
                        max_difference_px=float(np.nanmax(delta))))
        reports.append(dict(dataset=dataset,source_coordinate_dtypes_center_side=sorted(source_dtypes),native_endpoint_subtraction_dtypes=sorted(observed_dtypes),
            maximum=maximum,affected_frames_methods=affected))
    dump(args.root/"independent_precision_diagnostic.json",dict(datasets=reports,
        boundary="Saved E38 source arrays can include float32 coordinates; native subtraction occurs before float64 field subtraction. Promoting both endpoints before subtracting is a numerically different all-point diagnostic, not changed scientific fits. ULP is measured at the native endpoint difference, before angular projection."))
    print("E46 precision diagnostic written; no fitting/image reread",flush=True)


def main_cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--datasets",nargs="+",default=list(main.engine.DATASETS));p.add_argument("--phase",choices=("prepare","validate","diagnose_precision"),default="validate")
    args=p.parse_args();torch.set_num_threads(2);threadpool_limits(1)
    anchor=arithmetic_anchors()
    if anchor["status"]!="passed":raise RuntimeError("Independent field/photo math anchors failed")
    if args.phase=="diagnose_precision":
        precision_diagnostic(args)
        return
    if args.phase=="prepare":
        dump(args.root/"independent_validation_preparation.json",dict(status="prepared_not_data_validated",arithmetic_anchors=anchor,
            methods=list(main.METHODS),expected_split_fits=25,expected_source_frames=389,source_protocol="E38originalMAT/LK notE45encoded",
            photo_selector="Firstheldoutsource peractualset per fold; seed38/96percell replay in fullsourceorder; no score-error-based selection"))
        print("E46 independent saved-fit validator prepared; actual outputs not read")
        return
    reports=[]
    for ds in args.datasets:
        reports.append(validate_dataset(args,ds));print("E46 independentQA",ds,reports[-1]["status"],flush=True);gc.collect()
    report=dict(status="passed" if all(r["status"]=="passed" for r in reports) else "failed",datasets=reports,arithmetic_anchors=anchor,
        totals={key:sum(r[key] for r in reports) for key in ("source_frames","saved_details_checked","split_fits","method_parameter_sets","geometry_rows_checked","photo_rows_with_same_source_count_checked","coverage_rows_checked","angular_linear_fields_checked")},
        geometry_arithmetic="Original endpoint subtraction dtype preserved before independent float64 field query. Strict numeric thresholds retained. Early-float64 diagnostic and initial failed record preserved separately; no source/fit/scientific output changed.",
        precision_diagnostic="independent_precision_diagnostic.json",initial_failed_record="independent_validation_initial_float64_failed.json",
        boundary="SourceZ/K/T conditional. Geometry/masks independently recomputed. Photo coordinate seeds replayed; original photo coordinates were not serialized, so historical in-memory sampler identity is inferred from fixed code/seed/counts and score agreement. BoundedCPUphoto value checks only, not whole training objective or all-image rerun. No p-values as physical certification.")
    dump(args.root/"independent_validation.json",report)
    if report["status"]!="passed":raise RuntimeError("E46 independent saved-fit QA failed")


if __name__=="__main__":main_cli()
