"""E38 independent natural-texture LK observation and frozen-field evaluation.

Image-only goodFeatures + forward/backward LK; projected SL supplies positive
reference support and depth-edge eligibility, never LK targets/initialization.
Inputs and production assets are read-only. All eight +/-1,2 cardinal views
must pass geometric tracking gates. Every tested method keeps that same packet;
positive finite inverse coverage is also reported before their common mask.
Canonical model: side-center=(A/Z+C)*uv_xy+field(observed side_xy).
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
from scripts.calibration_validation.common.texture_sl_corner_bridge import sample_field
from scipy.stats import wilcoxon

ROOT = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
EXPECTED_UV = np.array([[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]])
PROTOCOL = dict(
    version="natural-lk-v1", observed="zero-based native XY, side-minus-center",
    field="Vx2xgrid_yxgrid_x at observed side XY, endpoint bilinear",
    curve="D=A/Z_mm+C; per-method A/C, b fixed to zero",
    intensity="manifest intensity_scale is a multiplier to [0,1]; round*255 for LK",
    features="goodFeatures max1800,quality.006,minDistance12,block5; margin32",
    depth_gate="original positive projected SL center; 5x5 positive-neighbor range<=20mm",
    depth_support="at least9/25 original positive neighbors; no fill-created SL samples",
    LK="21x21,maxLevel3,50 iterations/.001; no SL displacement initialization",
    track_gate="forward/backward success, FB<=.35px, side boundary margin16; all8views",
    inverse_gate="finite positive per-method inverse, common across methods; no error clipping",
    inference="No model inference; LK observer != metric ground truth",
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def intensity_scale(frame):
    """Require an explicit multiplier, not a maximum-dependent normalization."""
    value = frame.get("intensity_scale")
    if isinstance(value, dict):
        value = value.get("multiplier", value.get("scale"))
    if value is None:
        raise ValueError("Missing explicit intensity_scale multiplier")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("intensity_scale must be finite and positive")
    return value


def to_lk_u8(image, scale):
    value = np.asarray(image, np.float32) * float(scale)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite image intensity")
    if value.min() < -1e-5 or value.max() > 1.0001:
        raise ValueError("Declared intensity scale does not map stored image into [0,1]")
    return np.clip(np.rint(value * 255.), 0, 255).astype(np.uint8)


def selected_images(frame):
    """Return explicit selected views; source center40 != selected center4."""
    uv = np.asarray(frame["uv_offsets_vu"], float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("uv_offsets_vu must be finite Nx2 in selected-page order")
    chosen = frame.get("chosen_raw_pages_zero", frame.get("selected_pages_zero"))
    if chosen is None:
        raise ValueError("Missing explicit chosen/source page mapping")
    chosen = [int(x) for x in chosen]
    if len(chosen) != len(uv) or len(set(chosen)) != len(chosen):
        raise ValueError("Selected-page mapping must be unique and match UV rows")
    with tifffile.TiffFile(resolve_runtime_path(frame["views_path"])) as source:
        nsource = len(source.pages)
        if nsource == len(chosen):
            indices = list(range(nsource))
        elif max(chosen) < nsource:
            indices = chosen
        else:
            raise ValueError(f"Source has {nsource} pages, mapping={chosen}")
        views = [to_lk_u8(source.pages[p].asarray(), intensity_scale(frame)) for p in indices]
    zeros = np.flatnonzero(np.sum(uv**2, axis=1) == 0)
    if len(zeros) != 1:
        raise ValueError("Exactly one selected UV center required")
    center = int(zeros[0])
    declared = int(frame["center_page_zero"])
    if declared not in (center, chosen[center]):
        raise ValueError("Declared center is neither selected nor source center")
    sides = np.flatnonzero(np.sum(uv**2, axis=1) > 0)
    if len(sides) != 8 or not np.array_equal(uv[sides], EXPECTED_UV):
        raise ValueError("E38 requires canonical eight cardinal +/-1,2 views")
    hw = tuple(int(x) for x in frame["shape_hw"])
    if any(v.shape != hw for v in views):
        raise ValueError("Stored page shape does not match authoritative shape_hw")
    return views, center, sides, uv


def depth_eligibility(z):
    z = np.asarray(z, np.float32)
    positive = np.isfinite(z) & (z > 0)
    kernel = np.ones((5,5), np.uint8)
    upper = cv2.dilate(np.where(positive, z, -1e20).astype(np.float32), kernel)
    lower = cv2.erode(np.where(positive, z, 1e20).astype(np.float32), kernel)
    count = cv2.boxFilter(positive.astype(np.float32), -1, (5,5), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    edge = upper-lower
    eligible = positive & (count >= 9) & (edge <= 20)
    return eligible, positive, edge, count


def depth_source_status(frame):
    if frame.get("isolated_projection_refresh"):
        return "refreshed_native_projection_archived_public_unchanged"
    if frame.get("depth_status"):
        return str(frame["depth_status"])
    return "fresh_public" if frame.get("public_depth_freshness_pass") else "unconfirmed_public"


def track_frame(frame):
    """Measure and return raw tracks; all numerical eligibility is frozen here."""
    images, center_id, side_ids, uv = selected_images(frame)
    center = images[center_id]
    z = tifffile.imread(resolve_runtime_path(frame.get("depth_path", frame.get("depth_raw_path"))))
    if z.shape != center.shape:
        raise ValueError("Projected SL and selected center domains differ")
    depth_ok, positive, depth_range, depth_support = depth_eligibility(z)
    mask = depth_ok & (center > 8) & (center < 247)
    mask[:32] = mask[-32:] = False
    mask[:, :32] = mask[:, -32:] = False
    points = cv2.goodFeaturesToTrack(center, maxCorners=1800, qualityLevel=.006,
        minDistance=12, mask=mask.astype(np.uint8)*255, blockSize=5)
    xy = np.zeros((0,2), np.float32) if points is None else points[:,0].copy()
    yi, xi = (np.rint(xy).astype(int).T[::-1] if len(xy) else (np.array([],int),np.array([],int)))
    if len(xy) and not np.all(positive[yi,xi] & depth_ok[yi,xi]):
        raise AssertionError("Feature is outside original positive SL eligibility")
    options = dict(winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.001))
    sides, valid, fb, forward, backward, boundary = [], [], [], [], [], []
    h,w = center.shape
    for page in side_ids:
        if not len(xy):
            sides.append(np.zeros((0,2),np.float32));valid.append(np.zeros(0,bool))
            fb.append(np.zeros(0));forward.append(np.zeros(0,bool))
            backward.append(np.zeros(0,bool));boundary.append(np.zeros(0,bool));continue
        target,status,_ = cv2.calcOpticalFlowPyrLK(center,images[page],points,None,**options)
        back,backstatus,_ = cv2.calcOpticalFlowPyrLK(images[page],center,target,None,**options)
        q = target[:,0]
        error = np.linalg.norm(back[:,0]-xy,axis=1)
        in_bounds = np.isfinite(q).all(1) & (q[:,0]>16) & (q[:,0]<w-17) & (q[:,1]>16) & (q[:,1]<h-17)
        forward_ok,backward_ok = status[:,0].astype(bool),backstatus[:,0].astype(bool)
        ok = forward_ok & backward_ok & np.isfinite(error) & (error<=.35) & in_bounds
        sides.append(q);valid.append(ok);fb.append(error)
        forward.append(forward_ok);backward.append(backward_ok);boundary.append(in_bounds)
    return dict(center_xy=xy,side_xy=np.asarray(sides),valid=np.asarray(valid),
        depth_mm=np.asarray(z[yi,xi],float),uv_vu=uv[side_ids],image_shape_hw=np.array(center.shape),
        fb_error_px=np.asarray(fb),forward_ok=np.asarray(forward),backward_ok=np.asarray(backward),
        side_boundary_ok=np.asarray(boundary),reference_depth_local_range_mm=depth_range[yi,xi],
        reference_positive_neighbor_count=depth_support[yi,xi],
        positive_depth_pixels=np.array(int(positive.sum())),depth_eligible_pixels=np.array(int(depth_ok.sum())),
        feature_mask_pixels=np.array(int(mask.sum())),intensity_scale=np.array(intensity_scale(frame)),
        canonical_side_pages_zero=np.array(frame.get("chosen_raw_pages_zero",frame.get("selected_pages_zero")))[side_ids],
        reference_source=np.array(str(frame.get("depth_path",frame.get("depth_raw_path")))),
        source_freshness=np.array(depth_source_status(frame)))


def _curve_method(method, a=None, c=None):
    if isinstance(method, dict):
        field = method.get("field",method.get("fields"))
        aa = method.get("a",method.get("A",a));cc=method.get("c",method.get("C",c))
        if float(method.get("b",0)) != 0:
            raise ValueError("E38 tracker currently defines b=0 only")
    else:
        field,aa,cc = method,a,c
    if aa is None or cc is None:
        raise ValueError("Each method must carry its own authoritative A/C")
    aa,cc = float(aa),float(cc)
    if not np.isfinite(aa+cc) or aa == 0:
        raise ValueError("Invalid A/C inverse")
    return np.asarray(field,float),aa,cc


def reflect_field_and_views(field, source_uv_vu, target_uv_vu, *, flip_h=False, flip_w=False):
    """Coordinate conversion only; does not assert optical state equivalence.

    The preprocessor flips spatial H/W AND the associated angular V/U axis.
    For a reflected coordinate p_t=M p_s, field_t(p_t)=M field_s(p_s).
    Source view is looked up by uv_s=M uv_t; control-node coordinates reverse
    along flipped axes and the corresponding vector component changes sign.
    A/C need no numeric change for this coordinate operation alone.
    """
    source_uv=np.asarray(source_uv_vu,float);target_uv=np.asarray(target_uv_vu,float)
    value=np.asarray(field,float)
    if value.ndim!=4 or value.shape[:2]!=(len(source_uv),2):
        raise ValueError("Field/view shape mismatch")
    signs_vu=np.array([-1 if flip_h else 1,-1 if flip_w else 1])
    order=[]
    for uv in target_uv:
        candidates=np.flatnonzero(np.all(source_uv==uv*signs_vu,axis=1))
        if len(candidates)!=1:raise ValueError("Reflected UV has no unique source view")
        order.append(int(candidates[0]))
    result=value[order].copy()
    if flip_h:
        result=result[:,:,::-1,:].copy();result[:,1]*=-1
    if flip_w:
        result=result[:,:,:,::-1].copy();result[:,0]*=-1
    return result


def evaluate(packet, fields, a=None, c=None, *, return_detail=False):
    """Evaluate method-specific field+A/C on the same image-only tracks."""
    xy=np.asarray(packet["center_xy"],float);side=np.asarray(packet["side_xy"],float)
    valid=np.asarray(packet["valid"],bool);uvxy=np.asarray(packet["uv_vu"],float)[:,::-1]
    z=np.asarray(packet["depth_mm"],float)
    if len(valid)!=8 or not np.array_equal(packet["uv_vu"],EXPECTED_UV):
        raise ValueError("Expected all eight canonical E38 cardinal views")
    eligible=np.all(valid,axis=0) & np.isfinite(z) & (z>0)
    predictions={};residuals={};ds={};per_method={}
    for name,method in fields.items():
        field,aa,cc=_curve_method(method,a,c)
        corrected=side-xy[None]-sample_field(field,side,packet["image_shape_hw"])
        d=np.sum(corrected*uvxy[:,None],axis=-1)/np.sum(uvxy**2,axis=-1)[:,None]
        d[~valid]=np.nan
        counts=np.isfinite(d).sum(axis=0)
        mean=np.divide(np.nansum(d,axis=0),counts,out=np.full(len(z),np.nan),where=counts>0)
        with np.errstate(divide="ignore",invalid="ignore"):
            prediction=aa/(mean-cc)
        predictions[name]=prediction
        ds[name]=d
        ideal=(aa/z+cc)[None,:,None]*uvxy[:,None]
        residuals[name]=corrected-ideal
        per_method[name]=dict(a=aa,c=cc,field_shape=list(field.shape))
    common=eligible.copy()
    for prediction in predictions.values():
        common &= np.isfinite(prediction) & (prediction>0)
    rows=[]
    units=uvxy/np.linalg.norm(uvxy,axis=1)[:,None]
    transverse=np.stack([-units[:,1],units[:,0]],axis=-1)
    h,w=np.asarray(packet["image_shape_hw"],int)
    cell_x=np.clip(np.floor(xy[:,0]/w*4).astype(int),0,3)
    cell_y=np.clip(np.floor(xy[:,1]/h*3).astype(int),0,2)
    for name,prediction in predictions.items():
        state=eligible & np.isfinite(prediction) & (prediction>0)
        residual=residuals[name][:,common]
        err=prediction[common]-z[common]
        along=np.sum(residual*units[:,None],axis=-1)
        cross=np.sum(residual*transverse[:,None],axis=-1)
        selected=ds[name][:,common]
        med=np.median(selected,axis=0) if common.any() else np.zeros(0)
        rows.append(dict(method=name,detected_points=len(z),eligible_points=int(eligible.sum()),
            valid_inverse=int(state.sum()),common_points=int(common.sum()),invalid_inverse=int((eligible&~state).sum()),
            all8_track_coverage=float(eligible.mean()) if len(z) else 0,
            common_depth_coverage=float(common.mean()) if len(z) else 0,
            track_pairs_valid=int(valid.sum()),track_pairs_requested=int(valid.size),
            depth_mae_mm=float(np.mean(np.abs(err))) if len(err) else None,
            depth_bias_mm=float(np.mean(err)) if len(err) else None,
            component_rms_px=float(np.sqrt(np.mean(residual**2))) if len(err) else None,
            along_rms_px=float(np.sqrt(np.mean(along**2))) if len(err) else None,
            transverse_rms_px=float(np.sqrt(np.mean(cross**2))) if len(err) else None,
            view_disparity_MAD_px=float(np.median(np.abs(selected-med[None]))) if len(err) else None,
            reference_median_mm=float(np.median(z[common])) if len(err) else None,
            occupied_FOV_cells=int(len(set((cell_y[common]*4+cell_x[common]).tolist()))),
            a=per_method[name]["a"],c=per_method[name]["c"]))
    detail=dict(eligible=eligible,common=common,predictions=predictions,residuals=residuals,
                disparities=ds,methods=per_method)
    return (rows,detail) if return_detail else rows


def cache_path(frame, root=ROOT):
    dataset=str(frame.get("dataset",frame.get("batch")))
    group=str(frame.get("group",frame.get("set_name","real")))
    key=str(frame["key"]).replace("\\","/").rsplit("/",1)[-1]
    return Path(root)/"tracker"/"packets"/dataset/group/(key+".npz")


def source_signature(frame):
    paths={}
    for key in ("views_path","depth_path","depth_raw_path"):
        if frame.get(key):
            path=Path(frame[key]);stat=path.stat()
            paths[key]=dict(path=str(path.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    payload=dict(protocol=PROTOCOL,source_paths=paths,shape_hw=frame["shape_hw"],
        pages=frame.get("chosen_raw_pages_zero",frame.get("selected_pages_zero")),
        uv=frame["uv_offsets_vu"],scale=intensity_scale(frame),center=frame["center_page_zero"])
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def cached_track_frame(frame,root=ROOT):
    target=cache_path(frame,root);signature=source_signature(frame)
    if target.exists():
        with np.load(target,allow_pickle=False) as src:
            packet={k:src[k].copy() for k in src.files}
        if str(packet.get("source_signature",""))==signature:
            packet["source_freshness"]=np.array(depth_source_status(frame))
            return packet,True,target
        raise ValueError(f"Cached input/protocol differs: {target}; do not reuse stale tracks")
    packet=track_frame(frame);packet["source_signature"]=np.array(signature)
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**packet)
    return packet,False,target


def coverage_row(frame,packet):
    valid=packet["valid"];full=np.all(valid,axis=0)
    result=dict(dataset=frame.get("dataset",frame.get("batch")),group=frame.get("group",frame.get("set_name")),
        key=frame["key"],detected_points=len(full),all8_valid_points=int(full.sum()),
        valid_pairs=int(valid.sum()),requested_pairs=int(valid.size),
        positive_depth_pixels=int(packet["positive_depth_pixels"]),
        depth_eligible_pixels=int(packet["depth_eligible_pixels"]),
        feature_mask_pixels=int(packet["feature_mask_pixels"]),
        source_freshness=depth_source_status(frame),
        public_depth_freshness_pass=bool(frame.get("public_depth_freshness_pass",False)),
        input_defects=json.dumps(frame.get("input_defects",[]),ensure_ascii=False),
        status="ok" if len(full) else "no_features")
    for i,uv in enumerate(EXPECTED_UV):
        result[f"vu_{uv[0]}_{uv[1]}_valid"]=int(valid[i].sum())
    return result


def load_method_fits(path):
    """Load E38 solver's explicit method__field/__A/__C archive."""
    with np.load(path,allow_pickle=False) as source:
        values={key:source[key].copy() for key in source.files}
    names=sorted({key.rsplit("__",1)[0] for key in values})
    return {name:dict(field=values[name+"__field"],A=float(values[name+"__A"]),C=float(values[name+"__C"])) for name in names}


def summarize_evaluation(rows):
    result=[]
    for dataset in sorted({r["dataset"] for r in rows}):
        for group in ["all"]+sorted({r["group"] for r in rows if r["dataset"]==dataset}):
            selected=[r for r in rows if r["dataset"]==dataset and (group=="all" or r["group"]==group)]
            baseline={r["key"]:r for r in selected if r["method"]=="raw"}
            for method in sorted({r["method"] for r in selected}):
                subset=[r for r in selected if r["method"]==method]
                valid=[r for r in subset if r["depth_mae_mm"] is not None and baseline.get(r["key"],{}).get("depth_mae_mm") is not None]
                values=np.array([r["depth_mae_mm"] for r in valid])
                delta=values-np.array([baseline[r["key"]]["depth_mae_mm"] for r in valid])
                p=None if not len(delta) else (1. if np.all(delta==0) else float(wilcoxon(delta).pvalue))
                rms=[r["transverse_rms_px"] for r in valid]
                result.append(dict(dataset=dataset,group=group,method=method,requested_frames=len(subset),evaluated_frames=len(valid),
                    zero_common_frames=[r["key"] for r in subset if r["common_points"]==0],
                    frame_mean_depth_mae_mm=float(np.mean(values)) if len(values) else None,
                    wins_vs_raw=int(np.sum(delta<0)),frame_mean_minus_raw_mm=float(np.mean(delta)) if len(values) else None,
                    nominal_frame_wilcoxon_p=p,frame_mean_transverse_rms_px=float(np.mean(rms)) if len(rms) else None,
                    frame_mean_along_rms_px=float(np.mean([r["along_rms_px"] for r in valid])) if valid else None,
                    frame_mean_component_rms_px=float(np.mean([r["component_rms_px"] for r in valid])) if valid else None,
                    frame_mean_view_disparity_MAD_px=float(np.mean([r["view_disparity_MAD_px"] for r in valid])) if valid else None,
                    frame_mean_depth_bias_mm=float(np.mean([r["depth_bias_mm"] for r in valid])) if valid else None,
                    common_points=sum(r["common_points"] for r in subset),eligible_points=sum(r["eligible_points"] for r in subset),
                    detected_points=sum(r["detected_points"] for r in subset),
                    per_method_invalid_inverse=sum(r["invalid_inverse"] for r in subset)))
    return result


def evaluate_scheme(manifest,scheme,root=ROOT,dataset=None,*,fit_root=None,label=None):
    root=Path(root)
    fit_root=Path(fit_root) if fit_root is not None else root
    output_tag=(str(label)+"_"+scheme) if label else scheme
    natural=[f for f in manifest["frames"] if f.get("set_type")=="real" and (dataset is None or f["dataset"]==dataset)]
    frames={(f["dataset"],f["key"]):f for f in natural}
    if len(frames)!=len(natural):raise ValueError("Natural source keys are not unique within dataset")
    rows=[];ledger=[];seen=set()
    for batch in sorted({f["dataset"] for f in natural}):
        directory=fit_root/scheme/batch
        for info_path in sorted(directory.glob("fold*/fit_info.json")):
            info=json.loads(info_path.read_text(encoding="utf-8"))
            fit_path=info_path.with_name("fits.npz")
            if not fit_path.exists():raise ValueError(f"Fit metadata exists without fits: {info_path}")
            methods=load_method_fits(fit_path)
            recorded=info.get("fits",{})
            if set(recorded)!=set(methods):
                raise ValueError("Fit metadata and archive method names differ")
            ac_delta=max(abs(float(methods[m][k])-float(recorded[m][k])) for m in methods for k in ["A","C"])
            if ac_delta>1e-10:raise ValueError("Fit metadata and archive A/C values differ")
            target_keys=[key for key in info["test_image_keys"] if (batch,key) in frames]
            train=set(info.get("train_natural_photo_keys",[]))
            if train.intersection(target_keys):raise ValueError("Natural photo train/test key leakage")
            for key in target_keys:
                identity=(batch,key)
                if identity in seen:raise ValueError("A frame appears in multiple evaluation folds")
                seen.add(identity)
                frame=frames[identity];packet,_,_=cached_track_frame(frame,root)
                values,detail=evaluate(packet,methods,return_detail=True)
                output=root/"tracker"/output_tag/batch/frame["group"]/(key.rsplit("/",1)[-1]+"_evaluation.npz")
                output.parent.mkdir(parents=True,exist_ok=True)
                saved={"center_xy":packet["center_xy"],"reference_depth_mm":packet["depth_mm"],
                    "all8_eligible":detail["eligible"],"common_mask":detail["common"],
                    **{name+"__predicted_depth_mm":value for name,value in detail["predictions"].items()}}
                np.savez_compressed(output,**saved)
                rows.extend([dict(dataset=batch,group=frame["group"],key=key,scheme=scheme,fold=int(info["fold"]),
                    depth_status=depth_source_status(frame),**row) for row in values])
            ledger.append(dict(dataset=batch,fold=info["fold"],fit_path=str(fit_path),
                fit_info_path=str(info_path),test_natural_keys=target_keys,train_natural_keys=sorted(train),
                train_checker_keys=info.get("train_corner_keys",[]),methods=sorted(methods),
                fits_archive_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
                fit_metadata_archive_AC_max_abs=ac_delta))
    requested=sorted(frames)
    remaining=[list(k) for k in requested if k not in seen]
    if not rows:
        raise ValueError(f"No natural evaluation rows: fit_root={fit_root}, scheme={scheme}, "
                         f"dataset={dataset}, manifest_natural_frames={len(natural)}; "
                         "verify fit_info.json paths and named test-image identities. No result files written.")
    write_csv(root/"tracker"/(output_tag+"_per_frame.csv"),rows)
    summary=dict(scheme=scheme,protocol=PROTOCOL,results=summarize_evaluation(rows),
        evaluated_frame_count=len(seen),manifest_natural_frame_count=len(natural),
        not_evaluated_natural_frames=remaining,fold_ledger=ledger,
        boundary="Named heldout image rosters are authoritative. Frozen historical K/T; nominal exploratory frame-level p, no multiple-comparison correction. Track inverse masks depend on all compared methods.")
    summary.update(fit_root=str(fit_root),output_tag=output_tag)
    write_json(root/"tracker"/(output_tag+"_summary.json"),summary)
    return summary


def coverage_visuals(manifest,root=ROOT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root)
    frames=[f for f in manifest["frames"] if f.get("set_type")=="real" and cache_path(f,root).exists()]
    groups=sorted({(f["dataset"],f["group"]) for f in frames})
    fig,axes=plt.subplots(max(1,len(groups)),2,figsize=(12,2.6*max(1,len(groups))),squeeze=False)
    totals=[]
    for i,(dataset,group) in enumerate(groups):
        subset=sorted([f for f in frames if (f["dataset"],f["group"])==(dataset,group)],
                      key=lambda f:int(f["key"].rsplit("/",1)[-1]))
        rows=[];detect_bins=np.zeros((3,4),int);good_bins=np.zeros((3,4),int)
        for frame in subset:
            with np.load(cache_path(frame,root),allow_pickle=False) as source:
                packet={key:source[key] for key in source.files}
            row=coverage_row(frame,packet);rows.append(row)
            xy=packet["center_xy"];h,w=packet["image_shape_hw"]
            ix=np.clip(np.floor(xy[:,0]/w*4).astype(int),0,3)
            iy=np.clip(np.floor(xy[:,1]/h*3).astype(int),0,2)
            np.add.at(detect_bins,(iy,ix),1)
            good=np.all(packet["valid"],axis=0)
            np.add.at(good_bins,(iy[good],ix[good]),1)
        index=np.arange(len(rows))+1
        axes[i,0].plot(index,[r["detected_points"] for r in rows],label="detected",color="#aeb4c0")
        axes[i,0].plot(index,[r["all8_valid_points"] for r in rows],label="all 8 views",color="#2668b3")
        axes[i,0].set_title(f"{dataset} / {group}: {len(rows)} source files")
        axes[i,0].set_xlabel("Fixed numeric file roster position");axes[i,0].set_ylabel("Track centers")
        axes[i,0].legend(fontsize=8);axes[i,0].grid(alpha=.2)
        ratio=np.divide(good_bins,detect_bins,out=np.full((3,4),np.nan),where=detect_bins>0)
        im=axes[i,1].imshow(ratio,vmin=0,vmax=1,cmap="Blues",origin="upper",aspect="auto")
        for y in range(3):
            for x in range(4):
                axes[i,1].text(x,y,f"{good_bins[y,x]}/{detect_bins[y,x]}",ha="center",va="center",fontsize=8)
        axes[i,1].set_title("All-8 / detected per normalized FOV cell")
        axes[i,1].set_xlabel("Horizontal cell");axes[i,1].set_ylabel("Vertical cell")
        fig.colorbar(im,ax=axes[i,1],fraction=.025,pad=.025)
        totals.append(dict(dataset=dataset,group=group,frames=len(rows),
            detected_points=sum(r["detected_points"] for r in rows),all8_valid_points=sum(r["all8_valid_points"] for r in rows),
            minimum_all8_valid=min(r["all8_valid_points"] for r in rows),
            fewer100_points=[dict(key=r["key"],points=r["all8_valid_points"]) for r in rows if r["all8_valid_points"]<100],
            detected_FOV_cells=detect_bins.tolist(),all8_FOV_cells=good_bins.tolist()))
    fig.suptitle("Image-only natural-texture observer: source support and tracking coverage",fontsize=12)
    fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(root/"tracker"/"coverage_by_group.png",dpi=140);plt.close(fig)
    write_json(root/"tracker"/"coverage_all_groups.json",dict(groups=totals,
        cached_frames=len(frames),manifest_natural_frames=sum(f.get("set_type")=="real" for f in manifest["frames"]),
        source_support="Feature detection is conditional on original positive projected SL and depth-edge support; no error filtering",
        independent_observations="Counts are file/track coverage, not a claim of independent physical poses",
        original_SL="Original stored projected depth support, not a claim that sidecars contain only raw unfilled sensor pixels"))
    low=[f for f in frames if f["dataset"]=="20251222" and f["key"] in ["real1/00077","real1/00078"]]
    if low:
        fig,axes=plt.subplots(1,len(low),figsize=(6*len(low),5),squeeze=False)
        for ax,frame in zip(axes[0],low):
            images,center,_,_=selected_images(frame)
            with np.load(cache_path(frame,root),allow_pickle=False) as source:
                xy=source["center_xy"];good=np.all(source["valid"],axis=0)
            ax.imshow(images[center],cmap="gray",vmin=0,vmax=255)
            bad=xy[~good][::max(1,int((~good).sum()/400))]
            ax.scatter(bad[:,0],bad[:,1],s=6,c="#dc6a46",alpha=.45,label="fails all-8 gate")
            ax.scatter(xy[good,0],xy[good,1],s=17,c="#21b47a",label="passes all-8 gate")
            ax.set_title(f"{frame['dataset']} {frame['key']}: {good.sum()}/{len(good)}")
            ax.legend(loc="lower right",fontsize=8);ax.axis("off")
        fig.suptitle("Coverage diagnostic chosen by FB-track loss, not depth/model error")
        fig.tight_layout();fig.savefig(root/"tracker"/"1222_low_track_support.png",dpi=130);plt.close(fig)
    return totals


def conditions(root=ROOT):
    rows=[]
    for dataset in ["20251031","20251222","20260524","20260526","20260526_2"]:
        path=REPO/"configs"/("dataset_"+dataset+".py")
        spec=importlib.util.spec_from_file_location("condition_"+dataset,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        conf=module.CONFIG;pp=conf["preprocess"];cb=conf["checkerboard"]
        rows.append(dict(dataset=dataset,config=str(path),output_root=conf["paths"]["output_root"],
            angular_Nnum=pp["Nnum"],shape_hw=[pp["crop_h"],pp["crop_w"]],
            flip_h=pp["flip_h"],flip_w=pp["flip_w"],
            nominal_focal_mm=cb["center_focal_m"]*1000,pixel_um=cb["pixel_size_m"]*1e6,
            declared_output_scale=pp.get("output_scale"),declared_output_dtype=pp.get("output_dtype")))
    note=dict(configs=rows,source="read-only configs + docs/calibration/families.md",
        cases=[dict(pair=["20251031","20251222"],hardware="User confirmed same camera/MLA/main lens; unchanged focus is recalled, not proved",
            different="1031 mirror present/3x3 scan acquisition and noscan3 derivative;1222 no mirror/nonscan;flip_w false vs true",
            direct_import="not compatible by numeric grid shape alone",
            needed="explicit image/UV/vector reflection map and depth/curve units;optical mirror condition remains separate even if coordinates are mapped"),
            dict(pair=["20260526","20260526_2"],hardware="User confirmed same65MP camera/MLA",
            different="25mm vs50mm lenses;focus/state not assumed identical",
            direct_import="candidate only, not equivalent parameters",
            needed="freeze source field;refit target A/C only on target training data;compare target-ownfield and raw on target heldout frames"),
            dict(pair=["20260524","20260526_2"],hardware="Different small-sensor vs65MP branches;0524 installation concerns user-reported",
            direct_import="not physically matched;do not label failure as spatial-calibration principle failure")],
        protocol="A transferred field may be compared only after coordinate/UV/native-pixel convention is explicit;target A/C fitted train-only;source data origin/past-use dependence reported;no arbitrary depth-error-driven sign/scale selection",
        verified_preprocessor_contract=dict(source=str(REPO/"algorithms/preprocess/view_sampling.py"),
            flip_w="du_eff=-du and spatial col reversal; convert field with UV-U permutation, grid-X reversal, dx sign reversal",
            flip_h="dv_eff=-dv and spatial row reversal; convert field with UV-V permutation, grid-Y reversal, dy sign reversal",
            distinction="Coordinate conversion does not remove mirror/scan/lens/MLA optical differences"),
        unresolved="Config intentions do not certify stored prefield/depth freshness or hardware optical state")
    write_json(Path(root)/"transfer"/"parameter_conditions.json",note)
    return note


def synthetic_anchors(root=ROOT):
    uv=EXPECTED_UV.astype(float);uvxy=uv[:,::-1]
    z=np.array([600.,900.,1200.,1500.]);xy=np.array([[90,90],[160,110],[200,160],[270,190]],float)
    a,c=-4000.,2.;d=a/z+c
    field=np.zeros((8,2,3,4));field[:,0]=.3;field[:,1]=-.2
    side=xy[None]+d[None,:,None]*uvxy[:,None]+np.array([.3,-.2])[None,None]
    packet=dict(center_xy=xy,side_xy=side,valid=np.ones((8,4),bool),depth_mm=z,uv_vu=uv,image_shape_hw=np.array([240,360]))
    rows,detail=evaluate(packet,{"exact":dict(field=field,a=a,c=c),"raw":dict(field=np.zeros_like(field),a=a,c=c)},return_detail=True)
    exact=max(abs(detail["predictions"]["exact"]-z))
    packet_changed={**packet,"depth_mm":z+100}
    _,changed=evaluate(packet_changed,{"exact":dict(field=field,a=a,c=c)},return_detail=True)
    no_reference_init=float(np.max(abs(changed["predictions"]["exact"]-detail["predictions"]["exact"])))
    _,invalid=evaluate(packet,{"exact":dict(field=field,a=a,c=c),"negative":dict(field=field,a=-a,c=c)},return_detail=True)
    broken={**packet,"valid":np.ones((8,4),bool)};broken["valid"][0,0]=False
    _,eight=evaluate(broken,{"exact":dict(field=field,a=a,c=c)},return_detail=True)
    ramp=np.array([[0,128,255]],np.uint8)
    unit=np.array([[0,128/255,1]],np.float32)
    unit_error=int(np.max(abs(to_lk_u8(ramp,1/255).astype(int)-to_lk_u8(unit,1).astype(int))))
    rz=np.ones((48,64),np.float32)*1000;rz[:,32:]=1200;rz[10,10]=0
    gate,pos,_,_=depth_eligibility(rz)
    nonconstant=np.arange(8*2*3*4,dtype=float).reshape(8,2,3,4)/100
    reflected=reflect_field_and_views(nonconstant,uv,uv,flip_w=True)
    restored=reflect_field_and_views(reflected,uv,uv,flip_w=True)
    target_xy=side.copy();target_xy[:,:,0]=359-target_xy[:,:,0]
    source_order=[int(np.flatnonzero(np.all(uv==q*np.array([1,-1]),axis=1))[0]) for q in uv]
    target_at=sample_field(reflected,target_xy,packet["image_shape_hw"])
    source_xy=target_xy.copy();source_xy[:,:,0]=359-source_xy[:,:,0]
    source_at=sample_field(nonconstant[source_order],source_xy,packet["image_shape_hw"])
    source_at[:,:,0]*=-1
    result=dict(exact_field_inverse_max_abs_mm=float(exact),reference_changed_prediction_max_abs_mm=no_reference_init,
        declared_intensity_roundtrip_max_u8=unit_error,negative_inverse_common_count=int(invalid["common"].sum()),
        one_view_failure_all8_eligibility=list(map(bool,eight["eligible"])),
        zero_depth_not_eligible=not bool(gate[10,10]),depth_edge_rejected=not bool(gate[20,31]),
        flat_positive_eligible=bool(gate[20,20]),canonical_model=PROTOCOL)
    result["horizontal_reflection_roundtrip_field_max_abs_px"]=float(np.max(abs(restored-nonconstant)))
    result["horizontal_reflection_sample_covariance_max_abs_px"]=float(np.max(abs(target_at-source_at)))
    result["passed"]=bool(exact<1e-9 and no_reference_init==0 and unit_error==0 and not invalid["common"].any()
        and np.array_equal(eight["eligible"],[False,True,True,True]) and not gate[10,10] and not gate[20,31] and gate[20,20]
        and result["horizontal_reflection_roundtrip_field_max_abs_px"]==0
        and result["horizontal_reflection_sample_covariance_max_abs_px"]<1e-12)
    write_json(Path(root)/"tracker"/"synthetic_anchors.json",result)
    if not result["passed"]:raise AssertionError(result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--manifest",type=Path,default=ROOT/"inputs"/"manifest.json")
    parser.add_argument("--phase",choices=["anchors","track","evaluate","coverage"],default="track")
    parser.add_argument("--scheme",default="interleaved5")
    parser.add_argument("--fit-root",type=Path)
    parser.add_argument("--label")
    parser.add_argument("--dataset");parser.add_argument("--limit",type=int)
    parser.add_argument("--quiet",action="store_true")
    args=parser.parse_args();cv2.setNumThreads(4)
    if args.phase=="anchors":
        print(json.dumps(synthetic_anchors(args.root),indent=2));conditions(args.root);return
    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.phase=="coverage":
        totals=coverage_visuals(manifest,args.root)
        print(json.dumps([{k:r[k] for k in ["dataset","group","frames","detected_points","all8_valid_points","minimum_all8_valid"]} for r in totals],indent=2));return
    if args.phase=="evaluate":
        summary=evaluate_scheme(manifest,args.scheme,args.root,args.dataset,fit_root=args.fit_root,label=args.label)
        print(json.dumps([r for r in summary["results"] if r["group"]=="all"],indent=2));return
    frames=[f for f in manifest["frames"] if f.get("set_type","real") in ("real","natural")]
    if args.dataset:frames=[f for f in frames if f.get("dataset",f.get("batch"))==args.dataset]
    frames.sort(key=lambda f:(str(f.get("dataset",f.get("batch"))),str(f.get("group","")),str(f["key"])))
    if args.limit:frames=frames[:args.limit]
    rows=[];failures=[]
    for i,frame in enumerate(frames):
        try:
            packet,reused,path=cached_track_frame(frame,args.root)
            row=coverage_row(frame,packet);row.update(packet_path=str(path),cache_reused=reused)
            rows.append(row)
            if not args.quiet:
                print(f"tracked {i+1}/{len(frames)} {row['dataset']} {row['group']} {row['key']} all8={row['all8_valid_points']}/{row['detected_points']}",flush=True)
        except Exception as exc:
            failure=dict(dataset=frame.get("dataset",frame.get("batch")),group=frame.get("group"),key=frame["key"],error=repr(exc))
            failures.append(failure);print(json.dumps(failure),flush=True)
    tag=args.dataset or "all"
    write_csv(args.root/"tracker"/(tag+"_coverage.csv"),rows)
    write_json(args.root/"tracker"/(tag+"_coverage.json"),dict(protocol=PROTOCOL,requested_frames=len(frames),
        processed_frames=len(rows),failures=failures,rows=rows))
    conditions(args.root)
    if failures:raise RuntimeError(f"{len(failures)} input/tracking failures; recorded with their denominators")
    if args.quiet:
        print(json.dumps(dict(requested_frames=len(frames),processed_frames=len(rows),
            detected_points=sum(r["detected_points"] for r in rows),all8_points=sum(r["all8_valid_points"] for r in rows),failures=failures),indent=2))


if __name__=="__main__":
    main()
