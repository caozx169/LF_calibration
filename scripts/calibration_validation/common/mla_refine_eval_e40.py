"""E40: generic full-grid MLA candidates, fixed core9 and encoded observers.

Raw/source/production files are read-only. Candidates change only the native
YX0 MLA grid. Current White, all81 pooled percentile, archived bad-mask,
per-input encoding, physical feature/corner identities and core9 stay fixed.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from threadpoolctl import threadpool_limits

REPO=Path(__file__).resolve().parents[3]
from configs.contracts import load_config,raw_asset_paths
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps
from algorithms.preprocess.no_scan_preprocess import _fill_nan_stack,_load_bad_mask_views
from scripts.calibration_validation.common.flatfield_scene_e39 import remap,encode,lk,refine,sample,dump,write_csv,fast_robust_linear
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge

ROOT=RUNS_ROOT / 'calibration/20261010_mla_refinement_e40'
E38=RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
E39=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39'
DATASETS=("20251031","20251222","20260524","20260526","20260526_2")
PATCH_RADIUS=2
PATCH_OFFSETS=np.array([(x,y) for y in range(-PATCH_RADIUS,PATCH_RADIUS+1) for x in range(-PATCH_RADIUS,PATCH_RADIUS+1)],np.float32)


def load(path):return json.loads(resolve_runtime_path(path).read_text(encoding="utf-8-sig"))


def resolve_grid_path(value,manifest_path):
    p=resolve_runtime_path(value)
    return p if p.is_absolute() else Path(manifest_path).resolve().parent/p


def candidate_specs(path,datasets=None):
    manifest=load(path)
    if manifest.get("schema")!="E40_lattice_candidates_v1" or manifest.get("coordinate_order")!="YX" or manifest.get("coordinate_base")!=0:
        raise ValueError("Explicit E40 schema and native full-grid YX0 coordinates required")
    result={}
    for ds in manifest["datasets"]:
        dataset=ds["dataset"]
        if datasets and dataset not in datasets:continue
        if dataset in result:raise ValueError("Duplicate candidate dataset")
        candidates=[]
        for c in ds["candidates"]:
            name=c["name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+",name):raise ValueError("Candidate name must be a safe explicit path component")
            mode=c.get("nan_fill","reject")
            if mode not in ("reject","saved_ideal"):raise ValueError("Unknown nonfinite-center handling")
            candidates.append(dict(c,grid_yx0_path=str(resolve_grid_path(c["grid_yx0_path"],path)),nan_fill=mode))
        names=[c["name"] for c in candidates]
        if len(set(names))!=len(names) or not 2<=len(names)<=6 or ds["baseline"] not in names:
            raise ValueError("Require2..6 unique candidates including declared current-ideal baseline")
        result[dataset]=dict(ds,candidates=candidates)
    if not result or (datasets and set(datasets)!=set(result)):raise ValueError("Requested dataset has no explicit candidate specification")
    return result


def source_roster(dataset):
    frames=load(E39/"sources/manifest.json")["frames"]
    with np.load(E38/"inputs"/dataset/"corner_packet.npz",allow_pickle=False) as src:
        corners={k:src[k].copy() for k in src.files}
    keys=corners["frame_keys"].astype(str).tolist()
    uv=np.asarray(corners["uv_vu"],np.float32)
    if uv.shape!=(9,2) or len(np.unique(uv,axis=0))!=9 or np.sum(np.all(uv==0,axis=1))!=1:
        raise ValueError("E38 authoritative core9 UV is not unique")
    if np.any(np.max(abs(uv),axis=1)>2) or np.any(np.count_nonzero(uv,axis=1)>1):
        raise ValueError("E40 primary protocol requires the cardinal ±1/±2 core9")
    chosen=[f for f in frames if f["dataset"]==dataset and (f["set_type"]=="real" or f["key"] in keys)]
    if len({f["key"] for f in chosen})!=len(chosen):raise ValueError("Source frame identity is not unique")
    return chosen,corners,keys,uv


class CandidateDecoder:
    def __init__(self,dataset,spec,uv):
        self.dataset=dataset;self.spec=spec;self.uv=np.asarray(uv,np.float32)
        self.center=int(np.flatnonzero(np.all(self.uv==0,axis=1))[0])
        self.pages=((self.uv[:,0]+4)*9+self.uv[:,1]+4).astype(int)
        self.config=load_config("configs.dataset_"+dataset);self.cfg=self.config["preprocess"]
        if self.cfg.get("enable_highlight_processing",False):raise ValueError("Current E40 decoder expects explicitly disabled highlight matching")
        assets=raw_asset_paths(self.config)
        self.ideal=np.load(assets["mla_centers_ideal"])
        self.hw=(min(self.cfg["crop_h"],self.ideal.shape[0]),min(self.cfg["crop_w"],self.ideal.shape[1]))
        fullmask=tifffile.imread(assets["full_img_mask"])>0
        self.bad=_load_bad_mask_views(fullmask,self.ideal,self.pages.tolist(),9,self.cfg["flip_h"],self.cfg["flip_w"],*self.hw)
        slope=tifffile.imread(assets["slope_map"]).astype(np.float32)
        self.names=[c["name"] for c in spec["candidates"]]
        self.maps={};self.white={};self.meta={}
        uv81=np.stack(np.unravel_index(np.arange(81),(9,9)),-1)-4
        for c in spec["candidates"]:
            name=c["name"];grid=np.load(resolve_runtime_path(c["grid_yx0_path"]))
            if grid.shape!=self.ideal.shape or grid.ndim!=3 or grid.shape[-1]!=2:
                raise ValueError(f"{name}: candidate must preserve full saved MLA index grid")
            missing=~np.isfinite(grid).all(-1)
            if missing.any():
                if c["nan_fill"]!="saved_ideal":raise ValueError(f"{name}: nonfinite grid without declared saved-ideal fill")
                grid=np.where(missing[...,None],self.ideal,grid)
            if not np.isfinite(grid).all():raise ValueError("Candidate/fill still has invalid centers")
            if name==spec["baseline"] and not np.array_equal(grid,self.ideal):
                raise ValueError("Declared baseline must be exactly the saved current ideal grid")
            mx,my=build_lattice_sampling_maps(grid,self.uv[:,0],self.uv[:,1],self.cfg["flip_h"],self.cfg["flip_w"])
            self.maps[name]=(mx[:,:self.hw[0],:self.hw[1]],my[:,:self.hw[0],:self.hw[1]])
            ax,ay=build_lattice_sampling_maps(grid,uv81[:,0],uv81[:,1],self.cfg["flip_h"],self.cfg["flip_w"])
            white81=remap(slope,ax[:,:self.hw[0],:self.hw[1]],ay[:,:self.hw[0],:self.hw[1]])
            good=white81[np.isfinite(white81)&(white81>0)]
            scale=float(np.percentile(good,self.cfg["white_percentile"]))
            white=np.clip(white81[self.pages]/(scale+1e-6),0,1)
            denominator=np.maximum(white,.8*white[self.center:self.center+1])
            self.white[name]=np.maximum(denominator,1e-6)
            self.meta[name]=dict(grid_yx0_path=c["grid_yx0_path"],full_grid_shape=list(grid.shape),
                fallback_center_count=int(missing.sum()),white_pooled81_scale=scale,
                effective_gain_p99=float(np.percentile(1/self.white[name],99)),
                current_scope="all core9 lies within circle3.5; same floor08 rule, not full inverse")
            del ax,ay,mx,my,white81,good,white,grid
            print("candidate_decoder",dataset,name,"white_scale",scale,flush=True)

    def process(self,raw,name):
        result=remap(raw,*self.maps[name])/self.white[name]
        result[self.bad]=np.nan
        return _fill_nan_stack(result,self.cfg["nan_fill_iterations"])


def neighborhood(image,points,offsets):
    if not len(points):return np.zeros((0,len(offsets)),np.float32)
    xy=(np.asarray(points,np.float32)[:,None]+offsets[None]).reshape(-1,2)
    # remap destinations have signed-short dimension limits; query chunks
    # preserve the same image, interpolation and subpixel coordinates.
    samples=[sample(image,xy[i:i+30000]) for i in range(0,len(xy),30000)]
    return np.concatenate(samples).reshape(len(points),len(offsets))


def packet_path(root,dataset,key):
    group,stem=key.rsplit("/",1)
    return Path(root)/"scene"/dataset/group/(stem+"_observations.npz")


def extract(args,specs):
    old={(f["dataset"],f["key"]):f for f in load(E38/"inputs/manifest.json")["frames"]}
    for dataset,spec in specs.items():
        frames,corners,keys,uv=source_roster(dataset)
        if args.keys:frames=[f for f in frames if f["key"] in args.keys]
        if args.set_types:frames=[f for f in frames if f["set_type"] in args.set_types]
        if args.limit is not None:frames=frames[:args.limit]
        decoder=CandidateDecoder(dataset,spec,uv);center=decoder.center
        sides=np.flatnonzero(np.any(uv!=0,axis=1));started=time.time();items=[]
        for frame in frames:
            dataset,key=frame["dataset"],frame["key"];path=packet_path(args.root,dataset,key)
            if path.exists() and not args.recompute:
                with np.load(path,allow_pickle=False) as saved:
                    if saved["variants"].astype(str).tolist()!=decoder.names or not np.array_equal(saved["uv_vu"],uv):
                        raise ValueError("Existing E40 packet differs; explicitly recompute its isolated output")
                    if str(saved["dataset"])!=dataset or str(saved["key"])!=key:raise ValueError("Existing observation source identity differs")
                    items.append(dict(dataset=dataset,key=key,set_type=frame["set_type"],candidate_names=decoder.names,resumed_existing=True,
                        production_replay_mae_dn=float(saved["production_replay_mae_dn"]),production_replay_max_dn=float(saved["production_replay_max_dn"])))
                continue
            raw=cv2.imread(frame["source_raw_path"],cv2.IMREAD_GRAYSCALE)
            if raw is None:raise ValueError("Bound RAW cannot be decoded")
            raw=raw.astype(np.float32)
            reference=old[(dataset,key)]
            with tifffile.TiffFile(resolve_runtime_path(reference["views_path"])) as tif:
                public=np.stack([tif.pages[int(p)].asarray() for p in decoder.pages])
            if tuple(public.shape[1:])!=decoder.hw:raise ValueError("Fixed source and lattice output domains differ")
            if frame["set_type"]=="real":
                group,stem=key.rsplit("/",1)
                track=E38/"tracker/packets"/dataset/group/(stem+".npz")
                with np.load(track,allow_pickle=False) as src:
                    points=src["center_xy"].copy();z=src["depth_mm"].copy()
                    depth_range=src["reference_depth_local_range_mm"].copy()
                    neighbor_count=src["reference_positive_neighbor_count"].copy()
                corner_ids=np.zeros(0,int);corner_z=np.zeros(0);initial=np.zeros((9,0,2),np.float32)
            else:
                rows=corners["corner_frame_index"]==keys.index(key)
                corner_ids=corners["corner_index"][rows];corner_z=corners["depth_mm"][rows]
                initial=corners["side_xy"][:,rows].astype(np.float32)
                points=np.zeros((0,2),np.float32);z=np.zeros(0);depth_range=np.zeros(0);neighbor_count=np.zeros(0)
            scale=320. if dataset=="20260524" and frame["set_type"]=="checker" else decoder.cfg["output_scale"]
            values={};baseline_stats=None
            for name in decoder.names:
                floats=decoder.process(raw,name);images=encode(floats,scale)
                if name==spec["baseline"]:
                    delta=images.astype(float)-public
                    baseline_stats=dict(production_replay_mae_dn=float(np.mean(abs(delta))),production_replay_max_dn=float(np.max(abs(delta))))
                    moved=points.copy();transport=np.ones(len(points),bool);fb=np.zeros(len(points))
                else:
                    moved,transport,fb=lk(public[center],images[center],points)
                target_xy=[];valid=[];fb_side=[]
                for v in range(9):
                    if v==center:q,ok,error=moved.copy(),transport.copy(),fb.copy()
                    else:
                        q,ok,error=lk(images[center],images[v],moved);ok&=transport
                    target_xy.append(q);valid.append(ok);fb_side.append(error)
                corner_xy=[];corner_valid=[]
                for v in range(9):
                    q,ok=refine(images[v].astype(np.float32)/255.,initial[v])
                    corner_xy.append(q);corner_valid.append(ok)
                photo_points=np.asarray(corner_xy)[center] if frame["set_type"]=="checker" else moved
                photo_side=np.asarray(corner_xy)[sides] if frame["set_type"]=="checker" else np.asarray(target_xy)[sides]
                refpatch=neighborhood(images[center].astype(np.float32)/255.,photo_points,PATCH_OFFSETS)
                patches=np.stack([neighborhood(images[v].astype(np.float32)/255.,photo_side[i],PATCH_OFFSETS)
                    for i,v in enumerate(sides)])
                h,w=decoder.hw
                photo_ok=np.isfinite(photo_points).all(-1)&np.all(photo_points>=PATCH_RADIUS,axis=-1)&(photo_points[:,0]<=w-1-PATCH_RADIUS)&(photo_points[:,1]<=h-1-PATCH_RADIUS)
                photo_ok=np.isfinite(photo_side).all(-1)&np.all(photo_side>=PATCH_RADIUS,axis=-1)&(photo_side[...,0]<=w-1-PATCH_RADIUS)&(photo_side[...,1]<=h-1-PATCH_RADIUS)&photo_ok[None]
                values[name]=dict(center_xy=moved,side_xy=np.asarray(target_xy),valid=np.asarray(valid),
                    center_transport_valid=transport,center_transport_fb_px=fb,side_fb_px=np.asarray(fb_side),
                    corner_xy=np.asarray(corner_xy),corner_valid=np.asarray(corner_valid),
                    photo_reference_patches=refpatch.astype(np.float32),photo_side_patches=patches.astype(np.float32),photo_patch_valid=photo_ok,
                    image_statistics=np.array([np.mean(floats<0),np.mean(floats>scale),decoder.meta[name]["effective_gain_p99"]]))
                del images,floats,patches
            if list(values)!=decoder.names or baseline_stats is None:raise AssertionError("Candidate names are not bound to array insertion order")
            arrays={field:np.stack([values[name][field] for name in decoder.names]) for field in next(iter(values.values()))}
            for field,array in arrays.items():
                if array.shape[0]!=len(decoder.names):raise AssertionError(f"Candidate axis differs for {field}")
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(".writing.npz")
            np.savez_compressed(temporary,**arrays,dataset=np.array(dataset),key=np.array(key),set_type=np.array(frame["set_type"]),
                variants=np.array(decoder.names),candidate_grid_paths=np.array([c["grid_yx0_path"] for c in spec["candidates"]]),
                variant_order_version=np.array(2),uv_vu=uv,image_shape_hw=np.array(decoder.hw),
                depth_mm=z,corner_depth_mm=corner_z,corner_index=corner_ids,source_feature_index=np.arange(len(points)),
                source_center_xy=points,source_raw_path=np.array(frame["source_raw_path"]),output_scale=np.array(scale),
                reference_depth_local_range_mm=depth_range,reference_positive_neighbor_count=neighbor_count,
                patch_radius=np.array(PATCH_RADIUS),
                observer_domain=np.array("encoded_uint8_cornerSubPix_and_LK"),**{k:np.array(v) for k,v in baseline_stats.items()})
            temporary.replace(path)
            item=dict(dataset=dataset,key=key,set_type=frame["set_type"],candidate_names=decoder.names,**baseline_stats)
            items.append(item)
            dump(Path(args.root)/"scene"/dataset/"extraction_progress.json",dict(done=len(items),requested=len(frames),last=item,elapsed_s=time.time()-started))
            print("E40 extracted",dataset,key,len(items),"/",len(frames),flush=True)
        dump(Path(args.root)/"scene"/dataset/"extraction_summary.json",dict(dataset=dataset,frames=items,candidate_names=decoder.names,
            decoder=decoder.meta,core_uv_vu=uv,observer="same encoded uint8 cornerSubPix and image-only FB-LK",
            photo_cache="float32 [0,1] interpolated encoded5x5 patches at fixed observed tracks; field does not change this diagnostic; source depth never initializes target positions",
            boundary="Original E38 feature roster already conditions on SL-positive/local-depth support; E40 transports those fixed identities by images only; no new SL-driven target search"))
        del decoder;gc.collect()


def inspect(args,specs):
    rows=[]
    for dataset,spec in specs.items():
        frames,corners,keys,uv=source_roster(dataset)
        assets=raw_asset_paths(load_config("configs.dataset_"+dataset));ideal=np.load(assets["mla_centers_ideal"])
        for c in spec["candidates"]:
            p=Path(resolve_runtime_path(c["grid_yx0_path"]));exists=p.exists();shape=invalid=None
            if exists:
                a=np.load(p,mmap_mode="r");shape=list(a.shape);invalid=int((~np.isfinite(a).all(-1)).sum())
                if a.shape!=ideal.shape:raise ValueError("Candidate full-grid identity shape differs")
            rows.append(dict(dataset=dataset,name=c["name"],baseline=c["name"]==spec["baseline"],grid_yx0_path=str(p),exists=exists,
                full_grid_shape=shape,nonfinite_centers=invalid,nan_fill=c["nan_fill"],requested_checker_frames=len(keys),
                requested_real_frames=sum(f["set_type"]=="real" for f in frames),uv_vu=uv.tolist()))
    dump(Path(args.root)/"eval/candidate_inventory.json",rows)
    print(json.dumps(rows,ensure_ascii=False,indent=2))


def anchors(args,specs):
    """One real source per requested dataset, no mass extraction or fit."""
    from scripts.calibration_validation.common.flatfield_scene_e39 import Decoder,UV as UV17
    checks=[]
    for dataset,spec in specs.items():
        frames,_,_,uv=source_roster(dataset);frame=next((f for f in frames if not args.keys or f["key"] in args.keys),None)
        if frame is None:raise ValueError("Requested anchor source identity is absent")
        one=dict(spec,candidates=[c for c in spec["candidates"] if c["name"]==spec["baseline"]])
        generic=CandidateDecoder(dataset,one,uv);current=Decoder(dataset,["ideal"])
        raw=cv2.imread(frame["source_raw_path"],cv2.IMREAD_GRAYSCALE).astype(np.float32)
        actual=generic.process(raw,spec["baseline"]);ref,_,_=current.process(raw,"ideal","current")
        order=np.array([np.flatnonzero(np.all(UV17==u,axis=1))[0] for u in uv])
        error=float(np.max(abs(actual-ref[order])))
        scale=320. if dataset=="20260524" and frame["set_type"]=="checker" else generic.cfg["output_scale"]
        with tifffile.TiffFile(frame["public_views_path"]) as tif:
            public=np.stack([tif.pages[int(p)].asarray() for p in generic.pages])
        encoded_error=int(np.max(abs(encode(actual,scale).astype(int)-public.astype(int))))
        checks.append(dict(dataset=dataset,key=frame["key"],generic_vs_real_E39_Decoder_max_abs_float=error,
            generic_vs_public_core9_max_abs_dn=encoded_error,passed=error==0 and encoded_error==0))
        del generic,current,raw,actual,ref;gc.collect()
    report=dict(status="passed" if all(c["passed"] for c in checks) else "failed",checks=checks,
        scope="One explicitly bound real RAW per dataset; exact all81 White normalization/current bad-fill/encoding path; does not certify candidate quality")
    dump(Path(args.root)/"eval/baseline_anchors.json",report)
    print(json.dumps(report,indent=2))
    if report["status"]!="passed":raise AssertionError("Current-ideal baseline did not reproduce source")


def geometry(packet,fit):
    uvxy=np.asarray(packet["uv_vu"],float)[:,::-1]
    norm=np.linalg.norm(uvxy,axis=1)
    observed=packet["side_xy"]-packet["center_xy"][None]
    corrected=observed-bridge.sample_field(fit["field"],packet["side_xy"],packet["image_shape_hw"])
    d=np.sum(corrected*uvxy[:,None],axis=-1)/(norm**2)[:,None]
    with np.errstate(divide="ignore",invalid="ignore"):
        predicted=fit["A"]/(np.mean(d,axis=0)-fit["C"])
        residual=corrected-(fit["A"]/packet["depth_mm"]+fit["C"])[None,:,None]*uvxy[:,None]
    cross=np.stack([-uvxy[:,1],uvxy[:,0]],axis=-1)/norm[:,None]
    transverse=np.sum(corrected*cross[:,None],axis=-1)/norm[:,None]
    return dict(predicted_depth_mm=predicted,inverse_valid=np.isfinite(predicted)&(predicted>0),D_per_view=d,
        residual_native_xy=residual,residual_per_step_xy=residual/norm[:,None,None],transverse_per_step=transverse)


def score_geometry(values,z,observation_mask,depth_mask):
    obs=np.asarray(observation_mask,bool);depth=np.asarray(depth_mask,bool)
    residual=values["residual_native_xy"][:,obs]
    perstep=values["residual_per_step_xy"][:,obs]
    d=values["D_per_view"][:,obs]
    error=values["predicted_depth_mm"][depth]-z[depth]
    result=dict(n_observation_points=int(obs.sum()),n_depth_points=int(depth.sum()),n_common=int(depth.sum()),
        mae_mm=float(np.mean(abs(error))) if len(error) else None,
        bias_mm=float(np.mean(error)) if len(error) else None,
        forward_component_rms_native_px=float(np.sqrt(np.mean(residual**2))) if obs.any() else None,
        forward_component_rms_px_per_step=float(np.sqrt(np.mean(perstep**2))) if obs.any() else None,
        transverse_rms_px_per_step=float(np.sqrt(np.mean(values["transverse_per_step"][:,obs]**2))) if obs.any() else None,
        median_view_MAD_px_per_step=float(np.median(np.median(abs(d-np.median(d,axis=0)[None]),axis=0))) if obs.any() else None)
    result.update(component_rms_px=result["forward_component_rms_native_px"],transverse_rms_px=result["transverse_rms_px_per_step"],view_MAD_px=result["median_view_MAD_px_per_step"])
    return result


def score_photo(reference,targets,mask):
    if not np.any(mask):return dict(photo_points=0,photo_patches=0,photo_l1=None,photo_affine_l1=None,photo_ncc=None,photo_ncc_patches=0)
    r=np.asarray(reference[mask],float)[None]
    t=np.asarray(targets[:,mask],float)
    rc=r-r.mean(-1,keepdims=True);tc=t-t.mean(-1,keepdims=True)
    rv=np.sum(rc**2,-1);tv=np.sum(tc**2,-1)
    gain=np.divide(np.sum(rc*tc,-1),tv,out=np.zeros_like(tv),where=tv>1e-12)
    adjusted=gain[...,None]*tc+r.mean(-1,keepdims=True)
    ncc_valid=(rv>1e-12)&(tv>1e-12)
    ncc=np.divide(np.sum(rc*tc,-1),np.sqrt(rv*tv),out=np.zeros_like(tv),where=ncc_valid)
    return dict(photo_points=int(np.sum(mask)),photo_patches=int(t.shape[0]*t.shape[1]),
        photo_l1=float(np.mean(abs(t-r))),photo_affine_l1=float(np.mean(abs(adjusted-r))),
        photo_ncc=float(np.mean(ncc[ncc_valid])) if ncc_valid.any() else None,photo_ncc_patches=int(ncc_valid.sum()),
        source_patch_std_mean=float(np.mean(np.std(r,axis=-1))),target_patch_std_mean=float(np.mean(np.std(t,axis=-1))))


def summarize_rows(rows):
    metrics=("mae_mm","bias_mm","forward_component_rms_native_px","forward_component_rms_px_per_step","forward_all_eligible_rms_px",
             "transverse_rms_px_per_step","median_view_MAD_px_per_step")
    result=[]
    groups=sorted({(r["support"],r["comparison_candidate"],r["set_type"],r["variant"],r["state"]) for r in rows})
    for support,comparison,kind,variant,state in groups:
        chosen=[r for r in rows if (r["support"],r["comparison_candidate"],r["set_type"],r["variant"],r["state"])==(support,comparison,kind,variant,state)]
        row=dict(dataset=chosen[0]["dataset"],support=support,scope=support,comparison_candidate=comparison,set_type=kind,variant=variant,state=state,radius=2,frames=len(chosen),
            depth_scored_frames=sum(r["mae_mm"] is not None for r in chosen),
            scored_frames=sum(r["mae_mm"] is not None for r in chosen),
            zero_depth_support_frames=[r["key"] for r in chosen if not r["n_depth_points"]],
            zero_common_frames=[r["key"] for r in chosen if not r["n_depth_points"]],
            observation_points=sum(r["n_observation_points"] for r in chosen),depth_points=sum(r["n_depth_points"] for r in chosen),
            common_points=sum(r["n_depth_points"] for r in chosen),eligible_points=sum(r["n_eligible"] for r in chosen),
            requested_points=sum(r["n_requested"] for r in chosen),invalid_inverse=sum(r["invalid_inverse"] for r in chosen))
        for metric in metrics:
            values=[r[metric] for r in chosen if r[metric] is not None]
            row[metric]=float(np.mean(values)) if values else None
        row.update(component_rms_px=row["forward_component_rms_native_px"],transverse_rms_px=row["transverse_rms_px_per_step"],
            view_MAD_px=row["median_view_MAD_px_per_step"])
        result.append(row)
    return result


def evaluate(args,specs):
    from scipy.stats import wilcoxon
    bridge._robust_linear=fast_robust_linear
    for dataset,spec in specs.items():
        source,corners,keys,uv=source_roster(dataset);center=int(np.flatnonzero(np.all(uv==0,axis=1))[0]);sides=np.flatnonzero(np.any(uv!=0,axis=1))
        names=[c["name"] for c in spec["candidates"]];baseline=names.index(spec["baseline"])
        records=[]
        for frame in source:
            path=packet_path(args.root,dataset,frame["key"])
            if not path.exists():raise ValueError(f"Formal evaluation requires complete bound source roster: {path}")
            with np.load(path,allow_pickle=False) as src:r={k:src[k].copy() for k in src.files}
            if str(r["dataset"])!=dataset or str(r["key"])!=frame["key"] or r["variants"].astype(str).tolist()!=names:
                raise ValueError("Observation source/candidate order differs from explicit manifest")
            if int(r["variant_order_version"])<2 or not np.array_equal(r["uv_vu"],uv):raise ValueError("Explicit candidate axes/core9 are required")
            if str(r["observer_domain"])!="encoded_uint8_cornerSubPix_and_LK":raise ValueError("Formal observer domain differs")
            records.append(r)
        checker=[r for r in records if str(r["set_type"])=="checker"]
        if {str(r["key"]) for r in checker}!=set(keys):raise ValueError("Checker fit roster differs from E38")
        packets={}
        for vi,name in enumerate(names):
            packets[name]=dict(center_xy=np.concatenate([r["corner_xy"][vi,center] for r in checker]),
                side_xy=np.concatenate([r["corner_xy"][vi,sides] for r in checker],axis=1),
                valid=np.concatenate([r["corner_valid"][vi,sides]&r["corner_valid"][vi,center][None] for r in checker],axis=1),
                depth_mm=np.concatenate([r["corner_depth_mm"] for r in checker]),uv_vu=uv[sides],image_shape_hw=records[0]["image_shape_hw"],
                corner_frame_index=np.concatenate([np.full(len(r["corner_depth_mm"]),keys.index(str(r["key"])),int) for r in checker]),
                frame_binding_status=np.array("E38_source_file_verified_physical_corner_index"))
        common_train=np.logical_and.reduce([np.all(p["valid"],axis=0) for p in packets.values()])
        first=next(iter(packets.values()));common_train&=np.isfinite(first["depth_mm"])&(first["depth_mm"]>0)
        fits={};fit_rows=[];save={}
        for name,p in packets.items():
            for fold in range(5):
                train=(p["corner_frame_index"]%5!=fold)&common_train
                if train.sum()<100:raise ValueError("Insufficient all-candidate common checker training support")
                curve=bridge.fit_global_curve(p,train)
                field=bridge.fit_corner_calibration(p,train,grid_hw=(3,4),field_mode="vector")
                for state,fit in (("curve",dict(curve,field=np.zeros_like(field["field"]))),("field",field)):
                    fits[name,fold,state]=fit;prefix=name+"__fold"+str(fold)+"__"+state
                    save[prefix+"__field"]=fit["field"];save[prefix+"__A"]=np.array(fit["A"]);save[prefix+"__C"]=np.array(fit["C"])
                    fit_rows.append(dict(dataset=dataset,variant=name,fold=fold,state=state,A=fit["A"],C=fit["C"],
                        train_point_count=int(train.sum()),train_keys=[k for i,k in enumerate(keys) if i%5!=fold],test_keys=[k for i,k in enumerate(keys) if i%5==fold],
                        natural_frames_used_in_fit=0,field_grid_hw=[3,4],field_node_support_weight=field.get("field_node_support_weight"),
                        fit_diagnostics=fit.get("fit_diagnostics")))
            print("E40 fitted",dataset,name,flush=True)
        out=Path(args.root)/"eval"/dataset;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"fits.npz",**save,training_common_point_mask=common_train,variants=np.array(names),uv_vu=uv[sides])
        dump(out/"fit_info.json",dict(dataset=dataset,fit_rows=fit_rows,checker_keys=keys,common_train_points=int(common_train.sum()),
            requested_checker_points=len(common_train),curve="D=A/Z_mm+C; per-state/per-candidate A/C; b=0",
            field="full8-view2D3x4 joint curve+field; fields sampled at observed side XY; mean projected train field gauge",
            primary_train_support="Every candidate fitted on exactly the same all-candidate common physical checker points; pairwise evaluation never changes fit"))
        rows=[];coverage=[];photos=[]
        real_groups={g:sorted(f["key"] for f in source if f["set_type"]=="real" and f["group"]==g) for g in {f["group"] for f in source if f["set_type"]=="real"}}
        for r in records:
            key=str(r["key"]);kind=str(r["set_type"]);group=key.rsplit("/",1)[0]
            fold=keys.index(key)%5 if kind=="checker" else real_groups[group].index(key)%5
            z=r["corner_depth_mm"] if kind=="checker" else r["depth_mm"]
            centers=r["corner_xy"][:,center] if kind=="checker" else r["center_xy"]
            side=r["corner_xy"][:,sides] if kind=="checker" else r["side_xy"][:,sides]
            valid=(r["corner_valid"][:,sides]&r["corner_valid"][:,center,None]) if kind=="checker" else r["valid"][:,sides]
            eligible=np.all(valid,axis=1)&np.isfinite(z)[None]&(z[None]>0)
            observation_common=np.all(eligible,axis=0);values={};inverse=np.zeros((len(names),2,len(z)),bool)
            for vi,name in enumerate(names):
                packet=dict(center_xy=centers[vi],side_xy=side[vi],depth_mm=z,uv_vu=uv[sides],image_shape_hw=r["image_shape_hw"])
                for si,state in enumerate(("curve","field")):
                    values[vi,state]=geometry(packet,fits[name,fold,state]);inverse[vi,si]=values[vi,state]["inverse_valid"]
                    coverage.append(dict(dataset=dataset,key=key,set_type=kind,variant=name,state=state,requested_points=len(z),
                        input_eligible_points=int(eligible[vi].sum()),valid_inverse_points=int(np.sum(eligible[vi]&inverse[vi,si])),
                        inverse_failures=int(np.sum(eligible[vi]&~inverse[vi,si])),
                        center_transport_failures=int((~r["center_transport_valid"][vi]).sum()) if kind=="real" else 0,
                        center_corner_failures=int((~r["corner_valid"][vi,center]).sum()) if kind=="checker" else 0,
                        low_clip_fraction=float(r["image_statistics"][vi,0]),high_clip_fraction=float(r["image_statistics"][vi,1])))
            depth_common=observation_common&np.all(inverse,axis=(0,1))
            own_depth=eligible&np.all(inverse,axis=1)
            pair_obs=eligible&eligible[baseline][None]
            pair_depth=pair_obs&np.all(inverse,axis=1)&np.all(inverse[baseline],axis=0)[None]
            photo_eligible=eligible&np.all(r["photo_patch_valid"],axis=1)
            all_photo=np.all(photo_eligible,axis=0)
            for vi,name in enumerate(names):
                supports=[("all_candidates_common","",vi,observation_common,depth_common,all_photo),
                    ("own_support","",vi,eligible[vi],own_depth[vi],photo_eligible[vi])]
                if vi!=baseline:
                    shared_photo=photo_eligible[vi]&photo_eligible[baseline]
                    supports.extend([("pairwise_baseline_common",name,v,pair_obs[vi],pair_depth[vi],shared_photo) for v in (baseline,vi)])
                for support,comparison,v,obs,depth,photo_mask in supports:
                    for state in ("curve","field"):
                        fit=fits[names[v],fold,state]
                        rows.append(dict(dataset=dataset,key=key,set_type=kind,group=group,fold=fold,support=support,
                            comparison_candidate=comparison,variant=names[v],state=state,A=fit["A"],C=fit["C"],
                            n_requested=len(z),n_eligible=int(eligible[v].sum()),invalid_inverse=int(np.sum(eligible[v]&~values[v,state]["inverse_valid"])),
                            forward_all_eligible_rms_px=float(np.sqrt(np.mean(values[v,state]["residual_native_xy"][:,eligible[v]]**2))) if eligible[v].any() else None,
                            **score_geometry(values[v,state],z,obs,depth)))
                    photos.append(dict(dataset=dataset,key=key,set_type=kind,group=group,support=support,comparison_candidate=comparison,
                        variant=names[v],measurement="observed_track_patches_not_field_or_curve_prediction",
                        **score_photo(r["photo_reference_patches"][v],r["photo_side_patches"][v],photo_mask)))
            detail=out/"details"/group/(key.rsplit("/",1)[1]+".npz");detail.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(detail,variants=np.array(names),states=np.array(["curve","field"]),depth_mm=z,
                predicted_depth_mm=np.stack([[values[v,state]["predicted_depth_mm"] for state in ("curve","field")] for v in range(len(names))]),
                D_per_view=np.stack([[values[v,state]["D_per_view"] for state in ("curve","field")] for v in range(len(names))]),
                eligible=eligible,inverse_valid=inverse,all_observation_common_mask=observation_common,all_depth_common_mask=depth_common,
                pairwise_observation_mask=pair_obs,pairwise_depth_mask=pair_depth,uv_vu=uv[sides])
        paired=[];differences=[]
        for support in ("all_candidates_common","pairwise_baseline_common"):
            for kind in ("checker","real"):
                for name in names:
                    if name==spec["baseline"]:continue
                    comparison=name if support=="pairwise_baseline_common" else ""
                    for state in ("curve","field"):
                        selected=[r for r in rows if r["support"]==support and r["comparison_candidate"]==comparison and r["set_type"]==kind and r["state"]==state]
                        base={r["key"]:r for r in selected if r["variant"]==spec["baseline"]}
                        target={r["key"]:r for r in selected if r["variant"]==name}
                        for metric in ("mae_mm","forward_component_rms_px_per_step","transverse_rms_px_per_step","median_view_MAD_px_per_step"):
                            ds=[]
                            for key in sorted(set(base)&set(target)):
                                if base[key][metric] is None or target[key][metric] is None:continue
                                delta=target[key][metric]-base[key][metric];ds.append(delta)
                                differences.append(dict(dataset=dataset,key=key,set_type=kind,support=support,variant=name,state=state,metric=metric,
                                    candidate_minus_baseline=delta,baseline_value=base[key][metric],candidate_value=target[key][metric],
                                    common_depth_points=target[key]["n_depth_points"],common_observation_points=target[key]["n_observation_points"]))
                            delta=np.asarray(ds)
                            paired.append(dict(dataset=dataset,support=support,scope=support,set_type=kind,variant=name,state=state,radius=2,metric=metric,frames=len(delta),
                                mean_candidate_minus_baseline=float(np.mean(delta)) if len(delta) else None,
                                median_candidate_minus_baseline=float(np.median(delta)) if len(delta) else None,wins=int(np.sum(delta<0)),ties=int(np.sum(delta==0)),
                                nominal_frame_Wilcoxon_p=float(wilcoxon(delta).pvalue) if len(delta) and np.any(delta) else (1. if len(delta) else None)))
        write_csv(out/"per_frame.csv",rows);write_csv(out/"coverage.csv",coverage);write_csv(out/"photo_diagnostics.csv",photos)
        write_csv(out/"paired_frame_differences.csv",differences)
        primary_paired=[dict(r,n=r["frames"],mean_minus_current=r["mean_candidate_minus_baseline"],p=r["nominal_frame_Wilcoxon_p"]) for r in paired if r["metric"]=="mae_mm"]
        dump(out/"summary.json",dict(dataset=dataset,candidate_names=names,baseline=spec["baseline"],results=summarize_rows(rows),paired=primary_paired,paired_all_metrics=paired,
            requested_checker_frames=len(keys),requested_real_frames=len(records)-len(keys),training_common_checker_points=int(common_train.sum()),
            geometry_units="component_rms_px alias is nativepx; forward_component_rms_px_per_step is explicit angular-normalized. transverse_rms_px andview_MAD_px aliases arepx/step; transverse/D-MAD do not need referenceZ",
            depth_support="positive finite source SL Z and all8 observed tracks/corners; each shared depth domain additionally requires both states of all compared candidates to have a finite positive inverse; inverse failures retained in coverage",
            photo_scope="Separate observed-track5x5 encoded patch diagnostic with per-patch unconstrained affine gain/bias and NCC; independent of field/curve state, never counted twice as field gain",
            protocol="Same E38 frame roster/indexmod5. Only training checker points fit each candidate A/C andfull2D3x4field. No real point enters fit; real group sorted indexmod5 chooses one checkerfold model. All-candidate common training mask retained for pairwise evaluation too.",
            statistical_scope="Unadjusted exploratory frame-paired Wilcoxon; points/patches are not independent experimental replicates",production_or_original_writes=False))
        print("E40 evaluated",dataset,"records",len(records),"rows",len(rows),flush=True)


def intrinsic(args,specs):
    """Reuse E39's strictly source-bound train-only radial2 K/rigidT routine."""
    import scripts.calibration_validation.common.flatfield_intrinsic_refit_e39 as old
    out=Path(args.root)/"eval/intrinsic"
    summaries=[];validation=[];results=[]
    for dataset,spec in specs.items():
        names=[c["name"] for c in spec["candidates"]]
        result=old.run_dataset(dataset,variants=names,out=out,root=args.root)
        if result.get("status") not in ("complete","partial"):raise ValueError("E40 K/T requires complete observation packages")
        result["observer_domains"]="E40 main: same encoded uint8 cornerSubPix and sceneLK; stored_public is historicalMAT observer diagnostic, not the current-ideal baseline"
        result["primary_scope"]="E40 candidates from explicitmanifest plus historical stored_public diagnostic. Common center support intersection; same E38 train/test source roster, radial2K and rigidT train-only. IndependentSL130/142."
        result["baseline"]=spec["baseline"];dump(out/dataset/"summary.json",result);summaries.append(result)
        models=load(out/dataset/"models.json");rows=load(out/dataset/"per_frame.json")
        mae_error=0.;mask_error=0;checked=0
        for row in rows:
            if row.get("calibration_condition")!="trainfold_refit" or row.get("z_mae_mm") is None:continue
            point=out/dataset/row["protocol"]/row["variant"]/f"fold{row['fold']}"/(row["key"].replace("/","__")+".npz")
            with np.load(point,allow_pickle=False) as src:
                mask=src["valid_mask"]
                value=float(np.mean(abs(src["pnp_xyz_lf_mm"][mask,2]-src["sl_xyz_lf_mm"][mask,2])))
                mae_error=max(mae_error,abs(value-row["z_mae_mm"]));mask_error=max(mask_error,abs(int(mask.sum())-row["points"]))
            checked+=1
        overlaps=sum(bool(set(m["train_intrinsic_keys"])&set(m["test_keys"]) or set(m["train_T_keys"])&set(m["test_keys"])) for m in models)
        validation.append(dict(dataset=dataset,trainfold_KT_models=len(models),recomputed_point_packets=checked,
            maximum_Z_MAE_recalculation_difference_mm=mae_error,maximum_point_mask_count_difference=int(mask_error),train_test_overlaps=overlaps,
            physical_source_center_identity_max_px=result["source_identity"]["source_center_XY0_plus1_vs_existing_reference_max_abs_norm_px"]))
        for r in result["results"]:
            fits=[m for m in models if m["protocol"]==r["protocol"] and m["variant"]==r["variant"]]
            extra={}
            if r["calibration_condition"]=="trainfold_refit":
                extra=dict(fx_fold_mean_px=float(np.mean([m["K"][0][0] for m in fits])),fx_fold_std_px=float(np.std([m["K"][0][0] for m in fits])),
                    fy_fold_mean_px=float(np.mean([m["K"][1][1] for m in fits])),tz_fold_mean_mm=float(np.mean([m["t_mm"][2] for m in fits])))
            results.append(dict(dataset=dataset,baseline=spec["baseline"],**r,**extra))
    write_csv(out/"all_results.csv",results)
    passed=all(r["maximum_Z_MAE_recalculation_difference_mm"]==0 and r["maximum_point_mask_count_difference"]==0 and r["train_test_overlaps"]==0
        and r["physical_source_center_identity_max_px"]==0 for r in validation)
    dump(out/"validation.json",dict(status="passed" if passed else "failed",datasets=validation,
        total_trainfold_KT_models=sum(r["trainfold_KT_models"] for r in validation),total_recomputed_point_packets=sum(r["recomputed_point_packets"] for r in validation),
        observer_domain="E40 encoded uint8 cornerSubPix; stored_public separate historicalMAT diagnostic",production_or_original_writes=False))
    dump(out/"study_summary.json",dict(datasets=[s["dataset"] for s in summaries],summaries=summaries,
        status="complete" if all(s["status"]=="complete" for s in summaries) else "partial",validation=validation,
        source_scope="E39 frozen nativeSL identities and142/130 source roster reused; no source/production writes"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["inspect","anchors","extract","evaluate","intrinsic"],required=True)
    p.add_argument("--candidate-manifest",type=Path,required=True)
    p.add_argument("--datasets",nargs="+",default=list(DATASETS))
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--limit",type=int)
    p.add_argument("--keys",nargs="+")
    p.add_argument("--set-types",nargs="+",choices=["checker","real"])
    p.add_argument("--recompute",action="store_true")
    args=p.parse_args();cv2.setNumThreads(4);threadpool_limits(limits=1)
    specs=candidate_specs(args.candidate_manifest,args.datasets)
    if args.phase=="inspect":inspect(args,specs)
    elif args.phase=="anchors":anchors(args,specs)
    elif args.phase=="extract":extract(args,specs)
    elif args.phase=="evaluate":evaluate(args,specs)
    else:intrinsic(args,specs)


if __name__=="__main__":main()
