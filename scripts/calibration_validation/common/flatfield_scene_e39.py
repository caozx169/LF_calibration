"""E39: source-bound RAW lattice/flat-field factorial with fixed point identities.

Read-only source assets. Re-decode raw pixels before every comparison. White
percentile uses all81 original angular pages. Scene feature identities/depths
come from E38 source packets; lattice transports centers, radiometric policies
share those same centers. Checker identities use archived per-file corners.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile

REPO = Path(__file__).resolve().parents[3]
from configs.contracts import load_config, raw_asset_paths
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps
from algorithms.preprocess.no_scan_preprocess import (_fill_nan_stack, _load_bad_mask_views)
from scripts.calibration_validation.common.texture_sl_corner_bridge import fit_global_curve, fit_corner_calibration, sample_field
from threadpoolctl import threadpool_limits

ROOT = RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39'
E38 = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
UV = np.array([(v,0) for v in range(-4,0)]+[(0,u) for u in range(-4,0)]+[(0,0)]+
              [(0,u) for u in range(1,5)]+[(v,0) for v in range(1,5)], np.float32)
CENTER = 8
SIDES = np.flatnonzero(np.any(UV != 0, axis=1))
PAGES = ((UV[:,0]+4)*9+UV[:,1]+4).astype(int)
VARIANTS = [(l,p) for l in ["ideal","local","smooth"] for p in ["none","current","full"]]
VARIANTS += [("ideal",p) for p in ["floor08_all","bias_current","cap2_all"]]
NAMES = [l+"__"+p for l,p in VARIANTS]
SCENE_ROOT = ROOT/"scene"


def fast_robust_linear(design,target,scale=.3,max_irls=15):
    """Same componentwise soft-L1 IRLS, small Gram SVD instead of long LSMR.

    Field/curve gauge is still fixed by the original bridge after fitting.
    Actual source regression is recorded in solver_speed_anchor.json.
    """
    design=design.tocsr();weights=np.ones(len(target));previous=None
    for iteration in range(max_irls):
        weighted=design.multiply(weights[:,None]).tocsr()
        gram=(weighted.T@weighted).toarray()
        theta=np.linalg.lstsq(gram,weighted.T@(target*weights),rcond=1e-13)[0]
        residual=design@theta-target
        updated=(1+(residual/scale)**2)**(-.25)
        if previous is not None and np.max(abs(design@(theta-previous)))<1e-8:break
        weights,previous=updated,theta
    return theta,dict(irls_iterations=iteration+1,solver="small Gram SVD; rcond1e-13",
                      rms_component_px=float(np.sqrt(np.mean(residual**2))),
                      mae_component_px=float(np.mean(abs(residual))))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    def clean(v):
        if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [clean(x) for x in v]
        if isinstance(v, np.ndarray): return clean(v.tolist())
        if isinstance(v, np.generic): return clean(v.item())
        if isinstance(v, float) and not np.isfinite(v): return None
        return v
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2),encoding="utf-8")


def write_csv(path, rows):
    if not rows: raise ValueError("Refuse empty E39 result")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def remap(raw, mx, my):
    return np.stack([cv2.remap(raw,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                     for x,y in zip(mx,my)]).astype(np.float32)


def sample(image, xy):
    p=np.asarray(xy,np.float32)
    return cv2.remap(image,p[:,0,None],p[:,1,None],cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[:,0]


def lk(source, target, xy, limit=.35):
    xy=np.asarray(xy,np.float32)
    if not len(xy): return xy.copy(),np.zeros(0,bool),np.zeros(0)
    options=dict(winSize=(21,21),maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.001))
    p,s,_=cv2.calcOpticalFlowPyrLK(source,target,xy[:,None].copy(),None,**options)
    if p is None: return xy.copy(),np.zeros(len(xy),bool),np.full(len(xy),np.inf)
    back,t,_=cv2.calcOpticalFlowPyrLK(target,source,p,None,**options)
    q=p[:,0];error=np.linalg.norm(back[:,0]-xy,axis=1)
    h,w=source.shape
    valid=s[:,0].astype(bool)&t[:,0].astype(bool)&np.isfinite(q).all(1)&(error<=limit)
    valid&=(q[:,0]>16)&(q[:,0]<w-17)&(q[:,1]>16)&(q[:,1]<h-17)
    return q,valid,error


def refine(image, xy):
    xy=np.asarray(xy,np.float32)
    h,w=image.shape
    inside=np.isfinite(xy).all(1)&(xy[:,0]>=6)&(xy[:,0]<w-6)&(xy[:,1]>=6)&(xy[:,1]<h-6)
    result=xy.copy()
    if inside.any():
        q=cv2.cornerSubPix(image,xy[inside,None].copy(),(5,5),(-1,-1),
                          (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.001))[:,0]
        result[inside]=q
    valid=inside&np.isfinite(result).all(1)&(np.linalg.norm(result-xy,axis=1)<4.)
    return result,valid


def encode(views, scale):
    return np.rint(np.clip(views/float(scale),0,1)*255).astype(np.uint8)


class Decoder:
    def __init__(self,dataset,lattices):
        self.dataset=dataset;self.config=load_config("configs.dataset_"+dataset)
        self.cfg=self.config["preprocess"];assets=raw_asset_paths(self.config)
        self.ideal=np.load(assets["mla_centers_ideal"])
        self.slope=tifffile.imread(assets["slope_map"]).astype(np.float32)
        self.bias=tifffile.imread(assets["bias_map"]).astype(np.float32)
        fullmask=tifffile.imread(assets["full_img_mask"])>0
        hw=(min(self.cfg["crop_h"],self.ideal.shape[0]),min(self.cfg["crop_w"],self.ideal.shape[1]))
        self.hw=hw;self.maps={};self.whites={};self.biases={};self.scales={};self.centers={};self.gain_p99={}
        self.bad=_load_bad_mask_views(fullmask,self.ideal,PAGES.tolist(),9,
                                     self.cfg["flip_h"],self.cfg["flip_w"],*hw)
        for lattice in lattices:
            if lattice=="ideal": c=self.ideal
            elif lattice=="local":
                c=np.load(assets["mla_centers_ideal"].parent/"mla_centers_local.npy")
                if c.shape!=self.ideal.shape: raise ValueError("Local identity grid differs")
                c=np.where(np.isfinite(c).all(-1)[...,None],c,self.ideal)
            elif lattice=="smooth":
                source="20251222" if dataset=="20251031" else dataset
                path=ROOT/"lattice"/(source+"_mla_centers_smooth_local_circle11.npy")
                if not path.is_file(): raise FileNotFoundError(path)
                c=np.load(path)
                if c.shape!=self.ideal.shape: raise ValueError("Smooth grid identity differs")
            elif lattice=="phase":
                source="20251222" if dataset=="20251031" else dataset
                c=np.load(ROOT/"lattice"/(source+"_mla_centers_phase_corrected_local.npy"))
                if c.shape!=self.ideal.shape:raise ValueError("Phase candidate identity differs")
            else: raise ValueError(lattice)
            mx,my=build_lattice_sampling_maps(c,UV[:,0],UV[:,1],self.cfg["flip_h"],self.cfg["flip_w"])
            mx,my=mx[:,:hw[0],:hw[1]],my[:,:hw[0],:hw[1]]
            self.maps[lattice]=(mx,my);self.centers[lattice]=c
            # Exact production normalization is pooled over81 pages, even for17 extraction.
            uv81=np.stack(np.unravel_index(np.arange(81),(9,9)),-1)-4
            ax,ay=build_lattice_sampling_maps(c,uv81[:,0],uv81[:,1],self.cfg["flip_h"],self.cfg["flip_w"])
            white81=remap(self.slope,ax[:,:hw[0],:hw[1]],ay[:,:hw[0],:hw[1]])
            good=white81[np.isfinite(white81)&(white81>0)]
            scale=float(np.percentile(good,self.cfg["white_percentile"]))
            self.scales[lattice]=scale
            self.whites[lattice]=np.clip(white81[PAGES]/(scale+1e-6),0,1)
            self.biases[lattice]=remap(self.bias,mx,my)
            del ax,ay,white81,good
            print("decoder",dataset,lattice,"white_scale",scale,flush=True)

    def process(self,raw,lattice,policy,base=None):
        base=remap(raw,*self.maps[lattice]) if base is None else base
        white=self.whites[lattice]
        scope=np.linalg.norm(UV,axis=1)<=3.5
        if policy=="none": denominator=np.ones_like(white)
        elif policy in ["current","bias_current"]:
            denominator=np.ones_like(white)
            denominator[scope]=np.maximum(white[scope],.8*white[CENTER:CENTER+1])
        elif policy=="full": denominator=white.copy()
        elif policy=="floor08_all": denominator=np.maximum(white,.8*white[CENTER:CENTER+1])
        elif policy=="cap2_all": denominator=np.maximum(white,.5)
        elif policy=="raw_first":denominator=white.copy()
        else: raise ValueError(policy)
        denominator=np.maximum(denominator,1e-6)
        if (lattice,policy) not in self.gain_p99:
            if policy=="raw_first":
                unit_gain=remap(self.scales[lattice]/np.maximum(self.slope,1e-6),*self.maps[lattice])
                self.gain_p99[(lattice,policy)]=float(np.percentile(unit_gain,99))
            else:self.gain_p99[(lattice,policy)]=float(np.percentile(1/denominator,99))
        signal=base-self.biases[lattice] if policy=="bias_current" else base
        result=signal/denominator
        if policy=="raw_first":
            corrected=raw*self.scales[lattice]/np.maximum(self.slope,1e-6)
            result=remap(corrected,*self.maps[lattice])
        result[self.bad]=np.nan
        result=_fill_nan_stack(result,self.cfg["nan_fill_iterations"])
        return result,base,denominator


def observation_path(dataset, key):
    group,stem=key.split("/")
    return SCENE_ROOT/dataset/group/(stem+"_observations.npz")


OBSERVATION_VARIANT_FIELDS = ["center_xy", "side_xy", "valid", "photo_pairs",
                              "image_statistics", "corner_xy", "corner_valid"]


def repair_variant_order(args):
    """Repair derived v1 main packets; raw and production assets stay read-only.

    Extraction iterated lattice first, whereas the original labels put the
    three extra ideal policies last. Annex labels already matched iteration.
    """
    import hashlib
    for dataset in args.datasets:
        audit=[]
        for path in packets_for(dataset):
            with np.load(path,allow_pickle=False) as src:
                packet={k:src[k] for k in src.files}
            if int(packet.get("variant_order_version",0))>=2:continue
            labels=list(packet["variants"].astype(str))
            actual=[l+"__"+p for l in args.lattices for ll,p in VARIANTS
                    if ll==l and l+"__"+p in labels]
            if set(actual)!=set(labels) or len(actual)!=len(labels):
                raise ValueError("Cannot identify v1 derived array order")
            order=np.array([actual.index(name) for name in labels])
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            for field in OBSERVATION_VARIANT_FIELDS:packet[field]=packet[field][order]
            packet["variant_order_version"]=np.array(2)
            temporary=path.with_suffix(".order_repaired.npz")
            np.savez_compressed(temporary,**packet)
            temporary.replace(path)
            audit.append(dict(key=str(packet["key"]),previous_sha256=before,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              actual_v1_order=actual,published_order=labels))
        if audit:
            out=SCENE_ROOT/dataset
            obsolete=out/"superseded_variant_order_v1"
            obsolete.mkdir(exist_ok=True)
            for name in ["summary.json","summary_lsmr.json","per_frame.csv","coverage.csv","fits.npz"]:
                path=out/name
                if path.exists():path.replace(obsolete/name)
            dump(out/"variant_order_repair.json",dict(dataset=dataset,repaired_packets=audit,
                 reason="v1 saved array iteration differed from labels after first3 variants; comparisons superseded"))
        print("variant-order repaired",dataset,len(audit),flush=True)


def repair_annex_gain(args):
    """Fix only derived gain metadata; candidate images/coordinates are unchanged."""
    audit=load(ROOT/"white/raw_first_effective_gain_audit.json")
    gains={r["dataset"]:r["actual_raw_first_effective_p99"] for r in audit["datasets"]}
    rows=[]
    for dataset in args.datasets:
        for path in packets_for(dataset):
            with np.load(path,allow_pickle=False) as src:packet={k:src[k] for k in src.files}
            names=list(packet["variants"].astype(str))
            if "ideal__raw_first" not in names:raise ValueError("Expected annex raw-first branch")
            vi=names.index("ideal__raw_first")
            previous=float(packet["image_statistics"][vi,2])
            packet.setdefault("raw_first_old_full_gain_surrogate",np.array(previous))
            packet["image_statistics"][vi,2]=gains[dataset]
            packet["raw_first_gain_metadata_version"]=np.array(2)
            temporary=path.with_suffix(".gain_repaired.npz")
            np.savez_compressed(temporary,**packet);temporary.replace(path)
            rows.append(dict(dataset=dataset,key=str(packet["key"]),previous=previous,effective_unit_raw_gain_p99=gains[dataset]))
    dump(ROOT/"scene_annex/raw_first_gain_metadata_repair.json",dict(rows=rows,
         definition="P99 R(S/max(a,1e-6)) before bad-mask filling; unit uniform RAW input effective gain, not texture-dependent gain",
         image_outputs_unchanged=True))
    print("annex gain metadata corrected",len(rows),flush=True)


def extract(args):
    source=load(ROOT/"sources/manifest.json")
    old=load(E38/"inputs/manifest.json")
    oldframes={(f["dataset"],f["key"]):f for f in old["frames"]}
    for dataset in args.datasets:
        started=time.time()
        with np.load(E38/"inputs"/dataset/"corner_packet.npz",allow_pickle=False) as p:
            corners={k:p[k] for k in p.files}
        keys=list(corners["frame_keys"].astype(str));key_id={k:i for i,k in enumerate(keys)}
        frames=[f for f in source["frames"] if f["dataset"]==dataset and
                (f["set_type"]=="real" or f["key"] in key_id)]
        if args.keys: frames=[f for f in frames if f["key"] in args.keys]
        if args.annex:
            selected=set()
            for group in sorted({f["group"] for f in frames if f["set_type"]=="real"}):
                pool=[f for f in frames if f["group"]==group]
                selected.update(pool[i]["key"] for i in np.unique(np.linspace(0,len(pool)-1,min(12,len(pool))).round().astype(int)))
            frames=[f for f in frames if f["set_type"]=="checker" or f["key"] in selected]
        if args.limit: frames=frames[:args.limit]
        decoder=Decoder(dataset,args.lattices)
        names=[n for (l,p),n in zip(VARIANTS,NAMES) if l in args.lattices]
        active=[(l,p) for l,p in VARIANTS if l in args.lattices]
        summary=[]
        for count,frame in enumerate(frames):
            path=observation_path(dataset,frame["key"])
            if path.is_file() and not args.recompute:
                with np.load(path) as saved:
                    if list(saved["variants"].astype(str))!=names: raise ValueError("Existing variant protocol differs")
                    if "production_replay_mae_dn" in saved.files:
                        summary.append(dict(dataset=dataset,key=frame["key"],raw_path=str(saved["source_raw_path"]),
                            output_scale=float(saved["output_scale"]),production_replay_mae_dn=float(saved["production_replay_mae_dn"]),
                            production_replay_max_dn=float(saved["production_replay_max_dn"])))
                continue
            raw=cv2.imread(frame["source_raw_path"],cv2.IMREAD_GRAYSCALE)
            if raw is None: raise ValueError("RAW unreadable")
            raw=raw.astype(np.float32)
            reference=oldframes[(dataset,frame["key"])]
            with tifffile.TiffFile(resolve_runtime_path(reference["views_path"])) as tif:
                public_center=tif.pages[40].asarray()
                public9=np.stack([tif.pages[int(p)].asarray() for p in reference["chosen_raw_pages_zero"]])
            if frame["set_type"]=="real":
                track=E38/"tracker/packets"/dataset/frame["key"].split("/")[0]/(frame["stem"]+".npz")
                with np.load(track,allow_pickle=False) as p:
                    points=p["center_xy"].copy();depth=p["depth_mm"].copy()
                corner_ids=np.zeros(0,int);corner_z=np.zeros(0)
            else:
                rows=corners["corner_frame_index"]==key_id[frame["key"]]
                points=np.zeros((0,2),np.float32);depth=np.zeros(0)
                corner_ids=corners["corner_index"][rows]
                corner_z=corners["depth_mm"][rows]
                source_corner=corners["side_xy"][:,rows].astype(np.float32)
            # Encoding held fixed within each input. One archived0524 checker uses320.
            scale=320. if dataset=="20260524" and frame["set_type"]=="checker" else decoder.cfg["output_scale"]
            per_lattice={};item={"dataset":dataset,"key":frame["key"],"raw_path":frame["source_raw_path"],"output_scale":scale}
            center_all=[];side_all=[];valid_all=[];float_photo=[];stats=[]
            cxy_all=[];cok_all=[]
            for lattice in args.lattices:
                current,base,_=decoder.process(raw,lattice,"current")
                current_u8=encode(current,scale)
                if lattice=="ideal":
                    core=np.array([int(np.flatnonzero(np.all(UV==uv,axis=1))[0]) for uv in reference["uv_offsets_vu"]])
                    delta=current_u8[core].astype(float)-public9
                    item["production_replay_mae_dn"]=float(np.mean(abs(delta)))
                    item["production_replay_max_dn"]=float(np.max(abs(delta)))
                    moved=points.copy();transport=np.ones(len(points),bool)
                else:
                    moved,transport,_=lk(public_center,current_u8[CENTER],points)
                per_lattice[lattice]=(moved,transport)
                for policy in [p for l,p in active if l==lattice]:
                    if policy=="current": images=current
                    else: images,_,_=decoder.process(raw,lattice,policy,base)
                    encoded=encode(images,scale)
                    side=[];oks=[];photos=[]
                    for vi in range(len(UV)):
                        if vi==CENTER:
                            q=moved.copy();valid=transport.copy()
                        else:
                            q,valid,_=lk(encoded[CENTER],encoded[vi],moved)
                            valid&=transport
                        side.append(q);oks.append(valid)
                        if len(q):
                            ref=sample(images[CENTER],moved)/scale
                            target=sample(images[vi],q)/scale
                            photos.append(np.stack([ref,target],-1))
                        else: photos.append(np.zeros((0,2),np.float32))
                    center_all.append(moved);side_all.append(side);valid_all.append(oks);float_photo.append(photos)
                    radii=np.max(abs(UV),axis=1)
                    stats.append([float(np.mean(images<0)),float(np.mean(images>scale)),
                                  decoder.gain_p99[(lattice,policy)],
                                  float(np.mean(np.asarray(oks)[radii<=2])) if len(points) else 0.])
                    if frame["set_type"]=="checker":
                        cxy=[];cok=[]
                        for vi,uv in enumerate(UV):
                            which=np.flatnonzero(np.all(corners["uv_vu"]==uv,axis=1))
                            if len(which): initial=source_corner[int(which[0])]
                            else:
                                short=uv/max(abs(uv))*2
                                anchor=int(np.flatnonzero(np.all(corners["uv_vu"]==short,axis=1))[0])
                                initial=source_corner[4]+(source_corner[anchor]-source_corner[4])*(max(abs(uv))/2)
                            # Annex explicitly tests the stored8bit observer domain.
                            q,ok=refine(encoded[vi].astype(np.float32)/255 if args.annex else images[vi]/scale,initial)
                            cxy.append(q);cok.append(ok)
                        cxy_all.append(cxy);cok_all.append(cok)
                    else:
                        cxy_all.append(np.zeros((17,0,2),np.float32));cok_all.append(np.zeros((17,0),bool))
                del current,current_u8
            path.parent.mkdir(parents=True,exist_ok=True)
            actual_names=[l+"__"+p for l in args.lattices for ll,p in active if ll==l]
            order=np.array([actual_names.index(name) for name in names])
            np.savez_compressed(path,dataset=np.array(dataset),key=np.array(frame["key"]),
                set_type=np.array(frame["set_type"]),variants=np.array(names),uv_vu=UV,
                center_xy=np.array(center_all,np.float32)[order],side_xy=np.array(side_all,np.float32)[order],
                valid=np.array(valid_all)[order],depth_mm=depth,image_shape_hw=np.array(decoder.hw),
                photo_pairs=np.array(float_photo,np.float32)[order],image_statistics=np.array(stats)[order],
                corner_xy=np.array(cxy_all,np.float32)[order],corner_valid=np.array(cok_all)[order],
                variant_order_version=np.array(2),
                corner_index=corner_ids,corner_depth_mm=corner_z,
                source_raw_path=np.array(frame["source_raw_path"]),output_scale=np.array(scale),
                production_replay_mae_dn=np.array(item["production_replay_mae_dn"]),
                production_replay_max_dn=np.array(item["production_replay_max_dn"]))
            summary.append(item)
            dump(SCENE_ROOT/dataset/"extraction_progress.json",dict(done=count+1,requested=len(frames),last=item,elapsed_s=time.time()-started))
            print("extracted",dataset,frame["key"],count+1,"/",len(frames),"seconds",round(time.time()-started,1),flush=True)
        dump(SCENE_ROOT/dataset/"extraction_summary.json",dict(dataset=dataset,frames=summary,variants=names,
             operation="RAW re-extraction only; archived physical-point depth identity fixed; no raw or production writes"))
        del decoder;gc.collect()


def packets_for(dataset):
    return [p for p in sorted((SCENE_ROOT/dataset).glob("*/*_observations.npz"))]


def evaluate(args):
    from scipy.stats import wilcoxon
    import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge
    bridge._robust_linear=fast_robust_linear
    threadpool_limits(limits=1)
    for dataset in args.datasets:
        paths=packets_for(dataset)
        if not paths: raise ValueError("No actual observations")
        records=[];corner_records=[]
        for p in paths:
            with np.load(p,allow_pickle=False) as src: records.append({k:src[k] for k in src.files})
        if not args.annex and any(int(r.get("variant_order_version",0))<2 for r in records):
            raise ValueError("Main E39 packets require corrected variant_order_version=2")
        checker=[r for r in records if str(r["set_type"])=="checker"]
        names=list(records[0]["variants"].astype(str));uv=UV[SIDES]
        keys=[str(r["key"]) for r in checker]
        old=np.load(E38/"inputs"/dataset/"corner_packet.npz",allow_pickle=False)
        original_keys=list(old["frame_keys"].astype(str))
        if set(keys)!=set(original_keys): raise ValueError("Complete checker roster required for formal evaluation")
        source_frames=load(ROOT/"sources/manifest.json")["frames"]
        expected={f["key"] for f in source_frames if f["dataset"]==dataset and
                  (f["set_type"]=="real" or f["key"] in original_keys)}
        if args.annex:
            selected=set()
            for group in sorted({f["group"] for f in source_frames if f["dataset"]==dataset and f["set_type"]=="real"}):
                pool=[f for f in source_frames if f["dataset"]==dataset and f["group"]==group]
                selected.update(pool[i]["key"] for i in np.unique(np.linspace(0,len(pool)-1,min(12,len(pool))).round().astype(int)))
            expected=set(original_keys)|selected
        if {str(r["key"]) for r in records}!=expected:
            raise ValueError("Complete source-bound checker/scene roster required, not a partial extraction")
        per_method={};common_checker=[]
        for vi,name in enumerate(names):
            centers=[];sides=[];valid=[];zs=[];ids=[]
            for r in checker:
                centers.append(r["corner_xy"][vi,CENTER]);sides.append(r["corner_xy"][vi,SIDES])
                valid.append(r["corner_valid"][vi,SIDES]&r["corner_valid"][vi,CENTER][None])
                zs.append(r["corner_depth_mm"]);ids.extend([original_keys.index(str(r["key"]))]*len(zs[-1]))
            packet=dict(center_xy=np.concatenate(centers),side_xy=np.concatenate(sides,axis=1),
                        valid=np.concatenate(valid,axis=1),depth_mm=np.concatenate(zs),uv_vu=uv,
                        image_shape_hw=records[0]["image_shape_hw"],corner_frame_index=np.array(ids))
            per_method[name]=packet
        joint_checker=np.logical_and.reduce([np.all(p["valid"],axis=0) for p in per_method.values()])
        joint_checker&=np.isfinite(next(iter(per_method.values()))["depth_mm"])&(next(iter(per_method.values()))["depth_mm"]>0)
        frame_fold={key:i%5 for i,key in enumerate(original_keys)}
        fits={};fit_rows=[]
        for name,packet in per_method.items():
            for fold in range(5):
                train=np.array([i%5!=fold for i in packet["corner_frame_index"]])&joint_checker
                if train.sum()<100: raise ValueError("Insufficient joint train corners")
                raw=fit_global_curve(packet,train)
                field=fit_corner_calibration(packet,train,field_mode="vector")
                fits[(name,fold,"curve")]=dict(raw,field=np.zeros_like(field["field"]))
                fits[(name,fold,"field")]=field
                fit_rows.append(dict(variant=name,fold=fold,train_corners=int(train.sum()),
                                     curve_A=raw["A"],curve_C=raw["C"],field_A=field["A"],field_C=field["C"]))
            print("fitted",dataset,name,flush=True)
        save_values={}
        for (name,fold,state),fit in fits.items():
            prefix=name+"__fold"+str(fold)+"__"+state
            save_values[prefix+"__field"]=fit["field"]
            save_values[prefix+"__A"]=np.array(fit["A"])
            save_values[prefix+"__C"]=np.array(fit["C"])
        np.savez_compressed(SCENE_ROOT/dataset/"fits.npz",**save_values)
        rows=[];coverage=[];details={}
        for r in records:
            key=str(r["key"]);kind=str(r["set_type"])
            fold=frame_fold[key] if kind=="checker" else sorted(
                f["key"] for f in source_frames if f["dataset"]==dataset and f["set_type"]=="real" and f["group"]==key.split("/")[0]).index(key)%5
            z=r["corner_depth_mm"] if kind=="checker" else r["depth_mm"]
            cxy=r["corner_xy"][:,CENTER] if kind=="checker" else r["center_xy"]
            side=r["corner_xy"][:,SIDES] if kind=="checker" else r["side_xy"][:,SIDES]
            ok=r["corner_valid"][:,SIDES]&r["corner_valid"][:,CENTER,None] if kind=="checker" else r["valid"][:,SIDES]
            for radius in [1,2,3,4]:
                select=np.max(abs(uv),axis=1)<=radius
                eligible=np.all(ok[:,select],axis=1)&np.isfinite(z)[None]&(z[None]>0)
                common=np.all(eligible,axis=0)
                predictions={};residuals={};disps={}
                for vi,name in enumerate(names):
                    for state in ["curve","field"]:
                        fit=fits[(name,fold,state)]
                        corr=side[vi]-cxy[vi,None]-sample_field(fit["field"],side[vi],r["image_shape_hw"])
                        uvxy=uv[:,::-1]
                        d=np.sum(corr*uvxy[:,None],axis=-1)/np.sum(uvxy**2,axis=-1)[:,None]
                        mean=np.mean(d[select],axis=0)
                        with np.errstate(divide="ignore",invalid="ignore"): pred=fit["A"]/(mean-fit["C"])
                        common&=np.isfinite(pred)&(pred>0)
                        predictions[(vi,state)]=pred
                        residuals[(vi,state)]=corr[select]-(fit["A"]/z+fit["C"])[None,:,None]*uvxy[select,None]
                        disps[(vi,state)]=d[select]
                for vi,name in enumerate(names):
                    coverage.append(dict(dataset=dataset,key=key,set_type=kind,variant=name,radius=radius,
                        requested_points=len(z),eligible_points=int(eligible[vi].sum()),common_points=int(common.sum()),
                        clipped_fraction=float(r["image_statistics"][vi,1])))
                    for state in ["curve","field"]:
                        pred=predictions[(vi,state)];delta=pred[common]-z[common]
                        resid=residuals[(vi,state)][:,common];dd=disps[(vi,state)][:,common]
                        invalid=eligible[vi]&(~np.isfinite(pred)|(pred<=0))
                        unit=uv[select,::-1]/np.linalg.norm(uv[select],axis=1)[:,None]
                        cross=np.stack([-unit[:,1],unit[:,0]],-1)
                        photo_raw=photo_affine=None
                        if kind=="real" and common.any():
                            vals=r["photo_pairs"][vi,SIDES][select][:,common]
                            photo_raw=float(np.mean(abs(vals[...,1]-vals[...,0])))
                            vv=[]
                            for view in vals:
                                design=np.c_[view[:,1],np.ones(len(view))]
                                theta=np.linalg.lstsq(design,view[:,0],rcond=None)[0]
                                vv.append(np.mean(abs(design@theta-view[:,0])))
                            photo_affine=float(np.mean(vv))
                        rows.append(dict(dataset=dataset,key=key,set_type=kind,fold=fold,variant=name,state=state,radius=radius,
                            n_requested=len(z),n_eligible=int(eligible[vi].sum()),n_common=int(common.sum()),invalid_inverse=int(invalid.sum()),
                            mae_mm=float(np.mean(abs(delta))) if len(delta) else None,
                            bias_mm=float(np.mean(delta)) if len(delta) else None,
                            component_rms_px=float(np.sqrt(np.mean(resid**2))) if len(delta) else None,
                            transverse_rms_px=float(np.sqrt(np.mean(np.sum(resid*cross[:,None],-1)**2))) if len(delta) else None,
                            view_MAD_px=float(np.median(abs(dd-np.median(dd,axis=0)))) if len(delta) else None,
                            forward_all_eligible_rms_px=float(np.sqrt(np.mean(residuals[(vi,state)][:,eligible[vi]]**2))) if eligible[vi].any() else None,
                            photo_raw_l1=photo_raw,photo_affine_l1=photo_affine))
            print("evaluated",dataset,key,flush=True)
        results=[];paired=[]
        for kind in ["checker","real"]:
            for radius in [1,2,3,4]:
                for state in ["curve","field"]:
                    for name in names:
                        rr=[r for r in rows if r["set_type"]==kind and r["radius"]==radius and r["state"]==state and r["variant"]==name]
                        scored=[r for r in rr if r["mae_mm"] is not None]
                        results.append(dict(dataset=dataset,set_type=kind,radius=radius,state=state,variant=name,
                            frames=len(rr),scored_frames=len(scored),zero_common_frames=[r["key"] for r in rr if not r["n_common"]],
                            common_points=sum(r["n_common"] for r in rr),eligible_points=sum(r["n_eligible"] for r in rr),
                            requested_points=sum(r["n_requested"] for r in rr),invalid_inverse=sum(r["invalid_inverse"] for r in rr),
                            **{key:(float(np.mean([r[key] for r in scored if r[key] is not None])) if any(r[key] is not None for r in scored) else None)
                               for key in ["mae_mm","bias_mm","component_rms_px","transverse_rms_px","view_MAD_px","forward_all_eligible_rms_px","photo_raw_l1","photo_affine_l1"]}))
                        base=[r for r in rows if r["set_type"]==kind and r["radius"]==radius and r["state"]==state and r["variant"]=="ideal__current"]
                        lookup={r["key"]:r["mae_mm"] for r in base}
                        d=np.array([r["mae_mm"]-lookup[r["key"]] for r in scored if lookup[r["key"]] is not None])
                        paired.append(dict(set_type=kind,radius=radius,state=state,variant=name,n=len(d),
                            mean_minus_current=float(d.mean()) if len(d) else None,
                            wins=int(np.sum(d<0)),p=float(wilcoxon(d).pvalue) if len(d) and np.any(d) else 1.))
        out=SCENE_ROOT/dataset
        write_csv(out/"per_frame.csv",rows);write_csv(out/"coverage.csv",coverage)
        dump(out/"summary.json",dict(dataset=dataset,results=results,paired=paired,fits=fit_rows,
             reference="SL point identities/depths fixed from source; K/T refit evaluated separately; shared all-method masks and no error clipping",
             checker_common_count=int(joint_checker.sum()),checker_requested_count=len(joint_checker),
             angular_protocol="same17-view-trained A/C/2Dfield; average per-step D over first1/2/3/4 cardinal radii; range comparison also changes common support",
             geometric_point_observer="fixed source corner IDs, same5x5 cornerSubPix; " + ("stored8bit clipped domain" if args.annex else "unclipped float domain") + "; no SL-position initialization; no full-board redetection",
             scene_observer="fixed source E38 feature IDs; current-policy center transport per lattice shared over gain policies; image-only forward/backward LK .35px",
             p_interpretation="nominal frame-paired Wilcoxon; unadjusted exploratory comparisons"))


def main():
    global VARIANTS,NAMES,SCENE_ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["extract","evaluate","repair-order","repair-gain"],required=True)
    p.add_argument("--datasets",nargs="+",default=["20251031","20251222","20260524","20260526","20260526_2"])
    p.add_argument("--lattices",nargs="+",default=["ideal","local","smooth"])
    p.add_argument("--limit",type=int)
    p.add_argument("--keys",nargs="+")
    p.add_argument("--recompute",action="store_true")
    p.add_argument("--annex",action="store_true",help="Predeclared White-phase/raw-order/encoded-corner extension;12 evenly spaced real frames per group")
    args=p.parse_args();cv2.setNumThreads(4)
    if args.annex:
        VARIANTS=[("ideal",p) for p in ["none","current","full","raw_first"]]+[("phase","current")]
        NAMES=[l+"__"+p for l,p in VARIANTS]
        args.lattices=["ideal","phase"]
        SCENE_ROOT=ROOT/"scene_annex"
    SCENE_ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=="extract": extract(args)
    elif args.phase=="repair-order":repair_variant_order(args)
    elif args.phase=="repair-gain":repair_annex_gain(args)
    else:evaluate(args)


if __name__=="__main__": main()
