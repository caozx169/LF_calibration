"""E38: joint corner / ordinary checker texture / natural-scene calibration.

Existing K/T and prefield images define a conditional geometry. Whole-frame
folds isolate the new A/C/field fit. Dedicated characterboard captures are not
required. All derived data are written into this experiment's own directory.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from scripts.calibration_validation.common.texture_sl_experiment import sampled_images, photo_scores
from scripts.calibration_validation.common.texture_sl_corner_bridge import (fit_global_curve, fit_corner_calibration,
                                      evaluate_corner_calibration)

REPO = Path(__file__).resolve().parents[3]
OUT = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
METHODS = ["raw", "corner_xy", "geometry_joint", "checker_joint", "natural_joint",
           "combined_joint", "checker_fixed", "natural_photo_fixed", "combined_joint_w05", "combined_joint_w005"]


def read_selected(frame):
    pages = frame["chosen_raw_pages_zero"]
    with tifffile.TiffFile(resolve_runtime_path(frame["views_path"])) as tif:
        images = np.stack([tif.pages[int(p)].asarray() for p in pages]).astype(np.float32)
    images *= float(frame["intensity_scale"])
    if not np.isfinite(images).all() or images.min() < -.001 or images.max() > 1.001:
        raise ValueError(f"Explicit image-unit conversion fails [0,1]: {frame['key']}")
    center_local = pages.index(int(frame["center_page_zero"]))
    if np.any(np.asarray(frame["uv_offsets_vu"])[center_local] != 0):
        raise ValueError("Source-page center and selected UV center disagree")
    return images, center_local


def prepare_data(frames, device="cuda", points_per_cell=96, seed=38, image_store_path=None):
    rng = np.random.default_rng(seed)
    records, stacks = [], []
    max_pts = 12*points_per_cell
    shape = tuple(frames[0]["shape_hw"])
    uv_all = np.asarray(frames[0]["uv_offsets_vu"], dtype=np.float32)
    side_pages = np.flatnonzero(np.sum(uv_all**2, 1) > 0)
    h, w = shape
    image_store = None
    if image_store_path is not None:
        if str(device) != "cpu":
            raise ValueError("File-backed full images require the explicit CPU execution path")
        image_store_path = Path(image_store_path)
        image_store_path.parent.mkdir(parents=True, exist_ok=True)
        image_store = np.memmap(image_store_path, dtype=np.float32, mode="w+",
                               shape=(len(frames), len(side_pages), h, w))
    groups = sorted({str(f["set"]) for f in frames})
    for frame_index, frame in enumerate(frames):
        if tuple(frame["shape_hw"]) != shape or not np.array_equal(uv_all, frame["uv_offsets_vu"]):
            raise ValueError("One optical batch must have one explicitly bound native image/UV domain")
        images, center_idx = read_selected(frame)
        center = images[center_idx]
        depth = tifffile.imread(resolve_runtime_path(frame["depth_path"])).astype(np.float32)
        if depth.shape != shape:
            raise ValueError("Public SL depth and LF image dimensions differ")
        valid_z = np.isfinite(depth) & (depth > 0)
        valid = valid_z & (center > .03) & (center < .97)
        clean = np.where(valid_z, depth, np.median(depth[valid_z]))
        zy, zx = np.gradient(clean)
        # Missing/occlusion boundaries are part of the fixed source mask.
        valid &= np.hypot(zx, zy) < 20
        valid[:24] = valid[-24:] = False
        valid[:, :24] = valid[:, -24:] = False
        gy, gx = np.gradient(center)
        gradient = np.hypot(gx, gy)
        if valid.sum() < 64:
            raise ValueError(f"Insufficient eligible pixels: {frame['key']}")
        valid &= gradient >= np.percentile(gradient[valid], 75)
        points, counts = [], []
        for iy in range(3):
            for ix in range(4):
                y0,y1=round(iy*h/3),round((iy+1)*h/3)
                x0,x1=round(ix*w/4),round((ix+1)*w/4)
                yy,xx=np.where(valid[y0:y1,x0:x1])
                n=min(len(xx),points_per_cell)
                pick=rng.choice(len(xx),n,replace=False)
                points.append(np.stack([xx[pick]+x0, yy[pick]+y0],-1))
                counts.append(n)
        xy=np.concatenate(points).astype(np.float32)
        n=len(xy);pad=max_pts-n;xi,yi=xy.astype(int).T
        z,ref=depth[yi,xi],center[yi,xi]
        records.append(dict(key=frame["key"],set=frame["set"],set_type=frame["set_type"],n=n,
          xy=np.pad(xy,((0,pad),(0,0))),z=np.pad(z,(0,pad),constant_values=float(np.median(z))),
          ref=np.pad(ref,(0,pad)),valid=np.arange(max_pts)<n,cell_counts=counts,
          z_median_mm=float(np.median(z)),reference_support_fraction=float(valid_z.mean()),
          reference_status=frame.get("depth_status", "fresh_public" if frame.get("public_depth_freshness_pass") else "stale_public")))
        if image_store is None:
            stacks.append(torch.as_tensor(images[side_pages].copy(),device=device))
        else:
            image_store[frame_index] = images[side_pages]
        print(f"prepared {frame['dataset']} {frame['key']} photo_points={n}",flush=True)
    data={k:torch.as_tensor(np.stack([r[k] for r in records]),device=device) for k in ["xy","z","ref","valid"]}
    if image_store is not None:
        image_store.flush()
    data.update(images=torch.stack(stacks) if image_store is None else torch.from_numpy(image_store),
                images_file_backed=image_store is not None,
                uv=torch.as_tensor(uv_all[side_pages,::-1].copy(),device=device),
                shape_hw=shape,records=records,side_pages=side_pages,
                photo_group_ids=torch.as_tensor([groups.index(str(f['set'])) for f in frames],device=device))
    del stacks
    return data


def score_photo(data, fit):
    with torch.no_grad():
        field=torch.as_tensor(fit["field"],dtype=torch.float32,device=data["images"].device)
        sampled,query=sampled_images(data,field,float(fit["A"]),float(fit["C"]))
        scores=photo_scores(sampled,data["ref"],data["valid"])
        h,w=data["shape_hw"]
        inside=(query[...,0]>=1)&(query[...,0]<=w-2)&(query[...,1]>=1)&(query[...,1]<=h-2)
        mask=data["valid"][:,None]
        scores["query_coverage"]=(inside&mask).sum(-1)/mask.sum(-1)
        return {k:v.mean(-1).cpu().numpy() for k,v in scores.items()}


def save_fits(path, fits):
    values={}
    for method,fit in fits.items():
        values[method+"__field"]=fit["field"]
        values[method+"__A"]=fit["A"]
        values[method+"__C"]=fit["C"]
    np.savez_compressed(path,**values)


def load_fits(path, packet):
    values=dict(np.load(path))
    methods=sorted({k.split("__")[0] for k in values})
    return {m:dict(A=float(values[m+"__A"]),C=float(values[m+"__C"]),
       field=values[m+"__field"],raw_A=float(values[m+"__A"]),raw_C=float(values[m+"__C"]),
       uv_vu=packet["uv_vu"],image_shape_hw=packet["image_shape_hw"],frame_binding_status="source_bound") for m in methods}


def fit_methods(data,packet,train_corners,checker_indices,natural_indices,iterations,methods):
    from scripts.calibration_validation.common.natural_texture_joint import solve_joint
    global_curve=fit_global_curve(packet,train_corners)
    corner=fit_corner_calibration(packet,train_corners,field_mode="vector")
    fits={"raw":dict(corner,A=global_curve["A"],C=global_curve["C"],
                       raw_A=global_curve["A"],raw_C=global_curve["C"],field=np.zeros_like(corner["field"])),
          "corner_xy":corner}
    traces={}
    requested={
      "geometry_joint": ([],True,0.,5.),
      "checker_joint": (checker_indices,True,1.,5.),
      "natural_joint": (natural_indices,True,1.,5.),
      "combined_joint": (checker_indices+natural_indices,True,1.,5.),
      "checker_fixed": (checker_indices,False,1.,5.),
      "natural_photo_fixed": (natural_indices,False,1.,0.),
      "combined_joint_w05": (checker_indices+natural_indices,True,1.,.5),
      "combined_joint_w005": (checker_indices+natural_indices,True,1.,.05),
    }
    for name in methods:
        if name in fits: continue
        indices,optimize_curve,pw,gw=requested[name]
        fit=solve_joint(data,indices,packet,train_corners,corner,geometry_weight=gw,
                        iterations=iterations,optimize_curve=optimize_curve,photo_weight=pw)
        fits[name]=fit
        traces[name]={k:v for k,v in fit.items() if k in ["trace","curve_conditioning","training_objective","best_iteration","final_training_query_coverage","final_projected_training_field_mean_px_per_step","protocol"]}
        print(f"solved {name}: A={fit['A']:.3f} C={fit['C']:.6f}",flush=True)
    return fits,traces


def write_rows(path,rows):
    if not rows: return
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--datasets",nargs="+",default=["20251031","20251222","20260524","20260526","20260526_2"])
    parser.add_argument("--folds",type=int,nargs="+",default=list(range(5)))
    parser.add_argument("--methods",nargs="+",default=METHODS)
    parser.add_argument("--iterations",type=int,default=180)
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    parser.add_argument("--points-per-cell",type=int,default=96)
    parser.add_argument("--scheme",choices=["interleaved5","full_checker","real1_to_real2","real2_to_real1"],default="interleaved5")
    parser.add_argument("--run-tag",default="",help="Separate pilot outputs while sharing verified read-only inputs")
    parser.add_argument("--include-unbound-checker",action="store_true",
                        help="Allow source-bound checker images without corner-row identities as photo-only inputs")
    parser.add_argument("--recompute",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(8)
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda": torch.cuda.set_per_process_memory_fraction(.45)
    manifest=json.loads((args.root/"inputs/manifest.json").read_text(encoding="utf-8"))
    output=(args.root/args.run_tag if args.run_tag else args.root)/args.scheme;output.mkdir(parents=True,exist_ok=True)
    protocol=dict(scheme=args.scheme,device=device,geometry="fixed stored K/T; curve and field new joint solve",methods=args.methods,
      objective="normalized image affine-Charbonnier +5*per-frame angular geometry, group-balanced photo",
      joint_weight_sweep="combined main geometry weight5; separately declared .5 and .05 branches; no target-test best-weight selection",
      grid_hw=[3,4],iterations=args.iterations,points_per_cell=args.points_per_cell,
      split="source-bound checker pose modulo5; numeric natural image modulo5 independently by set",
      curve="A/Z+C; trained jointly with 2D field, mean projected training field zero gauge",
      source_production_writes=False,dedicated_characterboard_required=False)
    protocol["unbound_checker_images"]="photo-only source images included; no corner rows inferred" if args.include_unbound_checker else "held out of fitting until explicit photo-only experiment"
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    photo_rows,corner_rows,all_fit_info=[] ,[],[]
    for dataset in args.datasets:
        began=time.time()
        frames=[f for f in manifest["frames"] if f["dataset"]==dataset and f.get("eligible",True)]
        frames.sort(key=lambda f:(f["set"],int(f["key"].rsplit("/",1)[-1])))
        with np.load(args.root/"inputs"/dataset/"corner_packet.npz",allow_pickle=False) as src:
            packet={k:src[k] for k in src.files}
        bound_keys=set(np.asarray(packet["frame_keys"]).astype(str))
        frames=[f for f in frames if f["set_type"]=="real" or f["key"] in bound_keys or args.include_unbound_checker]
        stale=[f["key"] for f in frames if not f.get("public_depth_freshness_pass",False)
               and not f.get("depth_status","").startswith("refreshed")]
        if stale:
            raise ValueError(f"Source depths require isolated refresh before fitting: {stale[:5]}")
        uv=np.asarray(packet["uv_vu"])
        packet_side=np.flatnonzero(np.sum(uv**2,1)>0)
        packet["side_xy"]=packet["side_xy"][packet_side]
        packet["valid"]=packet["valid"][packet_side]
        packet["uv_vu"]=uv[packet_side]
        data=prepare_data(frames,device,args.points_per_cell)
        if not np.array_equal(packet["uv_vu"][:,::-1],data["uv"].cpu().numpy()):
            raise ValueError("Selected source-page UV and measured corner UV differ")
        data_dir=output/dataset;data_dir.mkdir(exist_ok=True)
        (data_dir/"sample_coverage.json").write_text(json.dumps([{k:r[k] for k in ["key","set","set_type","n","cell_counts","z_median_mm","reference_support_fraction","reference_status"]} for r in data["records"]],indent=2),encoding="utf-8")
        ids=packet["corner_frame_index"]
        frame_keys=np.asarray(packet["frame_keys"]).astype(str)
        id_to_key={int(i):str(frame_keys[int(i)]) for i in np.unique(ids)}
        key_fold={key:index%5 for index,(_,key) in enumerate(sorted(id_to_key.items()))}
        if args.include_unbound_checker:
            for group in sorted({f["set"] for f in frames if f["set_type"]=="checker"}):
                extra=[f for f in frames if f["set"]==group and f["key"] not in key_fold]
                for j,f in enumerate(extra):key_fold[f["key"]]=j%5
        natural_fold={}
        for group in sorted({f["set"] for f in frames if f["set_type"]=="real"}):
            for j,f in enumerate([f for f in frames if f["set"]==group]): natural_fold[f["key"]]=j%5
        actual_folds=args.folds if args.scheme=="interleaved5" else [0]
        for fold in actual_folds:
            if args.scheme=="interleaved5":
                train_corner=np.array([key_fold[id_to_key[int(i)]]!=fold for i in ids])
                train_chk=[i for i,f in enumerate(frames) if f["set_type"]=="checker" and key_fold.get(f["key"],fold)!=fold]
                train_real=[i for i,f in enumerate(frames) if f["set_type"]=="real" and natural_fold[f["key"]]!=fold]
                test_idx=[i for i,f in enumerate(frames) if (key_fold.get(f["key"],-1)==fold if f["set_type"]=="checker" else natural_fold[f["key"]]==fold)]
            else:
                train_corner=np.ones(len(ids),bool)
                train_chk=[i for i,f in enumerate(frames) if f["set_type"]=="checker" and f["key"] in key_fold]
                source_set="real1" if args.scheme=="real1_to_real2" else "real2"
                target_set="real2" if args.scheme=="real1_to_real2" else "real1"
                train_real=[] if args.scheme=="full_checker" else [i for i,f in enumerate(frames) if f["set_type"]=="real" and f["set"]==source_set]
                test_idx=[i for i,f in enumerate(frames) if f["set_type"]=="real" and (args.scheme=="full_checker" or f["set"]==target_set)]
            if not test_idx: raise ValueError("No target evaluation frames")
            fold_dir=data_dir/f"fold{fold}";fold_dir.mkdir(exist_ok=True)
            fit_path=fold_dir/"fits.npz"
            if fit_path.exists() and not args.recompute:
                fits=load_fits(fit_path,packet);traces={}
            else:
                fits,traces=fit_methods(data,packet,train_corner,train_chk,train_real,args.iterations,args.methods)
                save_fits(fit_path,fits)
            info=dict(dataset=dataset,fold=fold,scheme=args.scheme,compute_device=device,
              train_corner_keys=[id_to_key[int(i)] for i in np.unique(ids[train_corner])],
              test_corner_keys=[id_to_key[int(i)] for i in np.unique(ids[~train_corner])],
              train_checker_photo_keys=[frames[i]["key"] for i in train_chk],
              train_natural_photo_keys=[frames[i]["key"] for i in train_real],test_image_keys=[frames[i]["key"] for i in test_idx],traces=traces,
              fits={m:{"A":float(f["A"]),"C":float(f["C"])} for m,f in fits.items()})
            if not traces and (fold_dir/"fit_info.json").exists():
                saved_info=json.loads((fold_dir/"fit_info.json").read_text(encoding="utf-8"))
                info["compute_device"]=saved_info.get("compute_device","unrecorded_previous_fit")
            if traces: (fold_dir/"fit_info.json").write_text(json.dumps(info,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),encoding="utf-8")
            all_fit_info.append(info)
            evaluations={}
            for method,fit in fits.items():
                scores=score_photo(data,fit)
                for i in test_idx:
                    r=data["records"][i]
                    photo_rows.append(dict(dataset=dataset,fold=fold,key=r["key"],set=r["set"],set_type=r["set_type"],method=method,
                        photo_points=r["n"],z_median_mm=r["z_median_mm"],reference_status=r["reference_status"],**{k:float(v[i]) for k,v in scores.items()}))
                if args.scheme=="interleaved5": evaluations[method]=evaluate_corner_calibration(packet,fit,~train_corner)
            if evaluations:
                common=~train_corner & np.isfinite(packet["depth_mm"]) & (packet["depth_mm"]>0)
                for e in evaluations.values(): common &= np.isfinite(e["states"]["field"]["predicted_depth_mm"])
                for method,e in evaluations.items():
                    err=e["states"]["field"]["predicted_depth_mm"]-packet["depth_mm"]
                    for row in e["per_frame"]:
                        if row["state"]!="field": continue
                        shared=common&(ids==row["frame_index"])
                        corner_rows.append(dict(dataset=dataset,fold=fold,key=id_to_key[row["frame_index"]],method=method,
                           depth_mae_mm=float(np.mean(abs(err[shared]))) if shared.any() else None,
                           common_all_methods=int(shared.sum()),**row))
            write_rows(output/"photo_per_frame.csv",photo_rows)
            write_rows(output/"corner_per_frame.csv",corner_rows)
            print(f"completed {dataset} {args.scheme} fold={fold} elapsed={time.time()-began:.1f}s",flush=True)
        del data
        gc.collect()
        if device=="cuda": torch.cuda.empty_cache()
    (output/"fits_summary.json").write_text(json.dumps(all_fit_info,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),encoding="utf-8")


if __name__=="__main__": main()
