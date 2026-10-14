"""Join completed E39 numerical tracks, retain their different denominators."""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO=Path(__file__).resolve().parents[3]
ROOT=RUNS_ROOT / 'calibration/20261010_flatfield_lattice_e39'
OUT=ROOT/"synthesis"
DATASETS=["20251031","20251222","20260524","20260526","20260526_2"]
EXPECTED=[90,150,59,28,62]
ANNEX_EXPECTED=[48,55,39,28,44]


def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path,value):
    def clean(v):
        if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)):return [clean(x) for x in v]
        if isinstance(v,np.ndarray):return clean(v.tolist())
        if isinstance(v,np.generic):return clean(v.item())
        if isinstance(v,float) and not np.isfinite(v):return None
        return v
    path.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False),encoding="utf-8")


def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tables={};validation={};stats=[];identity_failures=[];all_replay=[]
    for protocol,expected in [("scene",EXPECTED),("scene_annex",ANNEX_EXPECTED)]:
        rows=[];paired=[]
        for dataset,n in zip(DATASETS,expected):
            folder=ROOT/protocol/dataset
            summary=load(folder/"summary.json")
            paths=sorted(folder.glob("*/*_observations.npz"))
            if len(paths)!=n:raise ValueError(f"Incomplete {protocol} {dataset}: {len(paths)}/{n}")
            versions=[];frame_types=[];replay=[]
            with np.load(RUNS_ROOT / 'calibration/20261009_natural_texture_e38/inputs'/dataset/"corner_packet.npz") as old:
                checker={str(key):old["depth_mm"][old["corner_frame_index"]==i]
                         for i,key in enumerate(old["frame_keys"])}
            for path in paths:
                with np.load(path,allow_pickle=False) as p:
                    names=p["variants"].astype(str);kind=str(p["set_type"]);key=str(p["key"])
                    frame_types.append(kind);versions.append(int(p.get("variant_order_version",0)))
                    replay.append(float(p["production_replay_max_dn"]))
                    for name in names:
                        vi=list(names).index(name);lattice=name.split("__")[0]
                        peer=list(names).index(lattice+"__current")
                        if not np.array_equal(p["center_xy"][vi],p["center_xy"][peer],equal_nan=True):
                            identity_failures.append([protocol,dataset,key,name,"policy_center_identity"])
                        if kind=="checker" and not np.array_equal(p["corner_depth_mm"],checker[key],equal_nan=True):
                            identity_failures.append([protocol,dataset,key,name,"checker_depth_identity"])
                        a=p["image_statistics"][vi]
                        stats.append(dict(protocol=protocol,dataset=dataset,key=key,set_type=kind,variant=name,
                                          negative_fraction=float(a[0]),clipped_fraction=float(a[1]),
                                          gain_p99=float(a[2]),core_tracking_fraction=float(a[3])))
            if protocol=="scene" and min(versions)!=2:raise ValueError("Uncorrected main variant labels")
            check=dict(frames=n,checker_frames=frame_types.count("checker"),real_frames=frame_types.count("real"),
                       production_replay_max_dn=max(replay),main_variant_order_verified=protocol!="scene" or all(v==2 for v in versions),
                       saved_order_version_counts={str(v):versions.count(v) for v in set(versions)})
            validation[protocol+"/"+dataset]=check;all_replay.extend(replay)
            for row in summary["results"]:rows.append(dict(protocol=protocol,**row))
            for row in summary["paired"]:paired.append(dict(protocol=protocol,dataset=dataset,**row))
        write(OUT/(protocol+"_results.csv"),rows);write(OUT/(protocol+"_paired.csv"),paired)
        tables[protocol]=dict(results=rows,paired=paired)
    write(OUT/"image_statistics_per_frame.csv",stats)
    aggregated=[]
    for protocol in tables:
        for dataset in DATASETS:
            for kind in ["checker","real"]:
                names=sorted({r["variant"] for r in stats if r["protocol"]==protocol and r["dataset"]==dataset})
                for name in names:
                    selected=[r for r in stats if r["protocol"]==protocol and r["dataset"]==dataset
                              and r["set_type"]==kind and r["variant"]==name]
                    aggregated.append(dict(protocol=protocol,dataset=dataset,set_type=kind,variant=name,
                        frames=len(selected),**{k:float(np.mean([r[k] for r in selected])) for k in
                         ["negative_fraction","clipped_fraction","gain_p99","core_tracking_fraction"]}))
    write(OUT/"image_statistics_summary.csv",aggregated)
    white=load(ROOT/"white/delivery_tables.json")
    d=load(ROOT/"sources/intrinsic_refit/study_summary.json")
    if d["pending_datasets"]:raise ValueError("K/T branch not complete")
    source=load(ROOT/"sources/source_summary.json")
    lattice=load(ROOT/"lattice/validation.json")
    angular=load(ROOT/"angular_common/summary.json")
    if identity_failures:raise ValueError(str(identity_failures[:3]))
    check=dict(packet_checks=validation,physical_point_identity_failures=identity_failures,
               main_frames=sum(EXPECTED),annex_frames=sum(ANNEX_EXPECTED),source_raw_headers=source["source_files_resolved"],
               production_replay_max_dn=max(all_replay),white_valid_exposures=lattice["readable_exposures"],
               white_requested_exposures=lattice["requested_exposures"],
               intrinsic_reference_frames=d["independent_SL_reference_frames"],
               main_checker_observer="unclipped float cornerSubPix; scene LK clipped8bit",
               annex_checker_observer="clipped8bit cornerSubPix; 72 declared real samples, not247",
               passed=max(all_replay)==0 and lattice["status"]=="passed")
    dump(OUT/"validation.json",check)
    dump(OUT/"summary.json",dict(white=white,scene=tables["scene"],annex=tables["scene_annex"],
                               image_statistics=aggregated,intrinsic=d,angular_common=angular,validation=check))
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    w=white["circle37_main"];x=np.arange(len(w));width=.2
    for j,(key,label) in enumerate([("none_angular_mae_percent","None"),
        ("current_floor08_circle37_angular_mae_percent","Current37"),("full_inverse_angular_mae_percent","Full inverse")]):
        axes[0,0].bar(x+(j-1)*width,[r[key] for r in w],width,label=label)
    axes[0,0].set_xticks(x,[r["dataset"][4:] for r in w]);axes[0,0].set_ylabel("Held-out angular response MAE (%)")
    axes[0,0].set_title("White: equal test exposure weight / circle37");axes[0,0].legend(fontsize=8)
    primary=tables["scene"]["results"];x=np.arange(5)
    for j,(name,label) in enumerate([("ideal__none","No flat"),("ideal__current","Current37"),("local__current","Local + current")]):
        selected=[next(r for r in primary if r["dataset"]==ds and r["variant"]==name and r["set_type"]=="real"
                       and r["radius"]==3 and r["state"]=="field") for ds in DATASETS]
        axes[0,1].bar(x+(j-1)*width,[r["mae_mm"] for r in selected],width,label=label)
    axes[0,1].set_xticks(x,[d[4:] for d in DATASETS]);axes[0,1].set_ylabel("Frame-mean SL-relative MAE (mm)")
    axes[0,1].set_title("Scene: same common points / radius3 / calibrated field");axes[0,1].legend(fontsize=8)
    for j,(name,label) in enumerate([("ideal__none","No flat"),("ideal__current","Current37"),("ideal__full","Full inverse")]):
        selected=[next(r for r in primary if r["dataset"]==ds and r["variant"]==name and r["set_type"]=="real"
                       and r["radius"]==3 and r["state"]=="field") for ds in DATASETS]
        axes[1,0].bar(x+(j-1)*width,[100*r["eligible_points"]/r["requested_points"] for r in selected],width,label=label)
    axes[1,0].set_xticks(x,[d[4:] for d in DATASETS]);axes[1,0].set_ylabel("Own eligible scene features (%)")
    axes[1,0].set_title("Coverage reported separately from common-point error");axes[1,0].legend(fontsize=8)
    ax=axes[1,1]
    for j,(name,label) in enumerate([("ideal__current","Ideal"),("local__current","Local"),("smooth__current","Smooth")]):
        selected=[next(r for r in primary if r["dataset"]==ds and r["variant"]==name and r["set_type"]=="checker"
                       and r["radius"]==3 and r["state"]=="field") for ds in DATASETS]
        ax.bar(x+(j-1)*width,[r["mae_mm"] for r in selected],width,label=label)
    ax.set_xticks(x,[d[4:] for d in DATASETS]);ax.set_ylabel("Frame-mean checker Z MAE (mm)")
    ax.set_title("White-only lattice candidates / frozen reference K,T");ax.legend(fontsize=8)
    for ax in axes.flat:ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.savefig(OUT/"flatfield_lattice_summary.png",dpi=160);plt.close(fig)
    print(json.dumps(check,ensure_ascii=False))


if __name__=="__main__":main()
