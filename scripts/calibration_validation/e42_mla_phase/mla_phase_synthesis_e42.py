"""Assemble E42 continuous observers without changing candidates or main scores."""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np

import scripts.calibration_validation.common.mla_refine_synthesis_e40 as audit
from scripts.calibration_validation.common.mla_components_synthesis_e41 import compare_frames,paired
from scripts.calibration_validation.common.mla_phase_candidates_e42 import ROOT,NAMES,DATASETS,SOURCES

OUT=ROOT/"synthesis"
LABELS=("Current","Matched old circle","Continuous NCC/circle","Iterated circle","Integrated pupil")
TITLES=("现役ideal","同格旧circle重标","连续NCC/circle","迭代连续circle","面积积分瞳像")


def main():
    OUT.mkdir(parents=True,exist_ok=True);audit.ROOT,audit.OUT,audit.NAMES=ROOT,OUT,NAMES
    result=[];frames=[];validation=[];comparisons=[];kt=[];ktcomparisons=[];photo=[];coverage=[]
    for d in DATASETS:
        s=audit.load(ROOT/"eval"/d/"summary.json")
        if s["candidate_names"]!=list(NAMES):raise ValueError("E42 candidate order differs")
        result+=s["results"]
        rows=audit.read_csv(ROOT/"eval"/d/"per_frame.csv");frames+=rows
        validation.append(audit.recalculate(d,rows))
        fits=audit.load(ROOT/"eval"/d/"fit_info.json")["fit_rows"]
        if len(fits)!=50 or any(set(r["train_keys"])&set(r["test_keys"]) or r["natural_frames_used_in_fit"] for r in fits):
            raise AssertionError("E42 training-only fits incomplete")
        for source in NAMES[:2]:
            for target in NAMES[1:]:
                if source!=target:comparisons+=[dict(dataset=d,**r) for r in compare_frames(rows,source,target)]
        k=audit.load(ROOT/"eval/intrinsic"/d/"summary.json")
        if k["status"]!="complete" or k["failures"]:raise ValueError("E42 incomplete K/T")
        kt+=[dict(dataset=d,**r) for r in k["results"]]
        krows=[r for r in audit.load(ROOT/"eval/intrinsic"/d/"per_frame.json") if r["protocol"]=="common_support" and r["calibration_condition"]=="trainfold_refit"]
        for source in NAMES[:2]:
            base={r["key"]:r for r in krows if r["variant"]==source}
            for target in NAMES[1:]:
                if source==target:continue
                new={r["key"]:r for r in krows if r["variant"]==target}
                for metric in ("z_mae_mm","pnp_reprojection_rms_px","sl_to_lf_reprojection_rms_px"):
                    keys=sorted(k for k in set(base)&set(new) if base[k].get(metric) is not None and new[k].get(metric) is not None)
                    ktcomparisons.append(dict(dataset=d,source=source,target=target,metric=metric,**paired([new[k][metric]-base[k][metric] for k in keys])))
        photo+=audit.read_csv(ROOT/"eval"/d/"photo_diagnostics.csv");coverage+=audit.read_csv(ROOT/"eval"/d/"coverage.csv")
    roster={(r["dataset"],r["key"]):r["set_type"] for r in frames}
    counts=dict(frames=len(roster),checker_frames=sum(t=="checker" for t in roster.values()),real_frames=sum(t=="real" for t in roster.values()))
    check=audit.load(ROOT/"validation/final_validation.json")
    good=counts==dict(frames=389,checker_frames=142,real_frames=247) and check["status"]=="passed"
    good&=all(v["maximum_depth_MAE_difference_mm"]==0 and v["maximum_depth_mask_count_difference"]==0 for v in validation)
    audit.dump(OUT/"validation.json",dict(passed=good,counts=counts,batches=validation,no_scene_fit_verified=True))
    audit.dump(OUT/"summary.json",dict(counts=counts,results=result,comparisons=comparisons,intrinsic=kt,intrinsic_paired=ktcomparisons,
        statistical_scope="Exploratory frame-paired, unadjusted multiple comparisons; within-batch frame mean, inherited reference; sameWhite mask separates re-calibration and estimator changes"))
    for filename,rows in (("geometry_all_supports.csv",result),("paired_vs_current_or_matched.csv",comparisons),("intrinsic_all_supports.csv",kt),
                          ("intrinsic_paired.csv",ktcomparisons),("photo_per_frame.csv",photo),("coverage_per_frame.csv",coverage)):
        audit.write_csv(OUT/filename,rows)
    tables(result,kt);figures(result)
    print(json.dumps(dict(passed=good,counts=counts,geometry_rows=len(frames),photo_rows=len(photo),coverage_rows=len(coverage)),indent=2))
    if not good:raise AssertionError("E42 incomplete or inconsistent synthesis")


def tables(results,kt):
    lines=["# E42：连续观察器，帧等权、同一物理点",""]
    lookup={(r["dataset"],r["set_type"],r["variant"],r["state"]):r for r in results if r["support"]=="all_candidates_common"}
    for kind in ("checker","real"):
        for state in ("curve","field"):
            lines+=[f"## {kind}/{state}，MAE(mm)","","| 批次 | "+" | ".join(TITLES)+" |","|---|"+"---:|"*len(NAMES)]
            for d in DATASETS:lines.append("| "+d+" | "+" | ".join(f'{lookup[d,kind,n,state]["mae_mm"]:.4f}' for n in NAMES)+" |")
            lines.append("")
    lookup={(r["dataset"],r["variant"]):r for r in kt if r["protocol"]=="common_support" and r["calibration_condition"]=="trainfold_refit"}
    for metric,title in (("frame_mean_Z_MAE_mm","PnP–SL Z MAE(mm)"),("frame_mean_PnP_reprojection_RMS_px","PnP reproj RMS(px)"),("frame_mean_SL_reprojection_RMS_px","SL→LF reproj RMS(px)")):
        lines += ["## "+title,"","| 批次 | "+" | ".join(TITLES)+" |","|---|"+"---:|"*len(NAMES)]
        for d in DATASETS:lines.append("| "+d+" | "+" | ".join(f'{lookup[d,n][metric]:.4f}' for n in NAMES)+" |")
        lines.append("")
    (OUT/"tables.md").write_text("\n".join(lines),encoding="utf-8")


def figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    synthetic=audit.load(ROOT/"synthetic/summary.json")["all_methods_common_results"]
    names=("production_circle",)+NAMES[2:];labels=("Old circle",)+LABELS[2:]
    for name,label in zip(names,labels):
        values=[next(r["parent_error"]["rms"] for r in synthetic if r["method"]==name and r["scenario"]==s) for s in ("disk","gradient","cat_eye")]
        axes[0].plot(("disk","gradient","cat_eye"),values,"-o",label=label,markersize=4)
        values=[]
        for d in SOURCES:
            s=audit.load(ROOT/"white"/d/"white_validation.json")
            v=[r["rms"] for r in s["results"] if r["method"]==name and r["support"]=="all_methods_all3_common" and r["group"]=="all"]
            values.append(np.mean(v))
        axes[1].plot([d[4:] for d in SOURCES],values,"-o",label=label,markersize=4)
    lookup={(r["dataset"],r["variant"]):r for r in results if r["support"]=="all_candidates_common" and r["set_type"]=="real" and r["state"]=="field"}
    for name,label in zip(NAMES,LABELS):
        axes[2].plot([d[4:] for d in DATASETS],[lookup[d,name]["mae_mm"]/lookup[d,NAMES[1]]["mae_mm"] for d in DATASETS],"-o",label=label,markersize=4)
    axes[2].axhline(1,color="gray",linestyle="--",linewidth=.8)
    axes[0].set(title="Known parent pupil, common phases",ylabel="Center RMS, raw px")
    axes[1].set(title="White exposure repeatability, common cells",ylabel="Mean pair center RMS, raw px")
    axes[2].set(title="Independent scene + same 2D field",ylabel="Depth MAE / matched old circle")
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(axis="x",labelrotation=25)
    axes[0].legend(fontsize=7);axes[2].legend(fontsize=7)
    fig.suptitle("E42: center truth in simulation, White repeatability and scene depth are distinct")
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/"phase_geometry_tradeoff.png",dpi=150);plt.close(fig)


if __name__=="__main__":main()
