"""Summarize E37's existing fitted outputs; no fitting or inference."""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = RUNS_ROOT / 'calibration/20261009_texture_sl_e37'
METHODS = ["raw", "corner_scalar", "corner_vector", "corner_geometry_l1", "corner_joint", "texture_zero", "corner_texture", "corner_texture_fine"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def paired(rows, metric, key, a, b):
    left = {r[key]: float(r[metric]) for r in rows if r["method"] == a}
    right = {r[key]: float(r[metric]) for r in rows if r["method"] == b}
    keys = sorted(set(left) & set(right))
    delta = np.array([left[k] - right[k] for k in keys])
    return dict(a=a, b=b, metric=metric, n=len(keys), mean_a_minus_b=float(delta.mean()),
                median_a_minus_b=float(np.median(delta)), wins_a=int(np.sum(delta < 0)),
                p=1. if np.all(delta == 0) else float(wilcoxon(delta).pvalue))


def main():
    photo = read_csv(ROOT / "comparison_raw/per_texture_frame.csv")
    corners = read_csv(ROOT / "comparison_raw/per_corner_frame.csv")
    photo += read_csv(ROOT / "comparison_raw/per_texture_frame_joint.csv")
    corners += read_csv(ROOT / "comparison_raw/per_corner_frame_joint.csv")
    tracker = read_csv(ROOT / "tracker/comparison_raw_per_frame.csv")
    manifest = json.loads((ROOT / "inputs/manifest.json").read_text(encoding="utf-8"))
    summaries, comparisons = [], []
    for ds in sorted({r["dataset"] for r in photo}):
        p = [r for r in photo if r["dataset"] == ds]
        c = [r for r in corners if r["dataset"] == ds]
        t = [r for r in tracker if r["dataset"] == ds]
        for method in METHODS:
            pp, cc, tt = [[r for r in group if r["method"] == method] for group in [p, c, t]]
            summaries.append(dict(dataset=ds, method=method, texture_frames=len(pp), checker_frames=len(cc),
               photo_affine_l1=float(np.mean([float(r["affine_l1"]) for r in pp])),
               photo_ncc=float(np.mean([float(r["ncc"]) for r in pp])),
               photo_min_query_coverage=float(np.min([float(r["query_coverage"]) for r in pp])),
               checker_mae_mm=float(np.mean([float(r["depth_mae_mm"]) for r in cc])),
               checker_requested_points=sum(int(r["n_requested_points"]) for r in cc),
               checker_shared_points=sum(int(r["common_points_all_methods"]) for r in cc),
               checker_state_valid_inverse=sum(int(r["n_valid_inverse"]) for r in cc),
               checker_rms_xy_px=float(np.mean([float(r["residual_component_rms_px"]) for r in cc])),
               texture_tracker_mae_mm=float(np.mean([float(r["depth_mae_mm"]) for r in tt])),
               tracker_detected_points=sum(int(r["detected_points"]) for r in tt),
               tracker_eligible_points=sum(int(r["eligible_points"]) for r in tt),
               tracker_shared_points=sum(int(r["common_points"]) for r in tt),
               tracker_state_valid_inverse=sum(int(r["valid_inverse"]) for r in tt),
               tracker_along_rms_px=float(np.mean([float(r["along_rms_px"]) for r in tt])),
               tracker_transverse_rms_px=float(np.mean([float(r["transverse_rms_px"]) for r in tt]))))
        for group, metric, key, domain in [(p,"affine_l1","key","photo"),
                                         (c,"depth_mae_mm","frame_index","checker"),
                                         (t,"depth_mae_mm","key","tracker")]:
            for a, b in [(m, "raw") for m in METHODS if m != "raw"] + [
                    ("corner_vector", "corner_scalar"), ("corner_texture", "corner_vector"),
                    ("corner_texture_fine", "corner_vector"), ("corner_texture_fine", "corner_texture"),
                    ("corner_joint", "corner_geometry_l1"), ("corner_joint", "corner_vector"),
                    ("corner_joint", "corner_texture"),
                    ("corner_texture", "texture_zero")]:
                comparisons.append(dict(dataset=ds, domain=domain, **paired(group, metric, key, a, b)))
    result = dict(scope="Frozen stored reference geometry; new held-out field/curve fit, not independent metric certification.",
        texture_frames=len(manifest["frames"]), checker_frames=sum(d["corner_packet"]["frame_count"] for d in manifest["datasets"]),
        results=summaries, paired_comparisons=comparisons,
        coverage_notes="Tracker masks common across all eight fields per frame. Primary and joint corner tables retain inverse/denominator counts separately. Frame counts, not pixels, are the statistical unit; nominal p without multiplicity correction.")
    (ROOT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "summary_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    labels = ["Raw", "Scalar\ncorners", "2D\ncorners", "Geometry\nL1", "Joint\ngeom+photo", "Texture\nfrom zero", "Pure\nphoto", "Finer\nphoto"]
    colors = ["#888888", "#64a4c8", "#2c799d", "#29658c", "#c4812e", "#9b89b8", "#419f78", "#1b6348"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    for row, ds in enumerate(sorted({r["dataset"] for r in summaries})):
        selected = {r["method"]: r for r in summaries if r["dataset"] == ds}
        x=np.arange(len(METHODS))
        axes[row,0].bar(x, [selected[m]["photo_affine_l1"]*100 for m in METHODS],color=colors)
        axes[row,0].set_ylabel("Affine image L1 (% intensity)")
        axes[row,0].set_title(f"{ds}: held-out characterboard images")
        axes[row,1].plot(x,[selected[m]["checker_mae_mm"] for m in METHODS],"o-",label="Checker corner observer")
        axes[row,1].plot(x,[selected[m]["texture_tracker_mae_mm"] for m in METHODS],"s-",label="Independent texture LK observer")
        axes[row,1].set_ylabel("SL-relative Z MAE (mm)")
        axes[row,1].set_title(f"{ds}: same fixed reference geometry")
        for ax in axes[row]:
            ax.set_xticks(x,labels,fontsize=8);ax.grid(axis="y",alpha=.2)
        if row==0: axes[row,1].legend(fontsize=8)
    fig.savefig(ROOT / "field_comparison.png", dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
    selected_methods=["raw","corner_scalar","corner_vector","corner_texture","corner_texture_fine"]
    for ax,ds in zip(axes,sorted({r["dataset"] for r in summaries})):
        lookup={r["method"]:r for r in summaries if r["dataset"]==ds}
        x=np.arange(5)
        ax.plot(x,[lookup[m]["tracker_along_rms_px"] for m in selected_methods],"o-",label="Along angular baseline")
        ax.plot(x,[lookup[m]["tracker_transverse_rms_px"] for m in selected_methods],"s-",label="Transverse to baseline")
        ax.set_xticks(x,["Raw","Scalar","2D","+texture","Fine"],fontsize=8)
        ax.set_title(ds);ax.set_ylabel("Texture LK residual RMS (px)");ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(ROOT / "two_dimensional_constraint.png",dpi=150);plt.close(fig)
    print(json.dumps({"frames":result["texture_frames"],"checker_frames":result["checker_frames"],"results":summaries},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
