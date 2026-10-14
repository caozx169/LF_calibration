"""Join E38 completed protocols for discussion without refitting any parameter."""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.calibration_validation.common.natural_texture_results import paired, read_csv

ROOT = RUNS_ROOT / 'calibration/20261009_natural_texture_e38'
METHODS = ["raw", "corner_xy", "geometry_joint", "checker_joint", "natural_joint",
           "combined_joint", "combined_joint_w05", "combined_joint_w005",
           "checker_fixed", "natural_photo_fixed"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    primary = load(ROOT / "interleaved5/summary.json")
    tracker = load(ROOT / "tracker/interleaved5_summary.json")
    track_rows = read_csv(ROOT / "tracker/interleaved5_per_frame.csv")
    corner_rows = read_csv(ROOT / "interleaved5/corner_per_frame.csv")
    datasets = sorted({r["dataset"] for r in track_rows})
    tables, comparisons = [], []
    for dataset in datasets:
        track = [r for r in track_rows if r["dataset"] == dataset]
        corner = [r for r in corner_rows if r["dataset"] == dataset]
        for method in METHODS:
            t = next(r for r in tracker["results"] if r["dataset"] == dataset
                     and r["group"] == "all" and r["method"] == method)
            c = next(r for r in primary["results"] if r["dataset"] == dataset
                     and r["group"] == "checkerboard" and r["method"] == method)
            tables.append(dict(dataset=dataset, method=method,
                               real_frames=t["evaluated_frames"],
                               real_mae_mm=t["frame_mean_depth_mae_mm"],
                               real_transverse_rms_px=t["frame_mean_transverse_rms_px"],
                               real_view_MAD_px=t["frame_mean_view_disparity_MAD_px"],
                               real_common_points=t["common_points"],
                               checker_frames=c["checker_frames"],
                               checker_mae_mm=c["checker_mae_mm"],
                               checker_xy_rms_px=c["checker_xy_rms_px"]))
        for domain, rows in [("real_all", track), ("checker", corner)]:
            for a, b in [("combined_joint_w005", "corner_xy"),
                         ("combined_joint_w005", "geometry_joint"),
                         ("combined_joint_w005", "combined_joint"),
                         ("checker_joint", "geometry_joint")]:
                comparisons.append(dict(dataset=dataset, domain=domain,
                                        **paired(rows, "depth_mae_mm", a, b)))

    scenes = []
    for scheme in ["full_checker", "real1_to_real2", "real2_to_real1"]:
        rows = read_csv(ROOT / "tracker" / f"{scheme}_per_frame.csv")
        methods = sorted({r["method"] for r in rows})
        for method in methods:
            rr = [r for r in rows if r["method"] == method]
            scenes.append(dict(scheme=scheme, method=method, n=len(rr),
                               mae_mm=float(np.mean([float(r["depth_mae_mm"]) for r in rr])),
                               vs_raw=paired(rows, "depth_mae_mm", method, "raw"),
                               vs_geometry=paired(rows, "depth_mae_mm", method, "geometry_joint")))

    photo = load(ROOT / "photo_support/summary.json")["results"]
    real_photo = {r["method"]: r for r in photo if r["group"] == "real1"}
    common_photo = dict(primary_points=real_photo["raw"]["primary_pixels"],
                        common_inside_points=real_photo["raw"]["common_inside_pixels"],
                        loss_fraction=1-real_photo["raw"]["common_inside_pixels"]/
                        real_photo["raw"]["primary_pixels"],
                        raw_l1=real_photo["raw"]["mean_affine_l1"],
                        corner_l1=real_photo["corner_xy"]["mean_affine_l1"],
                        combined005_l1=real_photo["combined_joint_w005"]["mean_affine_l1"])
    output = dict(primary=tables, paired=comparisons, whole_scene=scenes,
                  common_in_image_photo_1222=common_photo,
                  interpretation="Frozen K/T and SL-relative reference; equal frames, not all-points pooling; nominal paired p-values unadjusted; no test-best selection")
    (ROOT / "discussion_summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "discussion_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    styles = [("raw", "No field", "#888888"), ("corner_xy", "Corner XY", "#377a96"),
              ("combined_joint", "Joint: geometry weight 5", "#d69b3e"),
              ("combined_joint_w005", "Joint: geometry weight 0.05", "#498a63")]
    x = np.arange(len(datasets))
    real_labels = ["1031\n(n=66)", "1222\n(n=107)", "0524\n(n=32)", "0526*\n(n=12)", "0526_2\n(n=30)"]
    checker_labels = ["1031\n(n=24)", "1222\n(n=43)", "0524\n(n=27)", "0526*\n(n=16)", "0526_2\n(n=32)"]
    for method, label, color in styles:
        rows = [next(r for r in tables if r["dataset"] == dataset and r["method"] == method)
                for dataset in datasets]
        axes[0].plot(x, [r["real_mae_mm"] for r in rows], "o-", label=label, color=color)
        axes[1].plot(x, [r["checker_mae_mm"] for r in rows], "o-", label=label, color=color)
    axes[0].set_title("Held-out real / mixed images")
    axes[1].set_title("Held-out checker poses")
    for ax, labels in zip(axes, [real_labels, checker_labels]):
        ax.set_xticks(x, labels)
        ax.set_ylabel("Frame-mean SL-relative depth MAE (mm)")
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel("*0526 includes a dot target and optical platform; curves connect batches only for comparison.", fontsize=9)
    fig.savefig(ROOT / "joint_tradeoff.png", dpi=160)
    plt.close(fig)
    print(json.dumps(dict(batch_count=len(datasets), rows=len(tables), common_photo=common_photo,
                          primary=[r for r in tables if r["method"] == "combined_joint_w005"],
                          whole_scene=[r for r in scenes if r["method"] in ["geometry_joint", "combined_joint_w005"]]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
