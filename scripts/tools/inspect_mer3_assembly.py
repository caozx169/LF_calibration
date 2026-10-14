"""Inspect old unflattened white microimages and green-only decoding controls.

These diagnostics cannot certify the MLA-sensor distance without new optical
stimuli, such as stopping down the aperture and masking part of the pupil.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile

from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def green_view(raw, dark, slope, good, nearest, du, flat):
    sy, sx = nearest[..., 0], nearest[..., 1] + du
    measured = (sy + sx) % 2 == 1
    value = raw[sy, sx].astype(np.float32) - dark[sy, sx]
    if flat:
        valid = good[sy, sx]
        measured &= valid
        value = np.divide(value, slope[sy, sx], out=np.zeros_like(value), where=valid)
    kernel = np.outer([1, 2, 1], [1, 2, 1]).astype(np.float32)
    numerator = cv2.filter2D(np.where(measured, value, 0), -1, kernel)
    weight = cv2.filter2D(measured.astype(np.float32), -1, kernel)
    view = np.divide(numerator, weight, out=np.zeros_like(value), where=weight > 0)
    view[measured] = value[measured]
    lo, hi = np.percentile(view, [1, 99])
    return np.rint(np.clip((view - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def white_profiles(baseline, centers, output):
    capture = baseline / "multiexposure"
    white_path = capture / "foam_white_gain0_20261010_164823" / "mean" / "40.tif"
    dark_path = capture / "capped_dark_gain0_20261010_165346" / "mean" / "40.tif"
    white = tifffile.imread(white_path).astype(np.float32)
    white -= tifffile.imread(dark_path)
    parity_medians = [float(np.median(white[dy::2, dx::2]))
                      for dy in range(2) for dx in range(2)]
    balanced = white.copy()
    for (dy, dx), median in zip([(0, 0), (0, 1), (1, 0), (1, 1)], parity_medians):
        balanced[dy::2, dx::2] *= np.mean(parity_medians) / median
    # Global parity gains only: no per-pixel slope/flat, no raw interpolation.
    rows, cols = centers.shape[:2]
    profiles = []
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 10), constrained_layout=True)
    for row, fy in enumerate([.15, .5, .85]):
        for col, fx in enumerate([.15, .5, .85]):
            cy, cx = round(fy * (rows - 1)), round(fx * (cols - 1))
            points = np.rint(centers[cy - 30:cy + 30, cx - 30:cx + 30]).astype(np.int32)
            pixels = np.stack([
                balanced[points[..., 0] + dv, points[..., 1] + du]
                for dv in range(-3, 4) for du in range(-3, 4)
            ], -1).reshape(-1, 7, 7)
            # Remove slow illumination variation per lenslet, retaining its
            # angular profile; this is a diagnostic average, not a new flat.
            pixels /= np.maximum(pixels.mean(axis=(1, 2), keepdims=True), 1e-6)
            template = pixels.mean(axis=0)
            template /= template.max()
            profile = {"row": row, "col": col,
                       "native_center_yx": centers[cy, cx].tolist(),
                       "lenslets_averaged": len(pixels),
                       "relative_7x7": template.tolist(),
                       "minimum_over_maximum": float(template.min()),
                       "corner_mean_over_maximum": float(template[[0, 0, -1, -1], [0, -1, 0, -1]].mean())}
            profiles.append(profile)
            ax = axes[row, col]
            ax.imshow(template, vmin=0, vmax=1, cmap="viridis", interpolation="nearest",
                      extent=(-3.5, 3.5, 3.5, -3.5))
            ax.set_title(f"区域 {row + 1},{col + 1}：最低/峰值 {template.min():.2f}")
            ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
            ax.set_xlabel("局部原始像素 du"); ax.set_ylabel("dv")
    fig.suptitle("旧 F1.4 泡沫白场：九区平均微像\n扣暗 + 全局 CFA 平衡；未除逐像素平场，未去马赛克", fontsize=14)
    fig.savefig(output / "white_microimage_atlas.png", dpi=135)
    plt.close(fig)
    return {"white": str(white_path.resolve()), "matched_dark": str(dark_path.resolve()),
            "global_cfa_parity_medians_dn": parity_medians, "profiles": profiles,
            "meaning": "Old-state full-aperture response only; no independent axial-gap or tilt measurement."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    args.output.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    geometry = json.loads(args.geometry.read_text(encoding="utf-8"))
    centers = np.load(args.baseline / "capture_20261010_162124" / "white_analysis" / "mla_centers_white_candidate_yx.npy")
    nearest = np.rint(centers).astype(np.int32)
    white = white_profiles(args.baseline, centers, args.output)
    response = args.baseline / "multiexposure" / "paired_response_analysis" / "response_assets"
    dark = tifffile.imread(args.baseline / "multiexposure" / "capped_dark_gain0_20261010_165346" / "mean" / "20.tif")
    slope = tifffile.imread(response / "slope_map.tif")
    fits = tifffile.imread(response / "fits_map.tif")
    good = np.isfinite(slope) & (slope > 0) & np.isfinite(fits) & (fits > .99)
    cases = [(offset, flat) for offset in [2, 3] for flat in [False, True]]
    case_names = [f"green_{'flat' if flat else 'no_flat'}_pm{offset}" for offset, flat in cases]
    saved = np.full((len(audit["frames"]), len(cases), 2, 8, 11, 2), np.nan, np.float32)
    results = []
    for i, row in enumerate(audit["frames"]):
        folder = args.audit.parent / "frames" / f"{row['index']:02d}_{Path(row['filename']).stem}"
        reference = np.load(folder / "corners_xy.npy")[4]
        raw = np.fromfile(Path(audit["raw_dir"]) / row["filename"], np.uint8).reshape(4504, 4504)
        out = {"index": row["index"], "filename": row["filename"],
               "pnp_z_m": geometry["frames"][i]["fit_f_k1_pose"]["board_center_xyz_m"][2],
               "old_rgb_flat_pm3_dx": row["horizontal_end_to_end_median_xy_px"][0],
               "cases": {}}
        for j, ((offset, flat), name) in enumerate(zip(cases, case_names)):
            hits = []
            for du in [-offset, offset]:
                gray = green_view(raw, dark, slope, good, nearest, du, flat)
                corners, _ = detect_known_board(gray)
                grid = canonical_grid(corners)
                hits.append(None if grid is None else align_corner_order(grid, reference))
            detected = all(item is not None for item in hits)
            case = {"both_detected": detected}
            if detected:
                saved[i, j] = np.stack(hits)
                case["median_xy_px"] = np.median((hits[1] - hits[0]).reshape(-1, 2), axis=0).tolist()
            out["cases"][name] = case
        results.append(out)
        print(json.dumps({"index": row["index"], "complete_pairs": sum(case["both_detected"] for case in out["cases"].values())}), flush=True)
    np.save(args.output / "green_control_corners_xy.npy", saved)
    regressions = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for name, label in zip(case_names, ["绿色 ±2，不平场", "绿色 ±2，平场", "绿色 ±3，不平场", "绿色 ±3，平场"]):
        subset = [row for row in results if row["cases"][name]["both_detected"]]
        inv_z = 1 / np.array([row["pnp_z_m"] for row in subset])
        dx = np.array([row["cases"][name]["median_xy_px"][0] for row in subset])
        coef = np.polyfit(inv_z, dx, 1)
        regressions[name] = {"complete_pairs": len(subset),
                             "slope_px_m": float(coef[0]), "intercept_px": float(coef[1]),
                             "dx_range_px": [float(dx.min()), float(dx.max())]}
        axes[0].scatter(inv_z, dx, s=18, label=label)
        axes[1].bar(label, abs(coef[0]))
    axes[0].axhline(0, color="gray", linewidth=.7)
    axes[0].set(xlabel="粗标定 PnP 逆距离 / (1/m)", ylabel="左右表观位移 / px",
                title="绿色像素对照：距离信息仍存在")
    axes[0].legend(fontsize=8)
    axes[1].axhline(geometry["theory"]["end_coefficient_with_fitted_spatial_scale_px_m"] * 2 / 3,
                    color="#2563eb", linestyle="--", label="±2 理想薄透镜斜率量级")
    axes[1].axhline(geometry["theory"]["end_coefficient_with_fitted_spatial_scale_px_m"],
                    color="#1e3a8a", linestyle=":", label="±3 理想薄透镜斜率量级")
    axes[1].set(ylabel="位移—逆距离斜率绝对值 / (px·m)", title="平场并非主要差异；角度间距仍未验证")
    axes[1].tick_params(axis="x", labelrotation=16)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.savefig(args.output / "green_processing_controls.png", dpi=145)
    plt.close(fig)
    result = {"status": "ASSEMBLY_INDETERMINATE_NEEDS_APERTURE_AND_PUPIL_TEST",
              "white_profiles": white, "green_controls": results,
              "case_order": case_names, "regressions": regressions,
              "observer": "Actual native green CFA samples; same colour mask at each pair's endpoints; measured samples retained, missing green filled by normalized 3x3 tent; no gamma.",
              "limitations": [
                  "Old white and current board focus states differ; atlas is not a current-state assembly certificate.",
                  "Open-aperture white alone does not identify axial distance or tilt.",
                  "Depth-correlated apparent motion does not alone certify independent pupil views.",
                  "Pupil-mask ratios must use unflattened RAW at fixed exposure/gain, and central field first.",
              ]}
    (args.output / "assembly_inspection.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "regressions": regressions}, indent=2))


if __name__ == "__main__":
    main()
