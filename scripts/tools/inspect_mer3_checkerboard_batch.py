"""Audit native BayerRG8 checkerboard captures with the provisional 7x7 decoder.

Reads source RAW files without changing them. Uses actual CFA labels, the
previous white-phase lattice and declared exposure/gain; estimates no K/D/Z.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

from scripts.tools.inspect_lf_checkerboard_trial import align_corner_order
from scripts.tools.inspect_lf_view_quality import board_metrics
from scripts.tools.render_lf_color_preview import decode_view, display_rgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def canonical_grid(corners):
    if corners is None or corners.shape[:2] not in [(8, 11), (11, 8)]:
        return None
    grid = corners if corners.shape[:2] == (8, 11) else corners.transpose(1, 0, 2)
    if np.mean(np.diff(grid[..., 0], axis=1)) < 0:
        grid = grid[:, ::-1]
    if np.mean(np.diff(grid[..., 1], axis=0)) < 0:
        grid = grid[::-1]
    return grid.copy()


def detect_known_board(gray):
    # The physical board is established as 11x8 inner corners. A 4x4 seed with
    # LARGER can instead select a diagonal pseudo-grid when the board is rolled.
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE
    found, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (11, 8), flags)
    if not found:
        return None, None
    shape = tuple(meta.shape)
    if corners.shape[0] != 88 or shape not in [(8, 11), (11, 8)]:
        raise RuntimeError("Known physical board detection returned an incompatible grid")
    return corners.reshape(*shape, 2), shape


def detection_image(linear_rgb, valid):
    luminance = linear_rgb @ np.array([.2126, .7152, .0722], np.float32)
    lo, hi = np.percentile(luminance[valid], [1, 99])
    gray = np.rint(np.clip((luminance - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return gray, luminance


def sensor_board_stats(raw, centers, grid):
    # Inner-corner quadrilateral, not an axis-aligned box including background.
    xy = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]], np.float32)
    native = cv2.remap(centers, xy[:, 0].reshape(1, 4), xy[:, 1].reshape(1, 4), cv2.INTER_LINEAR).reshape(4, 2)
    polygon = np.rint(native[:, ::-1]).astype(np.int32)
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0) + 1
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, polygon - [x0, y0], 1)
    values = raw[y0:y1, x0:x1][mask > 0]
    return {"native_inner_polygon_xy": polygon.tolist(),
            "raw_saturation_fraction": float(np.mean(values == 255)),
            "raw_zero_fraction": float(np.mean(values == 0)),
            "raw_percentiles_p01_p50_p90_p99_max": np.percentile(values, [1, 50, 90, 99, 100]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exposure-ms", type=float, required=True)
    parser.add_argument("--gain-db", type=float, required=True)
    parser.add_argument("--square-mm", type=float, required=True)
    parser.add_argument("--scope", choices=["sampled9", "all49"], default="sampled9")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    baseline = args.baseline_root
    response = baseline / "multiexposure" / "paired_response_analysis" / "response_assets"
    dark_capture = baseline / "multiexposure" / "capped_dark_gain0_20261010_165346"
    manifest = json.loads((dark_capture / "capture_manifest.json").read_text(encoding="utf-8"))
    if abs(args.gain_db - manifest["gain_db_actual"]) > 1e-6:
        raise ValueError("Declared gain must match the available dark/white capture")
    levels = [row for row in manifest["levels"] if abs(row["actual_exposure_ms"] - args.exposure_ms) < 1e-6]
    if len(levels) != 1 or args.square_mm <= 0:
        raise ValueError("Expected matching dark exposure and positive checker square length")
    dark = tifffile.imread(dark_capture / "mean" / Path(levels[0]["mean_path"]).name)
    slope = tifffile.imread(response / "slope_map.tif")
    fits = tifffile.imread(response / "fits_map.tif")
    centers_path = baseline / "capture_20261010_162124" / "white_analysis" / "mla_centers_white_candidate_yx.npy"
    centers = np.load(centers_path)
    nearest = np.rint(centers).astype(np.int32)
    good = np.isfinite(slope) & (slope > 0) & np.isfinite(fits) & (fits > .99)
    offsets = [(v, u) for v in [-3, 0, 3] for u in [-3, 0, 3]] if args.scope == "sampled9" else [(v, u) for v in range(-3, 4) for u in range(-3, 4)]
    files = sorted(args.raw_dir.glob("*.raw"))
    if not files:
        raise ValueError("No RAW files found")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    frame_directory = output / "frames"
    frame_directory.mkdir(exist_ok=True)
    rows, overlays, all_points = [], [], []
    for index, path in enumerate(files, 1):
        match = re.search(r"_W(\d+)_H(\d+)_FBayerRG8\.raw$", path.name)
        if match is None:
            raise ValueError(f"Unrecognized native RAW filename: {path.name}")
        width, height = map(int, match.groups())
        if (height, width) != slope.shape or path.stat().st_size != height * width:
            raise ValueError(f"RAW size/shape mismatch: {path}")
        raw = np.fromfile(path, np.uint8).reshape(height, width)
        row = {"index": index, "filename": path.name, "bytes": path.stat().st_size,
               "source_format": "native headerless BayerRG8 inferred from filename and exact byte count",
               "global_raw_saturation_fraction": float(np.mean(raw == 255))}
        rgb, valid = decode_view(raw, dark, slope, good, nearest[..., 0], nearest[..., 1])
        rgb /= args.exposure_ms
        gray, luminance = detection_image(rgb, valid)
        white_point = float(np.percentile(luminance[valid], 99))
        preview = display_rgb(rgb, white_point)
        corners, shape = detect_known_board(gray)
        base = canonical_grid(corners)
        row["center_detected_corner_count"] = 0 if corners is None else corners.shape[0] * corners.shape[1]
        row["center_detected_rows_cols"] = None if shape is None else list(shape)
        row["complete_11x8"] = base is not None
        frame_output = frame_directory / f"{index:02d}_{path.stem}"
        frame_output.mkdir(exist_ok=True)
        Image.fromarray(preview).save(frame_output / "center_rgb_preview.png")
        tifffile.imwrite(frame_output / "center_rgb_linear.tif", rgb, photometric="rgb", compression="deflate")
        overlay = preview.copy()
        if base is not None:
            cv2.drawChessboardCorners(overlay, (11, 8), base.reshape(-1, 1, 2), True)
            all_points.append(base.reshape(-1, 2))
            row["board_raw"] = sensor_board_stats(raw, centers, base)
            points = base.reshape(-1, 2)
            row["centroid_xy"] = points.mean(axis=0).tolist()
            row["bbox_xyxy"] = np.r_[points.min(axis=0), points.max(axis=0)].tolist()
            row["inner_hull_area_fraction"] = cv2.contourArea(cv2.convexHull(points)) / np.prod(preview.shape[:2])
            row["inner_corner_margin_px"] = float(min(points[:, 0].min(), points[:, 1].min(), preview.shape[1] - 1 - points[:, 0].max(), preview.shape[0] - 1 - points[:, 1].max()))
            row["square_step_xy_px"] = [float(np.median(np.linalg.norm(np.diff(base, axis=1), axis=2))),
                                         float(np.median(np.linalg.norm(np.diff(base, axis=0), axis=2)))]
            yy, xx = np.mgrid[0:8, 0:11]
            object_xy = np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32) * args.square_mm
            homography, _ = cv2.findHomography(object_xy, points, 0)
            predicted = cv2.perspectiveTransform(object_xy[None], homography)[0]
            denominator = np.c_[object_xy, np.ones(88)] @ homography[2]
            row["homography_fit_rms_px"] = float(np.sqrt(np.mean(np.sum((predicted - points) ** 2, axis=1))))
            row["homography_denominator_ratio"] = float(denominator.max() / denominator.min())
            row["homography_object_mm_to_view_xy"] = homography.tolist()
            row["board_preview_metrics"] = board_metrics(preview, base)
            detections, saved = [], np.full((len(offsets), 8, 11, 2), np.nan, np.float32)
            for view_index, (dv, du) in enumerate(offsets):
                if dv == du == 0:
                    candidate = base
                else:
                    other_rgb, other_valid = decode_view(raw, dark, slope, good,
                                                         nearest[..., 0] + dv, nearest[..., 1] + du)
                    other_gray, _ = detection_image(other_rgb, other_valid)
                    found, _ = detect_known_board(other_gray)
                    candidate = canonical_grid(found)
                matched = None if candidate is None else align_corner_order(candidate, base)
                detection = {"dv": dv, "du": du, "full_grid_detected": matched is not None}
                if matched is not None:
                    saved[view_index] = matched
                    detection["median_xy_displacement_from_center_px"] = np.median((matched - base).reshape(-1, 2), axis=0).tolist()
                detections.append(detection)
            np.save(frame_output / "corners_xy.npy", saved)
            row["sampled_view_detections"] = detections
            row["sampled_full_grid_count"] = sum(item["full_grid_detected"] for item in detections)
            for name, first, second in [("horizontal", (0, -3), (0, 3)), ("vertical", (-3, 0), (3, 0))]:
                a, b = offsets.index(first), offsets.index(second)
                if np.isfinite(saved[[a, b]]).all():
                    row[f"{name}_end_to_end_median_xy_px"] = np.median((saved[b] - saved[a]).reshape(-1, 2), axis=0).tolist()
        Image.fromarray(overlay).save(frame_output / "center_corners.png")
        overlays.append(overlay)
        rows.append(row)
        (frame_output / "frame_audit.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"frame": index, "complete": row["complete_11x8"], "corners": row["center_detected_corner_count"],
                          "sampled_views": row.get("sampled_full_grid_count", 0), "total_sampled": len(offsets),
                          "board_saturation": row.get("board_raw", {}).get("raw_saturation_fraction")}), flush=True)
    tile, label_height, columns = 280, 45, 4
    sheet = Image.new("RGB", (columns * tile, int(np.ceil(len(rows) / columns)) * (tile + label_height)), (23, 28, 35))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for row, overlay in zip(rows, overlays):
        x, y = ((row["index"] - 1) % columns) * tile, ((row["index"] - 1) // columns) * (tile + label_height)
        sheet.paste(Image.fromarray(overlay).resize((tile, tile), Image.Resampling.LANCZOS), (x, y + label_height))
        draw.text((x + 7, y + 3), f"{row['index']:02d} | {row['center_detected_corner_count']} corners | {row.get('sampled_full_grid_count', 0)}/{len(offsets)} views", font=font, fill="white")
        width = row.get("board_preview_metrics", {}).get("edge_width_10_90_px")
        draw.text((x + 7, y + 24), "No full grid" if width is None else f"edge width {width:.2f} px", font=font, fill=(220, 226, 236))
    sheet.save(output / "all20_center_corners.jpg", quality=94)
    complete = [row for row in rows if row["complete_11x8"]]
    summary = {"status": "BATCH_QA_WITH_PROVISIONAL_WHITE_LATTICE", "raw_dir": str(args.raw_dir.resolve()),
               "source_files": len(files), "source_bytes": sum(row["bytes"] for row in rows),
               "declared_by_user": {"exposure_ms": args.exposure_ms, "gain_db": args.gain_db, "checker_square_mm": args.square_mm,
                                    "aperture_changed": False, "focus": "turned toward infinity again; not confirmed identical to white capture"},
               "centers": str(centers_path.resolve()), "response_assets": str(response.resolve()),
               "matched_dark": str((dark_capture / "mean" / Path(levels[0]["mean_path"]).name).resolve()),
               "rgb_pipeline": "native integer lookup + actual CFA masks; matched dark and prior foam slope; spatial tent completion; per-frame centre P99 plus sRGB for previews",
               "corner_observer": "linear RGB luminance, per-view P01/P99 normalization, SB fixed physical 11x8 with NORMALIZE+ACCURACY+EXHAUSTIVE; no LARGER",
               "linear_outputs": "center_rgb_linear.tif preserves pre-display float32 relative values, not untouched sensor RAW",
               "complete_center_frames": len(complete), "sampled_offsets_dv_du": offsets,
               "complete_sampled_grids": sum(row.get("sampled_full_grid_count", 0) for row in rows),
               "requested_sampled_grids": len(files) * len(offsets), "frames": rows,
               "limitations": ["Only declared exposure/gain and filename format available; headerless RAW has no embedded camera metadata.",
                               "Focus was adjusted; old white lattice/flat are provisional and must be revalidated in the new optical state.",
                               "Corner success and homography fit do not certify intrinsic, distortion, microlens centres or metric depth.",
                               "No camera or production calibration settings changed."]}
    if complete:
        combined = np.concatenate(all_points).astype(np.float32)
        hull = cv2.convexHull(combined)
        centroid = np.array([row["centroid_xy"] for row in complete])
        summary["coverage"] = {"corner_hull_fraction_of_image": cv2.contourArea(hull) / (642 * 643),
                               "corner_bbox_xyxy": np.r_[combined.min(axis=0), combined.max(axis=0)].tolist(),
                               "board_center_bbox_xyxy": np.r_[centroid.min(axis=0), centroid.max(axis=0)].tolist(),
                               "square_step_x_range_px": [min(row["square_step_xy_px"][0] for row in complete), max(row["square_step_xy_px"][0] for row in complete)],
                               "homography_denominator_ratio_range": [min(row["homography_denominator_ratio"] for row in complete), max(row["homography_denominator_ratio"] for row in complete)]}
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
        for row in complete:
            pts = np.array(row["bbox_xyxy"])
            axes[0].scatter(row["centroid_xy"][0], row["centroid_xy"][1], s=25)
            axes[0].text(row["centroid_xy"][0] + 4, row["centroid_xy"][1], str(row["index"]), fontsize=8)
        axes[0].plot(hull[:, 0, 0].tolist() + [hull[0, 0, 0]], hull[:, 0, 1].tolist() + [hull[0, 0, 1]], color="gray", linewidth=1)
        axes[0].set_xlim(0, 643); axes[0].set_ylim(642, 0); axes[0].set_aspect("equal")
        axes[0].set_title("Board centres and observed corner hull"); axes[0].set_xlabel("view x [px]"); axes[0].set_ylabel("view y [px]")
        axes[1].plot([row["index"] for row in complete], [row["square_step_xy_px"][0] for row in complete], "o-")
        axes[1].set_title("Apparent 20 mm square size"); axes[1].set_xlabel("capture index"); axes[1].set_ylabel("view px / square")
        for key, component, label in [("horizontal_end_to_end_median_xy_px", 0, "horizontal dx"), ("vertical_end_to_end_median_xy_px", 1, "vertical dy")]:
            subset = [row for row in complete if key in row]
            axes[2].plot([row["index"] for row in subset], [row[key][component] for row in subset], "o-", label=label)
        axes[2].set_title("Apparent motion between angular ends"); axes[2].set_xlabel("capture index"); axes[2].set_ylabel("native view px"); axes[2].legend()
        fig.savefig(output / "batch_coverage_and_motion.png", dpi=140)
        plt.close(fig)
    (output / "batch_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["source_files", "complete_center_frames", "complete_sampled_grids", "requested_sampled_grids", "coverage"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
