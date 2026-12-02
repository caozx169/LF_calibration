"""Inspect all five 20250802 checkerboard groups without fitting calibration.

Source stacks and prior calibration are read only. New corner detections,
coverage statistics and previews go to an explicit audit directory. Ordinal
raw/LF mappings are candidates, not proof of synchronization or a shared rig.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw


GROUPS = [f"checkboard_pose{i}" for i in (1, 2, 3, 6, 7)]
PATTERN = (11, 8)


def display_image(a):
    return np.rint(np.clip(np.nan_to_num(a), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def detect(a):
    gray = display_image(a)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    ok, points = cv2.findChessboardCornersSB(gray, PATTERN, flags)
    method = "OpenCV_SB_gamma_1_over_2.2"
    if not ok:
        lo, hi = np.nanpercentile(a, [0.5, 99.5])
        linear = np.rint(np.clip((np.nan_to_num(a) - lo) / max(hi - lo, 1e-8), 0, 1) * 255).astype(np.uint8)
        ok, points = cv2.findChessboardCornersSB(linear, PATTERN, flags | cv2.CALIB_CB_EXHAUSTIVE)
        method = "OpenCV_SB_linear_percentile_exhaustive"
    return (points.reshape(-1, 2) if ok else None), method


def correlation(a, b):
    a = a[::16, ::16].ravel().astype(float)
    b = b[::16, ::16].ravel().astype(float)
    return float(np.corrcoef(a, b)[0, 1])


def coverage(point_sets, shape):
    h, w = shape
    union = np.zeros((h, w), np.uint8)
    corner_counts = np.zeros((3, 4), int)
    frame_counts = np.zeros((3, 4), int)
    for points in point_sets:
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 3:
            continue
        hull = cv2.convexHull(points.astype(np.float32))
        cv2.fillConvexPoly(union, np.rint(hull[:, 0]).astype(np.int32), 1)
        gx = np.clip((points[:, 0] * 4 / w).astype(int), 0, 3)
        gy = np.clip((points[:, 1] * 3 / h).astype(int), 0, 2)
        np.add.at(corner_counts, (gy, gx), 1)
        for y, x in set(zip(gy.tolist(), gx.tolist())):
            frame_counts[y, x] += 1
    all_points = np.concatenate(point_sets) if point_sets else np.empty((0, 2))
    all_points = all_points[np.isfinite(all_points).all(axis=1)]
    bbox = np.r_[all_points.min(axis=0), all_points.max(axis=0)].tolist() if len(all_points) else None
    result = {
        "shape_hw": [h, w], "contributing_frames": len(point_sets),
        "inner_corner_hull_union_fraction": float(union.mean()),
        "corner_bbox_xyxy_zero_based": bbox,
        "normalized_grid_rows_cols": [3, 4],
        "corners_per_cell": corner_counts.tolist(), "frames_per_cell": frame_counts.tolist(),
        "boundary": "Union of detected inner-corner hulls; not full printed-board area or full-field calibration support. Grid is normalized 3x4, not a chosen production block_size.",
    }
    return result, union


def coverage_panel(title, points, shape):
    result, union = coverage(points, shape)
    h, w = shape
    canvas = np.full((h, w, 3), 242, np.uint8)
    canvas[union > 0] = [212, 235, 222]
    for xy in points:
        for x, y in xy[np.isfinite(xy).all(axis=1)]:
            cv2.circle(canvas, (round(float(x)), round(float(y))), 1, (40, 100, 180), -1)
    for row in range(3):
        for col in range(4):
            x, y = round(col * w / 4), round(row * h / 3)
            cv2.rectangle(canvas, (x, y), (round((col + 1) * w / 4) - 1, round((row + 1) * h / 3) - 1), (160, 160, 160), 1)
            text = f"{result['frames_per_cell'][row][col]} frames"
            cv2.putText(canvas, text, (x + 8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    preview = Image.fromarray(canvas).resize((518, 388))
    panel = Image.new("RGB", (518, 425), "white")
    panel.paste(preview, (0, 37))
    ImageDraw.Draw(panel).text((9, 8), f"{title}: inner-hull union {result['inner_corner_hull_union_fraction']:.1%}", fill="black")
    return result, panel


def live_path(path, repo):
    p = Path(path)
    if p.is_file():
        return p
    old = repo / "tmp"
    try:
        return repo / "runs" / p.relative_to(old)
    except ValueError:
        return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("E:/rawdata/20250802"))
    parser.add_argument("--dataset", type=Path, default=Path("D:/BBNC/Dataset/20250802"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-detections", action="store_true", help="Reuse this audit's saved SB detections when regenerating statistics/previews")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    previous = repo / "runs/calibration/20260930_all_sl"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames_dir = output / "frames"
    frames_dir.mkdir(exist_ok=True)
    cv2.setNumThreads(4)
    aggregate = output / "current_SB_corners_zero_based.npz"
    cached = np.load(aggregate) if args.reuse_detections and aggregate.is_file() else None
    matlab_path = output / "matlab_center_detection.json"
    matlab = json.loads(matlab_path.read_text(encoding="utf-8")) if matlab_path.is_file() else None
    matlab_by_key = {f"{x['group']}/{x['processed_stem']}": x for x in matlab["frames"]} if matlab else {}
    camera_all = json.loads((previous / "camera_observations.json").read_text(encoding="utf-8"))
    camera = next(x for x in camera_all["datasets"] if x["dataset"] == "20250802")
    historical = {}
    for item in camera["sourceAudit"] + camera["poses"] + camera["auxiliaryObservations"]:
        key = item.get("slKey")
        if key and item.get("finitePointCount", 0) > historical.get(key, {}).get("finitePointCount", 0):
            historical[key] = item
    result = {
        "operation": "All 84 LF stacks x nine chosen pages (SB), fresh MATLAB center detections when present, existing SL detection/depth and spatial coverage audit; no K/D/T/disparity/field fit",
        "fresh_matlab_center_detection_file": str(matlab_path) if matlab else None,
        "raw_root": str(args.raw_root), "processed_root": str(args.dataset),
        "pattern_inner_cols_rows": [11, 8], "existing_pose3_nominal_square_mm": 40,
        "nominal_boundary": "40 mm is retained pose3 WorldPoints; other groups have SL spacing measurements near 40 mm but no independent nominal-source binding in prior export.",
        "pairing_boundary": "Raw sample to processed LF is ordinal candidate only, except pose3 gray comparison against old and redecoded SL. Same raw directory contains BMP/MPDAT, but synchronization is not certified.",
        "groups": [], "frames": [],
    }
    npz_arrays = {}
    center_arrays = {}
    all_coverage_points = []
    panels = []
    angular_coverage = [[] for _ in range(9)]
    shape = None
    for group in GROUPS:
        raw_samples = sorted(p for p in (args.raw_root / group).iterdir() if p.is_dir())
        stacks = sorted((args.dataset / "lf" / group / "chosenviews").glob("*.tif"))
        raw_stacks = sorted((args.dataset / "raw/lf" / group).glob("*.tif"))
        if not (len(raw_samples) == len(stacks) == len(raw_stacks)):
            raise ValueError(f"Ordinal inventory mismatch: {group}")
        sl_root = previous / "decoded_cache" / f"E_20250802__{group}" / "checkerboard"
        sl_summary = json.loads((previous / f"E_20250802__{group}" / "sl_native/summary.json").read_text(encoding="utf-8"))
        sl_by_stem = {x["key"].split("/")[-1]: x for x in sl_summary["samples"]}
        group_points, contact_tiles, matched_pages = [], [], None
        group_rows = []
        for index, (source, stack_path, raw_stack) in enumerate(zip(raw_samples, stacks, raw_stacks)):
            with tifffile.TiffFile(stack_path) as tf:
                if len(tf.pages) != 9:
                    raise ValueError(f"Expected 9 chosen pages: {stack_path}")
                views = [p.asarray() for p in tf.pages]
            shape = views[4].shape
            with tifffile.TiffFile(raw_stack) as tf:
                raw_page_count = len(tf.pages)
                raw81_complete = raw_page_count == 81 and tf.pages[40].shape == shape
                center_corr = correlation(views[4], tf.pages[40].asarray()) if raw81_complete else None
                if index == 0 and raw81_complete:
                    raw_samples_small = [p.asarray()[::16, ::16].ravel() for p in tf.pages]
                    raw_samples_small = np.stack(raw_samples_small)
                    combined = np.concatenate([raw_samples_small, np.stack([v[::16, ::16].ravel() for v in views])])
                    corrs = np.corrcoef(combined)[81:, :81]
                    matches = corrs.argmax(axis=1)
                    matched_pages = {"raw_page_indices_1based": (matches + 1).tolist(), "correlation": corrs[np.arange(9), matches].tolist(), "verified_on": str(stack_path), "boundary": "Maximum sampled intensity correlation on one frame per group; angular mapping is not promoted as an exact extraction manifest."}
            current = []
            methods = []
            for vi, image in enumerate(views):
                checkpoint = frames_dir / f"{group}__{stack_path.stem}_SB.npz"
                if cached is None and not (args.reuse_detections and checkpoint.is_file()):
                    xy, method = detect(image)
                else:
                    candidate = cached[f"{group}__{stack_path.stem}"][vi] if cached is not None else np.load(checkpoint)["corners"][vi]
                    xy = candidate if np.isfinite(candidate).all() else None
                    method = "reused_this_audit_SB_detection"
                methods.append(method if xy is not None else "not_detected")
                current.append(xy)
                if xy is not None:
                    angular_coverage[vi].append(xy)
            key = f"{group}/{stack_path.stem}"
            old = historical.get(key, {})
            fresh_matlab = matlab_by_key.get(key, {})
            best = current[4]
            center_source = methods[4]
            if fresh_matlab.get("complete_expected_88"):
                best = np.asarray(fresh_matlab["points_matlab_xy_1based"], dtype=float) - 1
                if best.shape != (88, 2) or not np.isfinite(best).all():
                    raise ValueError(f"Invalid MATLAB full-grid output: {key}")
                if not ((best >= 0).all() and (best[:, 0] < shape[1]).all() and (best[:, 1] < shape[0]).all()):
                    raise ValueError(f"Out-of-frame MATLAB full-grid output: {key}")
                center_source = "fresh_MATLAB_expected_11x8_1based_to_0based"
            # Prior auto-grid observations include false grids on robot fences.
            # They remain metadata only, never coverage or calibration inputs.
            if best is not None:
                group_points.append(best)
                all_coverage_points.append(best)
                center_arrays[f"{group}__{stack_path.stem}"] = best
            saved = np.full((9, 88, 2), np.nan, np.float32)
            for vi, xy in enumerate(current):
                if xy is not None:
                    saved[vi] = xy
            npz_arrays[f"{group}__{stack_path.stem}"] = saved
            np.savez_compressed(frames_dir / f"{group}__{stack_path.stem}_SB.npz", corners=saved)
            sl = sl_by_stem[source.name]
            gray_path = sl_root / f"{source.name}.png"
            xyz_paths = [sl_root / f"{source.name}_{axis}.tif" for axis in "xyz"]
            old_gray = args.dataset / "raw/depth" / group / f"{stack_path.stem}.png"
            gray_equal = None
            if old_gray.is_file() and gray_path.is_file():
                gray_equal = bool(np.array_equal(cv2.imread(str(old_gray), 0), cv2.imread(str(gray_path), 0)))
            row = {
                "group": group, "processed_stem": stack_path.stem, "candidate_raw_sample": source.name,
                "source_directory": str(source), "bmp_paths": [str(x) for x in source.glob("*.bmp")],
                "mpdat_paths": [str(x) for x in source.glob("*.mpdat")], "lf_stack": str(stack_path),
                "raw81_stack": str(raw_stack), "raw_stack_pages_live": raw_page_count, "raw81_complete_live": raw81_complete,
                "image_shape_hw": list(shape), "center_raw40_chosen4_intensity_correlation": center_corr,
                "chosen_page_detected": [x is not None for x in current], "detector_per_chosen_page": methods,
                "current_center_full_88": current[4] is not None,
                "fresh_matlab_center_full_88": fresh_matlab.get("complete_expected_88", False),
                "fresh_matlab_center_finite_corners": fresh_matlab.get("finite_corners"),
                "fresh_matlab_board_size_squares": fresh_matlab.get("board_size_squares"),
                "retained_center_finite_corners": old.get("finitePointCount", 0),
                "retained_center_usage": "metadata_only_not_used_in_coverage",
                "coverage_center_source": center_source, "coverage_center_corners": len(best) if best is not None else 0,
                "sl_cache_complete_live": gray_path.is_file() and all(p.is_file() for p in xyz_paths),
                "sl_detected_retained": sl.get("detected", False), "sl_detected_corners_retained": sl.get("corners", 0),
                "sl_valid_corners_retained": sl.get("valid_corners", 0), "sl_corner_z_mm_retained": sl.get("corner_z"),
                "old_SL_gray_equal_redecoded_candidate": gray_equal,
                "sl_measurement_npz_live": str(live_path(sl["output_npz"], repo)) if sl.get("output_npz") else None,
            }
            result["frames"].append(row)
            group_rows.append(row)
            gray = display_image(views[4])
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            if best is not None:
                for x, y in best:
                    cv2.circle(rgb, (round(float(x)), round(float(y))), 2, (255, 65, 25), -1)
            Image.fromarray(rgb).save(frames_dir / f"{group}__{stack_path.stem}_center.png")
            tile = Image.new("RGB", (310, 257), "white")
            tile.paste(Image.fromarray(rgb).resize((310, 232)), (0, 25))
            ImageDraw.Draw(tile).text((6, 5), f"{stack_path.stem} / raw {source.name}: LF {row['coverage_center_corners']}, SL {row['sl_detected_corners_retained']}", fill="black")
            contact_tiles.append(tile)
            if index % 5 == 0 or index == len(stacks) - 1:
                print(json.dumps({"group": group, "frames_done": index + 1, "total": len(stacks)}, ensure_ascii=False), flush=True)
        cols = 4
        rows = (len(contact_tiles) + cols - 1) // cols
        contact = Image.new("RGB", (cols * 310, rows * 257), "#dcdcdc")
        for i, tile in enumerate(contact_tiles):
            contact.paste(tile, ((i % cols) * 310, (i // cols) * 257))
        contact.save(output / f"{group}_all_centers.jpg", quality=90)
        cov, panel = coverage_panel(group, group_points, shape)
        panels.append(panel)
        z_medians = [x["sl_corner_z_mm_retained"]["median"] for x in group_rows if x["sl_corner_z_mm_retained"]]
        result["groups"].append({
            "group": group, "frames": len(stacks), "current_center_full_88": sum(x["current_center_full_88"] for x in group_rows),
            "retained_center_full_88": sum(x["retained_center_finite_corners"] == 88 for x in group_rows),
            "fresh_matlab_center_full_88": sum(x["fresh_matlab_center_full_88"] for x in group_rows),
            "best_center_full_88": sum(x["coverage_center_corners"] == 88 for x in group_rows),
            "best_center_partial": sum(0 < x["coverage_center_corners"] < 88 for x in group_rows),
            "current_all9_complete_frames": sum(all(x["chosen_page_detected"]) for x in group_rows),
            "raw81_complete_live": sum(x["raw81_complete_live"] for x in group_rows),
            "current_view_successes": np.array([x["chosen_page_detected"] for x in group_rows]).sum(axis=0).tolist(),
            "sl_cache_complete_live": sum(x["sl_cache_complete_live"] for x in group_rows),
            "sl_detected_retained": sum(x["sl_detected_retained"] for x in group_rows),
            "sl_full88_retained": sum(x["sl_detected_corners_retained"] == 88 for x in group_rows),
            "candidate_full88_pairs": sum(x["coverage_center_corners"] == 88 and x["sl_detected_corners_retained"] == 88 for x in group_rows),
            "sl_frame_median_z_range_mm": [min(z_medians), max(z_medians)] if z_medians else None,
            "chosen_to_raw_page_correlation_mapping": matched_pages, "coverage": cov,
        })
    merged, panel = coverage_panel("ALL GROUPS (shared optical state unproven)", all_coverage_points, shape)
    panels.append(panel)
    result["merged_coverage_conditional_on_shared_optical_state"] = merged
    result["per_chosen_page_current_coverage"] = [coverage(p, shape)[0] for p in angular_coverage]
    montage = Image.new("RGB", (518 * 2, 425 * 3), "white")
    for i, panel in enumerate(panels):
        montage.paste(panel, ((i % 2) * 518, (i // 2) * 425))
    montage.save(output / "coverage_all_groups.png")
    np.savez_compressed(output / "current_SB_corners_zero_based.npz", **npz_arrays)
    np.savez_compressed(output / "accepted_center_corners_zero_based.npz", **center_arrays)
    (output / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    csv_keys = ["group", "processed_stem", "candidate_raw_sample", "lf_stack", "current_center_full_88", "retained_center_finite_corners", "coverage_center_corners", "sl_cache_complete_live", "sl_detected_corners_retained", "sl_valid_corners_retained", "old_SL_gray_equal_redecoded_candidate"]
    with (output / "frame_inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, csv_keys)
        writer.writeheader()
        writer.writerows({k: row[k] for k in csv_keys} for row in result["frames"])
    print(json.dumps({"output": str(output), "groups": [{k: v for k, v in g.items() if k not in ("coverage", "chosen_to_raw_page_correlation_mapping")} for g in result["groups"]], "merged_coverage": merged}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
