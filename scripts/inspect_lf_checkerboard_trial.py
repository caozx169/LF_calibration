"""Trial grayscale LF decode and chessboard detection using white-phase centers.

This does not calibrate intrinsics, refine optical axes, or reconstruct RGB.
Chessboard detections use only actual captured sensor data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile


def normalize(image, low, high):
    return np.clip((np.nan_to_num(image) - low) * 255 / max(high - low, 1e-6), 0, 255).astype(np.uint8)


def detect(image, pattern):
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    if pattern is None:
        flags |= cv2.CALIB_CB_LARGER | cv2.CALIB_CB_EXHAUSTIVE
    found, corners, meta = cv2.findChessboardCornersSBWithMeta(image, pattern or (4, 4), flags)
    if not found:
        return None, None
    shape = tuple(meta.shape) if meta is not None else tuple(reversed(pattern))
    if corners.shape[0] != shape[0] * shape[1]:
        raise RuntimeError("Detector metadata and corner count disagree")
    return corners.reshape(shape[0], shape[1], 2), shape


def align_corner_order(candidate, reference):
    orders = []
    for grid in [candidate, candidate.transpose(1, 0, 2)]:
        if grid.shape != reference.shape:
            continue
        for rows in [grid, grid[::-1]]:
            orders.extend([rows, rows[:, ::-1]])
    if not orders:
        return None
    return min(orders, key=lambda item: np.median(np.linalg.norm(item - reference, axis=2))).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--white-capture", type=Path, required=True)
    parser.add_argument("--response-assets", type=Path, required=True)
    parser.add_argument("--dark-capture", type=Path, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angular-size", type=int, default=7)
    parser.add_argument("--pattern", type=int, nargs=2, metavar=("COLS", "ROWS"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    white = json.loads((args.white_capture / "capture_manifest.json").read_text(encoding="utf-8"))
    dark = json.loads((args.dark_capture / "capture_manifest.json").read_text(encoding="utf-8"))
    if metadata["features"]["Gain"] != white["gain_db_actual"] or dark["gain_db_actual"] != white["gain_db_actual"]:
        raise ValueError("Scene and paired white/dark gains must match")
    if metadata["features"]["DeviceSerialNumber"] != white["serial"] or dark["serial"] != white["serial"]:
        raise ValueError("Scene and white/dark serial numbers must match")
    raw = tifffile.imread(args.raw)
    slope = tifffile.imread(args.response_assets / "slope_map.tif")
    r2 = tifffile.imread(args.response_assets / "fits_map.tif")
    centers = np.load(args.centers)
    exposure_ms = metadata["features"]["ExposureTime"] / 1000
    dark_level = min(dark["levels"], key=lambda item: abs(item["actual_exposure_ms"] - exposure_ms))
    if abs(dark_level["actual_exposure_ms"] - exposure_ms) > 1e-5:
        raise ValueError("A dark image with exactly the scene exposure is required")
    dark_mean = tifffile.imread(args.dark_capture / "mean" / Path(dark_level["mean_path"]).name)
    if raw.ndim != 2 or raw.dtype != np.uint8 or raw.shape != slope.shape or slope.shape != dark_mean.shape:
        raise ValueError("Expected matching native BayerRG8 scene and response-map shapes")
    if args.angular_size % 2 != 1 or centers.ndim != 3 or centers.shape[2] != 2:
        raise ValueError("Expected odd angular size and [rows,cols,(y,x)] centers")
    good = np.isfinite(slope) & (slope > 0) & np.isfinite(r2) & (r2 > .99)
    signal = np.zeros(raw.shape, np.float32)
    signal[good] = (raw[good].astype(np.float32) - dark_mean[good]) / (slope[good] * exposure_ms)
    good_float = good.astype(np.float32)
    margin = args.angular_size // 2
    views, validity, offsets = [], [], []
    for dv in range(-margin, margin + 1):
        for du in range(-margin, margin + 1):
            map_y, map_x = centers[..., 0] + dv, centers[..., 1] + du
            value = cv2.remap(signal, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            weight = cv2.remap(good_float, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid = weight >= .999
            value[~valid] = np.nan
            views.append(value)
            validity.append(valid)
            offsets.append([dv, du])
    stack = np.stack(views)
    masks = np.stack(validity)
    center_index = len(views) // 2
    center = stack[center_index]
    low, high = np.nanpercentile(center, [1, 99])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output / "gray_trial_views.tif", stack, photometric="minisblack")
    tifffile.imwrite(output / "gray_trial_validity.tif", masks.astype(np.uint8), photometric="minisblack")
    images = [normalize(view, low, high) for view in views]
    base_corners, base_shape = detect(images[center_index], tuple(args.pattern) if args.pattern else None)
    # With an unspecified physical pattern, independently detect the visible
    # rectangular subgrid. A clipped visible grid is not an exact board size.
    pattern = tuple(args.pattern) if args.pattern else None
    detections = []
    corner_arrays = []
    for index, ((dv, du), image) in enumerate(zip(offsets, images)):
        if index == center_index:
            corners, shape = base_corners, base_shape
        else:
            corners, shape = detect(image, pattern)
        row = {"index": index, "dv": dv, "du": du, "detected": corners is not None}
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if corners is not None:
            row["corners_shape_rows_cols"] = list(shape)
            row["corner_count"] = int(corners.shape[0] * corners.shape[1])
            row["board_corner_bbox_xy"] = [corners[..., 0].min().item(), corners[..., 1].min().item(),
                                           corners[..., 0].max().item(), corners[..., 1].max().item()]
            cv2.drawChessboardCorners(overlay, (shape[1], shape[0]), corners.reshape(-1, 1, 2), True)
            if base_corners is not None:
                aligned = align_corner_order(corners, base_corners)
                if aligned is not None:
                    delta = aligned - base_corners
                    row["median_displacement_from_center_xy_px"] = np.median(delta.reshape(-1, 2), axis=0).tolist()
                    row["displacement_spread_p95_about_median_px"] = float(np.percentile(np.linalg.norm(delta - np.median(delta.reshape(-1, 2), axis=0), axis=2), 95))
        corner_arrays.append(corners)
        detections.append(row)
        if index % args.angular_size == 0:
            print(json.dumps({"event": "angular_row", "completed_views": index + 1,
                              "detected_so_far": sum(item["detected"] for item in detections)}), flush=True)
        if index == center_index:
            cv2.imwrite(str(output / "center_trial_gray.png"), image)
            cv2.imwrite(str(output / "center_trial_corners.png"), overlay)
        images[index] = overlay
    if base_shape is not None:
        saved = np.full((len(views), base_shape[0], base_shape[1], 2), np.nan, np.float32)
        for index, corners in enumerate(corner_arrays):
            if corners is not None:
                aligned = align_corner_order(corners, base_corners)
                if aligned is not None:
                    saved[index] = aligned
        np.save(output / "trial_corners_xy.npy", saved)
    thumbnail_side = 250
    tile_height = thumbnail_side + 28
    montage = np.full((tile_height * args.angular_size, thumbnail_side * args.angular_size, 3), 245, np.uint8)
    for index, image in enumerate(images):
        row, col = divmod(index, args.angular_size)
        tile = cv2.resize(image, (thumbnail_side, thumbnail_side), interpolation=cv2.INTER_AREA)
        montage[row * tile_height + 28:(row + 1) * tile_height, col * thumbnail_side:(col + 1) * thumbnail_side] = tile
        label = f"dv={offsets[index][0]:+d}, du={offsets[index][1]:+d}: " + (str(detections[index]["corner_count"]) + " corners" if detections[index]["detected"] else "not detected")
        cv2.putText(montage, label, (col * thumbnail_side + 7, row * tile_height + 20), cv2.FONT_HERSHEY_SIMPLEX, .42, (10, 10, 10), 1, cv2.LINE_AA)
    cv2.imwrite(str(output / "all49_trial_corners.jpg"), montage)
    summary = {"status": "TRIAL_GRAY_DECODE_AND_DETECTION_ONLY", "raw_path": str(args.raw.resolve()),
               "exposure_ms": exposure_ms, "gain_db": white["gain_db_actual"], "raw_saturation_fraction": float((raw == 255).mean()),
               "gray_view_shape_h_w": list(center.shape), "sensor_response_valid_fraction": float(good.mean()),
               "gray_formula": "remap((scene_raw - matched_dark_mean) / (foam_response_slope_DN_per_ms * exposure_ms))",
               "centers": str(args.centers.resolve()), "angular_offsets_dv_du": offsets,
               "grayscale_display_shared_percentiles": [float(low), float(high)],
               "center_corner_shape_rows_cols": list(base_shape) if base_shape is not None else None,
               "detected_views": sum(item["detected"] for item in detections), "views": detections,
               "limitations": ["White-phase centers remain provisional; no geometric calibration performed.",
                               "Foam response correction is a grayscale diagnostic, not RGB demosaicing.",
                               "No checker square length assumed; no metric depth or camera intrinsics estimated.",
                               "Single captured pose does not establish calibration coverage or held-out reprojection accuracy."]}
    (output / "checkerboard_trial.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["status", "raw_saturation_fraction", "gray_view_shape_h_w",
                     "center_corner_shape_rows_cols", "detected_views", "exposure_ms", "gain_db"]}), flush=True)


if __name__ == "__main__":
    main()
