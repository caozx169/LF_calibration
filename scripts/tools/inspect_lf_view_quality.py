"""Compare the current 49-view previews and extract actual horizontal/vertical EPIs.

Single-pose diagnostic measurements, not camera MTF or validated optical depth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def edge_width(profile):
    left, right = np.mean(profile[:3]), np.mean(profile[-3:])
    if abs(right - left) < .01:
        return None
    normalized = (profile - left) / (right - left)
    normalized = np.maximum.accumulate(normalized)
    if normalized[0] >= .1 or normalized[-1] < .9:
        return None
    locations = np.arange(len(profile), dtype=np.float32)
    return float(np.interp(.9, normalized, locations) - np.interp(.1, normalized, locations))


def board_metrics(view, corner_grid):
    # Standardize the grid axes only for this measurement ROI.
    if np.median(np.abs(np.diff(corner_grid[..., 0], axis=0))) > np.median(np.abs(np.diff(corner_grid[..., 0], axis=1))):
        corner_grid = corner_grid.transpose(1, 0, 2)
    rows, cols = corner_grid.shape[:2]
    cell = 24
    yy, xx = np.mgrid[1:rows + 1, 1:cols + 1]
    destination = np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32) * cell
    transform, _ = cv2.findHomography(corner_grid.reshape(-1, 2), destination, 0)
    normalized = view.astype(np.float32) / 255
    linear = np.where(normalized <= .04045, normalized / 12.92,
                       ((normalized + .055) / 1.055) ** 2.4)
    rectified = cv2.warpPerspective(linear, transform, ((cols + 1) * cell, (rows + 1) * cell))
    luminance = rectified @ np.array([.2126, .7152, .0722], np.float32)
    patch_rgb, parity, patch_noise = [], [], []
    for row in range(1, rows):
        for col in range(1, cols):
            region = rectified[row * cell + 6:row * cell + 18, col * cell + 6:col * cell + 18]
            patch_rgb.append(np.median(region.reshape(-1, 3), axis=0))
            parity.append((row + col) % 2)
            values = region @ np.array([.2126, .7152, .0722], np.float32)
            patch_noise.append(float(np.std(values) / max(np.mean(values), 1e-6)))
    patch_rgb = np.array(patch_rgb)
    parity = np.array(parity)
    patch_luminance = patch_rgb @ np.array([.2126, .7152, .0722], np.float32)
    white_parity = int(np.median(patch_luminance[parity == 1]) > np.median(patch_luminance[parity == 0]))
    white = parity == white_parity
    white_level = float(np.median(patch_luminance[white]))
    black_level = float(np.median(patch_luminance[~white]))
    widths_x, widths_y = [], []
    pitch_x = float(np.median(np.linalg.norm(np.diff(corner_grid, axis=1), axis=2)))
    pitch_y = float(np.median(np.linalg.norm(np.diff(corner_grid, axis=0), axis=2)))
    for row in range(1, rows):
        y = round((row + .5) * cell)
        for col in range(2, cols):
            x = col * cell
            width = edge_width(luminance[y - 3:y + 4, x - 10:x + 11].mean(axis=0))
            if width is not None:
                widths_x.append(width * pitch_x / cell)
    for col in range(1, cols):
        x = round((col + .5) * cell)
        for row in range(2, rows):
            y = row * cell
            width = edge_width(luminance[y - 10:y + 11, x - 3:x + 4].mean(axis=1))
            if width is not None:
                widths_y.append(width * pitch_y / cell)
    return {
        "edge_width_10_90_px": float(np.median(widths_x + widths_y)),
        "edge_width_x_px": float(np.median(widths_x)),
        "edge_width_y_px": float(np.median(widths_y)),
        "measured_edges": len(widths_x) + len(widths_y),
        "white_gray_spatial_cv": float(np.median(np.array(patch_noise)[white])),
        "white_rgb_channel_spread": float(np.median(np.ptp(patch_rgb[white], axis=1) / np.mean(patch_rgb[white], axis=1))),
        "white_mean_rgb_linear": np.median(patch_rgb[white], axis=0).tolist(),
        "michelson_contrast": (white_level - black_level) / (white_level + black_level),
    }


def track_region(images, roi, design):
    x0, y0, x1, y1 = roi
    mask = np.zeros(images.shape[1:], np.uint8)
    mask[y0:y1, x0:x1] = 255
    points = cv2.goodFeaturesToTrack(images[24], maxCorners=80, qualityLevel=.01,
                                     minDistance=7, mask=mask, blockSize=7)
    result = {"roi_xyxy": list(roi), "detected_features": 0 if points is None else len(points)}
    if points is None:
        result["status"] = "NO_FEATURES"
        return result
    tracks, usable, errors = [], [], []
    parameters = dict(winSize=(25, 25), maxLevel=2,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001))
    for image in images:
        tracked, status, error = cv2.calcOpticalFlowPyrLK(images[24], image, points, None, **parameters)
        backward, back_status, _ = cv2.calcOpticalFlowPyrLK(image, images[24], tracked, None, **parameters)
        fb_error = np.linalg.norm(backward - points, axis=2).ravel()
        valid = (status.ravel() > 0) & (back_status.ravel() > 0) & (fb_error < .25) & (error.ravel() < 15)
        tracks.append(tracked.reshape(-1, 2))
        usable.append(valid)
        errors.append(fb_error)
    tracks, usable, errors = np.array(tracks), np.array(usable), np.array(errors)
    stable = usable.all(axis=0)
    result["stable_all_49"] = int(stable.sum())
    if stable.sum() < 4:
        result["status"] = "INSUFFICIENT_RELIABLE_TRACKS"
        return result
    tracks = tracks[:, stable]
    fit = np.linalg.lstsq(design, tracks.reshape(49, -1), rcond=None)[0].reshape(3, -1, 2)
    model = (design @ fit.reshape(3, -1)).reshape(49, -1, 2)
    result.update({
        "status": "APPARENT_IMAGE_DISPLACEMENT_ONLY",
        "slope_xy_per_u": np.median(fit[1], axis=0).tolist(),
        "slope_xy_per_v": np.median(fit[2], axis=0).tolist(),
        "fit_residual_median_norm_px": float(np.median(np.linalg.norm(tracks - model, axis=2))),
        "forward_backward_median_px": float(np.median(errors[:, stable])),
        "horizontal_extremes_median_xy_px": np.median(tracks[27] - tracks[21], axis=0).tolist(),
        "vertical_extremes_median_xy_px": np.median(tracks[45] - tracks[3], axis=0).tolist(),
        "horizontal_centerline_median_xy_by_u": np.median(tracks[21:28] - tracks[24], axis=1).tolist(),
        "vertical_centerline_median_xy_by_v": np.median(tracks[3::7] - tracks[24], axis=1).tolist(),
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    source = args.capture
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rgb = tifffile.imread(source / "color_preview" / "rgb_trial_views.tif")
    gray = tifffile.imread(source / "trial_decode" / "gray_trial_views.tif")
    corners = np.load(source / "trial_decode" / "trial_corners_xy.npy")
    decoding = json.loads((source / "trial_decode" / "checkerboard_trial.json").read_text())
    color_metadata = json.loads((source / "color_preview" / "color_preview.json").read_text())
    offsets = np.array(decoding["angular_offsets_dv_du"], dtype=np.float32)
    if rgb.shape != (49, 642, 643, 3) or gray.shape != (49, 642, 643) or not np.isfinite(corners).all():
        raise ValueError("Expected the complete 49-view checkerboard trial assets")
    slope = tifffile.imread(Path(color_metadata["response_assets"]) / "slope_map.tif")
    centers = np.rint(np.load(color_metadata["centers"])).astype(np.int32)
    center_board = corners[24].reshape(-1, 2)
    x0, y0 = np.floor(center_board.min(axis=0)).astype(int)
    x1, y1 = np.ceil(center_board.max(axis=0)).astype(int)
    native_board = centers[y0:y1 + 1, x0:x1 + 1]
    metrics, responses = [], []
    for index, (dv, du) in enumerate(offsets.astype(int)):
        row = board_metrics(rgb[index], corners[index])
        row.update({"index": index, "tiff_page": index + 1, "dv": int(dv), "du": int(du),
                    "radius_chebyshev": int(max(abs(dv), abs(du)))})
        yy, xx = native_board[..., 0] + dv, native_board[..., 1] + du
        red = (yy % 2 == 0) & (xx % 2 == 0)
        blue = (yy % 2 == 1) & (xx % 2 == 1)
        masks = [red, ~(red | blue), blue]
        response = slope[yy, xx]
        responses.append([float(np.median(response[m & np.isfinite(response) & (response > 0)])) for m in masks])
        metrics.append(row)
    responses = np.array(responses)
    for row, response in zip(metrics, responses):
        row["foam_response_vs_center_rgb"] = (response / responses[24]).tolist()
        row["foam_response_vs_center_mean"] = float(np.mean(response / responses[24]))
    groups = {}
    measured_keys = ["edge_width_10_90_px", "white_rgb_channel_spread", "white_gray_spatial_cv",
                     "michelson_contrast", "foam_response_vs_center_mean"]
    for radius in range(4):
        subset = [row for row in metrics if row["radius_chebyshev"] == radius]
        groups[str(radius)] = {"views": len(subset), **{key: float(np.median([row[key] for row in subset])) for key in measured_keys}}
    design = np.c_[np.ones(49), offsets[:, 1], offsets[:, 0]]
    points = corners.reshape(49, -1, 2)
    fit = np.linalg.lstsq(design, points.reshape(49, -1), rcond=None)[0].reshape(3, -1, 2)
    model = (design @ fit.reshape(3, -1)).reshape(49, -1, 2)
    disparity = {
        "chessboard_sb": {"points": 88,
            "slope_xy_per_u": np.median(fit[1], axis=0).tolist(),
            "slope_xy_per_v": np.median(fit[2], axis=0).tolist(),
            "fit_residual_median_norm_px": float(np.median(np.linalg.norm(points - model, axis=2))),
            "horizontal_extremes_median_xy_px": np.median(points[27] - points[21], axis=0).tolist(),
            "vertical_extremes_median_xy_px": np.median(points[45] - points[3], axis=0).tolist(),
            "horizontal_centerline_median_xy_by_u": np.median(points[21:28] - points[24], axis=1).tolist(),
            "vertical_centerline_median_xy_by_v": np.median(points[3::7] - points[24], axis=1).tolist(),
        }
    }
    low, high = decoding["grayscale_display_shared_percentiles"]
    images = np.rint(np.clip((np.nan_to_num(gray) - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    for name, roi in [("foreground_lk", (165, 525, 390, 638)),
                       ("chessboard_lk", (198, 314, 418, 465)),
                       ("background_lk", (90, 75, 465, 230))]:
        disparity[name] = track_region(images, roi, design)
    lf = gray.reshape(7, 7, 642, 643)
    horizontal_rows, vertical_cols = [318, 586, 174], [202, 295, 315]
    h_epi = np.stack([lf[3, :, y, :] for y in horizontal_rows])
    v_epi = np.stack([lf[:, 3, :, x] for x in vertical_cols])
    tifffile.imwrite(output / "horizontal_epi_gray.tif", h_epi, photometric="minisblack")
    tifffile.imwrite(output / "vertical_epi_gray.tif", v_epi, photometric="minisblack")
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.7), constrained_layout=True)
    for row, (name, region_h, region_v) in enumerate([
            ("Chessboard", (205, 275), (310, 382)), ("Foreground / paper", (235, 335), (540, 634))]):
        h, v = h_epi[row, :, region_h[0]:region_h[1]], v_epi[row, :, region_v[0]:region_v[1]]
        lo, hi = np.nanpercentile(np.r_[h.ravel(), v.ravel()], [2, 98])
        for col, (value, region, angular_axis, spatial_axis) in enumerate([
                (h, region_h, "u", "x"), (v, region_v, "v", "y")]):
            axis = axes[row, col]
            axis.imshow(value, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest",
                        extent=[region[0] - .5, region[1] - .5, 3.5, -3.5])
            axis.set_title(f"{name}: {'horizontal' if col == 0 else 'vertical'} EPI")
            axis.set_yticks(range(-3, 4))
            axis.set_ylabel(f"{angular_axis}: 7 captured samples")
            axis.set_xlabel(f"native view {spatial_axis} [px]")
    fig.suptitle("Measured LF slices (grayscale response corrected)")
    fig.savefig(output / "epi_diagnostic.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for axis, (key, title, cmap) in zip(axes, [
            ("edge_width_10_90_px", "Chessboard edge width [px]\nsmaller = sharper", "viridis_r"),
            ("white_rgb_channel_spread", "White-square RGB spread\nsmaller = more neutral", "viridis_r"),
            ("foam_response_vs_center_mean", "Foam raw response / centre\nRGB ratios averaged", "viridis")]):
        values = np.array([row[key] for row in metrics]).reshape(7, 7)
        im = axis.imshow(values, cmap=cmap)
        axis.set_xticks(range(7), range(-3, 4)); axis.set_yticks(range(7), range(-3, 4))
        axis.set_xlabel("u"); axis.set_ylabel("v"); axis.set_title(title)
        midpoint = (values.min() + values.max()) / 2
        for (v, u), value in np.ndenumerate(values):
            axis.text(u, v, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if (value > midpoint) == (cmap != "viridis_r") else "black")
        fig.colorbar(im, ax=axis, shrink=.7)
    fig.savefig(output / "view_quality_maps.png", dpi=140)
    plt.close(fig)
    summary = {"status": "SINGLE_POSE_PREVIEW_DIAGNOSTIC", "capture": str(source.resolve()),
               "ring_medians": groups, "views": metrics, "disparity": disparity,
               "epipolar_slices": {"horizontal_v": 0, "horizontal_y": horizontal_rows,
                                     "vertical_u": 0, "vertical_x": vertical_cols},
               "limits": ["Metrics describe this captured board and current trial decoder only, not camera MTF or final view quality.",
                          "White RGB spread is a channel-neutrality proxy, not colour-chart Delta E or independently known white illumination.",
                          "CFA interpolation and provisional phase centres may contribute to apparent displacement.",
                          "Only 7 angular samples; no geometric calibration or metrically verified depth."]}
    (output / "view_quality.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"ring_medians": groups,
                       "sharpest_pages": [row["tiff_page"] for row in sorted(metrics, key=lambda row: row["edge_width_10_90_px"])[:10]],
                       "disparity": disparity}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
