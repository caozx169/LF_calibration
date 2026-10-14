"""Compare MER3 white-response grids with stopped-down pupil-image centers.

Keeps mechanical lenslet centers distinct from image-defined pupil centers.
Geometry is evaluated with the same native-green observer for both grids;
neither candidate nor any fitted camera replaces production calibration.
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
from scripts.tools.inspect_lf_white_raw import fundamental_vectors, phase_lattice
from scripts.tools.inspect_mer3_assembly import green_view
from scripts.tools.inspect_mer3_checkerboard_batch import canonical_grid, detect_known_board

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def displacement_stats(delta, unit="sensor_px"):
    flat = np.asarray(delta).reshape(-1, 2)
    if not len(flat):
        return {"count": 0, "status": "NO_COMMON_FINITE_OBSERVATIONS"}
    length = np.linalg.norm(flat, axis=1)
    return {
        "count": len(flat), f"median_xy_{unit}": np.median(flat, axis=0).tolist(),
        f"norm_p50_p95_p99_max_{unit}": np.percentile(length, [50, 95, 99, 100]).tolist(),
        f"norm_rms_{unit}": float(np.sqrt(np.mean(length ** 2))),
    }


def balance_parities(raw):
    image = raw.astype(np.float32, copy=True)
    means = np.array([image[py::2, px::2].mean(dtype=np.float64)
                      for py in range(2) for px in range(2)])
    if not np.isfinite(means).all() or np.any(means <= 0):
        raise ValueError("Insufficient CFA mean for diagnostic parity balancing")
    for (py, px), mean in zip([(0, 0), (0, 1), (1, 0), (1, 1)], means):
        image[py::2, px::2] *= float(means.mean() / mean)
    return image, means


def estimate_grid(image, old, old_indices, parity=None):
    if parity is not None:
        masked = np.zeros_like(image)
        py, px = parity
        masked[py::2, px::2] = image[py::2, px::2]
        image = masked
    initial = fundamental_vectors(image, 7)
    vectors, offsets, basis, residuals, tiles = phase_lattice(image, initial)
    mid = tuple(np.array(old.shape[:2]) // 2)
    # Fix only the integer cell identity; continuous phase remains measured.
    cell_shift = np.rint(old[mid][::-1] @ vectors.T + offsets - old_indices[mid])
    predicted = (old_indices + cell_shift - offsets) @ basis.T
    delta = predicted - old[..., ::-1]
    report = {
        "reciprocal_vectors_cycles_per_sensor_px_xy": vectors.tolist(),
        "phase_offset_cycles": offsets.tolist(), "basis_step_xy_sensor_px": basis.tolist(),
        "identity_shift_cells": cell_shift.tolist(),
        "pitch_column_row_sensor_px": np.linalg.norm(basis, axis=0).tolist(),
        "column_angle_deg": float(np.degrees(np.arctan2(basis[1, 0], basis[0, 0]))),
        "phase_tile_residual_rms_sensor_px": float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
        "phase_tile_residual_p95_sensor_px": float(np.percentile(np.linalg.norm(residuals, axis=1), 95)),
            "difference_from_old": displacement_stats(delta),
            "support": "Affine grid fitted to 81 spatial Fourier-phase tiles; grid-point counts are predicted positions, not independent lenslet detections.",
        "center_difference_xy_sensor_px": delta[mid].tolist(),
    }
    return predicted[..., ::-1].astype(np.float32), report, residuals, tiles


def centroid_control(raw, candidate, old):
    image, _ = balance_parities(raw)
    dy, dx = np.mgrid[-3:4, -3:4]
    rows = []
    for fy in [.15, .5, .85]:
        for fx in [.15, .5, .85]:
            r, c = round(fy * (old.shape[0] - 1)), round(fx * (old.shape[1] - 1))
            selection = (slice(r - 10, r + 10), slice(c - 10, c + 10))
            reference = candidate[selection]
            points = np.rint(reference).astype(int)
            patches = image[points[..., 0, None, None] + dy, points[..., 1, None, None] + dx]
            background = np.percentile(patches, 15, axis=(-1, -2), keepdims=True)
            threshold = (background + patches.max(axis=(-1, -2), keepdims=True)) / 2
            weight = np.maximum(patches - threshold, 0)
            mass = weight.sum(axis=(-1, -2))
            peak = patches.max(axis=(-1, -2))
            valid = (mass > 20) & (peak > 20)
            if not valid.any():
                raise ValueError("Centroid control region has no usable bright cores")
            offset = np.stack([(weight * dy).sum((-1, -2)), (weight * dx).sum((-1, -2))], -1)
            offset = np.divide(offset, mass[..., None], out=np.zeros_like(offset), where=mass[..., None] > 0)
            measured = points + offset
            ring = np.ones((7, 7), bool)
            ring[1:-1, 1:-1] = False
            rows.append({
                "field_fraction_yx": [fy, fx], "usable_cores": int(valid.sum()), "requested_cores": valid.size,
                "observer": "Native intensity centroid above the local minimum-to-peak half-modulation threshold; no Gaussian PSF assumption.",
                "candidate_minus_old_xy_sensor_px": np.median((candidate[selection] - old[selection])[..., ::-1].reshape(-1, 2), axis=0).tolist(),
                "centroid_minus_candidate": displacement_stats((measured - reference)[valid][..., ::-1]),
                "centroid_minus_old": displacement_stats((measured - old[selection])[valid][..., ::-1]),
                "median_outer_ring_mass_fraction": float(np.median(weight[..., ring][valid].sum(-1) / mass[valid])),
            })
    return rows


def center_stage(args):
    old_path = args.baseline / "capture_20261010_162124/white_analysis/mla_centers_white_candidate_yx.npy"
    old = np.load(old_path)
    old_meta = json.loads(old_path.with_name("white_lattice_candidate.json").read_text(encoding="utf-8"))
    old_vectors = np.array(old_meta["reciprocal_vectors_cycles_per_pixel_xy"])
    old_offsets = np.array(old_meta["phase_offset_cycles"])
    old_indices = np.rint(old[..., ::-1] @ old_vectors.T + old_offsets)
    old_basis = np.linalg.inv(old_vectors)
    files = sorted((args.aperture / "source_raw").glob("*.raw"))
    if len(files) != 7 or any(p.stat().st_size != 4504 ** 2 for p in files):
        raise ValueError("Expected seven complete native aperture RAWs")
    slope_path = args.baseline / "multiexposure/paired_response_analysis/response_assets/slope_map.tif"
    sources = [("multiexposure_slope", slope_path)] + [(f"aperture_{i:02d}", p) for i, p in enumerate(files, 1)]
    summaries, grids = {}, {}
    for name, path in sources:
        raw = tifffile.imread(path) if path.suffix == ".tif" else np.fromfile(path, np.uint8).reshape(4504, 4504)
        balanced, means = balance_parities(raw)
        grid, row, residuals, tiles = estimate_grid(balanced, old, old_indices)
        grids[name] = grid
        row.update(source=str(path.resolve()), cfa_global_means=means.tolist(),
                   cfa_balance="One multiplicative mean per CFA parity for the Fourier observer only; no pixel flat or demosaic.")
        # Check independent colour support for the response slope and primary small stop.
        if name in ["multiexposure_slope", "aperture_06"]:
            phase_reports = []
            for parity in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                pgrid, preport, _, _ = estimate_grid(balanced, old, old_indices, parity)
                preport.update(parity_yx=list(parity), difference_from_pooled=displacement_stats((pgrid - grid)[..., ::-1]))
                preport["pooled_difference_p95_below_one_sensor_pixel"] = bool(preport['difference_from_pooled']['norm_p50_p95_p99_max_sensor_px'][1] < 1)
                phase_reports.append(preport)
            row["separate_cfa_observers"] = phase_reports
        if name in ["aperture_05", "aperture_06", "aperture_07"]:
            row["independent_native_centroid_control"] = centroid_control(raw, grid, old)
        summaries[name] = row
        np.save(args.output / f"centers_{name}_yx.npy", grid)
        np.savez_compressed(args.output / f"phase_tiles_{name}.npz", residual_xy=residuals, tile_xy=tiles)
        print(json.dumps({"stage": "centers", "source": name,
                          "pitch": row["pitch_column_row_sensor_px"],
                          "difference": row["difference_from_old"]["norm_p50_p95_p99_max_sensor_px"]}), flush=True)

    primary = "aperture_06"
    comparisons = {}
    for first, second in [("aperture_05", "aperture_06"), ("aperture_06", "aperture_07"),
                          ("multiexposure_slope", "aperture_01"), ("aperture_01", "aperture_06")]:
        comparisons[f"{second}_minus_{first}"] = displacement_stats((grids[second] - grids[first])[..., ::-1])
    ratio_matrix = np.array(summaries[primary]["basis_step_xy_sensor_px"]) @ np.linalg.inv(old_basis)
    result = {
        "status": "IMAGE_DEFINED_PUPIL_CENTER_VALIDATION_NOT_MECHANICAL_AXIS_METROLOGY",
        "old_center_source": str(old_path.resolve()), "old_shape_rows_cols_yx": list(old.shape),
        "old_pitch_column_row_sensor_px": [old_meta["pitch_column_px"], old_meta["pitch_row_px"]],
        "primary_candidate": primary,
        "primary_selection": "Frame 06 chosen before any board scores: smaller spot than 05, less severe quantization than 07; all 05-07 retained as controls.",
        "sources": summaries, "comparisons": comparisons,
        "primary_basis_relative_to_old_xy": ratio_matrix.tolist(),
        "meaning": "Small-stop spots locate images of the pupil center. These need not coincide with lenslet mechanical axes or the phase of a broad overlapping white response.",
        "limits": ["Focus was moved between old white and this aperture sweep.",
                   "Global phase fits are affine candidates; local residuals are retained and are not claimed as independent mechanical-axis errors.",
                   "The 07 image is strongly quantized and is not selected solely for having the smallest aperture.",
                   "Neither the grid scale change nor spot widths independently identifies the axial gap or its sign."]}
    save_json(args.output / "center_validation.json", result)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    delta = (grids[primary] - old)[..., ::-1]
    chosen = (slice(8, -8, 24), slice(8, -8, 24))
    xy = old[chosen][..., ::-1]
    arrows = delta[chosen]
    q = axes[0, 0].quiver(xy[..., 0], xy[..., 1], arrows[..., 0] * 60, arrows[..., 1] * 60,
                          np.linalg.norm(arrows, axis=-1), angles="xy", scale_units="xy", scale=1, cmap="viridis")
    axes[0, 0].set(xlim=(0, 4504), ylim=(4504, 0), aspect="equal", title="旧格点 → 第06张小光圈孔径像中心\n箭头放大60倍；颜色为实际 sensor px", xlabel="sensor x", ylabel="sensor y")
    fig.colorbar(q, ax=axes[0, 0], fraction=.045)
    axes[0, 1].hist(np.linalg.norm(delta, axis=-1).ravel(), bins=60, alpha=.7, label="小光圈06 − 旧格点")
    axes[0, 1].hist(np.linalg.norm(grids['multiexposure_slope'] - old, axis=-1).ravel(), bins=30, alpha=.7, label="多曝光斜率 − 旧格点")
    axes[0, 1].set(xlabel="中心定义间的位置差 / sensor px", ylabel="格点数", title="多曝光复现旧相位；小光圈定义发生系统变化")
    axes[0, 1].legend(fontsize=9)
    for component, label in enumerate(["横向周期", "纵向周期"]):
        axes[1, 0].plot(range(1, 8), [summaries[f'aperture_{i:02d}']['pitch_column_row_sensor_px'][component] for i in range(1, 8)], "o-", label=label)
    axes[1, 0].axhline(old_meta['pitch_column_px'], linestyle="--", color="gray", label="旧横向格距")
    axes[1, 0].set(xlabel="收光圈顺序，确切F数未知", ylabel="sensor px / 格", title="光圈收小时孔径像格距趋于稳定")
    axes[1, 0].legend(fontsize=9)
    values = np.array([row['candidate_minus_old_xy_sensor_px'] for row in summaries[primary]['independent_native_centroid_control']])
    for k, (dx, dy) in enumerate(values):
        axes[1, 1].text(k % 3, k // 3, f"Δx {dx:+.2f}\nΔy {dy:+.2f}", ha="center", va="center", fontsize=13)
    axes[1, 1].set(xlim=(-.5, 2.5), ylim=(2.5, -.5), aspect="equal", xticks=[0, 1, 2], yticks=[0, 1, 2], title="九区：小光圈中心 − 旧格点 / sensor px", xlabel="左 / 中 / 右", ylabel="上 / 中 / 下")
    for ax in axes.ravel():
        ax.grid(alpha=.15)
    fig.savefig(args.output / "center_grid_comparison.png", dpi=140)
    plt.close(fig)

    raw = np.fromfile(files[5], np.uint8).reshape(4504, 4504)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), constrained_layout=True)
    for ax, (fy, fx) in zip(axes.ravel(), [(y, x) for y in [.15, .5, .85] for x in [.15, .5, .85]]):
        r, c = round(fy * (old.shape[0] - 1)), round(fx * (old.shape[1] - 1))
        cy, cx = np.rint(old[r, c]).astype(int)
        y0, x0 = cy - 21, cx - 21
        patch = raw[y0:y0 + 42, x0:x0 + 42]
        ax.imshow(patch, cmap="gray", vmin=0, vmax=np.percentile(patch, 99), interpolation="nearest", extent=(x0-.5, x0+41.5, y0+41.5, y0-.5))
        for array, colour, marker, label in [(old, "#ef4444", "+", "旧白场格点"), (grids[primary], "#22d3ee", "x", "小光圈孔径像中心")]:
            points = array[r-2:r+3, c-2:c+3].reshape(-1, 2)
            ax.scatter(points[:, 1], points[:, 0], color=colour, marker=marker, s=36, linewidths=1, label=label)
        ax.set(xlim=(x0-.5, x0+41.5), ylim=(y0+41.5, y0-.5), title=f"视场 y={fy:.2f}, x={fx:.2f}")
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("第06张：原始Bayer像素与两套中心\n显示仅用同一灰度范围；定位没有原RAW插值或逐像素平场", fontsize=13)
    fig.savefig(args.output / "native_spot_center_overlay.png", dpi=150)
    plt.close(fig)


def depth_fit(deltas, xyz_by_frame):
    depths = np.stack([xyz[:, 2] for xyz in xyz_by_frame]) / 1000
    inverse = 1 / depths
    observed = np.asarray(deltas)
    complete = np.isfinite(observed).all(axis=(1, 2)) & np.isfinite(inverse).all(axis=1)
    frames = np.flatnonzero(complete)
    if len(frames) < 5:
        return {"complete_frames": len(frames), "status": "INSUFFICIENT_COMPLETE_FRAMES"}
    x, y = inverse[frames], observed[frames]
    design = np.c_[np.ones(x.size), x.ravel()]
    coefficient = np.linalg.lstsq(design, y.reshape(-1, 2), rcond=None)[0]
    predicted = (design @ coefficient).reshape(y.shape)
    slopes, errors, null_errors = [], [], []
    for held in range(len(frames)):
        train = np.arange(len(frames)) != held
        dtrain = np.c_[np.ones(x[train].size), x[train].ravel()]
        fit = np.linalg.lstsq(dtrain, y[train].reshape(-1, 2), rcond=None)[0]
        test = np.c_[np.ones(x[held].size), x[held].ravel()] @ fit
        null = y[train].reshape(-1, 2).mean(axis=0)
        slopes.append(fit[1])
        errors.append(np.mean(np.sum((test-y[held])**2, axis=1)))
        null_errors.append(np.mean(np.sum((null-y[held])**2, axis=1)))
    return {
        "complete_frames": len(frames), "complete_corner_pairs": int(len(frames) * 88),
        "intercept_xy_px": coefficient[0].tolist(), "inverse_depth_slope_xy_px_m": coefficient[1].tolist(),
        "training_vector_rms_px": float(np.sqrt(np.mean(np.sum((predicted-y)**2, axis=-1)))),
        "leave_one_board_out_vector_rms_px": float(np.sqrt(np.mean(errors))),
        "leave_one_board_out_constant_shift_rms_px": float(np.sqrt(np.mean(null_errors))),
        "leave_one_board_out_slope_xy_p05_p50_p95_px_m": np.percentile(slopes, [5, 50, 95], axis=0).tolist(),
        "frame_median_delta_xy_px": [np.median(row, axis=0).tolist() if np.isfinite(row).all() else [None, None] for row in observed],
    }


def geometry_stage(args):
    centers_info = json.loads((args.output / "center_validation.json").read_text(encoding="utf-8"))
    old = np.load(centers_info["old_center_source"])
    candidate = np.load(args.output / f"centers_{centers_info['primary_candidate']}_yx.npy")
    grids = {"old_white_phase": old, "small_aperture_pupil_center": candidate}
    # Common crop keeps every requested ±3 sample inside the actual sensor.
    crop = (slice(2, -2), slice(2, -2))
    grids = {name: grid[crop] for name, grid in grids.items()}
    for grid in grids.values():
        nearest = np.rint(grid).astype(int)
        if nearest.min() < 3 or nearest.max() > 4500:
            raise ValueError("Common crop is insufficient for ±3 native samples")
    dark = tifffile.imread(args.baseline / "multiexposure/capped_dark_gain0_20261010_165346/mean/20.tif")
    audit_path = args.batch / "audit_sampled9/batch_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    files = [args.batch / "source_raw" / row["filename"] for row in audit["frames"]]
    if len(files) != 20 or any(path.stat().st_size != 4504 ** 2 for path in files):
        raise ValueError("Expected twenty complete checker RAWs")
    offsets = [(0, 0), (0, -3), (0, -2), (0, -1), (0, 1), (0, 2), (0, 3),
               (-3, 0), (-2, 0), (-1, 0), (1, 0), (2, 0), (3, 0)]
    names = list(grids)
    corners = np.full((len(files), len(names), len(offsets), 8, 11, 2), np.nan, np.float32)
    reused = set()
    if args.stage == "inner-cross":
        checkpoint = json.loads((args.output / "geometry_validation.json").read_text(encoding="utf-8"))
        cached = np.load(args.output / "green_native_corners_xy.npy")
        if checkpoint["grid_cases"] != names or [r['filename'] for r in checkpoint['frames']] != [p.name for p in files]:
            raise ValueError("Inner-cross extension requires the same completed source batch and grid cases")
        if cached.shape != (len(files), len(names), len(checkpoint['offsets_dv_du']), 8, 11, 2):
            raise ValueError("Unexpected completed corner checkpoint shape")
        for previous_index, previous_offset in enumerate(checkpoint['offsets_dv_du']):
            target_index = offsets.index(tuple(previous_offset))
            corners[:, :, target_index] = cached[:, :, previous_index]
            reused.add(target_index)
    metrics = []
    for i, (path, row) in enumerate(zip(files, audit["frames"])):
        raw = np.fromfile(path, np.uint8).reshape(4504, 4504)
        reference_path = audit_path.parent / "frames" / f"{row['index']:02d}_{path.stem}" / "corners_xy.npy"
        reference = np.load(reference_path)[4] - [2, 2]
        frame_row = {"index": row["index"], "filename": path.name, "cases": {}}
        for j, name in enumerate(names):
            nearest = np.rint(grids[name]).astype(np.int32)
            count = 0
            for k, (dv, du) in enumerate(offsets):
                if k in reused:
                    count += int(np.isfinite(corners[i, j, k]).all())
                    continue
                shifted = nearest.copy()
                shifted[..., 0] += dv
                shifted[..., 1] += du
                gray = green_view(raw, dark, None, None, shifted, 0, False)
                found, _ = detect_known_board(gray)
                found = canonical_grid(found)
                if found is not None:
                    corners[i, j, k] = align_corner_order(found, reference)
                    count += 1
                if k == 0 and row['index'] in [1, 3, 6, 11]:
                    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                    if found is not None:
                        cv2.drawChessboardCorners(overlay, (11, 8), corners[i, j, k].reshape(-1, 1, 2), True)
                    from PIL import Image
                    Image.fromarray(overlay).save(args.output / f"board_{row['index']:02d}_{name}.png")
            frame_row["cases"][name] = {"complete_grids": count, "requested_grids": len(offsets)}
        metrics.append(frame_row)
        np.save(args.output / "green_native_corners_xy.npy", corners)
        print(json.dumps({"stage": "geometry", **frame_row}), flush=True)

    yy, xx = np.mgrid[:8, :11]
    objects = np.stack([xx, yy, np.zeros_like(xx)], -1).reshape(-1, 3).astype(np.float32) * 20
    height, width = next(iter(grids.values())).shape[:2]
    camera0 = np.array([[25 / (.00274*7), 0, (width-1)/2], [0, 25 / (.00274*7), (height-1)/2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    output_cases = {}
    for j, name in enumerate(names):
        central = corners[:, j, 0].reshape(len(files), 88, 2)
        if not np.isfinite(central).all():
            raise ValueError("Central-view calibration requires the complete twenty-frame support")
        rms, camera, distortion, rvecs, tvecs = cv2.calibrateCamera(
            [objects.copy() for _ in files], [pts[:, None].copy() for pts in central], (width, height),
            camera0.copy(), np.zeros(5), flags=flags,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-9))
        xyz, center_z = [], []
        for rvec, tvec in zip(rvecs, tvecs):
            rotation, _ = cv2.Rodrigues(rvec)
            points = objects @ rotation.T + tvec.ravel()
            if np.any(points[:, 2] <= 0):
                raise ValueError("PnP produced a behind-camera point")
            xyz.append(points)
            center_z.append(float(points[:, 2].mean()/1000))
        fits = {}
        for axis in ["horizontal", "vertical"]:
            for magnitude in [1, 2, 3]:
                first, last = ((0, -magnitude), (0, magnitude)) if axis == "horizontal" else ((-magnitude, 0), (magnitude, 0))
                a, b = offsets.index(first), offsets.index(last)
                delta = (corners[:, j, b] - corners[:, j, a]).reshape(len(files), 88, 2)
                paired = np.isfinite(corners[:, :, [a, b]]).all(axis=(1, 2, 3, 4, 5))
                delta[~paired] = np.nan
                fits[f"{axis}_pm{magnitude}"] = depth_fit(delta, xyz)
                fits[f"{axis}_pm{magnitude}"]["paired_frame_indices"] = (np.flatnonzero(paired) + 1).tolist()
        output_cases[name] = {
            "complete_grids": int(np.isfinite(corners[:, j]).all(axis=(2, 3, 4)).sum()),
            "requested_grids": len(files)*len(offsets), "central_camera_rms_px": float(rms),
            "camera_matrix": camera.tolist(), "distortion": distortion.ravel().tolist(),
            "board_center_z_m": center_z, "depth_fits": fits,
            "nominal_pm3_coefficient_px_m": float(camera[0, 0] * (6 * 25 * 2.74 / 27) / 1000),
        }
        print(json.dumps({"case": name, "central_rms": rms,
                          "depth_slopes": {key: fit.get('inverse_depth_slope_xy_px_m') for key, fit in fits.items()}}), flush=True)
    common = np.isfinite(corners).all(axis=(3, 4, 5))
    common_changes = {}
    for k, offset in enumerate(offsets):
        valid = common[:, 0, k] & common[:, 1, k]
        difference = corners[valid, 1, k] - corners[valid, 0, k]
        common_changes[str(offset)] = {"complete_frames": int(valid.sum()), "difference": displacement_stats(difference, "output_view_px")}
    all_angles = common.all(axis=(1, 2))
    change = corners[all_angles, 1] - corners[all_angles, 0]
    common_change = change.mean(axis=1, keepdims=True)
    energy = np.sum(change ** 2)
    change_decomposition = {
        "complete_frames": int(all_angles.sum()), "physical_points": int(all_angles.sum() * 88),
        "common_view_component_energy_fraction": float(len(offsets) * np.sum(common_change ** 2) / energy),
        "relative_to_center_change_rms_output_view_px": float(np.sqrt(np.mean(np.sum((change-change[:, :1])**2, axis=-1)))),
        "meaning": "Descriptive orthogonal decomposition of detected image-coordinate changes, not calibrated ray origins.",
    }
    result = {
        "status": "MATCHED_OBSERVER_CENTER_AB_AND_DEPTH_GEOMETRY_DIAGNOSTIC",
        "source_raw_count": len(files), "source_raw_bytes": sum(path.stat().st_size for path in files),
        "grid_cases": names, "offsets_dv_du": offsets, "common_crop_lenslets_top_left_bottom_right": [2, 2, 2, 2],
        "primary_evaluation": {"cross3x3_offsets_dv_du": [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]],
                               "cross5x5_offsets_dv_du": [[0, 0], [0, -2], [0, -1], [0, 1], [0, 2], [-2, 0], [-1, 0], [1, 0], [2, 0]],
                               "outer_pm3": "Diagnostic only; does not determine acceptance of the inner cross."},
        "decoded_shape_h_w": [height, width], "observer": "Native integer lookup; actual green CFA support; measured green retained, missing green completed with the same normalized spatial 3x3 tent. Matched old 20ms dark only; no flat, RGB luminance, gamma or native RAW interpolation.",
        "primary_candidate_chosen_before_geometry": centers_info['primary_candidate'],
        "frames": metrics, "cases": output_cases, "common_corner_change_by_angle": common_changes,
        "center_change_decomposition": change_decomposition,
        "limits": ["Only the thirteen listed cross offsets were checked; this is not all-49 calibration.",
                   "Current stopped-down grid was acquired after the board batch; no intervening physical stability metrology is available.",
                   "PnP scale uses a deliberately restricted central camera and the declared 20mm squares.",
                   "Leave-one-board-out scores hold out only the relative-displacement regression; the central K and PnP poses use the full central-view batch.",
                   "Depth regressions describe detected relative motion, not a certified physical pupil baseline or recovered axial gap.",
                   "Successful corner detection and a low central reprojection error do not prove angular separation."]}
    save_json(args.output / "geometry_validation.json", result)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, (axis, magnitude) in zip(axes.ravel(), [("horizontal", 1), ("horizontal", 2), ("vertical", 1), ("vertical", 2)]):
        component = 0 if axis == 'horizontal' else 1
        for name, label, color in [(names[0], "旧白场格点", "#ef4444"), (names[1], "小光圈孔径像中心", "#2563eb")]:
            case = output_cases[name]
            fit = case['depth_fits'][f'{axis}_pm{magnitude}']
            inverse = 1 / np.array(case['board_center_z_m'])
            values = np.array(fit['frame_median_delta_xy_px'])[:, component]
            ax.scatter(inverse, values, label=label, color=color, s=22)
            curve = np.linspace(inverse.min(), inverse.max(), 100)
            slope = fit['inverse_depth_slope_xy_px_m'][component]
            intercept = fit['intercept_xy_px'][component]
            ax.plot(curve, intercept+slope*curve, color=color, label=f"斜率 {slope:+.2f} px·m")
        ax.set(xlabel="中心视图PnP逆距离 / (1/m)", ylabel="端点视角相对位移 / 输出px", title=f"{'水平' if axis=='horizontal' else '垂直'} ±{magnitude}：相同绿色观察器")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("中心定义对棋盘相对几何的影响\n每个角点的实际PnP Z参与拟合；图示为每帧中位数", fontsize=13)
    fig.savefig(args.output / "center_ab_depth_geometry.png", dpi=145)
    plt.close(fig)


def stability_stage(args):
    geometry = json.loads((args.output / "geometry_validation.json").read_text(encoding="utf-8"))
    corners = np.load(args.output / "green_native_corners_xy.npy")
    offsets = [tuple(value) for value in geometry['offsets_dv_du']]
    rows = []
    for case_index, (name, case) in enumerate(geometry['cases'].items()):
        inverse = 1 / np.array(case['board_center_z_m'])
        for radius in [1, 2, 3]:
            for axis in ['horizontal', 'vertical']:
                component = 0 if axis == 'horizontal' else 1
                fit = case['depth_fits'][f'{axis}_pm{radius}']
                medians = np.array(fit['frame_median_delta_xy_px'], float)
                finite = np.isfinite(medians).all(axis=1)
                correlation = np.corrcoef(inverse[finite], medians[finite, component])[0, 1]
                angles = np.arange(-radius, radius+1)
                selected = [offsets.index((0, int(k)) if axis == 'horizontal' else (int(k), 0)) for k in angles]
                positions = corners[:, case_index, selected].reshape(len(inverse), len(selected), 88, 2)
                good = np.isfinite(positions).all(axis=(1, 2, 3))
                changes = positions[good] - corners[good, case_index, 0].reshape(-1, 1, 88, 2)
                gradient = np.einsum('v,fvpc->fpc', angles, changes) / (angles @ angles)
                residual = changes - angles[None, :, None, None] * gradient[:, None]
                rms = np.sqrt(np.mean(np.sum(residual ** 2, axis=-1), axis=1))
                rows.append({
                    "case": name, "radius": radius, "axis": axis,
                    "frame_median_depth_law_r_squared": float(correlation ** 2),
                    "paired_depth_fit_frames": fit['complete_frames'],
                    "inverse_depth_slope_px_m": fit['inverse_depth_slope_xy_px_m'][component],
                    "leave_one_board_out_vector_rms_px": fit['leave_one_board_out_vector_rms_px'],
                    "constant_shift_leave_one_board_out_rms_px": fit['leave_one_board_out_constant_shift_rms_px'],
                    "depth_model_leave_one_board_out_rms_reduction_percent": 100 * (1 - fit['leave_one_board_out_vector_rms_px'] / fit['leave_one_board_out_constant_shift_rms_px']),
                    "angular_linearity_complete_frames": int(good.sum()),
                    "angular_linearity_rms_p50_p95_output_view_px": np.percentile(rms, [50, 95]).tolist(),
                    "scope": "Primary inner cross" if radius == 1 else "Secondary inner cross" if radius == 2 else "Outer diagnostic only",
                })
    result = {
        "status": "INNER_CROSS_DISTANCE_LAW_CHECKED_OUTER_RING_NOT_AN_ACCEPTANCE_REQUIREMENT",
        "definition": {"cross3x3": "5 views: center and +/-1 along horizontal and vertical",
                       "cross5x5": "9 views: center and +/-1,+/-2 along horizontal and vertical"},
        "rows": rows,
        "limits": ["R squared is the correlation of per-frame median endpoint displacement with central PnP inverse distance.",
                   "Depth slopes and leave-one-board-out errors use individual corner Z; central K itself was fitted to the full batch.",
                   "Equal native offset steps need not be equally spaced physical viewpoints; the observed coefficients must be calibrated.",
                   "This confirms repeatable distance-dependent relative image structure under the stated observer, not an all-49 or independent metric-depth certificate."],
    }
    save_json(args.output / "inner_cross_stability.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--aperture", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["centers", "geometry", "inner-cross", "stability", "both"], default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    if args.stage in ["centers", "both"]:
        center_stage(args)
    if args.stage in ["geometry", "inner-cross", "both"]:
        geometry_stage(args)
    if args.stage in ["geometry", "inner-cross", "stability", "both"]:
        stability_stage(args)


if __name__ == "__main__":
    main()
