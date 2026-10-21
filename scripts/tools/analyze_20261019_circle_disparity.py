"""White-derived 13x13 MLA extraction and circle disparity/depth analysis.

This tool is deliberately self-contained so it can run on P16Gen2 next to the
source data.  It never modifies the source tree.  The white stage estimates a
13-pixel-period MLA grid from the five white RAW frames.  The scene stage
extracts the centered 9-view cross from that 13x13 angular grid, detects the
large circular target in every view, and fits signed side-minus-center center
displacement against the supplied laser range.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from circle_target_subpixel import locate_disk, measure_disk


RAW_SHAPE = (7000, 9344)
N_ANGULAR = 13
ANGULAR_MARGIN = N_ANGULAR // 2 + 1
VIEW_OFFSETS = [(-2, 0), (-1, 0), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]
VIEW_NAMES = ["v-2", "v-1", "u-2", "u-1", "center", "u+1", "u+2", "v+1", "v+2"]


def read_mono8(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".bmp":
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != RAW_SHAPE:
            raise ValueError(f"Invalid BMP shape: {path} -> {None if img is None else img.shape}")
        return img
    size = int(np.prod(RAW_SHAPE))
    data = np.fromfile(path, dtype=np.uint8)
    if data.size != size:
        raise ValueError(f"Invalid RAW byte count: {path}: {data.size} != {size}")
    return data.reshape(RAW_SHAPE)


def fundamental_vectors(image: np.ndarray, expected_pitch: float) -> np.ndarray:
    height, width = image.shape
    side = min(1024, height // 2 * 2, width // 2 * 2)
    y, x = (height - side) // 2, (width - side) // 2
    patch = image[y:y + side, x:x + side].astype(np.float32, copy=True)
    patch -= cv2.GaussianBlur(patch, (0, 0), expected_pitch)
    window = np.outer(np.hanning(side), np.hanning(side))
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch * window))) ** 2
    frequency = np.fft.fftshift(np.fft.fftfreq(side))
    lower, upper = 1 / (expected_pitch * 1.4), 1 / (expected_pitch * 0.7)
    fx, fy = np.meshgrid(frequency, frequency, indexing="xy")
    masks = [(fx > lower) & (fx < upper) & (np.abs(fy) < lower * .3),
             (fy > lower) & (fy < upper) & (np.abs(fx) < lower * .3)]
    vectors = []
    for mask in masks:
        iy, ix = np.unravel_index(np.argmax(np.where(mask, power, -1)), power.shape)
        vectors.append([frequency[ix], frequency[iy]])
    return np.asarray(vectors, dtype=np.float64)


def phase_lattice(image: np.ndarray, initial: np.ndarray, tile_count: int = 9):
    height, width = image.shape
    side = min(512, height // 2 * 2, width // 2 * 2)
    xs = np.linspace(side // 2, width - side // 2, tile_count).astype(int)
    ys = np.linspace(side // 2, height - side // 2, tile_count).astype(int)
    phases = np.zeros((2, tile_count, tile_count), dtype=np.float64)
    amplitudes = np.zeros_like(phases)
    window = np.outer(np.hanning(side), np.hanning(side))
    yy, xx = np.mgrid[:side, :side]
    for row, cy in enumerate(ys):
        for col, cx in enumerate(xs):
            y0, x0 = cy - side // 2, cx - side // 2
            patch = image[y0:y0 + side, x0:x0 + side].astype(np.float32, copy=True)
            patch -= cv2.GaussianBlur(patch, (0, 0), 8)
            y_abs = yy + y0
            x_abs = xx + x0
            for axis, (fx, fy) in enumerate(initial):
                value = np.sum(patch * window * np.exp(-2j * np.pi * (fx * x_abs + fy * y_abs)))
                phases[axis, row, col] = np.angle(value)
                amplitudes[axis, row, col] = abs(value) / window.sum()
    tile_y, tile_x = np.meshgrid(ys, xs, indexing="ij")
    scale = max(height, width)
    design = np.column_stack([
        np.ones(tile_x.size), (tile_x.ravel() - width / 2) / scale,
        (tile_y.ravel() - height / 2) / scale,
    ])
    fitted_vectors, offsets, phase_residuals = [], [], []
    for axis in range(2):
        phase = np.unwrap(np.unwrap(phases[axis], axis=1), axis=0).ravel()
        med = max(float(np.median(amplitudes[axis])), 1e-9)
        weight = np.sqrt(np.clip(amplitudes[axis].ravel() / med, 0.1, 3.0))
        beta = np.linalg.lstsq(design * weight[:, None], phase * weight, rcond=None)[0]
        fit = least_squares(lambda value: (design @ value - phase) * weight,
                            beta, loss="soft_l1", f_scale=0.05)
        beta = fit.x
        fitted_vectors.append(initial[axis] + beta[1:] / (2 * np.pi * scale))
        phase_at_origin = beta[0] - beta[1] * width / (2 * scale) - beta[2] * height / (2 * scale)
        offsets.append(phase_at_origin / (2 * np.pi))
        phase_residuals.append(phase - design @ beta)
    vectors = np.asarray(fitted_vectors)
    basis = np.linalg.inv(vectors)
    equivalent_xy = (basis @ (np.asarray(phase_residuals) / (2 * np.pi))).T
    return vectors, np.asarray(offsets), basis, equivalent_xy, np.stack([tile_x, tile_y], axis=-1)


def rectangular_centers(vectors, offsets, basis, shape, angular_margin):
    height, width = shape
    corners = np.asarray([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    indices = corners @ vectors.T + offsets
    cols = np.arange(np.ceil(indices[:, 0].min()), np.floor(indices[:, 0].max()) + 1)
    rows = np.arange(np.ceil(indices[:, 1].min()), np.floor(indices[:, 1].max()) + 1)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    xy = (np.stack([cc, rr], axis=-1) - offsets) @ basis.T
    valid = ((xy[..., 0] >= angular_margin) & (xy[..., 0] <= width - 1 - angular_margin)
             & (xy[..., 1] >= angular_margin) & (xy[..., 1] <= height - 1 - angular_margin))
    while not valid.all():
        counts = [(~valid[0]).sum(), (~valid[-1]).sum(), (~valid[:, 0]).sum(), (~valid[:, -1]).sum()]
        edge = int(np.argmax(counts))
        selection = [(slice(1, None), slice(None)), (slice(None, -1), slice(None)),
                     (slice(None), slice(1, None)), (slice(None), slice(None, -1))][edge]
        xy, valid = xy[selection], valid[selection]
        if not valid.size:
            raise RuntimeError("No rectangular grid fits within sensor margins")
    return xy.astype(np.float32)


def build_sampling_maps(centers_yx: np.ndarray):
    center_y = centers_yx[..., 0]
    center_x = centers_yx[..., 1]
    # Least-squares basis in (x,y), matching the repository convention.
    rows, cols = np.indices(centers_yx.shape[:2])
    design = np.column_stack([np.ones(rows.size), cols.ravel(), rows.ravel()])
    bx = np.linalg.lstsq(design, centers_yx[..., 1].ravel(), rcond=None)[0]
    by = np.linalg.lstsq(design, centers_yx[..., 0].ravel(), rcond=None)[0]
    col_unit = np.asarray([bx[1], by[1]], dtype=np.float64)
    row_unit = np.asarray([bx[2], by[2]], dtype=np.float64)
    col_unit /= np.linalg.norm(col_unit)
    row_unit /= np.linalg.norm(row_unit)
    maps_x, maps_y = [], []
    for dv, du in VIEW_OFFSETS:
        maps_x.append(center_x + du * col_unit[0] + dv * row_unit[0])
        maps_y.append(center_y + du * col_unit[1] + dv * row_unit[1])
    return np.asarray(maps_x, np.float32), np.asarray(maps_y, np.float32), col_unit, row_unit


def extract_views(raw: np.ndarray, maps_x: np.ndarray, maps_y: np.ndarray) -> np.ndarray:
    raw_f = raw.astype(np.float32, copy=False)
    out = np.empty_like(maps_x, dtype=np.float32)
    for i in range(len(VIEW_OFFSETS)):
        out[i] = cv2.remap(raw_f, maps_x[i], maps_y[i], interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    return out


def parse_distances(path: Path) -> dict[int, float]:
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*(\d+)\s+([0-9.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    if sorted(out) != list(range(1, 22)):
        raise ValueError(f"Expected distance entries 01..21, got {sorted(out)}")
    return out


def white_stage(root: Path, out: Path, expected_count: int = 5) -> tuple[np.ndarray, dict]:
    white_files = sorted((root / "white").glob("*.raw"))
    if len(white_files) != expected_count or expected_count < 2:
        raise ValueError(f"Expected {expected_count} white RAW files, got {len(white_files)}")
    mean = np.zeros(RAW_SHAPE, dtype=np.float32)
    stats = []
    for path in white_files:
        img = read_mono8(path)
        mean += img.astype(np.float32) / len(white_files)
        stats.append({"filename": path.name, "mean_dn": float(img.mean()),
                      "std_dn": float(img.std()), "saturated_fraction": float(np.mean(img == 255))})
    initial = fundamental_vectors(mean, float(N_ANGULAR))
    vectors, offsets, basis, residuals, tiles = phase_lattice(mean, initial)
    centers_xy = rectangular_centers(vectors, offsets, basis, mean.shape, ANGULAR_MARGIN)
    # rectangular_centers returns [x, y]; all downstream sampling contracts use [y, x].
    centers = centers_xy[..., ::-1].copy()
    np.save(out / "centers_ideal_yx.npy", centers)
    np.save(out / "white_mean.npy", mean)
    white_center_deltas = []
    for path in white_files:
        frame = read_mono8(path).astype(np.float32)
        frame_initial = fundamental_vectors(frame, float(N_ANGULAR))
        frame_vectors, frame_offsets, frame_basis, _frame_residuals, _ = phase_lattice(frame, frame_initial)
        frame_xy = rectangular_centers(frame_vectors, frame_offsets, frame_basis, frame.shape, ANGULAR_MARGIN)
        frame_yx = frame_xy[..., ::-1].copy()
        if frame_yx.shape != centers.shape:
            raise ValueError(f"White frame grid shape mismatch: {path}: {frame_yx.shape} != {centers.shape}")
        white_center_deltas.append(frame_yx - centers)
    white_center_deltas = np.asarray(white_center_deltas, dtype=np.float32)
    np.save(out / "white_center_repeatability_yx.npy", white_center_deltas)
    # Save a compact JPEG preview with the centers overlaid.
    preview = cv2.resize(np.clip(mean, 0, 255).astype(np.uint8), (1200, 900), interpolation=cv2.INTER_AREA)
    scale_x, scale_y = preview.shape[1] / mean.shape[1], preview.shape[0] / mean.shape[0]
    for y, x in centers[::max(1, centers.shape[0] // 80), ::max(1, centers.shape[1] // 80)].reshape(-1, 2):
        cv2.drawMarker(preview, (int(x * scale_x), int(y * scale_y)), 128, cv2.MARKER_CROSS, 3, 1)
    cv2.imwrite(str(out / "white_centers_preview.jpg"), preview, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    col_pitch = float(np.linalg.norm(basis[:, 0])); row_pitch = float(np.linalg.norm(basis[:, 1]))
    summary = {
        "status": "WHITE_DERIVED_13X13_MLA_CENTERS",
        "raw_shape_hw": list(RAW_SHAPE), "angular_samples": N_ANGULAR,
        "center_coordinate_convention": "zero-based native sensor [y,x]",
        "center_grid_shape_rows_cols": list(centers.shape[:2]),
        "pitch_column_px": col_pitch, "pitch_row_px": row_pitch,
        "column_step_xy_px": basis[:, 0].tolist(), "row_step_xy_px": basis[:, 1].tolist(),
        "initial_reciprocal_vectors_cycles_per_pixel_xy": initial.tolist(),
        "fitted_reciprocal_vectors_cycles_per_pixel_xy": vectors.tolist(),
        "phase_offset_cycles": offsets.tolist(),
        "phase_residual_rms_px": float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
        "phase_residual_p95_px": float(np.percentile(np.linalg.norm(residuals, axis=1), 95)),
        "white_center_repeatability_px": [
            {"filename": path.name,
             "delta_y_median_px": float(np.median(white_center_deltas[i, ..., 0])),
             "delta_x_median_px": float(np.median(white_center_deltas[i, ..., 1])),
             "delta_norm_p50_px": float(np.percentile(np.linalg.norm(white_center_deltas[i], axis=-1), 50)),
             "delta_norm_p95_px": float(np.percentile(np.linalg.norm(white_center_deltas[i], axis=-1), 95)),
             "delta_norm_max_px": float(np.max(np.linalg.norm(white_center_deltas[i], axis=-1)))}
            for i, path in enumerate(white_files)
        ],
        "white_frames": stats,
        "source": str(root / "white"),
        "limitations": ["White response phase gives a geometric lattice initialization; it is not an independent optical-axis certificate.",
                        "Circle depth fitting below is an empirical target-center displacement fit."]
    }
    (out / "white_centers_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return centers, summary


def fit_line(z: np.ndarray, d: np.ndarray) -> dict:
    good = np.isfinite(z) & np.isfinite(d)
    z, d = z[good], d[good]
    if len(z) < 3:
        return {"n": int(len(z)), "status": "INSUFFICIENT"}
    X = np.column_stack([np.ones(len(z)), 1.0 / z])
    beta = np.linalg.lstsq(X, d, rcond=None)[0]
    pred = X @ beta
    resid = d - pred
    sst = float(np.sum((d - d.mean()) ** 2))
    return {"n": int(len(z)), "status": "OK", "intercept_px": float(beta[0]),
            "inverse_depth_slope_px_m": float(beta[1]), "rmse_px": float(np.sqrt(np.mean(resid ** 2))),
            "r2": float(1 - np.sum(resid ** 2) / sst) if sst > 1e-12 else None,
            "depth_model": "disparity_px = intercept_px + inverse_depth_slope_px_m / Z_m"}


def scene_stage(root: Path, distance_file: Path, out: Path, centers: np.ndarray):
    maps_x, maps_y, col_unit, row_unit = build_sampling_maps(centers)
    distances = parse_distances(distance_file)
    rows = []
    centers_all = np.full((21, 5, len(VIEW_OFFSETS), 6), np.nan, np.float64)
    manifest = []
    np.save(out / 'mla_centers_ideal.npy', centers)
    (out / 'views_cross9').mkdir(exist_ok=True)
    (out / 'qc').mkdir(exist_ok=True)
    for point in range(1, 22):
        files = sorted((root / f"{point:02d}").glob("*.raw")) + sorted((root / f"{point:02d}").glob("*.bmp"))
        files = sorted(files, key=lambda p: p.name)
        if len(files) != 5:
            raise ValueError(f"Point {point:02d}: expected 5 frames, got {len(files)}")
        for rep, path in enumerate(files):
            views = extract_views(read_mono8(path), maps_x, maps_y)
            stack_name = f'{point:02d}_{rep+1:02d}.npy'
            np.save(out / 'views_cross9' / stack_name, views)
            seed = locate_disk(views[4])
            manifest.append(dict(point=point, repeat=rep+1, source=str(path),
                                 bytes=path.stat().st_size, stack=stack_name))
            tiles = []
            for view_idx, view in enumerate(views):
                det = measure_disk(view, seed)
                cx, cy, radius = det['cx'], det['cy'], det['radius']
                centers_all[point-1, rep, view_idx] = (
                    cx, cy, radius, det['coverage'], det['edge_rms'], det['valid'])
                rows.append({"point": point, "distance_m": distances[point], "repeat": rep + 1,
                             "filename": path.name, "view_index": view_idx, "view_name": VIEW_NAMES[view_idx],
                             "dv": VIEW_OFFSETS[view_idx][0], "du": VIEW_OFFSETS[view_idx][1],
                             "circle_cx_px": cx, "circle_cy_px": cy, "circle_radius_px": radius,
                             "edge_coverage": det['coverage'], "edge_rms_px": det['edge_rms'],
                             "contrast_dn": det['contrast'], "valid": int(det['valid'])})
                if not det['valid']:
                    raise ValueError(f'Circle quality failure at {point}/{rep+1}/{view_idx}: {rows[-1]}')
                if rep == 0:
                    x0, y0 = int(seed[0])-125, int(seed[1])-125
                    crop = view[y0:y0+250, x0:x0+250]
                    lo, hi = np.percentile(crop, [2, 95])
                    disp = np.clip((crop-lo)/max(hi-lo,1e-6)*255,0,255).astype(np.uint8)
                    disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
                    cv2.circle(disp,(round(cx-x0),round(cy-y0)),round(radius),(0,220,0),1,cv2.LINE_AA)
                    cv2.drawMarker(disp,(round(cx-x0),round(cy-y0)),(0,0,255),cv2.MARKER_CROSS,9,1)
                    cv2.putText(disp,VIEW_NAMES[view_idx],(8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,220,0),1)
                    tiles.append(disp)
            if rep == 0:
                montage = cv2.vconcat([cv2.hconcat(tiles[i:i+3]) for i in (0,3,6)])
                cv2.imwrite(str(out/'qc'/f'{point:02d}_cross9.png'), montage)
                cv2.imwrite(str(out/'qc'/f'{point:02d}_center.png'),np.clip(views[4],0,255).astype(np.uint8))
        print(f"point {point:02d}: {distances[point]:.3f} m; 45/45 disk measurements passed", flush=True)
    np.save(out / "circle_detections.npy", centers_all)
    with (out / "circle_detections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # Signed side-minus-center disparity; aggregate five repeats by median.
    cx = centers_all[:, :, :, 0]; cy = centers_all[:, :, :, 1]
    valid = (centers_all[..., 5] == 1) & np.isfinite(cx) & np.isfinite(cy)
    disp = np.stack([cx - cx[:, :, 4, None], cy - cy[:, :, 4, None]], axis=-1)
    disp = np.where(valid[..., None], disp, np.nan)
    median_disp = np.nanmedian(disp, axis=1)
    median_xy = np.nanmedian(np.stack([cx, cy], axis=-1), axis=1)
    distances_arr = np.asarray([distances[i] for i in range(1, 22)], dtype=np.float64)
    uv_xy = np.asarray(VIEW_OFFSETS, float)[:, ::-1]
    D = -np.sum(disp*uv_xy, axis=(2,3))/np.sum(uv_xy**2)
    D_point = np.median(D, axis=1)
    fits = {}
    for vi, (name, (dv, du)) in enumerate(zip(VIEW_NAMES, VIEW_OFFSETS)):
        if dv == 0 and du == 0:
            continue
        signed = -np.sum(median_disp[:,vi]*uv_xy[vi],axis=1)/(dv*dv+du*du)
        fits[name] = {'dx':fit_line(distances_arr,median_disp[:,vi,0]),
                     'dy':fit_line(distances_arr,median_disp[:,vi,1]),
                     'signed_per_step':fit_line(distances_arr,signed)}
    np.save(out/'disparity_per_frame.npy',D)
    point_fit = fit_line(distances_arr,D_point)
    np.save(out / "median_circle_xy.npy", median_xy)
    np.save(out / "median_disparity_xy.npy", median_disp)
    result = {
        "status": "INNER_DISK_SIGNED_DISPARITY_MEASURED",
        "source": str(root), "distance_file": str(distance_file),
        "raw_shape_hw": list(RAW_SHAPE), "angular_samples": N_ANGULAR,
        "view_offsets_dv_du": [list(x) for x in VIEW_OFFSETS], "view_names": VIEW_NAMES,
        "disparity_definition": "signed side-minus-center circle center in extracted view pixels; center view is index 4",
        "sampling_basis_col_xy": col_unit.tolist(), "sampling_basis_row_xy": row_unit.tolist(),
        "point_count": 21, "repeats_per_point": 5, "fits": fits,
        "scalar_disparity_definition": "D = -sum(du*dx + dv*dy)/sum(du^2+dv^2); px per angular sensor-pixel step; sign retained",
        "circle_edge": "bright inner disk to dark annulus, outward negative intensity gradient; all views identical edge",
        "measurement_columns": ['cx','cy','radius','edge_coverage','edge_rms','valid'],
        "stack_format": "float32 DN, [9, rows, cols], native sensor orientation, bilinear sampling, no flat field or depth-driven warp",
        "distances_m": distances_arr.tolist(), "point_disparity": D_point.tolist(),
        "repeat_disparity_std_px": np.std(D,axis=1,ddof=1).tolist(),
        "pooled_inverse_depth_fit": point_fit,
        "source_frames": manifest,
        "quality": {"valid_detection_count": int(valid.sum()),
                    "requested_detection_count": int(np.prod(centers_all.shape[:3]))},
        "limits": ["The inverse-depth line is an empirical fit over these 21 laser readings.",
                   "It does not by itself certify metric depth accuracy, view registration, or model performance."]
    }
    (out / "circle_disparity_fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--distance-file", type=Path, required=True)
    ap.add_argument("--centers", type=Path)
    ap.add_argument("--stage", choices=["all", "white", "scene"], default="all")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    centers = None
    white_summary = None
    if args.stage in ("all", "white"):
        centers, white_summary = white_stage(args.root, args.out)
        print(json.dumps(white_summary, ensure_ascii=False), flush=True)
    if args.stage in ("all", "scene"):
        if centers is None:
            centers = np.load(args.centers or args.out / "centers_ideal_yx.npy")
        assert centers.shape == (537,717,2)
        assert np.isfinite(centers).all()
        assert centers[...,0].min() >= 6 and centers[...,0].max() < RAW_SHAPE[0]-6
        assert centers[...,1].min() >= 6 and centers[...,1].max() < RAW_SHAPE[1]-6
        assert np.allclose(np.median(np.diff(centers,axis=1),axis=(0,1)),[0,13.012],atol=.01)
        scene_stage(args.root, args.distance_file, args.out, centers)


if __name__ == "__main__":
    main()
