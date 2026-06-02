from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import tifffile as tif

from project_contracts import checkerboard_set, load_config, load_field_calibration, real_set, resolve_viewidxs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate post-calibration fieldoffset quality from pre-fieldoffset .tif stacks.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="+", default=None, help="Lambertian/calibration sets to evaluate. Defaults to config fieldoffset_quality.sets.")
    parser.add_argument("--field-calibration-mat", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--points-per-cell", type=int, default=256)
    parser.add_argument("--gradient-percentile", type=float, default=88.0)
    parser.add_argument("--depth-edge-mm", type=float, default=35.0)
    parser.add_argument("--checkerboard-patterns", default="11x8,8x11,10x7,7x10,9x6,6x9")
    return parser


def resolve_requested_sets(config: dict[str, Any], requested: list[str] | None) -> list[str]:
    allowed = [str(value) for value in config["fieldoffset_quality"]["sets"]]
    if not allowed:
        raise ValueError("config fieldoffset_quality.sets must list at least one Lambertian/calibration evaluation set.")
    if requested is None:
        return allowed
    unknown = [set_name for set_name in requested if set_name not in allowed]
    if unknown:
        raise ValueError(
            "evaluate_fieldoffset_quality only accepts sets listed in config fieldoffset_quality.sets; "
            f"got {unknown}, allowed {allowed}."
        )
    return [str(value) for value in requested]


def parse_patterns(value: str) -> list[tuple[int, int]]:
    patterns: list[tuple[int, int]] = []
    for part in value.split(","):
        lhs, rhs = part.lower().split("x", 1)
        patterns.append((int(lhs), int(rhs)))
    return patterns


def resolve_set_dir(config: dict[str, Any], set_name: str) -> tuple[Path, str]:
    try:
        return checkerboard_set(config, set_name)["preprocess_dir"], "checkerboard"
    except KeyError:
        pass
    try:
        return real_set(config, set_name)["output_dir"], "real"
    except KeyError as exc:
        raise KeyError(f"Unknown checkerboard/real set: {set_name}") from exc


def list_samples(remap_dir: Path, max_count: int, sample_offset: int) -> list[tuple[str, Path, Path]]:
    samples: list[tuple[str, Path, Path]] = []
    for depth_path in sorted(remap_dir.glob("*_z_proj.tif"))[max(0, sample_offset):]:
        name = depth_path.name.replace("_z_proj.tif", "")
        stack_path = remap_dir / f"{name}.tif"
        if stack_path.exists():
            samples.append((name, stack_path, depth_path))
        if max_count > 0 and len(samples) >= max_count:
            break
    return samples


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    out = stack.astype(np.float32, copy=False)
    if np.nanmax(out) > 2.0:
        out = out / 255.0
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def build_corrected_stack(prefield_stack: np.ndarray, field_data: dict[str, Any], stack_viewidxs: list[int]) -> np.ndarray:
    corrected = normalize_stack(prefield_stack).copy()
    _, height, width = corrected.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    fieldoffset = np.asarray(field_data["fieldoffset"], dtype=np.float32)
    view_index_to_stack = {int(viewidx): stack_idx for stack_idx, viewidx in enumerate(stack_viewidxs)}
    for local_view, viewidx in enumerate(np.asarray(field_data["viewidxs"]).reshape(-1).astype(np.int64)):
        stack_idx = view_index_to_stack.get(int(viewidx))
        if stack_idx is None:
            continue
        shift_x = cv2.resize(fieldoffset[:, :, local_view, 0].T, (width, height), interpolation=cv2.INTER_LINEAR)
        shift_y = cv2.resize(fieldoffset[:, :, local_view, 1].T, (width, height), interpolation=cv2.INTER_LINEAR)
        corrected[stack_idx] = cv2.remap(
            corrected[stack_idx],
            xx - shift_x.astype(np.float32),
            yy - shift_y.astype(np.float32),
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        ).clip(0.0, 1.0)
    return corrected


def write_corrected_stack(path: Path, corrected: np.ndarray, source_dtype: np.dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(source_dtype, np.integer):
        tif.imwrite(path, np.rint(corrected.clip(0.0, 1.0) * 255.0).astype(source_dtype))
    else:
        tif.imwrite(path, corrected.astype(np.float32))


def metric_stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": None, "rms": None, "median_abs": None, "mad": None, "p95_abs": None}
    median = float(np.median(arr))
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "rms": float(np.sqrt(np.mean(arr * arr))),
        "median_abs": float(np.median(np.abs(arr))),
        "mad": float(np.median(np.abs(arr - median))),
        "p95_abs": float(np.percentile(np.abs(arr), 95)),
    }


def detect_corners(image: np.ndarray, patterns: list[tuple[int, int]]) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    img = image.astype(np.float32, copy=False)
    if np.nanmax(img) <= 2.0:
        img = img * 255.0
    img_u8 = np.nan_to_num(img, nan=0.0, posinf=255.0, neginf=0.0).clip(0, 255).astype(np.uint8)
    for pattern in patterns:
        if hasattr(cv2, "findChessboardCornersSB"):
            ok, corners = cv2.findChessboardCornersSB(img_u8, pattern)
        else:
            ok, corners = cv2.findChessboardCorners(img_u8, pattern)
            if ok:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
                corners = cv2.cornerSubPix(img_u8, corners, (11, 11), (-1, -1), criteria)
        if ok and corners is not None:
            return corners.reshape(-1, 2).astype(np.float32), pattern
    return None, None


def align_corner_order(corners: np.ndarray, center: np.ndarray) -> np.ndarray:
    if corners.shape != center.shape:
        return corners
    if np.nanmax(np.abs(corners - center)) <= 50.0:
        return corners
    flipped = corners[::-1].copy()
    if np.nanmax(np.abs(flipped - center)) < np.nanmax(np.abs(corners - center)):
        return flipped
    return corners


def block_xy(points_xy: np.ndarray, image_shape: tuple[int, int], block_size: np.ndarray, model_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = image_shape
    nx, ny = model_shape
    bw = float(block_size[1])
    bh = float(block_size[0])
    bx = np.clip(np.floor(points_xy[:, 0] / max(bw, 1.0)).astype(np.int64), 0, nx - 1)
    by = np.clip(np.floor(points_xy[:, 1] / max(bh, 1.0)).astype(np.int64), 0, ny - 1)
    inside = (points_xy[:, 0] >= 0) & (points_xy[:, 0] < width) & (points_xy[:, 1] >= 0) & (points_xy[:, 1] < height)
    bx[~inside] = -1
    by[~inside] = -1
    return bx, by


def evaluate_checker_geometry(
    stack: np.ndarray,
    depth: np.ndarray,
    field_data: dict[str, Any],
    stack_viewidxs: list[int],
    patterns: list[tuple[int, int]],
) -> dict[str, Any]:
    stack = normalize_stack(stack)
    center_viewidx = int(np.median(stack_viewidxs))
    stack_index = {int(viewidx): idx for idx, viewidx in enumerate(stack_viewidxs)}
    center_stack_idx = stack_index.get(center_viewidx)
    if center_stack_idx is None:
        return {"detected": False, "reason": "center_view_missing", "residual": metric_stats([]), "detected_views": 0, "_values": []}
    center_corners, pattern = detect_corners(stack[center_stack_idx], patterns)
    if center_corners is None:
        return {"detected": False, "reason": "center_corners_missing", "residual": metric_stats([]), "detected_views": 0, "_values": []}

    height, width = stack.shape[1:]
    bx, by = block_xy(center_corners, (height, width), np.asarray(field_data["block_size"]).reshape(-1), np.asarray(field_data["a"]).shape)
    rounded_x = np.clip(np.rint(center_corners[:, 0]).astype(np.int64), 0, width - 1)
    rounded_y = np.clip(np.rint(center_corners[:, 1]).astype(np.int64), 0, height - 1)
    z = depth[rounded_y, rounded_x].astype(np.float64)
    valid_points = (bx >= 0) & (by >= 0) & np.isfinite(z) & (z > 0)

    residuals: list[float] = []
    per_view: dict[str, dict[str, Any]] = {}
    viewidxs = np.asarray(field_data["viewidxs"]).reshape(-1).astype(np.int64)
    uv_offsets = np.asarray(field_data["uv_offsets"], dtype=np.float64)
    center_local = int(np.where(viewidxs == center_viewidx)[0][0]) if center_viewidx in set(viewidxs.tolist()) else -1
    for local_view, viewidx in enumerate(viewidxs):
        if local_view == center_local:
            continue
        stack_idx = stack_index.get(int(viewidx))
        if stack_idx is None:
            continue
        corners, used_pattern = detect_corners(stack[stack_idx], [pattern] if pattern is not None else patterns)
        if corners is None:
            per_view[str(int(viewidx))] = {"detected": False, "count": 0, "residual": metric_stats([])}
            continue
        corners = align_corner_order(corners, center_corners)
        if corners.shape != center_corners.shape:
            per_view[str(int(viewidx))] = {"detected": False, "count": 0, "residual": metric_stats([])}
            continue
        uv_v, uv_u = uv_offsets[local_view]
        uv_len = float(np.hypot(uv_v, uv_u))
        if uv_len <= 0:
            continue
        disp = corners - center_corners
        norm_disp = (disp[:, 0] * (uv_u / uv_len) + disp[:, 1] * (uv_v / uv_len)) / uv_len
        pred = field_data["a"][bx, by] / (z + field_data["b"][bx, by]) + field_data["c"][bx, by]
        view_residual = (norm_disp - pred)[valid_points]
        residuals.extend(view_residual[np.isfinite(view_residual)].astype(float).tolist())
        per_view[str(int(viewidx))] = {
            "detected": True,
            "pattern": f"{used_pattern[0]}x{used_pattern[1]}" if used_pattern is not None else None,
            "count": int(np.sum(np.isfinite(view_residual))),
            "residual": metric_stats(view_residual),
        }
    return {
        "detected": True,
        "pattern": f"{pattern[0]}x{pattern[1]}" if pattern is not None else None,
        "center_points": int(center_corners.shape[0]),
        "detected_views": int(sum(1 for item in per_view.values() if item["detected"])),
        "residual": metric_stats(residuals),
        "per_view": per_view,
        "_values": residuals,
    }


def gradient_sample_points(center: np.ndarray, depth: np.ndarray, field_data: dict[str, Any], points_per_cell: int, percentile: float, depth_edge_mm: float) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(center.astype(np.float32))
    grad = np.hypot(gx, gy)
    valid_depth = np.isfinite(depth) & (depth > 0)
    if np.any(valid_depth):
        fill = float(np.nanmedian(depth[valid_depth]))
        zy, zx = np.gradient(np.where(valid_depth, depth, fill))
        valid_depth &= np.hypot(zx, zy) < depth_edge_mm
    valid_intensity = (center > 5.0 / 255.0) & (center < 250.0 / 255.0)
    valid = valid_depth & valid_intensity
    threshold = np.percentile(grad[valid], percentile) if np.any(valid) else np.percentile(grad, percentile)
    mask = valid & (grad >= threshold)
    height, width = center.shape
    nx, ny = np.asarray(field_data["a"]).shape
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rng = np.random.default_rng(37)
    for by in range(ny):
        y0 = int(round(by * height / ny))
        y1 = int(round((by + 1) * height / ny))
        for bx in range(nx):
            x0 = int(round(bx * width / nx))
            x1 = int(round((bx + 1) * width / nx))
            yy, xx = np.where(mask[y0:y1, x0:x1])
            if xx.size == 0:
                continue
            count = min(points_per_cell, xx.size)
            pick = rng.choice(xx.size, size=count, replace=False)
            xs.append((xx[pick] + x0).astype(np.float32))
            ys.append((yy[pick] + y0).astype(np.float32))
    if not xs:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    return np.concatenate(xs), np.concatenate(ys)


def sample_image(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        image.astype(np.float32),
        x.reshape(1, -1).astype(np.float32),
        y.reshape(1, -1).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1)


def evaluate_photometric(
    prefield_stack: np.ndarray,
    corrected_stack: np.ndarray,
    depth: np.ndarray,
    field_data: dict[str, Any],
    stack_viewidxs: list[int],
    points_per_cell: int,
    gradient_percentile: float,
    depth_edge_mm: float,
) -> dict[str, Any]:
    prefield_stack = normalize_stack(prefield_stack)
    corrected_stack = normalize_stack(corrected_stack)
    center_viewidx = int(np.median(stack_viewidxs))
    stack_index = {int(viewidx): idx for idx, viewidx in enumerate(stack_viewidxs)}
    center_stack_idx = stack_index.get(center_viewidx)
    if center_stack_idx is None:
        return {"sample_points": 0, "prefield": metric_stats([]), "corrected": metric_stats([]), "improvement_fraction": None, "_prefield_values": [], "_corrected_values": []}
    center = prefield_stack[center_stack_idx]
    xs, ys = gradient_sample_points(center, depth, field_data, points_per_cell, gradient_percentile, depth_edge_mm)
    if xs.size == 0:
        return {"sample_points": 0, "prefield": metric_stats([]), "corrected": metric_stats([]), "improvement_fraction": None, "_prefield_values": [], "_corrected_values": []}
    height, width = center.shape
    bx, by = block_xy(np.column_stack([xs, ys]), (height, width), np.asarray(field_data["block_size"]).reshape(-1), np.asarray(field_data["a"]).shape)
    z = sample_image(depth.astype(np.float32), xs, ys)
    ref = sample_image(center, xs, ys)
    valid = (bx >= 0) & (by >= 0) & np.isfinite(z) & (z > 0) & np.isfinite(ref)
    prefield_losses: list[float] = []
    corrected_losses: list[float] = []
    viewidxs = np.asarray(field_data["viewidxs"]).reshape(-1).astype(np.int64)
    uv_offsets = np.asarray(field_data["uv_offsets"], dtype=np.float64)
    for local_view, viewidx in enumerate(viewidxs):
        if int(viewidx) == center_viewidx:
            continue
        stack_idx = stack_index.get(int(viewidx))
        if stack_idx is None:
            continue
        uv_v, uv_u = uv_offsets[local_view]
        pred = field_data["a"][bx, by] / (z + field_data["b"][bx, by]) + field_data["c"][bx, by]
        wx = xs + pred.astype(np.float32) * float(uv_u)
        wy = ys + pred.astype(np.float32) * float(uv_v)
        inside = valid & (wx >= 1.0) & (wx <= width - 2.0) & (wy >= 1.0) & (wy <= height - 2.0)
        if not np.any(inside):
            continue
        prefield_sample = sample_image(prefield_stack[stack_idx], wx[inside], wy[inside])
        corrected_sample = sample_image(corrected_stack[stack_idx], wx[inside], wy[inside])
        ref_values = ref[inside]
        prefield_losses.extend(np.sqrt((prefield_sample - ref_values) ** 2 + 1e-4).astype(float).tolist())
        corrected_losses.extend(np.sqrt((corrected_sample - ref_values) ** 2 + 1e-4).astype(float).tolist())
    prefield_stats = metric_stats(prefield_losses)
    corrected_stats = metric_stats(corrected_losses)
    prefield_mean = prefield_stats["mean"]
    corrected_mean = corrected_stats["mean"]
    improvement = None if prefield_mean in (None, 0) or corrected_mean is None else float((prefield_mean - corrected_mean) / max(prefield_mean, 1e-12))
    return {
        "sample_points": int(xs.size),
        "prefield": prefield_stats,
        "corrected": corrected_stats,
        "improvement_fraction": improvement,
        "_prefield_values": prefield_losses,
        "_corrected_values": corrected_losses,
    }


def summarize_set(sample_results: list[dict[str, Any]]) -> dict[str, Any]:
    prefield_geo: list[float] = []
    corrected_geo: list[float] = []
    prefield_photo: list[float] = []
    corrected_photo: list[float] = []
    for item in sample_results:
        prefield_geo.extend(item["geometry"]["prefield_values"])
        corrected_geo.extend(item["geometry"]["corrected_values"])
        prefield_photo.extend(item["photometric"]["prefield_values"])
        corrected_photo.extend(item["photometric"]["corrected_values"])
    prefield_photo_stats = metric_stats(prefield_photo)
    corrected_photo_stats = metric_stats(corrected_photo)
    prefield_photo_mean = prefield_photo_stats["mean"]
    corrected_photo_mean = corrected_photo_stats["mean"]
    return {
        "geometry": {"prefield": metric_stats(prefield_geo), "corrected": metric_stats(corrected_geo)},
        "photometric": {
            "prefield": prefield_photo_stats,
            "corrected": corrected_photo_stats,
            "improvement_fraction": None
            if prefield_photo_mean in (None, 0) or corrected_photo_mean is None
            else float((prefield_photo_mean - corrected_photo_mean) / max(prefield_photo_mean, 1e-12)),
        },
    }


def save_summary_figures(summary: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = []
    geo_prefield = []
    geo_corr = []
    photo_prefield = []
    photo_corr = []
    for set_name, set_summary in summary["sets"].items():
        labels.append(set_name)
        geo_prefield.append(set_summary["aggregate"]["geometry"]["prefield"]["rms"] or np.nan)
        geo_corr.append(set_summary["aggregate"]["geometry"]["corrected"]["rms"] or np.nan)
        photo_prefield.append(set_summary["aggregate"]["photometric"]["prefield"]["mean"] or np.nan)
        photo_corr.append(set_summary["aggregate"]["photometric"]["corrected"]["mean"] or np.nan)
    if not labels:
        return
    x = np.arange(len(labels))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].bar(x - width / 2, geo_prefield, width, label="prefield .tif")
    axes[0].bar(x + width / 2, geo_corr, width, label="corrected")
    axes[0].set_title("Geometry residual RMS")
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].legend()
    axes[1].bar(x - width / 2, photo_prefield, width, label="prefield .tif")
    axes[1].bar(x + width / 2, photo_corr, width, label="corrected")
    axes[1].set_title("Photometric robust L1 mean")
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].legend()
    fig.savefig(output_dir / "fieldoffset_quality_overview.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    field_asset_dir = config["paths"]["field_calib"]["asset_dir"]
    field_mat = args.field_calibration_mat or (field_asset_dir / "field_calibration.mat")
    output_dir = args.output_dir or (field_asset_dir / "fieldoffset_quality")
    output_dir.mkdir(parents=True, exist_ok=True)
    field_data = load_field_calibration(config, field_mat)
    patterns = parse_patterns(args.checkerboard_patterns)
    nnum = int(config["preprocess"]["Nnum"])

    summary: dict[str, Any] = {
        "config": args.config,
        "field_calibration_mat": str(field_mat),
        "output_dir": str(output_dir),
        "generated_corrected_stacks": True,
        "configured_quality_sets": list(config["fieldoffset_quality"]["sets"]),
        "sets": {},
    }
    for set_name in resolve_requested_sets(config, args.sets):
        remap_dir, set_kind = resolve_set_dir(config, set_name)
        stack_viewidxs = resolve_viewidxs(
            config["checkerboard"]["view_spec"] if set_kind == "checkerboard" else config["preprocess"]["view_spec"],
            nnum,
        )
        sample_results: list[dict[str, Any]] = []
        for name, stack_path, depth_path in list_samples(remap_dir, args.max_samples, args.sample_offset):
            prefield_stack_disk = tif.imread(stack_path)
            prefield_stack = normalize_stack(prefield_stack_disk)
            depth = tif.imread(depth_path).astype(np.float32)
            corrected = build_corrected_stack(prefield_stack, field_data, stack_viewidxs)
            corrected_path = output_dir / "corrected_stacks" / set_name / f"{name}_interp.tif"
            write_corrected_stack(corrected_path, corrected, prefield_stack_disk.dtype)
            prefield_geo = evaluate_checker_geometry(prefield_stack, depth, field_data, stack_viewidxs, patterns)
            corrected_geo = evaluate_checker_geometry(corrected, depth, field_data, stack_viewidxs, patterns)
            photometric = evaluate_photometric(
                prefield_stack,
                corrected,
                depth,
                field_data,
                stack_viewidxs,
                args.points_per_cell,
                args.gradient_percentile,
                args.depth_edge_mm,
            )
            sample_results.append(
                {
                    "set": set_name,
                    "name": name,
                    "stack_path": str(stack_path),
                    "depth_path": str(depth_path),
                    "corrected_stack_path": str(corrected_path),
                    "geometry": {
                        "prefield": prefield_geo,
                        "corrected": corrected_geo,
                        "prefield_values": prefield_geo["_values"],
                        "corrected_values": corrected_geo["_values"],
                    },
                    "photometric": {
                        "prefield": photometric["prefield"],
                        "corrected": photometric["corrected"],
                        "improvement_fraction": photometric["improvement_fraction"],
                        "sample_points": photometric["sample_points"],
                        "prefield_values": photometric["_prefield_values"],
                        "corrected_values": photometric["_corrected_values"],
                    },
                }
            )
            sample_results[-1]["geometry"]["prefield"].pop("_values", None)
            sample_results[-1]["geometry"]["corrected"].pop("_values", None)
            photometric.pop("_prefield_values", None)
            photometric.pop("_corrected_values", None)
        summary["sets"][set_name] = {
            "input_dir": str(remap_dir),
            "sample_count": len(sample_results),
            "samples": sample_results,
            "aggregate": summarize_set(sample_results),
        }
        for sample in sample_results:
            sample["geometry"].pop("prefield_values", None)
            sample["geometry"].pop("corrected_values", None)
            sample["photometric"].pop("prefield_values", None)
            sample["photometric"].pop("corrected_values", None)
    save_summary_figures(summary, output_dir)
    summary_path = output_dir / "fieldoffset_quality_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
