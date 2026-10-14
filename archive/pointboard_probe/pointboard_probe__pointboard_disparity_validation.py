from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROBE_DIR = Path(__file__).resolve().parent
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

from algorithms.depth_projection.project_depth import project_depth_file
from pointboard_detection_probe import choose_points, fit_grid
from configs.contracts import center_asset_paths, load_config, resolve_viewidxs


@dataclass
class SampleValidation:
    folder: str
    tracked_points: int
    complete_tracked_points: int
    candidate_center_points: int
    valid_depth_points: int
    depth_min: float
    depth_max: float
    norm_disp_count: int
    norm_disp_median: float
    norm_disp_mad: float
    fit_a: float
    fit_b: float
    fit_c: float
    fit_rms: float
    trimmed_fit_rms: float
    trimmed_inlier_ratio: float
    per_view_median_mad: float
    overlay_path: str
    plot_path: str
    warning: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate pointboard as supplemental disparity-depth data.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--probe-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--sample-names", nargs="*", default=["00002", "00020", "00038"])
    parser.add_argument("--match-radius", type=float, default=12.0)
    parser.add_argument("--min-views", type=int, default=13, help="Minimum matched views including center view.")
    parser.add_argument("--depth-min", type=float, default=1000.0)
    parser.add_argument("--depth-max", type=float, default=2600.0)
    return parser


def to_uint8_image(view: np.ndarray) -> np.ndarray:
    if view.dtype == np.uint8:
        return view
    arr = view.astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def detect_view_points(view: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    gray = to_uint8_image(view)
    _method, points = choose_points(gray)
    fit_points, row_col, _residual, _spacing, rms, _max_res, _angle, _rows, _cols, _occ = fit_grid(points)
    return fit_points.astype(np.float32), row_col.astype(np.int32), float(rms), float(_spacing)


def ensure_projected_depth(folder: str, remap_dir: Path, center_calibration_mat: Path) -> Path:
    proj_path = remap_dir / f"{folder}_z_proj.tif"
    if proj_path.exists():
        return proj_path
    x_path = remap_dir / f"{folder}_x.tif"
    y_path = remap_dir / f"{folder}_y.tif"
    z_path = remap_dir / f"{folder}_z.tif"
    if not x_path.exists() or not y_path.exists() or not z_path.exists():
        raise FileNotFoundError(f"Missing XYZ mpdat remap files for {folder}")
    project_depth_file(x_path, y_path, z_path, center_calibration_mat, 1024, 768, proj_path)
    return proj_path


def match_points(reference: np.ndarray, target: np.ndarray, radius: float) -> np.ndarray:
    matches = np.full((len(reference), 2), np.nan, dtype=np.float32)
    if len(reference) == 0 or len(target) == 0:
        return matches
    shift = np.median(target, axis=0) - np.median(reference, axis=0)
    predicted = reference + shift[None, :]
    used: set[int] = set()
    for idx, point in enumerate(predicted):
        deltas = target - point[None, :]
        dists = np.sqrt(np.sum(deltas * deltas, axis=1))
        order = np.argsort(dists)
        for candidate in order:
            if float(dists[candidate]) > radius:
                break
            if int(candidate) in used:
                continue
            matches[idx] = target[candidate]
            used.add(int(candidate))
            break
    return matches


def sample_depth(depth: np.ndarray, points: np.ndarray) -> np.ndarray:
    values = np.full((len(points),), np.nan, dtype=np.float32)
    height, width = depth.shape
    for idx, (x, y) in enumerate(points):
        xi = int(round(float(x)))
        yi = int(round(float(y)))
        if 0 <= xi < width and 0 <= yi < height:
            values[idx] = float(depth[yi, xi])
    return values


def compute_norm_disparity(
    tracks: np.ndarray,
    center_local_idx: int,
    uv_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    non_center = np.where(np.any(uv_offsets != 0, axis=1))[0]
    values: list[np.ndarray] = []
    point_ids: list[np.ndarray] = []
    view_ids: list[np.ndarray] = []
    center = tracks[:, center_local_idx, :]
    for local_idx in non_center:
        uv = uv_offsets[local_idx].astype(np.float32)
        uv_norm = float(np.linalg.norm(uv))
        if uv_norm <= 0:
            continue
        uv_dir = uv / uv_norm
        disp = tracks[:, local_idx, :] - center
        valid = np.all(np.isfinite(disp), axis=1) & np.all(np.isfinite(center), axis=1)
        norm_disp = (disp[:, 0] * uv_dir[1] + disp[:, 1] * uv_dir[0]) / uv_norm
        values.append(norm_disp[valid])
        point_ids.append(np.where(valid)[0].astype(np.int32))
        view_ids.append(np.full((int(np.sum(valid)),), local_idx, dtype=np.int32))
    if not values:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    return (
        np.concatenate(values).astype(np.float32),
        np.concatenate(point_ids).astype(np.int32),
        np.concatenate(view_ids).astype(np.int32),
    )


def reciprocal_model(depth: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.power(depth + b, -1.0) + c


def robust_mad(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def draw_tracks_overlay(
    center_view: np.ndarray,
    center_points: np.ndarray,
    tracked_mask: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    image = cv2.cvtColor(to_uint8_image(center_view), cv2.COLOR_GRAY2BGR)
    for idx, point in enumerate(center_points):
        color = (0, 255, 0) if tracked_mask[idx] else (0, 0, 255)
        cv2.circle(image, (int(round(point[0])), int(round(point[1]))), 4, color, 1, lineType=cv2.LINE_AA)
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def plot_disparity_depth(
    depths: np.ndarray,
    norm_disp: np.ndarray,
    fit_params: tuple[float, float, float] | None,
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    ax.scatter(depths, norm_disp, s=5, alpha=0.35)
    if fit_params is not None and depths.size:
        xs = np.linspace(float(np.nanmin(depths)), float(np.nanmax(depths)), 300)
        ax.plot(xs, reciprocal_model(xs, *fit_params), color="black", linewidth=1.5)
    ax.set_xlabel("Projected depth")
    ax.set_ylabel("Normalized disparity")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def median_per_view_mad(norm_disp: np.ndarray, view_ids: np.ndarray) -> float:
    mads: list[float] = []
    for view_id in np.unique(view_ids):
        values = norm_disp[view_ids == view_id]
        if values.size:
            mads.append(robust_mad(values))
    if not mads:
        return float("nan")
    return float(np.median(np.asarray(mads, dtype=np.float32)))


def validate_sample(
    folder: str,
    config: dict[str, Any],
    probe_root: Path,
    match_radius: float,
    min_views: int,
    depth_min: float,
    depth_max: float,
) -> SampleValidation:
    remap_dir = probe_root / "remap"
    stack_path = remap_dir / f"{folder}.tif"
    if not stack_path.exists():
        raise FileNotFoundError(f"Missing remapped stack: {stack_path}")
    stack = tif.imread(stack_path)
    preprocess_cfg = config["preprocess"]
    checkerboard_cfg = config["checkerboard"]
    nnum = int(preprocess_cfg["Nnum"])
    viewidxs = resolve_viewidxs(checkerboard_cfg["view_spec"], nnum)
    field_viewidxs = resolve_viewidxs(checkerboard_cfg["field_view_spec"], nnum)
    stack_indices = [viewidxs.index(viewidx) for viewidx in field_viewidxs]
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    center_local_idx = field_viewidxs.index(center_viewidx)
    uvs = np.asarray([[divmod(viewidx, nnum)[0], divmod(viewidx, nnum)[1]] for viewidx in field_viewidxs], dtype=np.float32)
    center_uv = np.asarray(divmod(center_viewidx, nnum), dtype=np.float32)
    uv_offsets = uvs - center_uv[None, :]

    detected: list[np.ndarray] = []
    for stack_idx in stack_indices:
        points, _row_col, _rms, _spacing = detect_view_points(stack[stack_idx])
        detected.append(points)

    center_points = detected[center_local_idx]
    tracks = np.full((len(center_points), len(stack_indices), 2), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = center_points
    for local_idx, points in enumerate(detected):
        if local_idx == center_local_idx:
            continue
        tracks[:, local_idx, :] = match_points(center_points, points, radius=match_radius)

    matched_view_counts = np.sum(np.all(np.isfinite(tracks), axis=2), axis=1)
    complete_mask = matched_view_counts == len(stack_indices)
    center_assets = center_asset_paths(config)
    depth_path = ensure_projected_depth(folder, remap_dir, center_assets["calibration_mat"])
    depth = tif.imread(depth_path).astype(np.float32)
    center_depths = sample_depth(depth, center_points)
    depth_mask = np.isfinite(center_depths) & (center_depths > depth_min) & (center_depths < depth_max)
    usable_mask = (matched_view_counts >= min_views) & depth_mask
    usable_tracks = tracks[usable_mask]
    usable_depths = center_depths[usable_mask]
    norm_disp, point_ids, view_ids = compute_norm_disparity(usable_tracks, center_local_idx, uv_offsets)
    repeated_depths = usable_depths[point_ids] if point_ids.size else np.zeros((0,), dtype=np.float32)
    valid_pair_mask = np.isfinite(norm_disp) & np.isfinite(repeated_depths)
    norm_disp = norm_disp[valid_pair_mask]
    repeated_depths = repeated_depths[valid_pair_mask]

    warning = ""
    fit_params: tuple[float, float, float] | None = None
    fit_rms = float("nan")
    trimmed_fit_rms = float("nan")
    trimmed_inlier_ratio = float("nan")
    if len(usable_depths) < 12:
        warning = "too_few_complete_tracks"
    elif len(norm_disp) < 100:
        warning = "too_few_disparity_pairs"
    else:
        try:
            params, _cov = curve_fit(
                reciprocal_model,
                repeated_depths.astype(np.float64),
                norm_disp.astype(np.float64),
                p0=np.asarray([1000.0, 0.0, 0.0], dtype=np.float64),
                maxfev=20000,
            )
            fit_params = (float(params[0]), float(params[1]), float(params[2]))
            residual = norm_disp - reciprocal_model(repeated_depths, *fit_params)
            fit_rms = float(np.sqrt(np.mean(residual * residual)))
            residual_abs = np.abs(residual)
            threshold = float(np.median(residual_abs) + 3.0 * np.median(np.abs(residual_abs - np.median(residual_abs))))
            if not np.isfinite(threshold) or threshold <= 0:
                threshold = float(np.percentile(residual_abs, 75))
            inliers = residual_abs <= threshold
            trimmed_inlier_ratio = float(np.mean(inliers))
            if np.sum(inliers) >= 50:
                params_trim, _cov_trim = curve_fit(
                    reciprocal_model,
                    repeated_depths[inliers].astype(np.float64),
                    norm_disp[inliers].astype(np.float64),
                    p0=np.asarray(fit_params, dtype=np.float64),
                    maxfev=20000,
                )
                fit_params = (float(params_trim[0]), float(params_trim[1]), float(params_trim[2]))
                residual_trim = norm_disp[inliers] - reciprocal_model(repeated_depths[inliers], *fit_params)
                trimmed_fit_rms = float(np.sqrt(np.mean(residual_trim * residual_trim)))
        except Exception as exc:
            warning = f"fit_failed:{exc}"

    overlay_path = probe_root / "validation" / f"{folder}_tracks_overlay.png"
    plot_path = probe_root / "validation" / f"{folder}_norm_disp_vs_depth.png"
    draw_tracks_overlay(
        stack[stack_indices[center_local_idx]],
        center_points,
        usable_mask,
        overlay_path,
        f"{folder}: complete={int(np.sum(usable_mask))}/{len(center_points)}",
    )
    plot_disparity_depth(
        repeated_depths,
        norm_disp,
        fit_params,
        plot_path,
        f"{folder}: pointboard normalized disparity vs depth",
    )
    if fit_params is None:
        fit_params = (float("nan"), float("nan"), float("nan"))
    return SampleValidation(
        folder=folder,
        tracked_points=int(np.sum(usable_mask)),
        complete_tracked_points=int(np.sum(complete_mask & depth_mask)),
        candidate_center_points=int(len(center_points)),
        valid_depth_points=int(np.sum(depth_mask)),
        depth_min=float(np.nanmin(usable_depths)) if usable_depths.size else float("nan"),
        depth_max=float(np.nanmax(usable_depths)) if usable_depths.size else float("nan"),
        norm_disp_count=int(len(norm_disp)),
        norm_disp_median=float(np.median(norm_disp)) if norm_disp.size else float("nan"),
        norm_disp_mad=robust_mad(norm_disp),
        fit_a=fit_params[0],
        fit_b=fit_params[1],
        fit_c=fit_params[2],
        fit_rms=fit_rms,
        trimmed_fit_rms=trimmed_fit_rms,
        trimmed_inlier_ratio=trimmed_inlier_ratio,
        per_view_median_mad=median_per_view_mad(norm_disp, view_ids),
        overlay_path=str(overlay_path),
        plot_path=str(plot_path),
        warning=warning,
    )


def write_summary(results: list[SampleValidation], probe_root: Path) -> None:
    output_dir = probe_root / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    (output_dir / "pointboard_disparity_validation_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_dir / "pointboard_disparity_validation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if not payload:
            return
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    results: list[SampleValidation] = []
    for folder in args.sample_names:
        result = validate_sample(
            folder=folder,
            config=config,
            probe_root=args.probe_root,
            match_radius=args.match_radius,
            min_views=args.min_views,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )
        results.append(result)
        print(
            f"{result.folder}: tracks={result.tracked_points}/{result.candidate_center_points} "
            f"complete={result.complete_tracked_points} "
            f"pairs={result.norm_disp_count} fit_rms={result.fit_rms:.4f} warning={result.warning}"
        )
    write_summary(results, args.probe_root)


if __name__ == "__main__":
    main()
