from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

from pointboard_disparity_validation import (
    compute_norm_disparity,
    detect_view_points,
    ensure_projected_depth,
    match_points,
    reciprocal_model,
    robust_mad,
    sample_depth,
)
from project_contracts import center_asset_paths, load_config, load_field_calibration, resolve_viewidxs


@dataclass
class CorrectionValidation:
    folder: str
    usable_tracks: int
    candidate_center_points: int
    norm_disp_pairs: int
    depth_min: float
    depth_max: float
    before_trimmed_rms: float
    after_trimmed_rms: float
    before_inlier_ratio: float
    after_inlier_ratio: float
    before_per_point_mad: float
    after_per_point_mad: float
    before_per_view_mad: float
    after_per_view_mad: float
    plot_path: str
    warning: str


@dataclass
class ScatterPayload:
    folder: str
    depth: float
    before_norm_disp: float
    after_norm_disp: float
    view_local_idx: int
    point_idx: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Use pointboard tracks to validate checkerboard field correction.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--probe-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--sample-names", nargs="*", default=["00002", "00020", "00038"])
    parser.add_argument("--match-radius", type=float, default=6.0)
    parser.add_argument("--min-views", type=int, default=8, help="Minimum matched views including center view.")
    parser.add_argument("--depth-min", type=float, default=1000.0)
    parser.add_argument("--depth-max", type=float, default=2600.0)
    return parser


def build_tracks(
    folder: str,
    config: dict[str, Any],
    probe_root: Path,
    match_radius: float,
    min_views: int,
    depth_min: float,
    depth_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], int]:
    remap_dir = probe_root / "remap"
    stack = tif.imread(remap_dir / f"{folder}.tif")
    preprocess_cfg = config["preprocess"]
    checkerboard_cfg = config["checkerboard"]
    nnum = int(preprocess_cfg["Nnum"])
    viewidxs = resolve_viewidxs(checkerboard_cfg["view_spec"], nnum)
    field_viewidxs = resolve_viewidxs(checkerboard_cfg["field_view_spec"], nnum)
    stack_indices = [viewidxs.index(viewidx) for viewidx in field_viewidxs]
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    center_local_idx = field_viewidxs.index(center_viewidx)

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
    center_assets = center_asset_paths(config)
    depth_path = ensure_projected_depth(folder, remap_dir, center_assets["calibration_mat"])
    depth = tif.imread(depth_path).astype(np.float32)
    center_depths = sample_depth(depth, center_points)
    depth_mask = np.isfinite(center_depths) & (center_depths > depth_min) & (center_depths < depth_max)
    usable_mask = (matched_view_counts >= min_views) & depth_mask
    return tracks[usable_mask], center_points[usable_mask], center_depths[usable_mask], center_points, field_viewidxs, center_local_idx


def uv_offsets_for_views(field_viewidxs: list[int], nnum: int) -> np.ndarray:
    center_viewidx = (nnum // 2) * nnum + nnum // 2
    center_uv = np.asarray(divmod(center_viewidx, nnum), dtype=np.float32)
    uvs = np.asarray([divmod(viewidx, nnum) for viewidx in field_viewidxs], dtype=np.float32)
    return uvs - center_uv[None, :]


def sample_field_offsets(
    tracks: np.ndarray,
    center_points: np.ndarray,
    field_viewidxs: list[int],
    field_data: dict[str, Any],
) -> np.ndarray:
    offsets = np.zeros_like(tracks, dtype=np.float32)
    block_size = np.asarray(field_data["block_size"]).reshape(-1)
    block_h = float(block_size[0])
    block_w = float(block_size[1])
    fieldoffset = np.asarray(field_data["fieldoffset"], dtype=np.float32)
    view_to_field_idx = {int(viewidx): idx for idx, viewidx in enumerate(np.asarray(field_data["viewidxs"]).reshape(-1))}
    max_x = fieldoffset.shape[0] - 1
    max_y = fieldoffset.shape[1] - 1
    for point_idx, point in enumerate(center_points):
        block_x = int(np.clip(np.floor(float(point[0]) / block_w), 0, max_x))
        block_y = int(np.clip(np.floor(float(point[1]) / block_h), 0, max_y))
        for local_idx, viewidx in enumerate(field_viewidxs):
            field_idx = view_to_field_idx.get(int(viewidx))
            if field_idx is None:
                continue
            offsets[point_idx, local_idx, :] = fieldoffset[block_x, block_y, field_idx, :]
    return offsets


def fit_trimmed_rms(depths: np.ndarray, norm_disp: np.ndarray) -> tuple[float, float]:
    if len(norm_disp) < 100:
        return float("nan"), float("nan")
    try:
        params, _cov = curve_fit(
            reciprocal_model,
            depths.astype(np.float64),
            norm_disp.astype(np.float64),
            p0=np.asarray([1000.0, 0.0, 0.0], dtype=np.float64),
            maxfev=20000,
        )
        residual = norm_disp - reciprocal_model(depths, *params)
        abs_res = np.abs(residual)
        center = np.median(abs_res)
        threshold = float(center + 3.0 * np.median(np.abs(abs_res - center)))
        if not np.isfinite(threshold) or threshold <= 0:
            threshold = float(np.percentile(abs_res, 75))
        inliers = abs_res <= threshold
        if np.sum(inliers) < 50:
            return float("nan"), float(np.mean(inliers))
        params_trim, _cov = curve_fit(
            reciprocal_model,
            depths[inliers].astype(np.float64),
            norm_disp[inliers].astype(np.float64),
            p0=np.asarray(params, dtype=np.float64),
            maxfev=20000,
        )
        residual_trim = norm_disp[inliers] - reciprocal_model(depths[inliers], *params_trim)
        return float(np.sqrt(np.mean(residual_trim * residual_trim))), float(np.mean(inliers))
    except Exception:
        return float("nan"), float("nan")


def grouped_mad(values: np.ndarray, group_ids: np.ndarray) -> float:
    mads: list[float] = []
    for group_id in np.unique(group_ids):
        group_values = values[group_ids == group_id]
        if group_values.size:
            mads.append(robust_mad(group_values))
    if not mads:
        return float("nan")
    return float(np.median(np.asarray(mads, dtype=np.float32)))


def norm_disp_payload(
    tracks: np.ndarray,
    depths: np.ndarray,
    center_local_idx: int,
    uv_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    norm_disp, point_ids, view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
    repeated_depths = depths[point_ids] if point_ids.size else np.zeros((0,), dtype=np.float32)
    valid = np.isfinite(norm_disp) & np.isfinite(repeated_depths)
    return norm_disp[valid], repeated_depths[valid], point_ids[valid], view_ids[valid]


def plot_before_after(
    before_depths: np.ndarray,
    before_norm: np.ndarray,
    after_depths: np.ndarray,
    after_norm: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140, sharey=True)
    axes[0].scatter(before_depths, before_norm, s=5, alpha=0.35)
    axes[0].set_title("Before fieldoffset")
    axes[1].scatter(after_depths, after_norm, s=5, alpha=0.35)
    axes[1].set_title("After checkerboard fieldoffset")
    for ax in axes:
        ax.set_xlabel("Projected depth")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Normalized disparity")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def center_field_curve_params(field_data: dict[str, Any]) -> tuple[float, float, float]:
    fielda = np.asarray(field_data["fielda"], dtype=np.float64)
    fieldb = np.asarray(field_data["fieldb"], dtype=np.float64)
    fieldc = np.asarray(field_data["fieldc"], dtype=np.float64)
    cx = fielda.shape[0] // 2
    cy = fielda.shape[1] // 2
    return float(fielda[cx, cy]), float(fieldb[cx, cy]), float(fieldc[cx, cy])


def plot_global_scatter(
    payloads: list[ScatterPayload],
    field_data: dict[str, Any],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    depths = np.asarray([p.depth for p in payloads], dtype=np.float32)
    before = np.asarray([p.before_norm_disp for p in payloads], dtype=np.float32)
    after = np.asarray([p.after_norm_disp for p in payloads], dtype=np.float32)
    valid = np.isfinite(depths) & np.isfinite(before) & np.isfinite(after)
    depths = depths[valid]
    before = before[valid]
    after = after[valid]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, sharey=True)
    axes[0].scatter(depths, before, s=2, alpha=0.14, linewidths=0)
    axes[1].scatter(depths, after, s=2, alpha=0.14, linewidths=0)
    a, b, c = center_field_curve_params(field_data)
    if depths.size:
        xs = np.linspace(float(np.nanmin(depths)), float(np.nanmax(depths)), 400)
        ys = reciprocal_model(xs, a, b, c)
        for ax in axes:
            ax.plot(xs, ys, color="black", linewidth=1.5, label="checkerboard center-block curve")
            ax.legend(loc="best", fontsize=8)
    axes[0].set_title("Pointboard before checkerboard fieldoffset")
    axes[1].set_title("Pointboard after checkerboard fieldoffset")
    for ax in axes:
        ax.set_xlabel("Projected depth")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Normalized disparity")
    fig.suptitle("All pointboard samples: normalized disparity vs depth")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def write_global_scatter(payloads: list[ScatterPayload], field_data: dict[str, Any], probe_root: Path) -> None:
    output_dir = probe_root / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pointboard_global_norm_disp_scatter.csv"
    records = [asdict(payload) for payload in payloads]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if records:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    plot_global_scatter(payloads, field_data, output_dir / "pointboard_global_norm_disp_before_after.png")


def validate_sample(
    folder: str,
    config: dict[str, Any],
    field_data: dict[str, Any],
    probe_root: Path,
    match_radius: float,
    min_views: int,
    depth_min: float,
    depth_max: float,
) -> tuple[CorrectionValidation, list[ScatterPayload]]:
    preprocess_cfg = config["preprocess"]
    nnum = int(preprocess_cfg["Nnum"])
    tracks, center_points, depths, all_center_points, field_viewidxs, center_local_idx = build_tracks(
        folder,
        config,
        probe_root,
        match_radius,
        min_views,
        depth_min,
        depth_max,
    )
    uv_offsets = uv_offsets_for_views(field_viewidxs, nnum)
    before_norm, before_depths, before_point_ids, before_view_ids = norm_disp_payload(tracks, depths, center_local_idx, uv_offsets)
    offsets = sample_field_offsets(tracks, center_points, field_viewidxs, field_data)
    corrected_tracks = tracks + offsets
    after_norm, after_depths, after_point_ids, after_view_ids = norm_disp_payload(corrected_tracks, depths, center_local_idx, uv_offsets)
    payload_count = min(len(before_norm), len(after_norm), len(before_depths), len(before_point_ids), len(before_view_ids))
    scatter_payloads = [
        ScatterPayload(
            folder=folder,
            depth=float(before_depths[idx]),
            before_norm_disp=float(before_norm[idx]),
            after_norm_disp=float(after_norm[idx]),
            view_local_idx=int(before_view_ids[idx]),
            point_idx=int(before_point_ids[idx]),
        )
        for idx in range(payload_count)
        if np.isfinite(before_depths[idx]) and np.isfinite(before_norm[idx]) and np.isfinite(after_norm[idx])
    ]

    before_rms, before_inlier = fit_trimmed_rms(before_depths, before_norm)
    after_rms, after_inlier = fit_trimmed_rms(after_depths, after_norm)
    plot_path = probe_root / "validation" / f"{folder}_fieldoffset_before_after.png"
    plot_before_after(before_depths, before_norm, after_depths, after_norm, plot_path, f"{folder}: pointboard check of checkerboard fieldoffset")

    warning = ""
    if len(tracks) < 12:
        warning = "too_few_tracks"
    return CorrectionValidation(
        folder=folder,
        usable_tracks=int(len(tracks)),
        candidate_center_points=int(len(all_center_points)),
        norm_disp_pairs=int(len(before_norm)),
        depth_min=float(np.nanmin(depths)) if depths.size else float("nan"),
        depth_max=float(np.nanmax(depths)) if depths.size else float("nan"),
        before_trimmed_rms=before_rms,
        after_trimmed_rms=after_rms,
        before_inlier_ratio=before_inlier,
        after_inlier_ratio=after_inlier,
        before_per_point_mad=grouped_mad(before_norm, before_point_ids),
        after_per_point_mad=grouped_mad(after_norm, after_point_ids),
        before_per_view_mad=grouped_mad(before_norm, before_view_ids),
        after_per_view_mad=grouped_mad(after_norm, after_view_ids),
        plot_path=str(plot_path),
        warning=warning,
    ), scatter_payloads


def write_summary(results: list[CorrectionValidation], probe_root: Path) -> None:
    output_dir = probe_root / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    (output_dir / "pointboard_field_correction_validation_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_dir / "pointboard_field_correction_validation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if not payload:
            return
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    field_data = load_field_calibration(config)
    results: list[CorrectionValidation] = []
    scatter_payloads: list[ScatterPayload] = []
    for folder in args.sample_names:
        result, payload = validate_sample(
            folder=folder,
            config=config,
            field_data=field_data,
            probe_root=args.probe_root,
            match_radius=args.match_radius,
            min_views=args.min_views,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )
        results.append(result)
        scatter_payloads.extend(payload)
        print(
            f"{folder}: tracks={result.usable_tracks}/{result.candidate_center_points} "
            f"pairs={result.norm_disp_pairs} rms {result.before_trimmed_rms:.4f}->{result.after_trimmed_rms:.4f} "
            f"pointMAD {result.before_per_point_mad:.4f}->{result.after_per_point_mad:.4f}"
        )
    write_summary(results, args.probe_root)
    write_global_scatter(scatter_payloads, field_data, args.probe_root)


if __name__ == "__main__":
    main()
