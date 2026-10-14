from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif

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
    reciprocal_model,
    sample_depth,
    to_uint8_image,
)
from pointboard_field_correction_validation import (
    ScatterPayload,
    fit_trimmed_rms,
    grouped_mad,
    plot_before_after,
    sample_field_offsets,
    uv_offsets_for_views,
)
from configs.contracts import center_asset_paths, load_config, load_field_calibration, resolve_viewidxs


@dataclass
class CorrShiftValidation:
    folder: str
    usable_tracks: int
    candidate_center_points: int
    norm_disp_pairs: int
    depth_min: float
    depth_max: float
    mean_score: float
    median_score: float
    mean_peak_gap: float
    before_trimmed_rms: float
    after_trimmed_rms: float
    before_inlier_ratio: float
    after_inlier_ratio: float
    before_per_point_mad: float
    after_per_point_mad: float
    before_per_view_mad: float
    after_per_view_mad: float
    overlay_path: str
    plot_path: str
    warning: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate pointboard field correction using center-seeded local correlation shifts.")
    parser.add_argument("--config", default="configs.dataset_20251222")
    parser.add_argument("--probe-root", type=Path, default=Path(r"debug\pointboard_probe"))
    parser.add_argument("--sample-names", nargs="*", default=None)
    parser.add_argument("--template-radius", type=int, default=10)
    parser.add_argument("--search-radius", type=int, default=20)
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--peak-gap-threshold", type=float, default=0.015)
    parser.add_argument("--min-views", type=int, default=8, help="Minimum tracked views including center view.")
    parser.add_argument("--depth-min", type=float, default=1000.0)
    parser.add_argument("--depth-max", type=float, default=2600.0)
    return parser


def list_depth_samples(probe_root: Path) -> list[str]:
    """Return remapped pointboard samples that have projected or raw depth data."""
    remap_dir = probe_root / "remap"
    samples: list[str] = []
    for path in sorted(remap_dir.glob("*_z.tif")):
        name = path.name
        if len(name) >= 10 and name[:5].isdigit():
            samples.append(name[:5])
    return samples


def _parabolic_offset(left: float, center: float, right: float) -> float:
    denom = left - 2.0 * center + right
    if abs(denom) < 1e-6:
        return 0.0
    value = 0.5 * (left - right) / denom
    return float(np.clip(value, -1.0, 1.0))


def _subpixel_peak(response: np.ndarray, peak_xy: tuple[int, int]) -> tuple[float, float]:
    x, y = peak_xy
    if x <= 0 or y <= 0 or x >= response.shape[1] - 1 or y >= response.shape[0] - 1:
        return float(x), float(y)
    dx = _parabolic_offset(float(response[y, x - 1]), float(response[y, x]), float(response[y, x + 1]))
    dy = _parabolic_offset(float(response[y - 1, x]), float(response[y, x]), float(response[y + 1, x]))
    return float(x) + dx, float(y) + dy


def _second_peak_score(response: np.ndarray, peak_xy: tuple[int, int], suppress_radius: int) -> float:
    masked = response.copy()
    x, y = peak_xy
    x0 = max(0, x - suppress_radius)
    x1 = min(masked.shape[1], x + suppress_radius + 1)
    y0 = max(0, y - suppress_radius)
    y1 = min(masked.shape[0], y + suppress_radius + 1)
    masked[y0:y1, x0:x1] = -np.inf
    value = float(np.max(masked))
    if not np.isfinite(value):
        return float("nan")
    return value


def dot_response_image(view: np.ndarray) -> np.ndarray:
    """Return a high-pass dark-dot response image for local correlation."""
    gray = to_uint8_image(view).astype(np.float32)
    small = cv2.GaussianBlur(gray, (0, 0), 1.0)
    large = cv2.GaussianBlur(gray, (0, 0), 6.0)
    response = large - small
    response -= float(np.mean(response))
    std = float(np.std(response))
    if std > 1e-6:
        response /= std
    return response.astype(np.float32)


def refine_dark_centroid(gray: np.ndarray, point: np.ndarray, radius: int) -> np.ndarray:
    """Refine a matched point as the weighted centroid of the local dark dot."""
    height, width = gray.shape
    x = float(point[0])
    y = float(point[1])
    xi = int(round(x))
    yi = int(round(y))
    r = int(radius)
    if xi - r < 0 or yi - r < 0 or xi + r + 1 > width or yi + r + 1 > height:
        return point.astype(np.float32)
    patch = gray[yi - r : yi + r + 1, xi - r : xi + r + 1].astype(np.float32)
    background = float(np.percentile(patch, 75))
    weights = np.clip(background - patch, 0.0, None)
    if float(np.sum(weights)) <= 1e-6:
        return point.astype(np.float32)
    yy, xx = np.mgrid[yi - r : yi + r + 1, xi - r : xi + r + 1].astype(np.float32)
    cx = float(np.sum(xx * weights) / np.sum(weights))
    cy = float(np.sum(yy * weights) / np.sum(weights))
    if np.hypot(cx - x, cy - y) > max(2.5, radius * 0.35):
        return point.astype(np.float32)
    return np.asarray([cx, cy], dtype=np.float32)


def correlate_point(
    center_img: np.ndarray,
    target_img: np.ndarray,
    target_gray: np.ndarray,
    point: np.ndarray,
    template_radius: int,
    search_radius: int,
    score_threshold: float,
    peak_gap_threshold: float,
) -> tuple[np.ndarray, float, float]:
    """Track one center-view dot by normalized cross-correlation in a local window."""
    height, width = center_img.shape
    x = float(point[0])
    y = float(point[1])
    xi = int(round(x))
    yi = int(round(y))
    r = int(template_radius)
    s = int(search_radius)
    if xi - r < 0 or yi - r < 0 or xi + r + 1 > width or yi + r + 1 > height:
        return np.asarray([np.nan, np.nan], dtype=np.float32), float("nan"), float("nan")
    if xi - r - s < 0 or yi - r - s < 0 or xi + r + s + 1 > width or yi + r + s + 1 > height:
        return np.asarray([np.nan, np.nan], dtype=np.float32), float("nan"), float("nan")

    template = center_img[yi - r : yi + r + 1, xi - r : xi + r + 1].astype(np.float32)
    search = target_img[yi - r - s : yi + r + s + 1, xi - r - s : xi + r + s + 1].astype(np.float32)
    if float(np.std(template)) < 1e-3 or float(np.std(search)) < 1e-3:
        return np.asarray([np.nan, np.nan], dtype=np.float32), float("nan"), float("nan")

    response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(response)
    peak_x, peak_y = _subpixel_peak(response, max_loc)
    second = _second_peak_score(response, max_loc, suppress_radius=max(2, r // 2))
    gap = float(max_val - second) if np.isfinite(second) else float("inf")
    if float(max_val) < score_threshold or gap < peak_gap_threshold:
        return np.asarray([np.nan, np.nan], dtype=np.float32), float(max_val), gap

    # The response coordinate is the template top-left inside the search crop.
    top_left_x = float(xi - r - s)
    top_left_y = float(yi - r - s)
    tracked = np.asarray([top_left_x + peak_x + r, top_left_y + peak_y + r], dtype=np.float32)
    tracked = refine_dark_centroid(target_gray, tracked, radius=max(4, r // 2))
    return tracked, float(max_val), gap


def correlate_view(
    center_view: np.ndarray,
    target_view: np.ndarray,
    center_points: np.ndarray,
    template_radius: int,
    search_radius: int,
    score_threshold: float,
    peak_gap_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_img = dot_response_image(center_view)
    target_img = dot_response_image(target_view)
    target_gray = to_uint8_image(target_view)
    tracked = np.full((len(center_points), 2), np.nan, dtype=np.float32)
    scores = np.full((len(center_points),), np.nan, dtype=np.float32)
    gaps = np.full((len(center_points),), np.nan, dtype=np.float32)
    for idx, point in enumerate(center_points):
        tracked_point, score, gap = correlate_point(
            center_img,
            target_img,
            target_gray,
            point,
            template_radius=template_radius,
            search_radius=search_radius,
            score_threshold=score_threshold,
            peak_gap_threshold=peak_gap_threshold,
        )
        tracked[idx] = tracked_point
        scores[idx] = score
        gaps[idx] = gap
    return tracked, scores, gaps


def filter_tracks_by_view_shift(
    tracks: np.ndarray,
    scores: np.ndarray,
    gaps: np.ndarray,
    center_local_idx: int,
    threshold_px: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject correlation tracks whose shift deviates from the view median."""
    filtered = tracks.copy()
    filtered_scores = scores.copy()
    filtered_gaps = gaps.copy()
    center = filtered[:, center_local_idx, :]
    for local_idx in range(filtered.shape[1]):
        if local_idx == center_local_idx:
            continue
        shift = filtered[:, local_idx, :] - center
        valid = np.all(np.isfinite(shift), axis=1)
        if int(np.sum(valid)) < 12:
            continue
        median_shift = np.nanmedian(shift[valid], axis=0)
        residual = np.sqrt(np.sum((shift - median_shift[None, :]) ** 2, axis=1))
        abs_res = residual[valid]
        med = float(np.nanmedian(abs_res))
        mad = float(np.nanmedian(np.abs(abs_res - med)))
        cutoff = max(threshold_px, med + 3.0 * mad)
        bad = valid & (residual > cutoff)
        filtered[bad, local_idx, :] = np.nan
        filtered_scores[bad, local_idx] = np.nan
        filtered_gaps[bad, local_idx] = np.nan
    return filtered, filtered_scores, filtered_gaps


def build_corr_tracks(
    folder: str,
    config: dict[str, Any],
    probe_root: Path,
    template_radius: int,
    search_radius: int,
    score_threshold: float,
    peak_gap_threshold: float,
    min_views: int,
    depth_min: float,
    depth_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], int, np.ndarray]:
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
    center_stack_idx = stack_indices[center_local_idx]

    center_points, _row_col, _rms, _spacing = detect_view_points(stack[center_stack_idx])
    tracks = np.full((len(center_points), len(stack_indices), 2), np.nan, dtype=np.float32)
    scores = np.full((len(center_points), len(stack_indices)), np.nan, dtype=np.float32)
    gaps = np.full((len(center_points), len(stack_indices)), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = center_points
    scores[:, center_local_idx] = 1.0
    gaps[:, center_local_idx] = np.inf

    center_view = stack[center_stack_idx]
    for local_idx, stack_idx in enumerate(stack_indices):
        if local_idx == center_local_idx:
            continue
        tracked, view_scores, view_gaps = correlate_view(
            center_view,
            stack[stack_idx],
            center_points,
            template_radius=template_radius,
            search_radius=search_radius,
            score_threshold=score_threshold,
            peak_gap_threshold=peak_gap_threshold,
        )
        tracks[:, local_idx, :] = tracked
        scores[:, local_idx] = view_scores
        gaps[:, local_idx] = view_gaps

    tracks, scores, gaps = filter_tracks_by_view_shift(tracks, scores, gaps, center_local_idx)
    matched_view_counts = np.sum(np.all(np.isfinite(tracks), axis=2), axis=1)
    center_assets = center_asset_paths(config)
    depth_path = ensure_projected_depth(folder, remap_dir, center_assets["calibration_mat"])
    depth = tif.imread(depth_path).astype(np.float32)
    center_depths = sample_depth(depth, center_points)
    depth_mask = np.isfinite(center_depths) & (center_depths > depth_min) & (center_depths < depth_max)
    usable_mask = (matched_view_counts >= min_views) & depth_mask
    return (
        tracks[usable_mask],
        center_points[usable_mask],
        center_depths[usable_mask],
        center_points,
        scores[usable_mask],
        gaps[usable_mask],
        field_viewidxs,
        center_local_idx,
        stack[center_stack_idx],
    )


def draw_corr_overlay(
    center_view: np.ndarray,
    center_points: np.ndarray,
    usable_points: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    image = cv2.cvtColor(to_uint8_image(center_view), cv2.COLOR_GRAY2BGR)
    usable_keys = {(round(float(p[0]), 2), round(float(p[1]), 2)) for p in usable_points}
    for point in center_points:
        key = (round(float(point[0]), 2), round(float(point[1]), 2))
        color = (0, 255, 0) if key in usable_keys else (0, 0, 255)
        cv2.circle(image, (int(round(float(point[0]))), int(round(float(point[1])))), 4, color, 1, lineType=cv2.LINE_AA)
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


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


def center_field_curve_params(field_data: dict[str, Any]) -> tuple[float, float, float]:
    fielda = np.asarray(field_data["fielda"], dtype=np.float64)
    fieldb = np.asarray(field_data["fieldb"], dtype=np.float64)
    fieldc = np.asarray(field_data["fieldc"], dtype=np.float64)
    cx = fielda.shape[0] // 2
    cy = fielda.shape[1] // 2
    return float(fielda[cx, cy]), float(fieldb[cx, cy]), float(fieldc[cx, cy])


def plot_global_corr_scatter(payloads: list[ScatterPayload], field_data: dict[str, Any], output_path: Path) -> None:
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
    axes[0].set_title("Correlation shift before checkerboard fieldoffset")
    axes[1].set_title("Correlation shift after checkerboard fieldoffset")
    for ax in axes:
        ax.set_xlabel("Projected depth")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Normalized disparity")
    fig.suptitle("All pointboard samples: center-seeded correlation shift")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def write_global_outputs(payloads: list[ScatterPayload], field_data: dict[str, Any], probe_root: Path) -> None:
    output_dir = probe_root / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pointboard_corrshift_global_norm_disp_scatter.csv"
    records = [asdict(payload) for payload in payloads]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if records:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    plot_global_corr_scatter(payloads, field_data, output_dir / "pointboard_corrshift_global_norm_disp_before_after.png")


def validate_sample(
    folder: str,
    config: dict[str, Any],
    field_data: dict[str, Any],
    probe_root: Path,
    template_radius: int,
    search_radius: int,
    score_threshold: float,
    peak_gap_threshold: float,
    min_views: int,
    depth_min: float,
    depth_max: float,
) -> tuple[CorrShiftValidation, list[ScatterPayload]]:
    preprocess_cfg = config["preprocess"]
    nnum = int(preprocess_cfg["Nnum"])
    (
        tracks,
        center_points,
        depths,
        all_center_points,
        scores,
        gaps,
        field_viewidxs,
        center_local_idx,
        center_view,
    ) = build_corr_tracks(
        folder,
        config,
        probe_root,
        template_radius,
        search_radius,
        score_threshold,
        peak_gap_threshold,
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
    plot_path = probe_root / "validation" / f"{folder}_corrshift_fieldoffset_before_after.png"
    plot_before_after(
        before_depths,
        before_norm,
        after_depths,
        after_norm,
        plot_path,
        f"{folder}: pointboard correlation-shift check of checkerboard fieldoffset",
    )
    overlay_path = probe_root / "corr_shift_overlays" / f"{folder}_center_tracks.png"
    draw_corr_overlay(
        center_view,
        all_center_points,
        center_points,
        overlay_path,
        f"{folder} corr-shift usable={len(center_points)}/{len(all_center_points)}",
    )

    finite_scores = scores[np.isfinite(scores) & (scores < 1.0)]
    finite_gaps = gaps[np.isfinite(gaps)]
    warning = ""
    if len(tracks) < 12:
        warning = "too_few_tracks"
    return CorrShiftValidation(
        folder=folder,
        usable_tracks=int(len(tracks)),
        candidate_center_points=int(len(all_center_points)),
        norm_disp_pairs=int(len(before_norm)),
        depth_min=float(np.nanmin(depths)) if depths.size else float("nan"),
        depth_max=float(np.nanmax(depths)) if depths.size else float("nan"),
        mean_score=float(np.nanmean(finite_scores)) if finite_scores.size else float("nan"),
        median_score=float(np.nanmedian(finite_scores)) if finite_scores.size else float("nan"),
        mean_peak_gap=float(np.nanmean(finite_gaps)) if finite_gaps.size else float("nan"),
        before_trimmed_rms=before_rms,
        after_trimmed_rms=after_rms,
        before_inlier_ratio=before_inlier,
        after_inlier_ratio=after_inlier,
        before_per_point_mad=grouped_mad(before_norm, before_point_ids),
        after_per_point_mad=grouped_mad(after_norm, after_point_ids),
        before_per_view_mad=grouped_mad(before_norm, before_view_ids),
        after_per_view_mad=grouped_mad(after_norm, after_view_ids),
        overlay_path=str(overlay_path),
        plot_path=str(plot_path),
        warning=warning,
    ), scatter_payloads


def write_summary(results: list[CorrShiftValidation], probe_root: Path) -> None:
    output_dir = probe_root / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    (output_dir / "pointboard_corrshift_field_correction_validation_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    csv_path = output_dir / "pointboard_corrshift_field_correction_validation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if payload:
            writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
            writer.writeheader()
            writer.writerows(payload)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    field_data = load_field_calibration(config)
    sample_names = args.sample_names if args.sample_names else list_depth_samples(args.probe_root)
    results: list[CorrShiftValidation] = []
    scatter_payloads: list[ScatterPayload] = []
    for folder in sample_names:
        result, payload = validate_sample(
            folder=folder,
            config=config,
            field_data=field_data,
            probe_root=args.probe_root,
            template_radius=args.template_radius,
            search_radius=args.search_radius,
            score_threshold=args.score_threshold,
            peak_gap_threshold=args.peak_gap_threshold,
            min_views=args.min_views,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )
        results.append(result)
        scatter_payloads.extend(payload)
        print(
            f"{folder}: tracks={result.usable_tracks}/{result.candidate_center_points} "
            f"pairs={result.norm_disp_pairs} score={result.median_score:.3f} "
            f"rms {result.before_trimmed_rms:.4f}->{result.after_trimmed_rms:.4f} "
            f"viewMAD {result.before_per_view_mad:.4f}->{result.after_per_view_mad:.4f}"
        )
    write_summary(results, args.probe_root)
    write_global_outputs(scatter_payloads, field_data, args.probe_root)


if __name__ == "__main__":
    main()
