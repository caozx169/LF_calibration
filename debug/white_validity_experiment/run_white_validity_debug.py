from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy.ndimage import median_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import build_center_grid_viewidxs
from algorithms.preprocess.view_sampling import extract_selected_subapertures


@dataclass(frozen=True)
class DebugConfig:
    grid_size: int = 5
    crop_h: int = 768
    crop_w: int = 1024
    white_percentile: float = 99.95
    fit_min: float = 0.98
    dead_slope_min: float = 2.0
    hot_slope_max: float = 40.0
    local_filter_size: int = 15
    local_ratio_low: float = 0.65
    local_ratio_high: float = 1.45
    s_smooth_size: int = 51
    s_residual_low: float = 0.82
    s_residual_high: float = 1.18
    mla_good_count_min: int = 23
    angular_floor: float = 0.8
    angular_clip_high: float = 1.3
    remap_mask_threshold: float = 0.999


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.full_like(numerator, np.nan, dtype=np.float32)
    valid = np.isfinite(denominator) & (np.abs(denominator) > 1e-8)
    out[valid] = numerator[valid] / denominator[valid]
    return out


def write_gray(path: Path, image: np.ndarray, *, vmin: float | None = None, vmax: float | None = None) -> None:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        norm = np.zeros_like(image, dtype=np.uint8)
    else:
        lo = float(np.percentile(finite, 1)) if vmin is None else vmin
        hi = float(np.percentile(finite, 99)) if vmax is None else vmax
        norm = np.clip((image - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
        norm = (norm * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), norm)


def write_bool(path: Path, mask: np.ndarray) -> None:
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def write_hist(path: Path, values: np.ndarray, title: str, xlabel: str, *, value_range: tuple[float, float] | None = None) -> None:
    finite = values[np.isfinite(values)]
    plt.figure(figsize=(7, 4))
    plt.hist(finite, bins=250, range=value_range, color="#4c78a8")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def percentile_lines(name: str, values: np.ndarray, qs: tuple[float, ...]) -> list[str]:
    finite = values[np.isfinite(values)]
    lines = [f"## {name}", f"count: {finite.size}"]
    if finite.size == 0:
        return lines
    for q in qs:
        lines.append(f"p{q:g}: {float(np.percentile(finite, q))}")
    lines.extend(
        [
            f"mean: {float(np.mean(finite))}",
            f"std: {float(np.std(finite))}",
            f"min: {float(np.min(finite))}",
            f"max: {float(np.max(finite))}",
        ]
    )
    return lines


def summarize_overlap(name: str, candidate: np.ndarray, current_bad: np.ndarray) -> list[str]:
    candidate = candidate.astype(bool)
    current_bad = current_bad.astype(bool)
    candidate_count = int(candidate.sum())
    current_count = int(current_bad.sum())
    overlap = int((candidate & current_bad).sum())
    new_count = int((candidate & ~current_bad).sum())
    return [
        f"## {name}",
        f"candidate_fraction: {float(candidate.mean())}",
        f"candidate_count: {candidate_count}",
        f"current_bad_fraction: {float(current_bad.mean())}",
        f"current_bad_count: {current_count}",
        f"overlap_count: {overlap}",
        f"candidate_new_count: {new_count}",
        f"candidate_new_fraction_of_all: {float((candidate & ~current_bad).mean())}",
        f"candidate_overlap_fraction: {float(overlap / candidate_count) if candidate_count else 0.0}",
    ]


def nanmedian_filter(image: np.ndarray, size: int) -> np.ndarray:
    """Approximate a NaN-aware median filter by filling NaNs with the global median."""
    finite = image[np.isfinite(image)]
    fill_value = float(np.median(finite)) if finite.size else 1.0
    filled = np.nan_to_num(image, nan=fill_value)
    return median_filter(filled, size=size).astype(np.float32)


def run_debug(args: argparse.Namespace) -> None:
    cfg = DebugConfig()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    slope = tif.imread(args.slope_map).astype(np.float32)
    bias = tif.imread(args.bias_map).astype(np.float32) if args.bias_map and args.bias_map.exists() else np.zeros_like(slope)
    fits = tif.imread(args.fits_map).astype(np.float32) if args.fits_map and args.fits_map.exists() else np.ones_like(slope)
    full_bad = tif.imread(args.full_img_mask).astype(np.float32) > 0
    cmos_bad = tif.imread(args.cmos_bad_pixel_map).astype(np.float32) > 0 if args.cmos_bad_pixel_map and args.cmos_bad_pixel_map.exists() else np.zeros_like(slope, dtype=bool)
    centers = np.load(args.centers)

    current_bad = full_bad | cmos_bad
    current_valid = (~current_bad) & (slope > 0) & (fits >= cfg.fit_min)
    slope_valid = slope[current_valid]
    white_scale = float(np.percentile(slope_valid, cfg.white_percentile))

    local_med = median_filter(slope, size=cfg.local_filter_size)
    local_ratio = safe_ratio(slope, local_med)
    local_low = (local_ratio < cfg.local_ratio_low) & current_valid
    local_high = (local_ratio > cfg.local_ratio_high) & current_valid
    dead_like = (slope > 0) & (slope < cfg.dead_slope_min) & ~current_bad
    hot_like = ((slope > cfg.hot_slope_max) | (bias > 50.0)) & ~current_bad
    low_fit = (fits < cfg.fit_min) & (slope > 0) & ~current_bad
    candidate_raw_bad = local_low | local_high | dead_like | hot_like | low_fit

    viewidxs = build_center_grid_viewidxs(9, grid_size=cfg.grid_size)
    v_indices, u_indices = np.unravel_index(viewidxs, (9, 9))
    dvs = (v_indices - 4).astype(np.float32)
    dus = (u_indices - 4).astype(np.float32)

    white = slope / white_scale
    raw_valid_strict = (~current_bad) & (slope > 0) & (fits >= cfg.fit_min) & ~candidate_raw_bad
    white_views = extract_selected_subapertures(white, centers, dvs, dus, flip_h=args.flip_h, flip_w=args.flip_w)
    old_valid_views = extract_selected_subapertures(current_valid.astype(np.float32), centers, dvs, dus, flip_h=args.flip_h, flip_w=args.flip_w)
    strict_valid_views = extract_selected_subapertures(raw_valid_strict.astype(np.float32), centers, dvs, dus, flip_h=args.flip_h, flip_w=args.flip_w)

    white_views = white_views[:, : cfg.crop_h, : cfg.crop_w]
    old_valid_views = old_valid_views[:, : cfg.crop_h, : cfg.crop_w] >= cfg.remap_mask_threshold
    strict_valid_views = strict_valid_views[:, : cfg.crop_h, : cfg.crop_w] >= cfg.remap_mask_threshold

    center_idx = len(viewidxs) // 2
    center_white = white_views[center_idx]
    center_valid_old = old_valid_views[center_idx] & np.isfinite(center_white) & (center_white > 0)
    s_for_smooth = center_white.copy()
    s_for_smooth[~center_valid_old] = np.nan
    s_smooth = nanmedian_filter(s_for_smooth, cfg.s_smooth_size)
    s_residual = center_white / s_smooth
    s_residual_bad = (
        center_valid_old
        & np.isfinite(s_residual)
        & ((s_residual < cfg.s_residual_low) | (s_residual > cfg.s_residual_high))
    )
    center_valid_view_domain = center_valid_old & ~s_residual_bad
    angular_ratio = white_views / center_white[None, :, :]
    view_domain_valid = old_valid_views & center_valid_view_domain[None, :, :]

    angular_candidate_bad = (
        view_domain_valid
        & np.isfinite(angular_ratio)
        & ((angular_ratio < cfg.angular_floor) | (angular_ratio > cfg.angular_clip_high))
    )
    good_angle_count = (
        view_domain_valid
        & np.isfinite(angular_ratio)
        & (angular_ratio >= cfg.angular_floor)
        & (angular_ratio <= cfg.angular_clip_high)
    ).sum(axis=0)
    candidate_bad_mla = good_angle_count < cfg.mla_good_count_min
    final_valid_views = (
        view_domain_valid
        & np.isfinite(angular_ratio)
        & (angular_ratio >= cfg.angular_floor)
        & (angular_ratio <= cfg.angular_clip_high)
        & ~candidate_bad_mla[None, :, :]
    )

    old_center_values = center_white[center_valid_old]
    strict_center_values = center_white[strict_valid_views[center_idx] & np.isfinite(center_white) & (center_white > 0)]
    view_domain_center_values = center_white[center_valid_view_domain]
    s_residual_values = s_residual[center_valid_old & np.isfinite(s_residual)]
    final_a_values = angular_ratio[final_valid_views]
    old_a_values = angular_ratio[
        old_valid_views
        & center_valid_old[None, :, :]
        & np.isfinite(angular_ratio)
    ]

    lines = [
        "# White validity debug",
        "",
        "## Inputs",
        f"slope_map: {args.slope_map}",
        f"bias_map: {args.bias_map}",
        f"fits_map: {args.fits_map}",
        f"full_img_mask: {args.full_img_mask}",
        f"cmos_bad_pixel_map: {args.cmos_bad_pixel_map}",
        f"centers: {args.centers}",
        f"flip_h: {args.flip_h}",
        f"flip_w: {args.flip_w}",
        "",
        "## Config",
    ]
    for key, value in cfg.__dict__.items():
        lines.append(f"{key}: {value}")
    lines.extend(
        [
            "",
            "## Current masks",
            f"current_bad_fraction: {float(current_bad.mean())}",
            f"full_bad_fraction: {float(full_bad.mean())}",
            f"cmos_bad_fraction: {float(cmos_bad.mean())}",
            f"current_valid_fraction_after_fit: {float(current_valid.mean())}",
            f"white_scale_p{cfg.white_percentile:g}: {white_scale}",
            "",
        ]
    )
    for name, mask in [
        ("candidate_raw_bad_all", candidate_raw_bad),
        ("local_low_new", local_low),
        ("local_high_new", local_high),
        ("dead_like_new", dead_like),
        ("hot_like_new", hot_like),
        ("low_fit_new", low_fit),
    ]:
        lines.extend(summarize_overlap(name, mask, current_bad))
        lines.append("")

    lines.extend(percentile_lines("S center with current valid", old_center_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.append("")
    lines.extend(percentile_lines("S center with strict valid", strict_center_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.append("")
    lines.extend(percentile_lines("S residual to smooth background", s_residual_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.append("")
    lines.extend(
        [
            "## S residual candidate bad",
            f"s_residual_bad_fraction_center: {float(s_residual_bad.mean())}",
            f"s_residual_bad_count_center: {int(s_residual_bad.sum())}",
            f"s_residual_bad_fraction_among_current_center_valid: {float(s_residual_bad.sum() / max(1, center_valid_old.sum()))}",
        ]
    )
    lines.append("")
    lines.extend(percentile_lines("S center with view-domain valid", view_domain_center_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.append("")
    lines.extend(percentile_lines("A with current valid", old_a_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.append("")
    lines.extend(percentile_lines("A with strict/final valid", final_a_values, (0.01, 0.1, 1, 5, 50, 95, 99, 99.9)))
    lines.extend(
        [
            "",
            "## Remap-level validity",
            f"old_valid_views_fraction: {float(old_valid_views.mean())}",
            f"strict_valid_views_fraction: {float(strict_valid_views.mean())}",
            f"view_domain_valid_fraction: {float(view_domain_valid.mean())}",
            f"angular_candidate_bad_fraction: {float(angular_candidate_bad.mean())}",
            f"candidate_bad_mla_fraction: {float(candidate_bad_mla.mean())}",
            f"final_valid_views_fraction: {float(final_valid_views.mean())}",
            f"good_angle_count_min: {int(good_angle_count.min())}",
            f"good_angle_count_p1: {float(np.percentile(good_angle_count, 1))}",
            f"good_angle_count_median: {float(np.median(good_angle_count))}",
            f"good_angle_count_max: {int(good_angle_count.max())}",
        ]
    )
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_gray(outdir / "slope_norm.png", slope / white_scale, vmin=0.0, vmax=1.2)
    write_gray(outdir / "local_ratio.png", local_ratio, vmin=0.5, vmax=1.5)
    write_bool(outdir / "current_bad_mask.png", current_bad)
    write_bool(outdir / "candidate_raw_bad_new.png", candidate_raw_bad & ~current_bad)
    write_bool(outdir / "local_low_new.png", local_low & ~current_bad)
    write_bool(outdir / "local_high_new.png", local_high & ~current_bad)
    write_bool(outdir / "candidate_bad_mla.png", candidate_bad_mla)
    write_gray(outdir / "good_angle_count.png", good_angle_count.astype(np.float32), vmin=0, vmax=len(viewidxs))
    write_gray(outdir / "S_center_current.png", np.where(center_valid_old, center_white, np.nan), vmin=0.4, vmax=1.05)
    write_gray(outdir / "S_smooth.png", s_smooth, vmin=0.4, vmax=1.05)
    write_gray(outdir / "S_residual.png", s_residual, vmin=0.75, vmax=1.25)
    write_bool(outdir / "S_residual_bad.png", s_residual_bad)
    write_gray(outdir / "A_center5_median_final.png", np.nanmedian(np.where(final_valid_views, angular_ratio, np.nan), axis=0), vmin=0.8, vmax=1.1)

    write_hist(outdir / "S_current_hist.png", old_center_values, "S center current valid", "S", value_range=(0.3, 1.2))
    write_hist(outdir / "S_strict_hist.png", strict_center_values, "S center strict valid", "S", value_range=(0.3, 1.2))
    write_hist(outdir / "S_view_domain_hist.png", view_domain_center_values, "S center view-domain valid", "S", value_range=(0.3, 1.2))
    write_hist(outdir / "S_residual_hist.png", s_residual_values, "S residual to smooth background", "S/S_smooth", value_range=(0.5, 1.5))
    write_hist(outdir / "A_current_hist.png", old_a_values, "A current valid", "A", value_range=(0.5, 1.5))
    write_hist(outdir / "A_final_hist.png", final_a_values, "A final valid", "A", value_range=(0.5, 1.5))

    tif.imwrite(outdir / "candidate_raw_bad_new.tif", (candidate_raw_bad & ~current_bad).astype(np.uint8))
    tif.imwrite(outdir / "S_residual_bad.tif", s_residual_bad.astype(np.uint8))
    tif.imwrite(outdir / "candidate_bad_mla.tif", candidate_bad_mla.astype(np.uint8))
    tif.imwrite(outdir / "final_valid_views_center5.tif", final_valid_views.astype(np.uint8), imagej=True, metadata={"axes": "ZYX"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug white-field valid-mask quality.")
    parser.add_argument("--slope-map", required=True, type=Path)
    parser.add_argument("--bias-map", type=Path)
    parser.add_argument("--fits-map", type=Path)
    parser.add_argument("--full-img-mask", required=True, type=Path)
    parser.add_argument("--cmos-bad-pixel-map", type=Path)
    parser.add_argument("--centers", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--flip-h", action="store_true")
    parser.add_argument("--flip-w", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_debug(args)


if __name__ == "__main__":
    main()
