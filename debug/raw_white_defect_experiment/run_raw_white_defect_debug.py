from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib import mla_calibration


NUMERIC_STEM = re.compile(r"^(\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class RawWhiteConfig:
    low_threshold: float = 10.0
    sat_threshold: float = 250.0
    min_fit_points: int = 3
    min_r2: float = 0.98
    dead_slope_threshold: float = 2.0
    hot_slope_percentile: float = 99.99
    median_blur_size: int = 5
    mla_patch_radius: int = 4
    mla_core_radius: float = 2.0
    mla_peak_local_size: int = 15
    mla_peak_ratio_low: float = 0.65
    mla_peak_ratio_high: float = 1.35
    mla_area_ratio_threshold: float = 0.75
    mla_area_min: int = 12
    mla_area_max: int = 70
    mla_core_min_ratio: float = 0.65
    debug_downsample: int = 8


def parse_exposure(path: Path) -> float:
    match = NUMERIC_STEM.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"Exposure TIFF stem must be numeric: {path.name}")
    return float(match.group(1))


def list_exposure_files(sum_dir: Path) -> tuple[list[Path], np.ndarray]:
    files = [path for path in sum_dir.glob("*.tif") if NUMERIC_STEM.fullmatch(path.stem)]
    if not files:
        raise FileNotFoundError(f"No numeric exposure TIFFs found under {sum_dir}")
    indexed = sorted((parse_exposure(path), path) for path in files)
    return [item[1] for item in indexed], np.asarray([item[0] for item in indexed], dtype=np.float32)


def fit_response_from_raw_stack(
    files: list[Path],
    exposure: np.ndarray,
    *,
    cfg: RawWhiteConfig,
    block_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit response like ext_slope.run, but stream rows to keep memory bounded.

    The fitting rules intentionally mirror algorithms.raw_calib.ext_slope:
    use the first sample above low_threshold as the linear-window start, the
    first saturated sample as the stop, group pixels by (start, stop), solve
    y = slope * exposure + bias with least squares, and compute R^2.
    """
    sample = tif.imread(files[0])
    height, width = sample.shape
    n_exp = len(files)
    # These TIFFs are compressed/non-contiguous and cannot be row-memmapped by
    # tifffile. Read each exposure once, then process the in-memory stack by
    # row blocks. This keeps the fitting logic aligned with ext_slope.py while
    # avoiding repeated full-image decodes per block.
    full_stack = np.empty((height, width, n_exp), dtype=np.float32)
    for idx, path in enumerate(files):
        full_stack[:, :, idx] = tif.imread(path).astype(np.float32)
    slope = np.zeros((height, width), dtype=np.float32)
    bias = np.zeros((height, width), dtype=np.float32)
    r2 = np.zeros((height, width), dtype=np.float32)
    used_count = np.zeros((height, width), dtype=np.uint8)

    for y0 in range(0, height, block_rows):
        y1 = min(height, y0 + block_rows)
        stack = full_stack[y0:y1, :, :]
        pixels_flat = stack.reshape(-1, n_exp)
        num_pixels = pixels_flat.shape[0]

        is_above_low = pixels_flat > cfg.low_threshold
        is_saturated = pixels_flat >= cfg.sat_threshold

        valid_start = is_above_low.any(axis=1)
        idx_start = np.argmax(is_above_low, axis=1)
        idx_start[~valid_start] = -1

        valid_sat = is_saturated.any(axis=1)
        idx_sat = np.argmax(is_saturated, axis=1)
        idx_sat[~valid_sat] = n_exp

        valid_pixel_mask = (idx_start >= 0) & (idx_start < idx_sat)
        slope_flat = np.zeros(num_pixels, dtype=np.float32)
        bias_flat = np.zeros(num_pixels, dtype=np.float32)
        r2_flat = np.zeros(num_pixels, dtype=np.float32)
        used_count_flat = np.maximum(idx_sat - idx_start, 0).astype(np.uint8)

        valid_indices = np.where(valid_pixel_mask)[0]
        range_pairs = np.column_stack((idx_start[valid_indices], idx_sat[valid_indices]))
        if range_pairs.size:
            unique_pairs, group_idx = np.unique(range_pairs, axis=0, return_inverse=True)
            for k, (s_idx, sat_idx) in enumerate(unique_pairs):
                if (sat_idx - s_idx) < cfg.min_fit_points:
                    continue
                current_group_mask = group_idx == k
                pixel_indices = valid_indices[current_group_mask]
                t_lin = exposure[s_idx:sat_idx]
                y_group = pixels_flat[pixel_indices, s_idx:sat_idx]
                x_design = np.column_stack((t_lin, np.ones(len(t_lin), dtype=np.float32)))

                beta, _, _, _ = np.linalg.lstsq(x_design, y_group.T, rcond=None)
                y_pred = (x_design @ beta).T
                y_mean = np.mean(y_group, axis=1, keepdims=True)
                ss_res = np.sum((y_group - y_pred) ** 2, axis=1)
                ss_tot = np.sum((y_group - y_mean) ** 2, axis=1)

                with np.errstate(divide="ignore", invalid="ignore"):
                    r2_vals = 1.0 - ss_res / ss_tot
                r2_vals[np.isnan(r2_vals)] = 0.0

                slope_flat[pixel_indices] = beta[0, :].astype(np.float32)
                bias_flat[pixel_indices] = beta[1, :].astype(np.float32)
                r2_flat[pixel_indices] = r2_vals.astype(np.float32)

        slope[y0:y1, :] = slope_flat.reshape(y1 - y0, width)
        bias[y0:y1, :] = bias_flat.reshape(y1 - y0, width)
        r2[y0:y1, :] = r2_flat.reshape(y1 - y0, width)
        used_count[y0:y1, :] = used_count_flat.reshape(y1 - y0, width)

    return slope, bias, r2, used_count


def circular_mask(radius: int, core_radius: float) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (yy**2 + xx**2) <= core_radius**2


def detect_mla_defects_from_raw_response(
    slope: np.ndarray,
    pixel_bad: np.ndarray,
    centers_ideal: np.ndarray,
    cfg: RawWhiteConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Detect defective MLAs using generated centers and ext_bad_pixels-style cues."""
    height, width = slope.shape
    radius = cfg.mla_patch_radius
    core_mask = circular_mask(radius, cfg.mla_core_radius)
    nr, nc = centers_ideal.shape[:2]
    peaks = np.zeros((nr, nc), dtype=np.float32)
    areas = np.zeros_like(peaks)
    core_ratios = np.ones_like(peaks)
    valid_patches = np.zeros_like(peaks, dtype=bool)
    core_bad_flags = np.zeros_like(peaks, dtype=bool)

    for i in range(nr):
        for j in range(nc):
            y, x = centers_ideal[i, j]
            if np.isnan(y) or np.isnan(x):
                continue
            cy, cx = int(round(float(y))), int(round(float(x)))
            if cy - radius < 0 or cy + radius >= height or cx - radius < 0 or cx + radius >= width:
                continue
            y_slice = slice(cy - radius, cy + radius + 1)
            x_slice = slice(cx - radius, cx + radius + 1)
            patch = slope[y_slice, x_slice].copy()
            bad_patch = pixel_bad[y_slice, x_slice]
            core_bad_flags[i, j] = bool(np.any(bad_patch[core_mask]))
            patch[bad_patch] = 0.0
            local_peak = float(np.max(patch))
            peaks[i, j] = local_peak
            valid_patches[i, j] = local_peak > 0
            if local_peak > 0:
                areas[i, j] = float(np.sum(patch > local_peak * cfg.mla_area_ratio_threshold))
                core_vals = patch[core_mask]
                core_ratios[i, j] = float(np.min(core_vals) / local_peak)

    local_peak_med = ndimage.median_filter(peaks, size=cfg.mla_peak_local_size)
    local_area_med = ndimage.median_filter(areas, size=cfg.mla_peak_local_size)
    mla_bad = np.zeros_like(peaks, dtype=bool)
    valid = valid_patches & (local_peak_med > 0)
    mla_bad |= core_bad_flags
    mla_bad |= valid & (peaks < local_peak_med * cfg.mla_peak_ratio_low)
    mla_bad |= valid & (peaks > local_peak_med * cfg.mla_peak_ratio_high)
    mla_bad |= valid & (np.abs(areas - local_area_med) > 8.0)
    mla_bad |= valid & ((areas < cfg.mla_area_min) | (areas > cfg.mla_area_max))
    mla_bad |= valid & (core_ratios < cfg.mla_core_min_ratio)
    mla_bad |= ~valid_patches

    full_mla_mask = np.zeros_like(slope, dtype=np.uint8)
    for i in range(nr):
        for j in range(nc):
            if not mla_bad[i, j]:
                continue
            y, x = centers_ideal[i, j]
            if np.isnan(y) or np.isnan(x):
                continue
            cy, cx = int(round(float(y))), int(round(float(x)))
            if cy - radius < 0 or cy + radius >= height or cx - radius < 0 or cx + radius >= width:
                continue
            y_slice = slice(cy - radius, cy + radius + 1)
            x_slice = slice(cx - radius, cx + radius + 1)
            full_mla_mask[y_slice, x_slice] = 1

    stats = {
        "n_row_centers": float(nr),
        "n_col_centers": float(nc),
        "n_mla": float(mla_bad.size),
        "bad_mla_count": float(np.sum(mla_bad)),
        "bad_mla_fraction": float(np.mean(mla_bad)),
        "core_bad_mla_count": float(np.sum(core_bad_flags)),
        "low_peak_mla_count": float(np.sum(valid & (peaks < local_peak_med * cfg.mla_peak_ratio_low))),
        "high_peak_mla_count": float(np.sum(valid & (peaks > local_peak_med * cfg.mla_peak_ratio_high))),
        "area_bad_mla_count": float(
            np.sum(valid & ((np.abs(areas - local_area_med) > 8.0) | (areas < cfg.mla_area_min) | (areas > cfg.mla_area_max)))
        ),
        "core_ratio_bad_mla_count": float(np.sum(valid & (core_ratios < cfg.mla_core_min_ratio))),
        "peak_median": float(np.median(peaks[valid_patches])) if np.any(valid_patches) else 0.0,
        "area_median": float(np.median(areas[valid_patches])) if np.any(valid_patches) else 0.0,
    }
    return mla_bad, full_mla_mask, stats


def write_gray(path: Path, image: np.ndarray, *, vmin: float | None = None, vmax: float | None = None) -> None:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        out = np.zeros_like(image, dtype=np.uint8)
    else:
        lo = float(np.percentile(finite, 1)) if vmin is None else vmin
        hi = float(np.percentile(finite, 99)) if vmax is None else vmax
        out = np.clip((image - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        out = (out * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), out)


def write_bool(path: Path, mask: np.ndarray) -> None:
    cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def write_hist(path: Path, values: np.ndarray, title: str, xlabel: str) -> None:
    finite = values[np.isfinite(values)]
    plt.figure(figsize=(7, 4))
    plt.hist(finite, bins=250, color="#4c78a8")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def run(args: argparse.Namespace) -> None:
    cfg = RawWhiteConfig()
    args.outdir.mkdir(parents=True, exist_ok=True)
    files, exposure = list_exposure_files(args.sum_dir)
    slope, bias, r2, used_count = fit_response_from_raw_stack(files, exposure, cfg=cfg, block_rows=args.block_rows)

    fit_bad = (slope <= 0) | (used_count < cfg.min_fit_points) | (r2 < cfg.min_r2)
    dead_bad = (slope > 0) & (slope < cfg.dead_slope_threshold)
    positive_slope = slope[slope > 0]
    hot_threshold = float(np.percentile(positive_slope, cfg.hot_slope_percentile)) if positive_slope.size else cfg.dead_slope_threshold
    hot_bad = slope > hot_threshold
    pixel_bad = fit_bad | dead_bad | hot_bad

    slope_for_centers = slope.copy()
    if np.any(pixel_bad) and cfg.median_blur_size > 1:
        blur_size = cfg.median_blur_size + (cfg.median_blur_size % 2 == 0)
        slope_median = cv2.medianBlur(slope.astype(np.float32), blur_size)
        slope_for_centers[pixel_bad] = slope_median[pixel_bad]

    centers_results = mla_calibration.process_full_image(slope_for_centers)
    centers_local_path = args.outdir / "raw_only_mla_centers_local.npy"
    centers_local = mla_calibration.save_centers_npy(centers_results, centers_local_path)
    if centers_local is None:
        raise RuntimeError("Raw-only MLA center detection failed.")
    centers_ideal, _ = mla_calibration.fit_global_lattice(centers_local, lattice_model="affine")
    np.save(args.outdir / "raw_only_mla_centers_ideal.npy", centers_ideal)
    mla_calibration.visualize_centers_grid(slope_for_centers, centers_local, args.outdir / "raw_only_mla_centers_check.png")
    mla_calibration.visualize_ideal_lattice_grid(slope_for_centers, centers_ideal, args.outdir / "raw_only_mla_ideal_check.png")

    mla_bad, full_mla_mask, mla_stats = detect_mla_defects_from_raw_response(slope_for_centers, pixel_bad, centers_ideal, cfg)
    full_bad = pixel_bad | (full_mla_mask > 0)

    tif.imwrite(args.outdir / "raw_only_slope_map.tif", slope.astype(np.float32))
    tif.imwrite(args.outdir / "raw_only_bias_map.tif", bias.astype(np.float32))
    tif.imwrite(args.outdir / "raw_only_r2_map.tif", r2.astype(np.float32))
    tif.imwrite(args.outdir / "raw_only_used_count.tif", used_count.astype(np.uint8))
    tif.imwrite(args.outdir / "raw_only_pixel_bad_mask.tif", pixel_bad.astype(np.uint8))
    tif.imwrite(args.outdir / "raw_only_mla_bad_mask.tif", full_mla_mask.astype(np.uint8))
    tif.imwrite(args.outdir / "raw_only_full_bad_mask.tif", full_bad.astype(np.uint8))
    np.save(args.outdir / "raw_only_mla_bad_grid.npy", mla_bad)

    ds = cfg.debug_downsample
    write_gray(args.outdir / "slope_preview.png", slope[::ds, ::ds])
    write_gray(args.outdir / "r2_preview.png", r2[::ds, ::ds], vmin=0.95, vmax=1.0)
    write_bool(args.outdir / "pixel_bad_preview.png", pixel_bad[::ds, ::ds])
    write_bool(args.outdir / "mla_bad_preview.png", full_mla_mask[::ds, ::ds] > 0)
    write_bool(args.outdir / "full_bad_preview.png", full_bad[::ds, ::ds])
    write_hist(args.outdir / "slope_hist.png", slope[slope > 0], "Raw-only fitted slope", "slope")
    write_hist(args.outdir / "r2_hist.png", r2[slope > 0], "Raw-only fit R2", "R2")

    lines = [
        "# Raw-only white defect debug",
        "",
        "## Inputs",
        f"sum_dir: {args.sum_dir}",
        f"n_exposures: {len(files)}",
        f"exposure: {exposure.tolist()}",
        "",
        "## Config",
    ]
    for key, value in cfg.__dict__.items():
        lines.append(f"{key}: {value}")
    lines.extend(
        [
            "",
            "## Pixel bad masks",
            f"fit_bad_fraction: {float(np.mean(fit_bad))}",
            f"dead_bad_fraction: {float(np.mean(dead_bad))}",
            f"hot_threshold_p{cfg.hot_slope_percentile:g}: {hot_threshold}",
            f"hot_bad_fraction: {float(np.mean(hot_bad))}",
            f"pixel_bad_fraction: {float(np.mean(pixel_bad))}",
            f"full_bad_fraction: {float(np.mean(full_bad))}",
            "",
            "## Fitted response",
        ]
    )
    valid_slope = slope[~pixel_bad & (slope > 0)]
    for q in (0.01, 0.1, 1, 5, 50, 95, 99, 99.9, 99.99):
        lines.append(f"slope_p{q:g}: {float(np.percentile(valid_slope, q))}")
    lines.extend(["", "## MLA stats"])
    for key, value in mla_stats.items():
        lines.append(f"{key}: {value}")
    lines.extend(
        [
            "",
            "## Output files",
            "raw_only_slope_map.tif",
            "raw_only_r2_map.tif",
            "raw_only_pixel_bad_mask.tif",
            "raw_only_mla_bad_mask.tif",
            "raw_only_full_bad_mask.tif",
            "raw_only_mla_centers_local.npy",
            "raw_only_mla_centers_ideal.npy",
            "raw_only_mla_bad_grid.npy",
        ]
    )
    (args.outdir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Raw-only white stack defect detection debug.")
    parser.add_argument("--sum-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--block-rows", type=int, default=128)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
