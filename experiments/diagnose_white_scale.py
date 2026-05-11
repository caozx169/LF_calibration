from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import build_center_grid_viewidxs
from algorithms.preprocess.view_sampling import extract_selected_subapertures


@dataclass(frozen=True)
class CalibrationPaths:
    slope_map: Path
    full_img_mask: Path
    centers: Path
    fits_map: Path | None = None
    cmos_bad_pixel_map: Path | None = None


def fill_nan_weighted(arr: np.ndarray) -> np.ndarray:
    """Fill NaN pixels with one-ring weighted neighbor averages."""
    kernel = np.array(
        [
            [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
            [1.0, 0.0, 1.0],
            [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
        ],
        dtype=np.float32,
    )
    out = arr.copy()
    for idx in range(out.shape[0]):
        valid = (~np.isnan(out[idx])).astype(np.float32)
        arr0 = np.nan_to_num(out[idx], nan=0.0)
        weighted_sum = cv2.filter2D(arr0, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        weight_sum = cv2.filter2D(valid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        fill_mask = np.isnan(out[idx]) & (weight_sum > 0)
        out[idx, fill_mask] = weighted_sum[fill_mask] / weight_sum[fill_mask]
    return out


def percentiles(values: np.ndarray, qs: tuple[float, ...]) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    return {f"p{q:g}": float(np.percentile(finite, q)) for q in qs}


def load_optional_mask(path: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None or not path.exists():
        return np.zeros(shape, dtype=bool)
    return tif.imread(path).astype(np.float32) > 0


def build_gain_and_masks(
    calibration: CalibrationPaths,
    *,
    grid_size: int,
    flip_h: bool,
    flip_w: bool,
    white_percentile: float,
    crop_h: int,
    crop_w: int,
    min_white: float,
    fit_min: float,
    good_count_min: int,
    angular_min: float,
    angular_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    slope = tif.imread(calibration.slope_map).astype(np.float32)
    full_bad = tif.imread(calibration.full_img_mask).astype(np.float32) > 0
    centers = np.load(calibration.centers)
    fits = tif.imread(calibration.fits_map).astype(np.float32) if calibration.fits_map and calibration.fits_map.exists() else None
    cmos_bad = load_optional_mask(calibration.cmos_bad_pixel_map, slope.shape)

    viewidxs = build_center_grid_viewidxs(9, grid_size=grid_size)
    v_indices, u_indices = np.unravel_index(viewidxs, (9, 9))
    dvs = (v_indices - 4).astype(np.float32)
    dus = (u_indices - 4).astype(np.float32)

    valid_raw = (~full_bad) & (~cmos_bad) & (slope > 0)
    if fits is not None:
        valid_raw &= fits >= fit_min
    white_scale = float(np.percentile(slope[valid_raw], white_percentile))
    white_norm = slope / white_scale

    white_views = extract_selected_subapertures(white_norm, centers, dvs, dus, flip_h=flip_h, flip_w=flip_w)
    valid_views = extract_selected_subapertures(valid_raw.astype(np.float32), centers, dvs, dus, flip_h=flip_h, flip_w=flip_w) > 0.99
    white_views = white_views[:, :crop_h, :crop_w]
    valid_views = valid_views[:, :crop_h, :crop_w]

    valid_views &= np.isfinite(white_views)
    valid_views &= white_views >= min_white

    center_idx = len(viewidxs) // 2
    center_white = white_views[center_idx]
    center_valid = valid_views[center_idx]
    space_gain = center_white.copy()
    space_gain[~center_valid] = np.nan
    for _ in range(3):
        if not np.isnan(space_gain).any():
            break
        space_gain = fill_nan_weighted(space_gain[None, :, :])[0]
    space_gain = np.nan_to_num(space_gain, nan=float(np.nanmedian(space_gain)))
    space_gain = np.clip(space_gain, min_white, None)

    angular_ratio = white_views / space_gain[None, :, :]
    angular_valid = valid_views & (angular_ratio >= angular_min) & (angular_ratio <= angular_max)
    good_count = angular_valid.sum(axis=0)
    mla_valid = good_count >= good_count_min
    final_valid = angular_valid & mla_valid[None, :, :]

    total_gain = white_views.copy()
    total_gain[~final_valid] = np.nan
    for _ in range(5):
        if not np.isnan(total_gain).any():
            break
        total_gain = fill_nan_weighted(total_gain)
    total_gain = np.nan_to_num(total_gain, nan=1.0)
    total_gain = np.clip(total_gain, min_white, None)

    stats = {
        "white_scale": white_scale,
        "mla_valid_fraction": float(mla_valid.mean()),
        "angular_valid_fraction": float(final_valid.mean()),
        "total_gain_min": float(np.nanmin(total_gain)),
        "total_gain_median": float(np.nanmedian(total_gain)),
        "total_gain_max": float(np.nanmax(total_gain)),
    }
    return total_gain, final_valid, white_views, stats


def diagnose_white_limited_scale(
    total_gain: np.ndarray,
    final_valid: np.ndarray,
    *,
    raw_ceiling: float,
) -> dict[str, float]:
    """Estimate corrected intensity distribution for a saturated raw field."""
    corrected_ceiling = raw_ceiling / total_gain
    values = corrected_ceiling[final_valid]
    stats = {
        "raw_ceiling": raw_ceiling,
        "corrected_ceiling_min": float(np.min(values)),
        "corrected_ceiling_median": float(np.median(values)),
        "corrected_ceiling_max": float(np.max(values)),
    }
    stats.update(percentiles(values, (50.0, 90.0, 95.0, 99.0, 99.9, 99.95, 99.99)))
    return stats


def process_sample(
    bmp_path: Path,
    total_gain: np.ndarray,
    final_valid: np.ndarray,
    calibration: CalibrationPaths,
    *,
    grid_size: int,
    flip_h: bool,
    flip_w: bool,
    crop_h: int,
    crop_w: int,
) -> tuple[np.ndarray, dict[str, float]]:
    img = cv2.imread(str(bmp_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read BMP: {bmp_path}")
    centers = np.load(calibration.centers)
    viewidxs = build_center_grid_viewidxs(9, grid_size=grid_size)
    v_indices, u_indices = np.unravel_index(viewidxs, (9, 9))
    dvs = (v_indices - 4).astype(np.float32)
    dus = (u_indices - 4).astype(np.float32)
    raw_views = extract_selected_subapertures(img.astype(np.float32), centers, dvs, dus, flip_h=flip_h, flip_w=flip_w)
    raw_views = raw_views[:, :crop_h, :crop_w]
    corrected = raw_views / total_gain
    corrected[~final_valid] = np.nan
    for _ in range(5):
        if not np.isnan(corrected).any():
            break
        corrected = fill_nan_weighted(corrected)
    corrected = np.nan_to_num(corrected, nan=0.0)

    valid_values = corrected[final_valid]
    stats = percentiles(valid_values, (50.0, 90.0, 95.0, 99.0, 99.9, 99.95, 99.99))
    stats.update(
        {
            "raw_mean_cv": float(np.std(raw_views.mean(axis=(1, 2))) / np.mean(raw_views.mean(axis=(1, 2)))),
            "wb_mean_cv": float(np.std(corrected.mean(axis=(1, 2))) / np.mean(corrected.mean(axis=(1, 2)))),
            "frac_gt300": float(np.mean(valid_values > 300.0)),
            "frac_gt350": float(np.mean(valid_values > 350.0)),
            "frac_gt400": float(np.mean(valid_values > 400.0)),
        }
    )
    return corrected, stats


def write_hist(path: Path, values: np.ndarray, title: str, xlabel: str) -> None:
    finite = values[np.isfinite(values)]
    plt.figure(figsize=(7, 4))
    plt.hist(finite, bins=200, color="#4c78a8")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose white-balance gain and output scale.")
    parser.add_argument("--slope-map", required=True, type=Path)
    parser.add_argument("--full-img-mask", required=True, type=Path)
    parser.add_argument("--centers", required=True, type=Path)
    parser.add_argument("--fits-map", type=Path)
    parser.add_argument("--cmos-bad-pixel-map", type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--sample", action="append", default=[], type=Path)
    parser.add_argument("--grid-size", type=int, default=5)
    parser.add_argument("--flip-h", action="store_true")
    parser.add_argument("--flip-w", action="store_true")
    parser.add_argument("--white-percentile", type=float, default=99.95)
    parser.add_argument("--crop-h", type=int, default=768)
    parser.add_argument("--crop-w", type=int, default=1024)
    parser.add_argument("--min-white", type=float, default=0.15)
    parser.add_argument("--fit-min", type=float, default=0.98)
    parser.add_argument("--good-count-min", type=int, default=23)
    parser.add_argument("--angular-min", type=float, default=0.45)
    parser.add_argument("--angular-max", type=float, default=1.75)
    parser.add_argument("--raw-ceiling", type=float, default=255.0)
    parser.add_argument("--output-scales", default="300,350,400")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    calibration = CalibrationPaths(
        slope_map=args.slope_map,
        full_img_mask=args.full_img_mask,
        centers=args.centers,
        fits_map=args.fits_map,
        cmos_bad_pixel_map=args.cmos_bad_pixel_map,
    )
    total_gain, final_valid, white_views, gain_stats = build_gain_and_masks(
        calibration,
        grid_size=args.grid_size,
        flip_h=args.flip_h,
        flip_w=args.flip_w,
        white_percentile=args.white_percentile,
        crop_h=args.crop_h,
        crop_w=args.crop_w,
        min_white=args.min_white,
        fit_min=args.fit_min,
        good_count_min=args.good_count_min,
        angular_min=args.angular_min,
        angular_max=args.angular_max,
    )
    ceiling_stats = diagnose_white_limited_scale(total_gain, final_valid, raw_ceiling=args.raw_ceiling)
    write_hist(args.outdir / "white_gain_hist.png", total_gain[final_valid], "White gain distribution", "gain")
    write_hist(
        args.outdir / "corrected_saturated_raw_hist.png",
        (args.raw_ceiling / total_gain)[final_valid],
        "Corrected value for raw ceiling",
        f"{args.raw_ceiling} / gain",
    )
    write_hist(args.outdir / "white_views_hist.png", white_views[final_valid], "White views distribution", "white / p99.95")

    output_scales = [float(x) for x in args.output_scales.split(",") if x.strip()]
    lines = ["# White-balance scale diagnostics", ""]
    lines.append("## Inputs")
    for key, value in vars(args).items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("## Gain stats")
    for key, value in gain_stats.items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("## Saturated raw ceiling after white balance")
    for key, value in ceiling_stats.items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("## Candidate scale clip rates for saturated raw ceiling")
    saturated_values = (args.raw_ceiling / total_gain)[final_valid]
    for scale in output_scales:
        lines.append(f"scale_{scale:g}_frac_gt: {float(np.mean(saturated_values > scale))}")

    for sample_path in args.sample:
        corrected, sample_stats = process_sample(
            sample_path,
            total_gain,
            final_valid,
            calibration,
            grid_size=args.grid_size,
            flip_h=args.flip_h,
            flip_w=args.flip_w,
            crop_h=args.crop_h,
            crop_w=args.crop_w,
        )
        stem = sample_path.parent.name if sample_path.parent.name else sample_path.stem
        sample_id = f"{sample_path.parent.parent.name}_{stem}_{sample_path.stem}"
        safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in sample_id)
        tif.imwrite(
            args.outdir / f"{safe_id}_wb_float32_25x{args.crop_h}x{args.crop_w}.tif",
            np.clip(corrected / max(output_scales), 0.0, 1.0).astype(np.float32),
            imagej=True,
            metadata={"axes": "ZYX"},
        )
        for scale in output_scales:
            out_u8 = np.clip(corrected / scale, 0.0, 1.0)
            tif.imwrite(
                args.outdir / f"{safe_id}_wb_scale{scale:g}_uint8_25x{args.crop_h}x{args.crop_w}.tif",
                (out_u8 * 255.0 + 0.5).astype(np.uint8),
                imagej=True,
                metadata={"axes": "ZYX"},
            )
        lines.append("")
        lines.append(f"## Sample: {sample_path}")
        for key, value in sample_stats.items():
            lines.append(f"{key}: {value}")

    (args.outdir / "white_scale_diagnostics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
