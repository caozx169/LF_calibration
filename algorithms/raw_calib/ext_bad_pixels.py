from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import median_filter



def calc_circ_mask(sz: int, radius: float) -> np.ndarray:
    y, x = np.ogrid[-sz // 2 + 1: sz // 2 + 1, -sz // 2 + 1: sz // 2 + 1]
    return x ** 2 + y ** 2 <= radius ** 2



def detect_mla_defects_v2(
    slope_map: np.ndarray,
    error_map: np.ndarray,
    centers_ideal: np.ndarray,
    *,
    pitch: float = 9.0,
    circ_radius: float = 3.5,
    core_hole_radius: float = 2.0,
    peak_median_filter_size: int = 15,
    area_median_filter_size: int = 15,
    peak_ratio_threshold: float = 0.65,
    area_deviation_threshold: float = 8.0,
    area_min: float = 15.0,
    area_max: float = 65.0,
    core_min_ratio: float = 0.75,
) -> np.ndarray:
    h, w = slope_map.shape
    nr, nc = centers_ideal.shape[:2]
    template_size = int(np.round(pitch))
    half_p = template_size // 2
    circ_mask = calc_circ_mask(template_size, radius=circ_radius)
    core_hole_mask = calc_circ_mask(template_size, radius=core_hole_radius)
    full_img_mask = np.zeros((h, w), dtype=np.uint8)
    peaks = np.zeros((nr, nc), dtype=np.float32)
    areas = np.zeros((nr, nc), dtype=np.float32)
    core_err_flags = np.zeros((nr, nc), dtype=bool)

    for i in range(nr):
        for j in range(nc):
            y, x = centers_ideal[i, j]
            cy, cx = int(round(y)), int(round(x))
            if cy - half_p < 0 or cy + half_p >= h or cx - half_p < 0 or cx + half_p >= w:
                continue
            y_slice = slice(cy - half_p, cy + half_p + 1)
            x_slice = slice(cx - half_p, cx + half_p + 1)
            patch = slope_map[y_slice, x_slice]
            err_patch = error_map[y_slice, x_slice]
            if np.any(err_patch[circ_mask] > 0):
                core_err_flags[i, j] = True
            valid_patch = patch * (err_patch == 0)
            local_max = np.max(valid_patch)
            local_min = np.min(valid_patch)
            peaks[i, j] = local_max
            if (local_max - local_min) > 1e-4:
                areas[i, j] = np.sum(valid_patch > (local_max * 0.75))

    local_med_peaks = median_filter(peaks, size=peak_median_filter_size)
    local_med_areas = median_filter(areas, size=area_median_filter_size)

    for i in range(nr):
        for j in range(nc):
            y, x = centers_ideal[i, j]
            cy, cx = int(round(y)), int(round(x))
            if cy - half_p < 0 or cy + half_p >= h or cx - half_p < 0 or cx + half_p >= w:
                continue
            y_slice = slice(cy - half_p, cy + half_p + 1)
            x_slice = slice(cx - half_p, cx + half_p + 1)
            patch = slope_map[y_slice, x_slice]
            err_patch = error_map[y_slice, x_slice]
            valid_patch = patch * (err_patch == 0)
            local_max = peaks[i, j]
            is_defective = False
            if core_err_flags[i, j]:
                is_defective = True
            elif local_max < local_med_peaks[i, j] * peak_ratio_threshold:
                is_defective = True
            elif abs(areas[i, j] - local_med_areas[i, j]) > area_deviation_threshold or areas[i, j] < area_min or areas[i, j] > area_max:
                is_defective = True
            elif local_max > 1e-3:
                core_min = np.min(valid_patch[core_hole_mask])
                if core_min < local_max * core_min_ratio:
                    is_defective = True
            if is_defective:
                full_img_mask[y_slice, x_slice] = 1

    return full_img_mask | (error_map > 0).astype(np.uint8)



def save_full_mask_overlay(image: np.ndarray, full_img_mask: np.ndarray, output_path: Path) -> None:
    positive_pixels = image[image > 0]
    if positive_pixels.size == 0:
        image_norm = np.zeros_like(image, dtype=np.float32)
    else:
        vmin, vmax = np.percentile(positive_pixels, [1, 99])
        image_norm = np.clip((image - vmin) / (vmax - vmin + 1e-8), 0, 1)
    image_rgb = np.stack([image_norm] * 3, axis=-1) * 255.0
    red_layer = np.zeros_like(image_rgb)
    red_layer[:, :, 0] = 255.0
    alpha = np.zeros_like(image_norm)
    alpha[full_img_mask > 0] = 0.5
    overlay = (1.0 - alpha[..., None]) * image_rgb + alpha[..., None] * red_layer
    cv2.imwrite(str(output_path), overlay.astype(np.uint8))



def run(
    base_dir: str | Path,
    output_dir: str | Path | None = None,
    centers_path: str | Path | None = None,
    *,
    pitch: float = 9.0,
    circ_radius: float = 3.5,
    core_hole_radius: float = 2.0,
    peak_median_filter_size: int = 15,
    area_median_filter_size: int = 15,
    peak_ratio_threshold: float = 0.65,
    area_deviation_threshold: float = 8.0,
    area_min: float = 15.0,
    area_max: float = 65.0,
    core_min_ratio: float = 0.75,
    dead_slope_min: float = 0.0,
    dead_slope_max: float = 2.0,
    hot_slope_threshold: float = 40.0,
    hot_bias_threshold: float = 50.0,
    unstable_fit_threshold: float = 0.95,
    median_blur_size: int = 5,
) -> dict[str, Path]:
    """Detect CMOS and MLA defects using configurable thresholds."""
    base_dir = Path(base_dir)
    output_dir = Path(output_dir) if output_dir is not None else base_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    slope_path = base_dir / 'slope_map.tif'
    bias_path = base_dir / 'bias_map.tif'
    fits_path = base_dir / 'fits_map.tif'
    error_path = base_dir / 'error_map.tif'
    if centers_path is None:
        centers_path = base_dir / 'mla_centers_ideal.npy'
    else:
        centers_path = Path(centers_path)

    slope_map = tifffile.imread(slope_path).astype(np.float32)
    bias_map = tifffile.imread(bias_path).astype(np.float32) if bias_path.exists() else np.zeros_like(slope_map)
    fits_map = tifffile.imread(fits_path).astype(np.float32) if fits_path.exists() else np.zeros_like(slope_map)
    error_map = tifffile.imread(error_path).astype(np.float32) if error_path.exists() else np.zeros_like(slope_map)

    dead_mask = (slope_map > dead_slope_min) & (slope_map < dead_slope_max)
    hot_mask = (slope_map > hot_slope_threshold) | (bias_map > hot_bias_threshold)
    unstable_mask = (slope_map > 0) & (fits_map < unstable_fit_threshold)
    bad_pixel_map = np.zeros_like(slope_map, dtype=np.uint8)
    bad_pixel_map[dead_mask] = 1
    bad_pixel_map[hot_mask] = 2
    bad_pixel_map[unstable_mask] = 3

    bad_pixel_path = output_dir / 'cmos_bad_pixel_map.tif'
    tifffile.imwrite(bad_pixel_path, bad_pixel_map)

    outputs = {'cmos_bad_pixel_map': bad_pixel_path}
    if centers_path.exists():
        centers_ideal = np.load(centers_path)
        cmos_bad_mask = bad_pixel_map > 0
        if np.any(cmos_bad_mask) and median_blur_size > 1:
            blur_size = int(median_blur_size)
            if blur_size % 2 == 0:
                blur_size += 1
            slope_median = cv2.medianBlur(slope_map, blur_size)
            slope_map_repaired = slope_map.copy()
            slope_map_repaired[cmos_bad_mask] = slope_median[cmos_bad_mask]
        else:
            slope_map_repaired = slope_map
        full_img_mask = detect_mla_defects_v2(
            slope_map_repaired,
            error_map,
            centers_ideal,
            pitch=pitch,
            circ_radius=circ_radius,
            core_hole_radius=core_hole_radius,
            peak_median_filter_size=peak_median_filter_size,
            area_median_filter_size=area_median_filter_size,
            peak_ratio_threshold=peak_ratio_threshold,
            area_deviation_threshold=area_deviation_threshold,
            area_min=area_min,
            area_max=area_max,
            core_min_ratio=core_min_ratio,
        )
        full_mask_path = output_dir / 'full_img_mask.tif'
        tifffile.imwrite(full_mask_path, full_img_mask)
        save_full_mask_overlay(slope_map_repaired, full_img_mask, output_dir / 'full_img_mask.png')
        outputs['full_img_mask'] = full_mask_path
    return outputs



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-dir', required=True)
    parser.add_argument('--output-dir')
    parser.add_argument('--centers-path')
    parser.add_argument('--pitch', type=float, default=9.0)
    parser.add_argument('--circ-radius', type=float, default=3.5)
    parser.add_argument('--core-hole-radius', type=float, default=2.0)
    parser.add_argument('--peak-median-filter-size', type=int, default=15)
    parser.add_argument('--area-median-filter-size', type=int, default=15)
    parser.add_argument('--peak-ratio-threshold', type=float, default=0.65)
    parser.add_argument('--area-deviation-threshold', type=float, default=8.0)
    parser.add_argument('--area-min', type=float, default=15.0)
    parser.add_argument('--area-max', type=float, default=65.0)
    parser.add_argument('--core-min-ratio', type=float, default=0.75)
    parser.add_argument('--dead-slope-min', type=float, default=0.0)
    parser.add_argument('--dead-slope-max', type=float, default=2.0)
    parser.add_argument('--hot-slope-threshold', type=float, default=40.0)
    parser.add_argument('--hot-bias-threshold', type=float, default=50.0)
    parser.add_argument('--unstable-fit-threshold', type=float, default=0.95)
    parser.add_argument('--median-blur-size', type=int, default=5)
    return parser



def main() -> None:
    args = build_parser().parse_args()
    run(
        args.base_dir,
        args.output_dir,
        args.centers_path,
        pitch=args.pitch,
        circ_radius=args.circ_radius,
        core_hole_radius=args.core_hole_radius,
        peak_median_filter_size=args.peak_median_filter_size,
        area_median_filter_size=args.area_median_filter_size,
        peak_ratio_threshold=args.peak_ratio_threshold,
        area_deviation_threshold=args.area_deviation_threshold,
        area_min=args.area_min,
        area_max=args.area_max,
        core_min_ratio=args.core_min_ratio,
        dead_slope_min=args.dead_slope_min,
        dead_slope_max=args.dead_slope_max,
        hot_slope_threshold=args.hot_slope_threshold,
        hot_bias_threshold=args.hot_bias_threshold,
        unstable_fit_threshold=args.unstable_fit_threshold,
        median_blur_size=args.median_blur_size,
    )


if __name__ == '__main__':
    main()
