from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import tifffile
from loguru import logger


NUMERIC_STEM_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)$")



def extract_exposure_from_stem(path: Path) -> float:
    """Extract exposure time from a TIFF filename stem.

    Args:
        path: TIFF file path whose stem encodes the exposure.

    Returns:
        Exposure value parsed from the filename stem.

    Raises:
        ValueError: If the filename stem is not numeric.
    """
    match = NUMERIC_STEM_PATTERN.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"Expected a numeric TIFF stem like 01.tif, got: {path.name}")
    return float(match.group(1))



def load_tif_stack(sum_dir: Path) -> tuple[list[Path], np.ndarray]:
    """Load TIFF files and infer exposure times from numeric filenames, skipping damaged ones.

    Args:
        sum_dir: Directory containing exposure TIFF files.

    Returns:
        Sorted TIFF paths and inferred exposure times.
    """
    filenames = [Path(path) for path in glob.glob(str(sum_dir / '*.tif'))]
    if not filenames:
        raise FileNotFoundError(f'No tif files found under {sum_dir}')

    import tifffile
    valid_indexed = []
    for path in filenames:
        try:
            # 1. Check if the filename encodes exposure time correctly
            exp = extract_exposure_from_stem(path)
            # 2. Check if the TIFF structure itself is non-damaged/readable
            with tifffile.TiffFile(path) as tif:
                # Quickly inspect the first page to verify header integrity
                _ = tif.pages[0].shape
            valid_indexed.append((exp, path))
        except Exception as e:
            logger.warning(f"Skipping damaged TIFF file {path.name}: {e}")

    if not valid_indexed:
        raise FileNotFoundError(f'No valid non-damaged TIFF files found under {sum_dir}')

    indexed = sorted(valid_indexed)
    exposure_time = np.asarray([item[0] for item in indexed], dtype=np.float32)
    sorted_files = [item[1] for item in indexed]
    return sorted_files, exposure_time



def run(
    sum_dir: str | Path,
    output_dir: str | Path,
    exposure_time: np.ndarray | None = None,
    sat_threshold: float = 250.0,
    low_threshold: float = 10.0,
) -> dict[str, Path]:
    """Estimate slope, bias, and fit maps from a white-board exposure stack.

    Args:
        sum_dir: Directory containing exposure TIFF files.
        output_dir: Output directory for calibration assets.
        exposure_time: Optional explicit exposure times. If omitted, they are inferred
            from numeric TIFF filenames such as `01.tif`, `02.tif`, etc.
        sat_threshold: Saturation threshold.
        low_threshold: Minimum usable intensity threshold.

    Returns:
        Output asset paths.
    """
    sum_dir = Path(sum_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f'Loading white-board exposure stack from {sum_dir}')
    filenames, inferred_exposure_time = load_tif_stack(sum_dir)
    logger.info(f'Found {len(filenames)} exposure TIFF files')
    if exposure_time is None:
        exposure_time = inferred_exposure_time
    else:
        exposure_time = np.asarray(exposure_time, dtype=np.float32)
        if len(exposure_time) != len(filenames):
            raise ValueError(
                f'Exposure time count ({len(exposure_time)}) does not match TIFF count ({len(filenames)}) under {sum_dir}'
            )

    num_exp = len(filenames)
    info = tifffile.imread(filenames[0])
    h, w = info.shape
    pixels = np.zeros((h, w, num_exp), dtype=np.float32)

    for i, filename in enumerate(filenames):
        logger.info(f'Loading exposure image {i + 1}/{num_exp}: {filename.name}')
        pixels[:, :, i] = tifffile.imread(filename).astype(np.float32)

    pixels_flat = pixels.reshape(-1, num_exp)
    num_pixels = pixels_flat.shape[0]

    is_above_low = pixels_flat > low_threshold
    is_saturated = pixels_flat >= sat_threshold

    valid_start = is_above_low.any(axis=1)
    idx_start = np.argmax(is_above_low, axis=1)
    idx_start[~valid_start] = -1

    valid_sat = is_saturated.any(axis=1)
    idx_sat = np.argmax(is_saturated, axis=1)
    idx_sat[~valid_sat] = num_exp

    valid_pixel_mask = (idx_start >= 0) & (idx_start < idx_sat)

    slope_flat = np.zeros(num_pixels, dtype=np.float32)
    bias_flat = np.zeros(num_pixels, dtype=np.float32)
    fits_flat = np.zeros(num_pixels, dtype=np.float32)

    valid_indices = np.where(valid_pixel_mask)[0]
    range_pairs = np.column_stack((idx_start[valid_indices], idx_sat[valid_indices]))
    unique_pairs, group_idx = np.unique(range_pairs, axis=0, return_inverse=True)

    logger.info(f'Fitting slope groups: {len(unique_pairs)} unique exposure ranges')
    for k, (s_idx, sat_idx) in enumerate(unique_pairs):
        if (sat_idx - s_idx) < 3:
            continue

        current_group_mask = group_idx == k
        pixel_indices = valid_indices[current_group_mask]
        t_lin = exposure_time[s_idx:sat_idx]
        y_group = pixels_flat[pixel_indices, s_idx:sat_idx]
        x_design = np.column_stack((t_lin, np.ones(len(t_lin), dtype=np.float32)))

        beta, _, _, _ = np.linalg.lstsq(x_design, y_group.T, rcond=None)
        slopes = beta[0, :]
        intercepts = beta[1, :]

        y_pred = (x_design @ beta).T
        y_mean = np.mean(y_group, axis=1, keepdims=True)
        ss_res = np.sum((y_group - y_pred) ** 2, axis=1)
        ss_tot = np.sum((y_group - y_mean) ** 2, axis=1)

        with np.errstate(divide='ignore', invalid='ignore'):
            r2 = 1.0 - ss_res / ss_tot
        r2[np.isnan(r2)] = 0.0

        fits_flat[pixel_indices] = r2
        slope_flat[pixel_indices] = slopes
        bias_flat[pixel_indices] = intercepts

    slope_map = slope_flat.reshape((h, w))
    bias_map = bias_flat.reshape((h, w))
    fits_map = fits_flat.reshape((h, w))

    outputs = {
        'slope_map': output_dir / 'slope_map.tif',
        'bias_map': output_dir / 'bias_map.tif',
        'fits_map': output_dir / 'fits_map.tif',
    }
    logger.info('Writing slope_map/bias_map/fits_map')
    tifffile.imwrite(outputs['slope_map'], slope_map.astype(np.float32))
    tifffile.imwrite(outputs['bias_map'], bias_map.astype(np.float32))
    tifffile.imwrite(outputs['fits_map'], fits_map.astype(np.float32))
    return outputs



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--sum-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--sat-threshold', type=float, default=250.0)
    parser.add_argument('--low-threshold', type=float, default=10.0)
    return parser



def main() -> None:
    args = build_parser().parse_args()
    run(args.sum_dir, args.output_dir, sat_threshold=args.sat_threshold, low_threshold=args.low_threshold)


if __name__ == '__main__':
    main()
