from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
from loguru import logger

from algorithms.raw_calib.bad_pixel_patch_stack import PatchStackBadPixelConfig, compute_patch_stack_bad_pixel_mask



def _patch_stack_config_from_options(options: dict[str, object]) -> PatchStackBadPixelConfig:
    """Build a PatchStackBadPixelConfig from ext_bad_pixels keyword options."""
    field_names = set(PatchStackBadPixelConfig.__dataclass_fields__.keys())
    unknown = sorted(set(options) - field_names)
    if unknown:
        raise ValueError(f"Unsupported patch-stack bad-pixel options: {unknown}")
    cfg_kwargs = {key: options[key] for key in field_names if key in options}
    return PatchStackBadPixelConfig(**cfg_kwargs)


def save_local_mask_overlay(check_stack: np.ndarray, output_path: Path) -> None:
    """Save a local-domain bad-mask overlay from the patch-stack check image."""
    gray = np.clip(check_stack[0], 0.0, 1.0)
    mask = check_stack[1] > 0
    gray_u8 = np.rint(gray * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * red
    cv2.imwrite(str(output_path), np.clip(rgb, 0, 255).astype(np.uint8))


def _write_mask_summary(
    output_path: Path,
    *,
    slope_map: np.ndarray,
    fits_map: np.ndarray,
    error_map: np.ndarray,
    invalid_slope_mask: np.ndarray,
    dead_mask: np.ndarray,
    hot_mask: np.ndarray,
    unstable_mask: np.ndarray,
    sensor_bad_mask: np.ndarray,
    mla_partial: np.ndarray | None,
    mla_whole: np.ndarray | None,
    full_img_mask: np.ndarray | None,
) -> None:
    """Write a compact summary of raw-space bad-mask ownership."""
    same_shape = full_img_mask is not None and full_img_mask.shape == sensor_bad_mask.shape
    valid = np.ones_like(sensor_bad_mask, dtype=bool) if not same_shape else ~full_img_mask.astype(bool)
    lines = [
        "# Bad pixel mask summary",
        "",
        "## Principle",
        "full_img_mask is the single local-domain MLA mosaic invalid mask for preprocessing.",
        "sensor_bad_mask contains raw/sensor-level invalid pixels including invalid slope, hot/dead response, unstable fits, and input error_map.",
        "patch-stack full_img_mask contains local MLA pixels rejected by the debug-tuned patch-stack detector.",
        "",
        "## Counts",
        f"total_pixels: {slope_map.size}",
        f"invalid_slope_count: {int(invalid_slope_mask.sum())}",
        f"dead_slope_count: {int(dead_mask.sum())}",
        f"hot_count: {int(hot_mask.sum())}",
        f"unstable_fit_count: {int(unstable_mask.sum())}",
        f"input_error_map_count: {int((error_map > 0).sum())}",
        f"sensor_bad_count: {int(sensor_bad_mask.sum())}",
    ]
    if mla_partial is not None:
        lines.append(f"mla_partial_bad_count: {int(mla_partial.astype(bool).sum())}")
    if mla_whole is not None:
        lines.append(f"mla_whole_bad_count: {int(mla_whole.astype(bool).sum())}")
    if full_img_mask is not None:
        full_bool = full_img_mask.astype(bool)
        lines.extend(
            [
                f"full_img_mask_shape: {tuple(full_img_mask.shape)}",
                f"full_img_mask_count: {int(full_bool.sum())}",
                f"full_img_mask_fraction: {float(full_bool.mean())}",
            ]
        )
    if same_shape:
        lines.extend(
            [
                "## Residual Checks Under full_img_mask Valid Region",
                f"valid_nonfinite_slope_count: {int((valid & ~np.isfinite(slope_map)).sum())}",
                f"valid_nonpositive_slope_count: {int((valid & np.isfinite(slope_map) & (slope_map <= 0)).sum())}",
                f"valid_positive_slope_fit_lt_0p95_count: {int((valid & (slope_map > 0) & (fits_map < 0.95)).sum())}",
                f"valid_positive_slope_fit_lt_0p98_count: {int((valid & (slope_map > 0) & (fits_map < 0.98)).sum())}",
            ]
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def run(
    base_dir: str | Path,
    output_dir: str | Path | None = None,
    centers_path: str | Path | None = None,
    *,
    dead_slope_min: float | None = None,
    dead_slope_max: float | None = None,
    enable_abs_dead_slope_mask: bool = False,
    hot_slope_threshold: float = 40.0,
    hot_bias_threshold: float = 50.0,
    unstable_fit_threshold: float = 0.95,
    **patch_stack_options: object,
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

    logger.info(f'Loading bad-pixel inputs from {base_dir}')
    slope_map = tifffile.imread(slope_path).astype(np.float32)
    bias_map = tifffile.imread(bias_path).astype(np.float32) if bias_path.exists() else np.zeros_like(slope_map)
    fits_map = tifffile.imread(fits_path).astype(np.float32) if fits_path.exists() else np.zeros_like(slope_map)
    error_map = tifffile.imread(error_path).astype(np.float32) if error_path.exists() else np.zeros_like(slope_map)

    invalid_slope_mask = ~np.isfinite(slope_map) | (slope_map <= 0)
    if not enable_abs_dead_slope_mask or dead_slope_min is None or dead_slope_max is None:
        dead_mask = np.zeros_like(slope_map, dtype=bool)
    else:
        dead_mask = (slope_map > dead_slope_min) & (slope_map < dead_slope_max)
    hot_mask = (slope_map > hot_slope_threshold) | (bias_map > hot_bias_threshold)
    unstable_mask = (slope_map > 0) & (fits_map < unstable_fit_threshold)
    bad_pixel_map = np.zeros_like(slope_map, dtype=np.uint8)
    bad_pixel_map[invalid_slope_mask] = 1
    bad_pixel_map[dead_mask] = 1
    bad_pixel_map[hot_mask] = 2
    bad_pixel_map[unstable_mask] = 3

    bad_pixel_path = output_dir / 'cmos_bad_pixel_map.tif'
    logger.info(
        'Writing CMOS bad-pixel map: '
        f'invalid={int(invalid_slope_mask.sum())}, '
        f'dead={int(dead_mask.sum())}, '
        f'hot={int(hot_mask.sum())}, '
        f'unstable={int(unstable_mask.sum())}'
    )
    tifffile.imwrite(bad_pixel_path, bad_pixel_map)

    outputs = {'cmos_bad_pixel_map': bad_pixel_path}
    if centers_path.exists():
        logger.info(f'Loading MLA centers for bad-pixel extraction: {centers_path}')
        centers_ideal = np.load(centers_path)
        cmos_bad_mask = bad_pixel_map > 0
        sensor_bad_mask = cmos_bad_mask | (error_map > 0)
        logger.info('Running patch-stack MLA defect detector')
        patch_stack_cfg = _patch_stack_config_from_options(patch_stack_options)
        result = compute_patch_stack_bad_pixel_mask(
            slope_map,
            centers_ideal,
            cfg=patch_stack_cfg,
        )
        full_img_mask = result.full_img_mask.astype(np.uint8)
        sensor_raw = sensor_bad_mask.astype(np.uint8)
        logger.info(
            'Patch-stack MLA defect detector complete: '
            f'local_bad_pixels={int(full_img_mask.astype(bool).sum())}, '
            f'bad_mlas={int((result.full_bad_local.sum(axis=(2, 3)) > 0).sum())}'
        )

        full_mask_path = output_dir / 'full_img_mask.tif'
        logger.info(f'Writing full_img_mask and bad-mask diagnostics: bad_count={int(full_img_mask.astype(bool).sum())}')
        tifffile.imwrite(full_mask_path, full_img_mask)
        tifffile.imwrite(output_dir / 'sensor_bad_mask.tif', sensor_raw)
        tifffile.imwrite(output_dir / 'patch_stack_check.tif', result.check_stack.astype(np.float32), imagej=True, metadata={'axes': 'ZYX'})
        save_local_mask_overlay(result.check_stack, output_dir / 'full_img_mask.png')
        _write_mask_summary(
            output_dir / 'bad_pixel_mask_summary.txt',
            slope_map=slope_map,
            fits_map=fits_map,
            error_map=error_map,
            invalid_slope_mask=invalid_slope_mask,
            dead_mask=dead_mask,
            hot_mask=hot_mask,
            unstable_mask=unstable_mask,
            sensor_bad_mask=sensor_bad_mask,
            mla_partial=None,
            mla_whole=None,
            full_img_mask=full_img_mask,
        )
        outputs['sensor_bad_mask'] = output_dir / 'sensor_bad_mask.tif'
        outputs['full_img_mask'] = full_mask_path
        outputs['patch_stack_check'] = output_dir / 'patch_stack_check.tif'
        outputs['bad_pixel_mask_summary'] = output_dir / 'bad_pixel_mask_summary.txt'
    else:
        logger.warning(f'MLA centers not found, only CMOS bad-pixel summary will be written: {centers_path}')
        _write_mask_summary(
            output_dir / 'bad_pixel_mask_summary.txt',
            slope_map=slope_map,
            fits_map=fits_map,
            error_map=error_map,
            invalid_slope_mask=invalid_slope_mask,
            dead_mask=dead_mask,
            hot_mask=hot_mask,
            unstable_mask=unstable_mask,
            sensor_bad_mask=bad_pixel_map > 0,
            mla_partial=None,
            mla_whole=None,
            full_img_mask=None,
        )
        outputs['bad_pixel_mask_summary'] = output_dir / 'bad_pixel_mask_summary.txt'
    return outputs



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-dir', required=True)
    parser.add_argument('--output-dir')
    parser.add_argument('--centers-path')
    parser.add_argument('--dead-slope-min', type=float)
    parser.add_argument('--dead-slope-max', type=float)
    parser.add_argument('--enable-abs-dead-slope-mask', action='store_true')
    parser.add_argument('--hot-slope-threshold', type=float, default=40.0)
    parser.add_argument('--hot-bias-threshold', type=float, default=50.0)
    parser.add_argument('--unstable-fit-threshold', type=float, default=0.95)
    return parser



def main() -> None:
    args = build_parser().parse_args()
    run(
        args.base_dir,
        args.output_dir,
        args.centers_path,
        dead_slope_min=args.dead_slope_min,
        dead_slope_max=args.dead_slope_max,
        enable_abs_dead_slope_mask=args.enable_abs_dead_slope_mask,
        hot_slope_threshold=args.hot_slope_threshold,
        hot_bias_threshold=args.hot_bias_threshold,
        unstable_fit_threshold=args.unstable_fit_threshold,
    )


if __name__ == '__main__':
    main()
