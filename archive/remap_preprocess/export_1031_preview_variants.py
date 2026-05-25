from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, _fill_nan_stack, _remap_views
from project_contracts import load_config, resolve_viewidxs, validate_raw_calib_assets


CONFIG_NAME = "dataset_20251031"
OUTPUT_DIR = Path(r"D:\BBNC\Dataset\20251031\noscan3\preview")
OUTPUT_SCALE = 320.0

SAMPLES = [
    ("r00009", Path(r"F:\20251031\real\00009")),
    ("r2_00023", Path(r"F:\20251109\real\00023")),
]


def build_preprocessor(apply_white_balance: bool) -> tuple[NoScanPreprocessorV2, dict, list[int]]:
    """Create a preprocessor for center 5x5 preview export."""
    config = load_config(CONFIG_NAME)
    preprocess_cfg = config["preprocess"]
    extract_cfg = config["extract_options"]
    raw_assets = validate_raw_calib_assets(config)
    viewidxs = resolve_viewidxs("center5x5", preprocess_cfg["Nnum"])
    white_viewidxs = resolve_viewidxs(preprocess_cfg["white_view_spec"], preprocess_cfg["Nnum"])
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets["slope_map"],
        error_map_path=raw_assets["full_img_mask"],
        centers_npy_path=raw_assets["mla_centers_ideal"],
        Nnum=preprocess_cfg["Nnum"],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg["crop_h"],
        crop_w=preprocess_cfg["crop_w"],
        flip_h=preprocess_cfg["flip_h"],
        flip_w=preprocess_cfg["flip_w"],
        overexposed_grid_size=preprocess_cfg["overexposed_grid_size"],
        apply_white_balance=apply_white_balance,
        apply_bad_pixel_mask=extract_cfg["enable_bad_pixel_mask"],
        white_percentile=preprocess_cfg["white_percentile"],
        white_core_radius=preprocess_cfg["white_core_radius"],
        white_patch_radius=preprocess_cfg["white_patch_radius"],
        white_relative_floor=preprocess_cfg["white_relative_floor"],
        min_valid_weight=preprocess_cfg["min_valid_weight"],
        output_scale=1.0,
        output_dtype="float32",
        highlight_saturation_threshold=256.0,
        highlight_min_area=preprocess_cfg["highlight_min_area"],
        highlight_target_percentile=preprocess_cfg["highlight_target_percentile"],
        highlight_inner_feather_px=preprocess_cfg["highlight_inner_feather_px"],
        highlight_pad=preprocess_cfg["highlight_pad"],
        nan_fill_iterations=preprocess_cfg["nan_fill_iterations"],
    )
    return preprocessor, preprocess_cfg, viewidxs


def preprocess_raw_units(folder: Path, preprocessor: NoScanPreprocessorV2, postfix: str) -> np.ndarray:
    """Run preprocessing up to raw corrected units, without scaling or clipping."""
    img_paths = sorted(
        [path for path in folder.iterdir() if path.suffix.lower() == postfix],
        key=lambda path: path.stat().st_mtime,
    )
    if not img_paths:
        raise FileNotFoundError(f"No {postfix} image found under {folder}")
    img = cv2.imread(str(img_paths[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    raw_views = _remap_views(
        img,
        preprocessor.maps_x,
        preprocessor.maps_y,
        preprocessor.crop_h,
        preprocessor.crop_w,
    )
    views = raw_views / preprocessor.white_views
    if preprocessor.apply_bad_pixel_mask:
        views[preprocessor.bad_mask_views] = np.nan
    return _fill_nan_stack(views, preprocessor.nan_fill_iterations)


def write_stats(name: str, tag: str, views: np.ndarray) -> None:
    finite = views[np.isfinite(views)]
    percentiles = np.percentile(finite, [0, 50, 95, 99, 99.5, 99.9, 100])
    print(
        f"{name}_{tag}: "
        f"min={percentiles[0]:.3f}, p50={percentiles[1]:.3f}, "
        f"p95={percentiles[2]:.3f}, p99={percentiles[3]:.3f}, "
        f"p99.5={percentiles[4]:.3f}, p99.9={percentiles[5]:.3f}, "
        f"max={percentiles[6]:.3f}"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    no_white, preprocess_cfg, _ = build_preprocessor(apply_white_balance=False)
    white, _, _ = build_preprocessor(apply_white_balance=True)
    postfix = preprocess_cfg["input_postfix"]

    for name, folder in SAMPLES:
        raw = preprocess_raw_units(folder, no_white, postfix)
        flat = preprocess_raw_units(folder, white, postfix)
        u8 = np.rint(np.clip(flat / OUTPUT_SCALE, 0.0, 1.0) * 255.0).astype(np.uint8)

        tif.imwrite(OUTPUT_DIR / f"{name}_raw.tif", raw.astype(np.float32))
        tif.imwrite(OUTPUT_DIR / f"{name}_flat.tif", flat.astype(np.float32))
        tif.imwrite(OUTPUT_DIR / f"{name}_u8.tif", u8)

        write_stats(name, "raw", raw)
        write_stats(name, "flat", flat)
        print(f"{name}_u8: min={int(u8.min())}, max={int(u8.max())}, shape={u8.shape}")


if __name__ == "__main__":
    main()
