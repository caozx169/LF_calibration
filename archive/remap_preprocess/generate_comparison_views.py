from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import algorithms.preprocess.no_scan_preprocess as nsp
from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import load_config, validate_raw_calib_assets, resolve_viewidxs


def make_bgr_view(view_gray: np.ndarray) -> np.ndarray:
    scaled = np.clip(view_gray, 0, 255)
    bgr = (scaled + 0.5).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)


def generate_views(use_nearest: bool):
    # Apply interpolation override
    if use_nearest:
        def nearest_remap_views(image, maps_x, maps_y, crop_h, crop_w):
            image_f32 = image.astype(np.float32, copy=False)
            views = np.empty_like(maps_x, dtype=np.float32)
            for idx in range(maps_x.shape[0]):
                views[idx] = cv2.remap(
                    image_f32,
                    maps_x[idx],
                    maps_y[idx],
                    interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            return views[:, :crop_h, :crop_w]
        nsp._remap_views = nearest_remap_views
    else:
        def bilinear_remap_views(image, maps_x, maps_y, crop_h, crop_w):
            image_f32 = image.astype(np.float32, copy=False)
            views = np.empty_like(maps_x, dtype=np.float32)
            for idx in range(maps_x.shape[0]):
                views[idx] = cv2.remap(
                    image_f32,
                    maps_x[idx],
                    maps_y[idx],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            return views[:, :crop_h, :crop_w]
        nsp._remap_views = bilinear_remap_views

    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    raw_assets = validate_raw_calib_assets(config)
    preprocess_cfg = config['preprocess']
    
    viewidxs = resolve_viewidxs(preprocess_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets['slope_map'],
        error_map_path=raw_assets['full_img_mask'],
        centers_npy_path=raw_assets['mla_centers_ideal'],
        Nnum=preprocess_cfg['Nnum'],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg['crop_h'],
        crop_w=preprocess_cfg['crop_w'],
        flip_h=preprocess_cfg['flip_h'],
        flip_w=preprocess_cfg['flip_w'],
        overexposed_grid_size=preprocess_cfg['overexposed_grid_size'],
        apply_white_balance=False,
        apply_bad_pixel_mask=True,
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype='float32',
    )
    
    # Process Checkerboard
    checkerboard_root = Path(r"E:\rawdata\20251222\checkboard")
    chk_folder = sorted([d for d in checkerboard_root.iterdir() if d.is_dir()])[0]
    chk_views = preprocessor.process(chk_folder, postfix=preprocess_cfg['input_postfix'])
    
    # Process Real
    pointboard_root = Path(r"E:\rawdata\20251222\pointboard")
    pb_folder = sorted([d for d in pointboard_root.iterdir() if d.is_dir()])[0]
    pb_views = preprocessor.process(pb_folder, postfix=preprocess_cfg['input_postfix'])
    
    # Extract View 36 (extreme left, u = -4, v = 0)
    view36_idx = viewidxs.index(36)
    chk_36 = chk_views[view36_idx]
    pb_36 = pb_views[view36_idx]
    
    suffix = "nearest" if use_nearest else "bilinear"
    output_dir = REPO_ROOT / "debug" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cv2.imwrite(str(output_dir / f"checkerboard_view36_{suffix}.png"), make_bgr_view(chk_36))
    cv2.imwrite(str(output_dir / f"real_view36_{suffix}.png"), make_bgr_view(pb_36))


def main():
    print("Generating extreme viewpoint 36 (Left Edge View) comparisons...")
    print("Running Bilinear remapping...")
    generate_views(use_nearest=False)
    print("Running Nearest Neighbor remapping...")
    generate_views(use_nearest=True)
    print("SUCCESS: Comparison views generated successfully in debug/comparison/!")


if __name__ == "__main__":
    main()
