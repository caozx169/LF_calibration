from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import load_config, raw_asset_paths, resolve_viewidxs


def make_bgr_view(view_gray: np.ndarray) -> np.ndarray:
    """Rescale 0-1 grayscale float image to 0-255 uint8 BGR."""
    scaled = np.clip(view_gray, 0, 1)
    bgr = (scaled * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)


def main() -> None:
    print("Initializing optimized preprocessor preview...")
    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    raw_assets = raw_asset_paths(config)
    preprocess_cfg = config['preprocess']
    
    viewidxs = resolve_viewidxs(preprocess_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    
    # Construct production preprocessor using the newly generated 1222 assets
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
        apply_white_balance=True,
        apply_bad_pixel_mask=True,
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype='float32',
        highlight_saturation_threshold=preprocess_cfg['highlight_saturation_threshold'],
        highlight_min_area=preprocess_cfg['highlight_min_area'],
        highlight_target_percentile=preprocess_cfg['highlight_target_percentile'],
        highlight_inner_feather_px=preprocess_cfg['highlight_inner_feather_px'],
        highlight_pad=preprocess_cfg['highlight_pad'],
        nan_fill_iterations=preprocess_cfg['nan_fill_iterations'],
    )
    
    output_dir = REPO_ROOT / "debug" / "preview_preprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Process Checkerboard Image Folder '00002'
    cb_folder = Path("E:/rawdata/20251222/checkboard/00002")
    print(f"\nProcessing checkerboard folder: {cb_folder.name}...")
    cb_views = preprocessor.process(cb_folder, postfix=preprocess_cfg['input_postfix'])
    
    # Save raw remapped multi-view TIF
    cb_tif_path = output_dir / "checkboard_00002_remapped.tif"
    tif.imwrite(str(cb_tif_path), cb_views)
    print(f"  - Saved checkerboard remapped TIF (shape {cb_views.shape}) to: {cb_tif_path}")
    
    # Save central view (view 40 for Nnum=9, which is the center view idx) BGR visual PNG
    # viewidxs maps [0..80] to [0..Nnum*Nnum-1], the center is 40
    center_idx_in_stack = viewidxs.index(40)
    cb_center = cb_views[center_idx_in_stack]
    cb_png_path = output_dir / "checkboard_00002_center_view.png"
    cv2.imwrite(str(cb_png_path), make_bgr_view(cb_center))
    print(f"  - Saved checkerboard BGR center view PNG to: {cb_png_path}")
    
    # 2. Process Real Image Folder '00002'
    real_folder = Path("E:/rawdata/20251222/real1/00002")
    print(f"\nProcessing real image folder: {real_folder.name}...")
    real_views = preprocessor.process(real_folder, postfix=preprocess_cfg['input_postfix'])
    
    # Save raw remapped multi-view TIF
    real_tif_path = output_dir / "real1_00002_remapped.tif"
    tif.imwrite(str(real_tif_path), real_views)
    print(f"  - Saved real remapped TIF (shape {real_views.shape}) to: {real_tif_path}")
    
    # Save central view BGR visual PNG
    real_center = real_views[center_idx_in_stack]
    real_png_path = output_dir / "real1_00002_center_view.png"
    cv2.imwrite(str(real_png_path), make_bgr_view(real_center))
    print(f"  - Saved real BGR center view PNG to: {real_png_path}")
    
    print("\nSUCCESS: Preprocessing preview completed beautifully!")


if __name__ == "__main__":
    main()
