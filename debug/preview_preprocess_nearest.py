from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import tifffile as tif
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import algorithms.preprocess.no_scan_preprocess as nsp
from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import load_config, validate_raw_calib_assets, resolve_viewidxs


# Monkey-patch _remap_views in no_scan_preprocess to use cv2.INTER_NEAREST
def nearest_remap_views(image, maps_x, maps_y, crop_h, crop_w):
    image_f32 = image.astype(np.float32, copy=False)
    views = np.empty_like(maps_x, dtype=np.float32)
    for idx in range(maps_x.shape[0]):
        views[idx] = cv2.remap(
            image_f32,
            maps_x[idx],
            maps_y[idx],
            interpolation=cv2.INTER_NEAREST,  # Force Nearest Neighbor!
            borderMode=cv2.BORDER_REPLICATE,
        )
    return views[:, :crop_h, :crop_w]


def make_bgr_view(view_gray: np.ndarray) -> np.ndarray:
    """Rescale 0-255 grayscale float image to 0-255 uint8 BGR."""
    scaled = np.clip(view_gray, 0, 255)
    bgr = (scaled + 0.5).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)


def main() -> None:
    print("==================================================")
    print("Initializing Nearest Neighbor Preprocess Preview...")
    print("Force cv2.INTER_NEAREST for all remapping steps!")
    print("==================================================")
    
    # Apply monkey patch
    nsp._remap_views = nearest_remap_views
    print("Successfully monkey-patched nsp._remap_views with cv2.INTER_NEAREST!")
    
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
    
    output_dir = REPO_ROOT / "debug" / "preview_nearest"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process Checkerboard
    checkerboard_root = Path(r"E:\rawdata\20251222\checkboard")
    checkerboard_dirs = sorted([d for d in checkerboard_root.iterdir() if d.is_dir()])
    if checkerboard_dirs:
        chk_folder = checkerboard_dirs[0]
        print(f"\nProcessing Checkerboard Sample folder (Nearest): {chk_folder.name}")
        chk_views = preprocessor.process(chk_folder, postfix=preprocess_cfg['input_postfix'])
        
        tif_path = output_dir / f"checkerboard_{chk_folder.name}_nearest.tif"
        tif.imwrite(str(tif_path), chk_views)
        
        center_idx = viewidxs.index(40)
        chk_center = chk_views[center_idx]
        png_path = output_dir / f"checkerboard_{chk_folder.name}_nearest_center_view.png"
        cv2.imwrite(str(png_path), make_bgr_view(chk_center))
        print(f"  - Saved Nearest BGR center view PNG to: {png_path}")
        
    # Process Real pointboard
    pointboard_root = Path(r"E:\rawdata\20251222\pointboard")
    pointboard_dirs = sorted([d for d in pointboard_root.iterdir() if d.is_dir()])
    if pointboard_dirs:
        pb_folder = pointboard_dirs[0]
        print(f"\nProcessing Real Pointboard Sample folder (Nearest): {pb_folder.name}")
        pb_views = preprocessor.process(pb_folder, postfix=preprocess_cfg['input_postfix'])
        
        tif_path = output_dir / f"real_{pb_folder.name}_nearest.tif"
        tif.imwrite(str(tif_path), pb_views)
        
        center_idx = viewidxs.index(40)
        pb_center = pb_views[center_idx]
        png_path = output_dir / f"real_{pb_folder.name}_nearest_center_view.png"
        cv2.imwrite(str(png_path), make_bgr_view(pb_center))
        print(f"  - Saved Nearest BGR center view PNG to: {png_path}")
        
    print("\nSUCCESS: Nearest neighbor previews generated successfully!")


if __name__ == "__main__":
    main()
