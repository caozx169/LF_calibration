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

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import load_config, validate_raw_calib_assets, resolve_viewidxs


def make_bgr_view(view_gray: np.ndarray) -> np.ndarray:
    """Rescale 0-255 grayscale float image to 0-255 uint8 BGR."""
    scaled = np.clip(view_gray, 0, 255)
    bgr = (scaled + 0.5).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)


def main() -> None:
    print("==================================================")
    print("Initializing Preprocess Sample Preview...")
    print("Only performing REMAP + BAD-PIXEL INTERPOLATION")
    print("==================================================")
    
    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    raw_assets = validate_raw_calib_assets(config)
    preprocess_cfg = config['preprocess']
    
    viewidxs = resolve_viewidxs(preprocess_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    
    # 1. Setup the preprocessor (apply_white_balance=False, apply_bad_pixel_mask=True)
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
        apply_white_balance=False,  # DO NOT do flat-field correction
        apply_bad_pixel_mask=True,  # DO bad-pixel patching
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype='float32',
    )
    
    output_dir = REPO_ROOT / "debug" / "preview_preprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Pick a Checkerboard sample
    checkerboard_root = Path(r"E:\rawdata\20251222\checkboard")
    checkerboard_dirs = sorted([d for d in checkerboard_root.iterdir() if d.is_dir()])
    if checkerboard_dirs:
        chk_folder = checkerboard_dirs[0]
        print(f"\nProcessing Checkerboard Sample folder: {chk_folder.name}")
        # Run preprocessing
        chk_views = preprocessor.process(chk_folder, postfix=preprocess_cfg['input_postfix'])
        
        # Save TIF and Center BGR PNG
        tif_path = output_dir / f"checkerboard_{chk_folder.name}_remapped.tif"
        tif.imwrite(str(tif_path), chk_views)
        print(f"  - Saved 81-view TIF to: {tif_path}")
        
        center_idx = viewidxs.index(40)
        chk_center = chk_views[center_idx]
        png_path = output_dir / f"checkerboard_{chk_folder.name}_center_view.png"
        cv2.imwrite(str(png_path), make_bgr_view(chk_center))
        print(f"  - Saved BGR center view PNG to: {png_path}")
    else:
        print("\nWARNING: No checkerboard directories found in E:\\rawdata\\20251222\\checkboard")
        
    # 3. Pick a Real pointboard sample
    pointboard_root = Path(r"E:\rawdata\20251222\pointboard")
    pointboard_dirs = sorted([d for d in pointboard_root.iterdir() if d.is_dir()])
    if pointboard_dirs:
        pb_folder = pointboard_dirs[0]
        print(f"\nProcessing Real Pointboard Sample folder: {pb_folder.name}")
        # Run preprocessing
        pb_views = preprocessor.process(pb_folder, postfix=preprocess_cfg['input_postfix'])
        
        # Save TIF and Center BGR PNG
        tif_path = output_dir / f"real_{pb_folder.name}_remapped.tif"
        tif.imwrite(str(tif_path), pb_views)
        print(f"  - Saved 81-view TIF to: {tif_path}")
        
        center_idx = viewidxs.index(40)
        pb_center = pb_views[center_idx]
        png_path = output_dir / f"real_{pb_folder.name}_center_view.png"
        cv2.imwrite(str(png_path), make_bgr_view(pb_center))
        print(f"  - Saved BGR center view PNG to: {png_path}")
    else:
        print("\nWARNING: No pointboard directories found in E:\\rawdata\\20251222\\pointboard")
        
    print("\nSUCCESS: Remapping and bad pixel patching previews generated beautifully!")


if __name__ == "__main__":
    main()
