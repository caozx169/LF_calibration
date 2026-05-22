from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, _remap_views
from project_contracts import load_config, raw_asset_paths, resolve_viewidxs


def make_bgr_view(view_gray: np.ndarray) -> np.ndarray:
    """Rescale 0-1 grayscale float image to 0-255 uint8 BGR."""
    scaled = np.clip(view_gray, 0, 1)
    bgr = (scaled * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)


def main() -> None:
    print("Initializing pure slope map remapping preview...")
    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    raw_assets = raw_asset_paths(config)
    preprocess_cfg = config['preprocess']
    
    viewidxs = resolve_viewidxs(preprocess_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    
    # 1. Load the raw slope map and centers
    slope_map_path = Path(raw_assets['slope_map'])
    print(f"Loading raw slope map from: {slope_map_path}")
    slope_map = tif.imread(slope_map_path).astype(np.float32)
    
    # 2. Construct the preprocessor to get the maps_x and maps_y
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
        apply_bad_pixel_mask=False,
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype='float32',
    )
    
    # 3. Perform pure coordinate remapping on the slope map itself
    print("\nRemapping slope map views using self.maps_x and self.maps_y (WITHOUT flat-field/bad-pixel corrections)...")
    slope_views = _remap_views(
        slope_map,
        preprocessor.maps_x,
        preprocessor.maps_y,
        preprocessor.crop_h,
        preprocessor.crop_w
    )
    
    # 4. Normalize slope views for beautiful visual dynamic range
    valid_samples = slope_views[np.isfinite(slope_views) & (slope_views > 0)]
    scale_factor = float(np.percentile(valid_samples, preprocess_cfg['white_percentile']))
    normalized_views = np.clip(slope_views / (scale_factor + 1e-6), 0.0, 1.0).astype(np.float32)
    
    # 5. Output results directly to the preview directory
    output_dir = REPO_ROOT / "debug" / "preview_preprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the lossless remapped 81-view slope map TIF
    slope_tif_path = output_dir / "slope_map_remapped.tif"
    tif.imwrite(str(slope_tif_path), normalized_views)
    print(f"  - Saved remapped slope map TIF (shape {normalized_views.shape}) to: {slope_tif_path}")
    
    # Save central view (view 40 for Nnum=9) BGR visual PNG
    center_idx_in_stack = viewidxs.index(40)
    slope_center = normalized_views[center_idx_in_stack]
    slope_png_path = output_dir / "slope_map_remapped_center_view.png"
    cv2.imwrite(str(slope_png_path), make_bgr_view(slope_center))
    print(f"  - Saved remapped slope map BGR center view PNG to: {slope_png_path}")
    
    print("\nSUCCESS: Pure slope map remapping preview completed beautifully!")


if __name__ == "__main__":
    main()
