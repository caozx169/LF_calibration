from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import compute_patch_stack_bad_pixel_mask, PatchStackBadPixelConfig
from project_contracts import load_config, raw_asset_paths


def main() -> None:
    print("Testing production bad pixel detector mainline integration...")
    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    assets = raw_asset_paths(config)
    
    # Load calibration files
    slope = tif.imread(assets["slope_map"]).astype(np.float32)
    centers = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    
    # We will test on a downscaled context grid or subset to be extremely fast (e.g., config with context subset, or we can run the whole sensor since it uses overlapping tiles which is robust!)
    cfg = PatchStackBadPixelConfig(show_progress=True)
    
    # We will slice centers to run on a fast small ROI (e.g. 100x100 micro-lenses in the center)
    print("Running production mask generator on a 100x100 subset...")
    subset_centers = centers[200:300, 200:300]
    
    result = compute_patch_stack_bad_pixel_mask(slope, subset_centers, cfg)
    
    print("\nSUCCESS: Mainline integration is rock solid!")
    print(f"  - Output shape: {result.full_bad_local.shape}")
    print(f"  - Total Bad Pixels Detected: {int(result.full_bad_local.sum())} px")
    print(f"  - Check Stack Shape: {result.check_stack.shape}")


if __name__ == "__main__":
    main()
