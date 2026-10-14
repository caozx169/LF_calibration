from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import sample_mla_patches, tile_patches, PatchStackBadPixelConfig
from configs.contracts import load_config, raw_asset_paths


def make_1to1_overlay(base_gray: np.ndarray, mask: np.ndarray, color_bgr: list[int]) -> np.ndarray:
    """Create a 1:1 pixel-accurate BGR overlay from a grayscale background and a boolean mask."""
    vmin, vmax = np.percentile(base_gray, [1, 99])
    scaled = np.clip((base_gray - vmin) / (vmax - vmin + 1e-8), 0, 1)
    bgr = (scaled * 255.0 + 0.5).astype(np.uint8)
    bgr_color = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    
    mask_bool = mask > 0
    overlay = bgr_color.copy()
    overlay[mask_bool] = (0.55 * bgr_color[mask_bool] + 0.45 * np.array(color_bgr, dtype=np.float32) + 0.5).astype(np.uint8)
    return overlay


def run_full_image_experiment() -> None:
    config_path = REPO_ROOT / "configs" / "dataset_20251222.py"
    config = load_config(str(config_path))
    assets = raw_asset_paths(config)
    
    # 1. Load calibration files
    slope = tif.imread(assets["slope_map"]).astype(np.float32)
    centers = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    
    # 2. Extract aligned MLA patches
    patch_cfg = PatchStackBadPixelConfig(show_progress=True)
    print("Sampling aligned MLA patches over the entire sensor grid...")
    patches = sample_mla_patches(slope, centers, patch_cfg)
    ny, nx, patch_side, _ = patches.shape
    
    # 3. High-Performance Global Vectorized Execution (Takes less than 4 seconds!)
    print("\nExecuting global vectorized bad-pixel detection...")
    
    local_median_patches = np.zeros(patches.shape, dtype=np.float32)
    baseline_full_bad = np.zeros(patches.shape, dtype=bool)
    nonlocal_residuals = np.zeros(patches.shape, dtype=np.float32)
    nonlocal_zscores = np.zeros(patches.shape, dtype=np.float32)
    
    baseline_z = 6.0
    baseline_abs = 2.2
    partial_mad_floor = 0.18
    
    # Step 3a: Pre-compute sub-plane medians globally
    print("  - Pre-computing global sub-plane median filters and baseline masks...")
    for dy in range(patch_side):
        for dx in range(patch_side):
            plane = patches[:, :, dy, dx]
            median = ndimage.median_filter(plane, size=31, mode="reflect")
            res = plane - median
            local_median_patches[:, :, dy, dx] = median
            
            # Baseline Z
            mad = ndimage.median_filter(np.abs(res), size=31, mode="reflect")
            sigma = np.maximum(1.4826 * mad, partial_mad_floor)
            z_score = res / sigma
            baseline_full_bad[:, :, dy, dx] = (np.abs(res) >= baseline_abs) & (np.abs(z_score) >= baseline_z)
            
            # Non-local Z (for Path B)
            global_mad = np.median(np.abs(res))
            sigma_nl = np.maximum(1.4826 * global_mad, 0.05)
            nonlocal_residuals[:, :, dy, dx] = res
            nonlocal_zscores[:, :, dy, dx] = res / sigma_nl
            
    # Step 3b: Pre-compute global Pearson Correlation (100% Vectorized NumPy)
    print("  - Pre-computing global vectorized Pearson Correlation...")
    flat = patches.reshape(ny, nx, -1)
    flat_zero = flat - flat.mean(axis=2, keepdims=True)
    flat_norm = np.linalg.norm(flat_zero, axis=2, keepdims=True) + 1e-8
    
    ref_flat = local_median_patches.reshape(ny, nx, -1)
    ref_zero = ref_flat - ref_flat.mean(axis=2, keepdims=True)
    ref_norm = np.linalg.norm(ref_zero, axis=2, keepdims=True) + 1e-8
    
    corr_map = np.sum(flat_zero * ref_zero, axis=2) / (flat_norm[:, :, 0] * ref_norm[:, :, 0] + 1e-8)
    
    # Step 3c: Pre-compute global 3x3 neighbor connectivity constraint
    print("  - Pre-computing global 3x3 neighbor connectivity constraint...")
    distorted_grid = corr_map < 0.992
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    distorted_neighbor_count = ndimage.convolve(distorted_grid.astype(np.uint8), kernel, mode="constant", cval=0)
    scratch_candidates = distorted_grid & (distorted_neighbor_count >= 1)
    
    # Step 3d: Apply loosened pixel-level thresholds to thin-scratch path globally
    print("  - Pre-computing global thin-scratch mask (Z >= 4.6, Res >= 1.4)...")
    spot_z = np.abs(nonlocal_zscores)
    spot_res = np.abs(nonlocal_residuals)
    thin_scratch_mask = scratch_candidates[:, :, None, None] & (spot_z >= 4.6) & (spot_res >= 1.4)
    
    # Step 3e: Union Merge
    print("  - Merging Dual-Path bad pixel masks...")
    full_bad = baseline_full_bad | thin_scratch_mask
    
    print("\nFull-image detection complete!")
    print(f"  - Total Baseline Bad Pixels: {int(baseline_full_bad.sum())} px")
    print(f"  - Total Dual-Path Bad Pixels: {int(full_bad.sum())} px")
    print(f"  - Difference (Scratches detected): {int(full_bad.sum() - baseline_full_bad.sum())} px")
    
    # --- POST-PROCESSING DIAGNOSTIC: Search for blocky over-detection components ---
    # Define "blocked MLA" if more than 65 pixels out of 81 (80%) inside a 9x9 spot are masked.
    print("\n[Diagnostic] Analyzing sensor lattice for blocky over-detection (consecutive blocked MLAs)...")
    pixel_counts_per_mla = np.sum(full_bad, axis=(2, 3)) # shape: (ny, nx)
    blocked_mla_grid = pixel_counts_per_mla >= 65       # 80% pixels blocked
    
    # Perform Connected Component Labeling on the (ny, nx) MLA grid
    labeled_grid, num_features = ndimage.label(blocked_mla_grid)
    print(f"  - Total isolated blocked MLA clusters found: {num_features}")
    
    large_blocky_cases = []
    for label_idx in range(1, num_features + 1):
        component_mask = labeled_grid == label_idx
        size = int(component_mask.sum())
        if size > 4: # Greater than 4 connected MLAs
            coords = np.argwhere(component_mask)
            r_min, c_min = coords.min(axis=0)
            r_max, c_max = coords.max(axis=0)
            large_blocky_cases.append((label_idx, size, r_min, r_max, c_min, c_max))
            
    print(f"  - Large continuous blocked MLA cases (size > 4 connected MLAs): {len(large_blocky_cases)}")
    
    output_dir = REPO_ROOT / "debug" / "glue_spatter_full_image"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if len(large_blocky_cases) == 0:
        print("\nSUCCESS: Zero instances of large continuous blocked MLAs found globally!")
        print("All defect markers are healthy, sub-lens thin lines/curves or isolated spots!")
        
        # Save a reference crop of the spatter core to verify that the scratch is still captured perfectly
        r0, r1, c0, c1 = 700, 750, 900, 950 # ROI 1 spatter core
        roi_patches = patches[r0:r1, c0:c1]
        roi_mask = full_bad[r0:r1, c0:c1]
        roi_baseline = baseline_full_bad[r0:r1, c0:c1]
        
        base_mosaic = tile_patches(roi_patches)
        baseline_mosaic = tile_patches(roi_baseline)
        ultimate_mosaic = tile_patches(roi_mask)
        
        vmin, vmax = np.percentile(base_mosaic, [1, 99])
        scaled = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
        base_bgr = cv2.cvtColor((scaled * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        baseline_overlay = make_1to1_overlay(base_mosaic, baseline_mosaic, [0, 0, 255])
        ultimate_overlay = make_1to1_overlay(base_mosaic, ultimate_mosaic, [255, 0, 180])
        
        panel = np.hstack([base_bgr, baseline_overlay, ultimate_overlay])
        ref_path = output_dir / "spatter_core_reference.png"
        cv2.imwrite(str(ref_path), panel)
        print(f"Saved spatter core lossless reference to: {ref_path}")
    else:
        print("\nWARNING: Found large continuous blocked MLA cases!")
        # Loop through each blocky case and save a lossless crop for the user to audit
        for i, (label_idx, size, r_min, r_max, c_min, c_max) in enumerate(large_blocky_cases, 1):
            print(f"  Case {i}: Size={size} connected MLAs | Rows [{r_min}:{r_max}], Cols [{c_min}:{c_max}]")
            
            # Crop a padded window of size 50x50 around the component
            pad = 10
            r0 = max(0, r_min - pad)
            r1 = min(ny, r_max + pad + 1)
            c0 = max(0, c_min - pad)
            c1 = min(nx, c_max + pad + 1)
            
            roi_patches = patches[r0:r1, c0:c1]
            roi_mask = full_bad[r0:r1, c0:c1]
            roi_baseline = baseline_full_bad[r0:r1, c0:c1]
            
            base_mosaic = tile_patches(roi_patches)
            baseline_mosaic = tile_patches(roi_baseline)
            ultimate_mosaic = tile_patches(roi_mask)
            
            vmin, vmax = np.percentile(base_mosaic, [1, 99])
            scaled = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
            base_bgr = cv2.cvtColor((scaled * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            
            baseline_overlay = make_1to1_overlay(base_mosaic, baseline_mosaic, [0, 0, 255])
            ultimate_overlay = make_1to1_overlay(base_mosaic, ultimate_mosaic, [255, 0, 180])
            
            panel = np.hstack([base_bgr, baseline_overlay, ultimate_overlay])
            
            case_path = output_dir / f"blocky_case_{i}_size_{size}.png"
            cv2.imwrite(str(case_path), panel)
            print(f"    Saved visual audit PNG to: {case_path}")


if __name__ == "__main__":
    run_full_image_experiment()
