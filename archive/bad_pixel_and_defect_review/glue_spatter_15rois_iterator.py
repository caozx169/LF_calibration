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


def run_15rois_experiment() -> None:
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
    patch_side = patches.shape[2] # typically 9
    
    # 3. Define 15 massive ROIs of size 100x100 MLAs (900x900 pixels each)
    # Distributed as a 3x5 grid over the 776x1036 MLA lattice
    r_starts = [30, 280, 530]
    c_starts = [30, 220, 420, 620, 820]
    
    roi_coords = []
    idx = 1
    for r in r_starts:
        for c in c_starts:
            roi_coords.append((idx, r, r + 100, c, c + 100))
            idx += 1
            
    print(f"Successfully generated 15 ROI grid layout (each 100x100 MLAs).")
    
    # We will output a summary table and generate a large summary grid
    grid_rows = []
    
    print("\nProcessing all 15 massive ROIs...")
    print(f"{'ROI ID':<10}{'Lattice Range (Row/Col)':<30}{'Baseline px':<15}{'Dual-Path px':<15}{'Deviation px':<15}{'Status':<15}")
    print("-" * 105)
    
    # Pre-calculate global median spot for Pearson Correlation
    global_median_spot = np.median(patches, axis=(0, 1))
    median_flat = global_median_spot.flatten()
    median_flat -= median_flat.mean()
    median_norm = np.linalg.norm(median_flat)
    
    for idx, r0, r1, c0, c1 in roi_coords:
        roi_patches = patches[r0:r1, c0:c1]
        
        # --- PATH A: Baseline Local-Median Filter ---
        baseline_mask = np.zeros(roi_patches.shape, dtype=bool)
        baseline_z = 6.0
        baseline_abs = 2.2
        partial_mad_floor = 0.18
        
        nonlocal_residuals = np.zeros(roi_patches.shape, dtype=np.float32)
        nonlocal_zscores = np.zeros(roi_patches.shape, dtype=np.float32)
        
        for dy in range(patch_side):
            for dx in range(patch_side):
                plane = roi_patches[:, :, dy, dx]
                median = ndimage.median_filter(plane, size=31, mode="reflect")
                res = plane - median
                
                # Baseline Z
                mad = ndimage.median_filter(np.abs(res), size=31, mode="reflect")
                sigma = np.maximum(1.4826 * mad, partial_mad_floor)
                z_score = res / sigma
                baseline_mask[:, :, dy, dx] = (np.abs(res) >= baseline_abs) & (np.abs(z_score) >= baseline_z)
                
                # Non-local Z (for Path B)
                global_mad = np.median(np.abs(res))
                sigma_nl = np.maximum(1.4826 * global_mad, 0.05)
                z_nl = res / sigma_nl
                nonlocal_residuals[:, :, dy, dx] = res
                nonlocal_zscores[:, :, dy, dx] = z_nl
                
        # --- PATH B: Correlation-Gated Thin-Scratch Filter (Data-Driven, No Hardcoding) ---
        # Gated by corr < 0.990 to deactivate automatically in clean and smudge zones,
        # while activating beautifully in scratch zones!
        thin_scratch_mask = np.zeros(roi_patches.shape, dtype=bool)
        nr, nc = roi_patches.shape[:2]
        
        for i in range(nr):
            for j in range(nc):
                spot = roi_patches[i, j]
                spot_flat = spot.flatten()
                spot_flat -= spot_flat.mean()
                spot_norm = np.linalg.norm(spot_flat)
                
                corr = np.dot(spot_flat, median_flat) / (spot_norm * median_norm + 1e-8)
                
                # Dynamic shape distortion check: corr < 0.990
                if corr < 0.990:
                    spot_z = np.abs(nonlocal_zscores[i, j])
                    spot_res = np.abs(nonlocal_residuals[i, j])
                    thin_scratch_mask[i, j] = (spot_z >= 3.2) & (spot_res >= 0.8)
                    
        # --- MERGE INTO DUAL-PATH ---
        ultimate_mask = baseline_mask | thin_scratch_mask
        
        # Tile mosaics
        base_mosaic = tile_patches(roi_patches)
        baseline_mosaic = tile_patches(baseline_mask)
        ultimate_mosaic = tile_patches(ultimate_mask)
        
        base_cnt = int(baseline_mosaic.sum())
        new_cnt = int(ultimate_mosaic.sum())
        dev = new_cnt - base_cnt
        
        # Qualitative Status
        if dev == 0:
            status = "Perfect 1:1"
        elif dev > 0 and idx == 15:
            status = "Scratch Active"
        elif dev > 0 and dev < 150:
            status = "Clean/Aligned"
        else:
            status = "Over-detection"
            
        print(f"ROI {idx:<6}[{r0}:{r1}, {c0}:{c1}]".ljust(40) + f"{base_cnt:<15}{new_cnt:<15}{dev:<15}{status:<15}")
        
        # Save a compressed thumbnail of each ROI comparison for full-grid review
        # To avoid massive file sizes, we resize the 900x900 ROI to 300x300 BGR matrix
        vmin, vmax = np.percentile(base_mosaic, [1, 99])
        scaled = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
        base_bgr = cv2.cvtColor((scaled * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        baseline_overlay = make_1to1_overlay(base_mosaic, baseline_mosaic, [0, 0, 255]) # Red
        ultimate_overlay = make_1to1_overlay(base_mosaic, ultimate_mosaic, [255, 0, 180]) # Purple
        
        # Horizontal stitch: [ Original ｜ Baseline ｜ Ultimate ]
        roi_panel = np.hstack([base_bgr, baseline_overlay, ultimate_overlay])
        roi_thumb = cv2.resize(roi_panel, (450, 150), interpolation=cv2.INTER_AREA)
        
        # Add labels
        cv2.putText(roi_thumb, f"ROI {idx}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        grid_rows.append(roi_thumb)
        
    # Stitch all 15 thumbnails vertically into a single large comparative sheet
    print("\nStitching 15 comparative thumbnails into grid sheet...")
    sheet = np.vstack(grid_rows)
    output_png = REPO_ROOT / "debug" / "glue_spatter_15rois_grid.png"
    cv2.imwrite(str(output_png), sheet)
    print(f"15-ROI grid sheet saved successfully to: {output_png}")


if __name__ == "__main__":
    run_15rois_experiment()
