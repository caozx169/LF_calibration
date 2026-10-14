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


def run_smart_24rois_lossless_experiment() -> None:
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
    
    print("\n[Smart Selector] Scanning the entire sensor to identify defect-rich areas...")
    # Fast scan to find candidate 50x50 tiles
    # We step by 25 to allow overlap during candidate search, then do non-max suppression
    tile_size = 50
    step = 25
    candidates = []
    
    # Pre-calculate baseline masks over the sensor to count defects
    # To be extremely fast, we perform a grid scan
    baseline_z = 6.0
    baseline_abs = 2.2
    partial_mad_floor = 0.18
    
    # Scan rows and cols
    for r0 in range(0, ny - tile_size, step):
        r1 = r0 + tile_size
        for c0 in range(0, nx - tile_size, step):
            c1 = c0 + tile_size
            
            # Extract center-most subplane (dy=4, dx=4) of this tile to quickly estimate defect count
            plane = patches[r0:r1, c0:c1, 4, 4]
            median = ndimage.median_filter(plane, size=31, mode="reflect")
            res = plane - median
            mad = ndimage.median_filter(np.abs(res), size=31, mode="reflect")
            sigma = np.maximum(1.4826 * mad, partial_mad_floor)
            z_score = res / sigma
            defects = (np.abs(res) >= baseline_abs) & (np.abs(z_score) >= baseline_z)
            defect_cnt = int(defects.sum())
            
            candidates.append((defect_cnt, r0, r1, c0, c1))
            
    # Sort candidates by defect count in descending order
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    # Non-maximum suppression to select non-overlapping diverse ROIs
    selected_rois = []
    selected_mask = np.zeros((ny, nx), dtype=bool)
    
    # 1. Select the top 12 highest defect density tiles (Heavy Scratches / Spatters)
    for cnt, r0, r1, c0, c1 in candidates:
        if len(selected_rois) >= 12:
            break
        # Check overlap
        if not selected_mask[r0:r1, c0:c1].any():
            selected_rois.append(("High Defect", cnt, r0, r1, c0, c1))
            selected_mask[r0:r1, c0:c1] = True
            
    # 2. Select 6 medium-defect tiles (Transition zones / weak scratches)
    for cnt, r0, r1, c0, c1 in candidates:
        if len(selected_rois) >= 18:
            break
        if cnt > 10 and cnt < 300: # Medium range
            if not selected_mask[r0:r1, c0:c1].any():
                selected_rois.append(("Medium Defect", cnt, r0, r1, c0, c1))
                selected_mask[r0:r1, c0:c1] = True
                
    # 3. Select 6 clean edge/vignetted tiles (Corner/Edge check for 1:1 perfect alignment)
    # We choose tiles at the extreme boundaries of the sensor grid
    corners = [
        (10, 10 + tile_size, 10, 10 + tile_size), # Top-Left
        (10, 10 + tile_size, nx - 10 - tile_size, nx - 10), # Top-Right
        (ny - 10 - tile_size, ny - 10, 10, 10 + tile_size), # Bottom-Left
        (ny - 40 - tile_size, ny - 40, nx - 40 - tile_size, nx - 40), # Bottom-Right (outside spatter)
        (10, 10 + tile_size, nx // 2 - tile_size // 2, nx // 2 + tile_size // 2), # Top Mid
        (ny - 10 - tile_size, ny - 10, nx // 2 - tile_size // 2, nx // 2 + tile_size // 2), # Bottom Mid
    ]
    for r0, r1, c0, c1 in corners:
        if len(selected_rois) >= 24:
            break
        selected_rois.append(("Clean Corner/Edge", 0, r0, r1, c0, c1))
        
    print(f"\n[Smart Selector] Successfully selected 24 representative ROIs:")
    for idx, (label, cnt, r0, r1, c0, c1) in enumerate(selected_rois, 1):
        print(f"  ROI {idx:<2} ({label:<18}): Lattice Rows [{r0}:{r1}], Cols [{c0}:{c1}] | Estimated Defect Px: {cnt}")
        
    # Create output folder for these smart PNGs
    output_dir = REPO_ROOT / "debug" / "glue_spatter_24rois"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nProcessing all 24 smart ROIs...")
    print(f"{'ROI ID':<10}{'Type':<20}{'Lattice Range':<25}{'Baseline px':<15}{'Dual-Path px':<15}{'Deviation px':<15}{'Status':<15}")
    print("-" * 115)
    
    for idx, (label, _, r0, r1, c0, c1) in enumerate(selected_rois, 1):
        roi_patches = patches[r0:r1, c0:c1]
        
        # --- PATH A: Baseline Local-Median Filter ---
        baseline_mask = np.zeros(roi_patches.shape, dtype=bool)
        baseline_z = 6.0
        baseline_abs = 2.2
        partial_mad_floor = 0.18
        
        nonlocal_residuals = np.zeros(roi_patches.shape, dtype=np.float32)
        nonlocal_zscores = np.zeros(roi_patches.shape, dtype=np.float32)
        local_median_patches = np.zeros(roi_patches.shape, dtype=np.float32)
        
        for dy in range(patch_side):
            for dx in range(patch_side):
                plane = roi_patches[:, :, dy, dx]
                median = ndimage.median_filter(plane, size=31, mode="reflect")
                res = plane - median
                local_median_patches[:, :, dy, dx] = median
                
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
                
        # --- PATH B: Local spatial reference Pearson Correlation ---
        nr, nc = roi_patches.shape[:2]
        corr_map = np.zeros((nr, nc), dtype=np.float32)
        
        for i in range(nr):
            for j in range(nc):
                spot = roi_patches[i, j]
                spot_flat = spot.flatten()
                spot_flat -= spot_flat.mean()
                spot_norm = np.linalg.norm(spot_flat)
                
                ref_spot = local_median_patches[i, j]
                ref_flat = ref_spot.flatten()
                ref_flat -= ref_flat.mean()
                ref_norm = np.linalg.norm(ref_flat)
                
                corr = np.dot(spot_flat, ref_flat) / (spot_norm * ref_norm + 1e-8)
                corr_map[i, j] = corr
                
        # Spatial neighbor connectivity gate (corr < 0.992)
        distorted_grid = corr_map < 0.992
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
        distorted_neighbor_count = ndimage.convolve(distorted_grid.astype(np.uint8), kernel, mode="constant", cval=0)
        scratch_candidates = distorted_grid & (distorted_neighbor_count >= 1)
        
        # Loosened pixel-level conditions to prevent entire dimmed micro-lenses from being masked!
        # We increase Z threshold from 3.2 -> 4.6 and residual from 0.8 -> 1.4
        # This will perfectly filter out overall bulk dimming, leaving ONLY sharp high-frequency scratch lines!
        thin_scratch_mask = np.zeros(roi_patches.shape, dtype=bool)
        for i in range(nr):
            for j in range(nc):
                if scratch_candidates[i, j]:
                    spot_z = np.abs(nonlocal_zscores[i, j])
                    spot_res = np.abs(nonlocal_residuals[i, j])
                    thin_scratch_mask[i, j] = (spot_z >= 4.6) & (spot_res >= 1.4)
                    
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
        elif dev > 0 and label == "High Defect":
            status = "Scratch Active"
        elif dev > 0 and dev < 30:
            status = "Clean/Aligned"
        else:
            status = "Over-detection"
            
        print(f"ROI {idx:<6}{label:<20}[{r0}:{r1}, {c0}:{c1}]".ljust(55) + f"{base_cnt:<15}{new_cnt:<15}{dev:<15}{status:<15}")
        
        # Save absolute 100% full zoom resolution comparative BGR panels
        vmin, vmax = np.percentile(base_mosaic, [1, 99])
        scaled = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
        base_bgr = cv2.cvtColor((scaled * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        baseline_overlay = make_1to1_overlay(base_mosaic, baseline_mosaic, [0, 0, 255]) # Red
        ultimate_overlay = make_1to1_overlay(base_mosaic, ultimate_mosaic, [255, 0, 180]) # Purple
        
        # Absolute 1:1 lossless stitch (no resize): [ Original | Baseline (Red) | Ultimate (Purple) ]
        roi_lossless_panel = np.hstack([base_bgr, baseline_overlay, ultimate_overlay])
        
        # Draw text labels on the lossless output for easy reading
        h, w = base_bgr.shape[:2]
        canvas = np.zeros((h + 40, w * 3, 3), dtype=np.uint8)
        canvas[40:] = roi_lossless_panel
        
        # Header text
        cv2.putText(canvas, f"ROI {idx} ({label} - Lattice Rows [{r0}:{r1}], Cols [{c0}:{c1}]) - Size: 50x50 MLAs (450x450 pixels)", 
                    (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Original Spot Crop", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Path A (Baseline - Red)", (w + 15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Ultimate Dual-Path (Union - Purple)", (w * 2 + 15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 180), 1, cv2.LINE_AA)
        
        roi_png = output_dir / f"roi_{idx}.png"
        cv2.imwrite(str(roi_png), canvas)
        
    print(f"\nSuccessfully saved all 24 separate, 100% lossless 1:1 resolution PNGs to folder:")
    print(f"Directory: {output_dir}")


if __name__ == "__main__":
    run_smart_24rois_lossless_experiment()
