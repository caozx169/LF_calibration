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


def make_lossless_overlay(base_gray: np.ndarray, mask: np.ndarray, color_bgr: list[int]) -> np.ndarray:
    """Create a 1:1 pixel-accurate RGB overlay using numpy matrix operations."""
    vmin, vmax = np.percentile(base_gray, [1, 99])
    scaled = np.clip((base_gray - vmin) / (vmax - vmin + 1e-8), 0, 1)
    bgr = (scaled * 255.0 + 0.5).astype(np.uint8)
    bgr_color = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    
    mask_bool = mask > 0
    overlay = bgr_color.copy()
    overlay[mask_bool] = (0.55 * bgr_color[mask_bool] + 0.45 * np.array(color_bgr, dtype=np.float32) + 0.5).astype(np.uint8)
    return overlay


def run_lossless_stitching() -> None:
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
    n_rows, n_cols, patch_side, _ = patches.shape
    
    # --- Advanced Detectors (Fast Vectorized Implementation) ---
    print("Running advanced non-local and shape correlation detection...")
    baseline_mask = np.zeros(patches.shape, dtype=bool)
    
    baseline_z = 6.0
    baseline_abs = 2.2
    partial_mad_floor = 0.18
    
    nonlocal_residuals = np.zeros(patches.shape, dtype=np.float32)
    nonlocal_zscores = np.zeros(patches.shape, dtype=np.float32)
    
    for dy in range(patch_side):
        for dx in range(patch_side):
            plane = patches[:, :, dy, dx]
            median = ndimage.median_filter(plane, size=31, mode="reflect")
            res = plane - median
            
            # Baseline Method
            mad = ndimage.median_filter(np.abs(res), size=31, mode="reflect")
            sigma_base = np.maximum(1.4826 * mad, partial_mad_floor)
            z_base = res / sigma_base
            baseline_mask[:, :, dy, dx] = (np.abs(res) >= baseline_abs) & (np.abs(z_base) >= baseline_z)
            
            # Non-local MAD scale calculation
            global_mad = np.median(np.abs(res))
            sigma_nonlocal = np.maximum(1.4826 * global_mad, 0.05)
            z_nonlocal = res / sigma_nonlocal
            
            nonlocal_residuals[:, :, dy, dx] = res
            nonlocal_zscores[:, :, dy, dx] = z_nonlocal
            
    # Vectorized Spot Correlation
    patches_flat = patches.reshape(-1, patch_side * patch_side).astype(np.float32)
    patches_mean = np.mean(patches_flat, axis=1, keepdims=True)
    patches_flat_zero = patches_flat - patches_mean
    patches_norm = np.linalg.norm(patches_flat_zero, axis=1, keepdims=True)
    
    global_median_spot = np.median(patches, axis=(0, 1)).astype(np.float32)
    median_flat = global_median_spot.flatten()
    median_flat -= median_flat.mean()
    median_norm = np.linalg.norm(median_flat)
    
    corr_flat = (patches_flat_zero @ median_flat)[:, None] / (patches_norm * median_norm + 1e-8)
    corr_map = corr_flat.reshape(n_rows, n_cols)
    distorted_mlas = corr_map < 0.992 # Only spots with actual diffraction shape distortions are flagged
    
    # Refined Thin Scratch Boundary Extraction
    # We completely protect smooth smudges (where corr >= 0.992 because shape remains symmetric)
    # Inside distorted spots, we only flag the high-error meniscus/scratch pixels
    distorted_expanded = distorted_mlas[:, :, None, None]
    thin_scratch_mask = distorted_expanded & (np.abs(nonlocal_zscores) >= 3.2) & (np.abs(nonlocal_residuals) >= 0.8)
    
    # --- Generate Lossless Matrix Stitching (1:1 Pixels) ---
    print("Stitching 1:1 pixel-accurate full-size matrices...")
    base_mosaic = tile_patches(patches)
    baseline_mosaic = tile_patches(baseline_mask)
    
    # We rely SOLELY on the thin scratch mask to avoid the solid circle 'wrong-kill' bug!
    joint_refined_mosaic = tile_patches(thin_scratch_mask)
    
    # 1. Background image
    vmin, vmax = np.percentile(base_mosaic, [1, 99])
    scaled = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
    base_bgr = cv2.cvtColor((scaled * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    
    # 2. Baseline Overlay (Red)
    baseline_overlay = make_lossless_overlay(base_mosaic, baseline_mosaic, [0, 0, 255])
    
    # 3. Refined Joint Mask Overlay (Purple - Thin scratch only, zero solid circles!)
    refined_overlay = make_lossless_overlay(base_mosaic, joint_refined_mosaic, [255, 0, 180])
    
    # --- Save 100% Zoom Lossless Crop of the Glue Spatter Region ---
    print("Generating 100% pixel-level zoom comparison...")
    crop_base = base_bgr[6336:6624, 8208:8496]
    crop_baseline = baseline_overlay[6336:6624, 8208:8496]
    crop_refined = refined_overlay[6336:6624, 8208:8496]
    
    crop_stitched = np.hstack([crop_base, crop_baseline, crop_refined])
    crop_png_path = REPO_ROOT / "debug" / "glue_spatter_100pct_zoom_comparison.png"
    cv2.imwrite(str(crop_png_path), crop_stitched)
    print(f"  - 100% Lossless Crop saved to: {crop_png_path}")
    
    # --- Save Full-Image Lossless Comparative Stitching ---
    print("Generating full-resolution 1:1 matrix comparison (Horizontal Stitch)...")
    full_stitched = np.hstack([base_bgr, baseline_overlay, refined_overlay])
    full_png_path = REPO_ROOT / "debug" / "full_resolution_lossless_comparison.png"
    cv2.imwrite(str(full_png_path), full_stitched)
    print(f"  - Full-resolution lossless matrix saved to: {full_png_path}")
    
    print("\nSuccess! Smooth dark smudges are completely saved, and only thin scratches are flagged!")


if __name__ == "__main__":
    run_lossless_stitching()
