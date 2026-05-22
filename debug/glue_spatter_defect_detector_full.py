from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif
from scipy import ndimage
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import sample_mla_patches, tile_patches, PatchStackBadPixelConfig
from project_contracts import load_config, raw_asset_paths


def build_full_comparison_plots(
    base_mosaic: np.ndarray,
    baseline_mask: np.ndarray,
    refined_mask: np.ndarray,
    output_path: Path,
) -> None:
    """Generate a highly visual full-image comparison plot."""
    print("Generating full-image comparison plots...")
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    
    # Normalize background
    vmin, vmax = np.percentile(base_mosaic, [1, 99])
    bg_gray = np.clip((base_mosaic - vmin) / (vmax - vmin + 1e-8), 0, 1)
    
    # 1. Background Aligned Intensity Mosaic
    axes[0].imshow(bg_gray, cmap='gray')
    axes[0].set_title("Full-Image Aligned Patch Background", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Helper to overlay masks
    def overlay(base: np.ndarray, mask: np.ndarray, color: list[float]) -> np.ndarray:
        rgb = cv2.cvtColor((base * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        mask_bool = mask > 0
        rgb[mask_bool] = 0.65 * rgb[mask_bool] + 0.35 * np.array(color)
        return rgb

    # 2. Baseline Overlay (Red)
    axes[1].imshow(overlay(bg_gray, baseline_mask, [1.0, 0.0, 0.0]))
    axes[1].set_title(f"Baseline Mask (Total: {int(baseline_mask.sum())} px)", fontsize=14)
    axes[1].axis('off')
    
    # 3. Advanced Refined Overlay (Purple - Thin scratch only, no solid circles!)
    axes[2].imshow(overlay(bg_gray, refined_mask, [0.8, 0.0, 1.0]))
    axes[2].set_title(f"Advanced Joint Mask (Total: {int(refined_mask.sum())} px)", fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def run_full_experiment() -> None:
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
    
    # --- STEP 1: Fully Vectorized Non-Local Robust MAD Scale residual calculation ---
    print("Computing fully vectorized Non-Local Robust MAD residual planes...")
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
            
    # --- STEP 2: Fully Vectorized Pearson Spot Shape Correlation Anomaly ---
    print("Computing fully vectorized Pearson Spot Correlation Anomalies...")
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
    
    # Flag distorted micro-lenses
    distorted_mlas = corr_map < 0.992
    print(f"Detected {int(distorted_mlas.sum())} / {n_rows * n_cols} distorted microlenses globally.")
    
    # --- STEP 3: Refined Thin Scratch Boundary Extraction (Full-Image) ---
    print("Applying pixel-level 'thin scratch' boundary extraction on distorted spots...")
    distorted_expanded = distorted_mlas[:, :, None, None]
    
    # We rely SOLELY on the thin scratch mask to avoid solid circle wrong-kills
    thin_scratch_mask = distorted_expanded & (np.abs(nonlocal_zscores) >= 3.2) & (np.abs(nonlocal_residuals) >= 0.8)
    
    # --- STEP 4: Tile Masks and background for visualization ---
    print("Tiling results for visualization...")
    base_mosaic = tile_patches(patches)
    baseline_mosaic = tile_patches(baseline_mask)
    joint_refined_mosaic = tile_patches(thin_scratch_mask)
    
    output_png = REPO_ROOT / "debug" / "glue_spatter_detection_compare_full.png"
    build_full_comparison_plots(
        base_mosaic,
        baseline_mosaic,
        joint_refined_mosaic,
        output_png,
    )
    
    print("\n================ FULL-IMAGE DETECTION STATISTICS ================")
    print(f"Total MLA cells processed: {n_rows} x {n_cols} = {n_rows * n_cols} spots")
    print(f"  - Baseline Method detected: {int(baseline_mosaic.sum())} bad pixels")
    print(f"  - Refined Thin Scratch Method detected: {int(joint_refined_mosaic.sum())} bad pixels")
    print(f"  - Global Sensitivity Boost: {joint_refined_mosaic.sum() / max(baseline_mosaic.sum(), 1):.2f}x")
    print("=================================================================")
    print(f"\nSuccess! Full-image comparison saved to: {output_png}")


if __name__ == "__main__":
    run_full_experiment()
