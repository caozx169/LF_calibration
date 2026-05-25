from __future__ import annotations

from pathlib import Path
import numpy as np
import tifffile as tiff
import cv2

def main():
    print("Analyzing raw slope map peaks near center...")
    slope_path = Path("D:/BBNC/Dataset/20251222/raw_calib_assets/slope_map.tif")
    if not slope_path.exists():
        print(f"Slope map not found at {slope_path}")
        return
        
    img = tiff.imread(slope_path).astype(np.float32)
    h, w = img.shape
    print(f"Loaded slope map of shape: {img.shape}")
    
    # Let's crop a window of 200x200 around the center [3500, 4672]
    cy, cx = 3500, 4672
    crop = img[cy-100:cy+100, cx-100:cx+100]
    
    # Save the crop to a png for visualization
    vmin, vmax = np.percentile(crop, [1, 99])
    crop_norm = np.clip((crop - vmin) / (vmax - vmin + 1e-8) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite("debug/slope_map_crop.png", crop_norm)
    print("Saved debug/slope_map_crop.png")
    
    # Find local maxima in the crop
    # A local maximum is a pixel that is larger than its 8 neighbors
    local_max = crop == cv2.dilate(crop, np.ones((9, 9), np.uint8))
    # Filter by threshold
    threshold = 0.5 * crop.max()
    peak_mask = local_max & (crop > threshold)
    ys, xs = np.where(peak_mask)
    print(f"Found {len(ys)} local maxima in the 200x200 center crop")
    
    # Sort them by y then x
    peaks_all = sorted(zip(ys, xs), key=lambda p: (p[0], p[1]))
    peaks = [p for p in peaks_all if 5 <= p[0] < 195 and 5 <= p[1] < 195]
    
    # Let's refine these peaks using two methods:
    # 1. Centroid (COM) in a 5x5 window
    # 2. 2D Paraboloid Fit in a 7x7 window
    
    print("\nRefined Peak Coordinates near center (relative to crop origin [cy-100, cx-100]):")
    for i, (ry, rx) in enumerate(peaks):
        if i >= 20:
            break
            
        # 1. Centroid
        win_size = 5
        half = win_size // 2
        patch = crop[ry-half:ry+half+1, rx-half:rx+half+1]
        yy, xx = np.mgrid[-half:half+1, -half:half+1]
        # Shift intensities to be non-negative
        p_min = patch.min()
        p_shifted = patch - p_min
        sum_p = p_shifted.sum()
        if sum_p > 0:
            com_y = ry + (p_shifted * yy).sum() / sum_p
            com_x = rx + (p_shifted * xx).sum() / sum_p
        else:
            com_y, com_x = ry, rx
            
        # 2. Paraboloid Fit (from mla_calibration.py)
        refine_radius = 3
        patch_7 = crop[ry-refine_radius:ry+refine_radius+1, rx-refine_radius:rx+refine_radius+1]
        y_grid, x_grid = np.mgrid[-refine_radius:refine_radius+1, -refine_radius:refine_radius+1]
        x_flat = x_grid.flatten()
        y_flat = y_grid.flatten()
        A = np.column_stack([x_flat**2, y_flat**2, x_flat*y_flat, x_flat, y_flat, np.ones_like(x_flat)])
        A_pinv = np.linalg.pinv(A)
        z = patch_7.flatten()
        coeffs = A_pinv @ z
        a, b, c, d, e = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]
        denom = 4 * a * b - c**2
        if denom != 0:
            para_y = ry + (c * d - 2 * a * e) / denom
            para_x = rx + (c * e - 2 * b * d) / denom
        else:
            para_y, para_x = ry, rx
            
        print(f"Peak {i}: Coarse=[{ry}, {rx}], COM=[{com_y:.4f}, {com_x:.4f}], Para=[{para_y:.4f}, {para_x:.4f}]")

if __name__ == "__main__":
    main()
