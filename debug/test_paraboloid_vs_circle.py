from __future__ import annotations
import cv2
import numpy as np
import tifffile as tiff
from pathlib import Path

# Copied from mla_calibration.py
def fit_circle_algebraic(patch: np.ndarray) -> tuple[float, float, float, bool]:
    h, w = patch.shape
    smooth = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0.8)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    max_g = grad_mag.max()
    if max_g < 1e-5:
        return 0, 0, 0, False

    mask = grad_mag > (max_g * 0.2)
    yy, xx = np.mgrid[:h, :w]
    ex = xx[mask].astype(np.float64)
    ey = yy[mask].astype(np.float64)
    ew = grad_mag[mask].astype(np.float64)
    if len(ex) < 5:
        return 0, 0, 0, False

    a = np.column_stack([2 * ex, 2 * ey, np.ones(len(ex))])
    b = ex ** 2 + ey ** 2
    w_sqrt = np.sqrt(ew)
    a *= w_sqrt[:, None]
    b *= w_sqrt

    try:
        res, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return 0, 0, 0, False

    cx, cy = res[0], res[1]
    r_sq = res[2] + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return 0, 0, 0, False
    return cx, cy, np.sqrt(r_sq), True

# Proposed: 2D Paraboloid Fit
def fit_paraboloid_peak(patch: np.ndarray, r: int) -> tuple[float, float, bool]:
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    x = xx.flatten()
    y = yy.flatten()
    z = patch.flatten()
    
    # Model: z = a*x^2 + b*y^2 + c*x*y + d*x + e*y + f
    A = np.column_stack([x**2, y**2, x*y, x, y, np.ones_like(x)])
    try:
        res, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
        
    a, b, c, d, e, f = res
    denom = 4 * a * b - c**2
    if abs(denom) < 1e-6:
        return 0.0, 0.0, False
    
    xp = (c * e - 2 * b * d) / denom
    yp = (c * d - 2 * a * e) / denom
    
    # If the peak is far outside the patch, it's likely an unstable fit
    if abs(xp) > r + 1.5 or abs(yp) > r + 1.5:
        return 0.0, 0.0, False
        
    return yp, xp, True

def main():
    slope_map_path = r"E:\rawdata\20251203\slope_map.tif"
    centers_path = r"E:\rawdata\20251203\mla_centers_ideal.npy"
    
    print(f"Loading slope map: {slope_map_path}")
    image = tiff.imread(slope_map_path).astype(np.float32)
    print(f"Loading ideal centers: {centers_path}")
    centers = np.load(centers_path)
    
    nr, nc = centers.shape[:2]
    print(f"MLA grid shape: {nr} rows, {nc} columns")
    
    # Find active regions
    valid_mask = ~np.isnan(centers[:, :, 0])
    valid_rows, valid_cols = np.where(valid_mask)
    
    # 5 test fields of view: Center, Top-Left, Top-Right, Bottom-Left, Bottom-Right
    # To avoid border clipping issues, we select coordinates slightly inside the boundary (padding of 15)
    pad = 15
    
    # Filter valid positions that are well within the image borders (e.g., y > 15, x > 15, y < H-15, x < W-15)
    H, W = image.shape
    inside_mask = (centers[:, :, 0] > pad) & (centers[:, :, 0] < H - pad) & \
                  (centers[:, :, 1] > pad) & (centers[:, :, 1] < W - pad) & valid_mask
                  
    v_rows, v_cols = np.where(inside_mask)
    
    # 1. Center
    center_y_target, center_x_target = H // 2, W // 2
    dists = (centers[v_rows, v_cols, 0] - center_y_target)**2 + (centers[v_rows, v_cols, 1] - center_x_target)**2
    idx_c = np.argmin(dists)
    pos_center = (v_rows[idx_c], v_cols[idx_c])
    
    # 2. Top-Left
    idx_tl = np.argmin(centers[v_rows, v_cols, 0]**2 + centers[v_rows, v_cols, 1]**2)
    pos_tl = (v_rows[idx_tl], v_cols[idx_tl])
    
    # 3. Top-Right
    idx_tr = np.argmin(centers[v_rows, v_cols, 0]**2 + (W - centers[v_rows, v_cols, 1])**2)
    pos_tr = (v_rows[idx_tr], v_cols[idx_tr])
    
    # 4. Bottom-Left
    idx_bl = np.argmin((H - centers[v_rows, v_cols, 0])**2 + centers[v_rows, v_cols, 1]**2)
    pos_bl = (v_rows[idx_bl], v_cols[idx_bl])
    
    # 5. Bottom-Right
    idx_br = np.argmin((H - centers[v_rows, v_cols, 0])**2 + (W - centers[v_rows, v_cols, 1])**2)
    pos_br = (v_rows[idx_br], v_cols[idx_br])
    
    test_regions = {
        "Center      ": pos_center,
        "Top-Left    ": pos_tl,
        "Top-Right   ": pos_tr,
        "Bottom-Left ": pos_bl,
        "Bottom-Right": pos_br
    }
    
    print("\n" + "="*85)
    print(f"{'Field of View':<15} | {'Ideal Grid (y, x)':<22} | {'Circle Fit (y, x)':<22} | {'Paraboloid (y, x)':<22}")
    print("-"*85)
    
    for name, (r_idx, c_idx) in test_regions.items():
        cy_ideal, cx_ideal = centers[r_idx, c_idx]
        ry, rx = int(round(cy_ideal)), int(round(cx_ideal))
        
        # 1. Circle Fit (11x11 patch)
        refine_radius = 5
        patch_circle = image[ry - refine_radius : ry + refine_radius + 1, rx - refine_radius : rx + refine_radius + 1]
        cx_c, cy_c, _, success_c = fit_circle_algebraic(patch_circle)
        if success_c:
            y_circle = (ry - refine_radius) + cy_c
            x_circle = (rx - refine_radius) + cx_c
            str_circle = f"({y_circle:.3f}, {x_circle:.3f})"
        else:
            y_circle, x_circle = float('nan'), float('nan')
            str_circle = "Failed"
            
        # 2. Proposed Paraboloid Fit (7x7 patch, r=3)
        r_p = 3
        patch_para = image[ry - r_p : ry + r_p + 1, rx - r_p : rx + r_p + 1]
        yp_p, xp_p, success_p = fit_paraboloid_peak(patch_para, r_p)
        if success_p:
            y_para = ry + yp_p
            x_para = rx + xp_p
            str_para = f"({y_para:.3f}, {x_para:.3f})"
        else:
            y_para, x_para = float('nan'), float('nan')
            str_para = "Failed"
            
        print(f"{name:<15} | ({cy_ideal:.3f}, {cx_ideal:.3f}) | {str_circle:<22} | {str_para:<22}")
        
        # Print differences if both succeeded
        if success_c and success_p:
            dy = y_para - y_circle
            dx = x_para - x_circle
            print(f"{' '*15} | Diff (Paraboloid - Circle): dy = {dy:+.4f} px, dx = {dx:+.4f} px")
            print(f"{' '*15} | Diff (Paraboloid - Ideal):  dy = {y_para - cy_ideal:+.4f} px, dx = {x_para - cx_ideal:+.4f} px")
            print(f"{' '*15} | Diff (Circle - Ideal):      dy = {y_circle - cy_ideal:+.4f} px, dx = {x_circle - cx_ideal:+.4f} px")
        print("-"*85)

if __name__ == '__main__':
    main()
