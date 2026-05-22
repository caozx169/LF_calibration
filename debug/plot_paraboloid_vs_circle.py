from __future__ import annotations
import cv2
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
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
    
    if abs(xp) > r + 1.5 or abs(yp) > r + 1.5:
        return 0.0, 0.0, False
        
    return yp, xp, True

def main():
    slope_map_path = r"E:\rawdata\20251203\slope_map.tif"
    centers_path = r"E:\rawdata\20251203\mla_centers_ideal.npy"
    
    print(f"Loading slope map: {slope_map_path}")
    image = tiff.imread(slope_map_path).astype(np.float32)
    centers = np.load(centers_path)
    
    H, W = image.shape
    pad = 15
    valid_mask = ~np.isnan(centers[:, :, 0])
    inside_mask = (centers[:, :, 0] > pad) & (centers[:, :, 0] < H - pad) & \
                  (centers[:, :, 1] > pad) & (centers[:, :, 1] < W - pad) & valid_mask
                  
    v_rows, v_cols = np.where(inside_mask)
    
    # Select the 5 regions
    center_y_target, center_x_target = H // 2, W // 2
    dists = (centers[v_rows, v_cols, 0] - center_y_target)**2 + (centers[v_rows, v_cols, 1] - center_x_target)**2
    idx_c = np.argmin(dists)
    pos_center = (v_rows[idx_c], v_cols[idx_c])
    
    idx_tl = np.argmin(centers[v_rows, v_cols, 0]**2 + centers[v_rows, v_cols, 1]**2)
    pos_tl = (v_rows[idx_tl], v_cols[idx_tl])
    
    idx_tr = np.argmin(centers[v_rows, v_cols, 0]**2 + (W - centers[v_rows, v_cols, 1])**2)
    pos_tr = (v_rows[idx_tr], v_cols[idx_tr])
    
    idx_bl = np.argmin((H - centers[v_rows, v_cols, 0])**2 + centers[v_rows, v_cols, 1]**2)
    pos_bl = (v_rows[idx_bl], v_cols[idx_bl])
    
    idx_br = np.argmin((H - centers[v_rows, v_cols, 0])**2 + (W - centers[v_rows, v_cols, 1])**2)
    pos_br = (v_rows[idx_br], v_cols[idx_br])
    
    test_regions = {
        "Center": pos_center,
        "Top-Left": pos_tl,
        "Top-Right": pos_tr,
        "Bottom-Left": pos_bl,
        "Bottom-Right": pos_br
    }
    
    # Setup matplotlib figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 9))
    plt.suptitle("MLA Microlens Center Calibration Method Comparison\nGradient Circle Fit (11x11) vs. 2D Paraboloid Peak Fit (7x7)", fontsize=16, fontweight='bold')
    
    for idx, (name, (r_idx, c_idx)) in enumerate(test_regions.items()):
        cy_ideal, cx_ideal = centers[r_idx, c_idx]
        ry, rx = int(round(cy_ideal)), int(round(cx_ideal))
        
        # 1. Circle Fit (11x11 patch)
        refine_radius = 5
        patch_circle = image[ry - refine_radius : ry + refine_radius + 1, rx - refine_radius : rx + refine_radius + 1]
        cx_c, cy_c, _, success_c = fit_circle_algebraic(patch_circle)
        y_circle = (ry - refine_radius) + cy_c if success_c else float('nan')
        x_circle = (rx - refine_radius) + cx_c if success_c else float('nan')
            
        # 2. Proposed Paraboloid Fit (7x7 patch, r=3)
        r_p = 3
        patch_para = image[ry - r_p : ry + r_p + 1, rx - r_p : rx + r_p + 1]
        yp_p, xp_p, success_p = fit_paraboloid_peak(patch_para, r_p)
        y_para = ry + yp_p if success_p else float('nan')
        x_para = rx + xp_p if success_p else float('nan')
        
        # -------------------------------------------------------------
        # Row 1: Grayscale crop with overlaid marker dots
        # -------------------------------------------------------------
        # We display a 13x13 region for visual context
        disp_r = 6
        crop_disp = image[ry - disp_r : ry + disp_r + 1, rx - disp_r : rx + disp_r + 1]
        
        ax_img = axes[0, idx]
        ax_img.imshow(crop_disp, cmap='viridis', origin='upper')
        ax_img.set_title(f"{name}", fontsize=12, fontweight='bold')
        
        # Map our global coordinates to local patch index [0, 12]
        # global_coord = local_coord + (ry - disp_r)  =>  local_coord = global_coord - ry + disp_r
        local_y_ideal = cy_ideal - ry + disp_r
        local_x_ideal = cx_ideal - rx + disp_r
        
        local_y_circle = y_circle - ry + disp_r if success_c else float('nan')
        local_x_circle = x_circle - rx + disp_r if success_c else float('nan')
        
        local_y_para = y_para - ry + disp_r if success_p else float('nan')
        local_x_para = x_para - rx + disp_r if success_p else float('nan')
        
        # Plot markers on the image
        if success_c:
            ax_img.plot(local_x_circle, local_y_circle, 'r+', markersize=10, markeredgewidth=2, label='Circle Fit')
        if success_p:
            ax_img.plot(local_x_para, local_y_para, 'gx', markersize=10, markeredgewidth=2, label='Paraboloid')
        ax_img.plot(local_x_ideal, local_y_ideal, 'bs', markersize=6, alpha=0.6, label='Ideal Grid')
        
        ax_img.set_xlim(-0.5, 2 * disp_r + 0.5)
        ax_img.set_ylim(2 * disp_r + 0.5, -0.5) # Invert y axis for image indexing
        ax_img.axis('on')
        if idx == 0:
            ax_img.legend(loc='lower left', fontsize=8)
            
        # -------------------------------------------------------------
        # Row 2: Horizontal 1D Profile across the peak
        # -------------------------------------------------------------
        ax_prof = axes[1, idx]
        
        # Get the row values at ry (the integer center y coordinate)
        profile_row = image[ry, rx - disp_r : rx + disp_r + 1]
        xs = np.arange(rx - disp_r, rx + disp_r + 1)
        
        ax_prof.plot(xs, profile_row, 'o-', color='navy', markersize=4, alpha=0.5, label='Data Row')
        
        # Draw vertical lines at detected centers
        if success_c:
            ax_prof.axvline(x_circle, color='red', linestyle='--', linewidth=1.5, label='Circle Center')
        if success_p:
            ax_prof.axvline(x_para, color='green', linestyle='-', linewidth=2, label='Paraboloid Peak')
        ax_prof.axvline(cx_ideal, color='blue', linestyle=':', linewidth=1.5, alpha=0.7, label='Ideal Center')
        
        ax_prof.set_xlabel("Pixel X Coordinate", fontsize=9)
        if idx == 0:
            ax_prof.set_ylabel("Slope Map Intensity", fontsize=10)
            ax_prof.legend(loc='upper right', fontsize=8)
            
        ax_prof.grid(True, linestyle=':', alpha=0.6)
        
        # Annotate differences
        if success_c and success_p:
            dx = x_para - x_circle
            ax_prof.text(0.05, 0.05, f"dx = {dx:+.3f} px", transform=ax_prof.transAxes, 
                         color='darkgreen', fontweight='bold', fontsize=10,
                         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.tight_layout()
    output_path = Path("d:/BBNC/LF_calibration_v2/debug/comparison_plots.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSuccessfully generated and saved comparison plots to: {output_path}")
    plt.close()

if __name__ == '__main__':
    main()
