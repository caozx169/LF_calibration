from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def generate_subpixel_checkerboard(width: int, height: int, cx: float, cy: float) -> np.ndarray:
    """Generate a mathematically perfect, anti-aliased sub-pixel checkerboard corner
    by rendering at 16x oversampling and downsampling with area interpolation.
    """
    scale = 16
    sw, sh = width * scale, height * scale
    scx, scy = cx * scale, cy * scale
    
    # Meshgrid at high resolution
    yy, xx = np.meshgrid(np.arange(sh), np.arange(sw), indexing='ij')
    mask_x = xx >= scx
    mask_y = yy >= scy
    
    # XOR pattern to make checkerboard quadrants
    large_img = np.zeros((sh, sw), dtype=np.uint8)
    large_img[mask_x ^ mask_y] = 255
    
    # Downsample using AREA interpolation for perfect sub-pixel anti-aliasing
    img = cv2.resize(large_img, (width, height), interpolation=cv2.INTER_AREA)
    return img


def solve_line_intersection(p1: tuple[float, float], v1: tuple[float, float], 
                            p2: tuple[float, float], v2: tuple[float, float]) -> tuple[float, float]:
    x1, y1 = p1
    vx1, vy1 = v1
    x2, y2 = p2
    vx2, vy2 = v2
    A = np.array([[vy1, -vx1], [vy2, -vx2]], dtype=np.float64)
    B = np.array([vy1 * x1 - vx1 * y1, vy2 * x2 - vx2 * y2], dtype=np.float64)
    try:
        intersection = np.linalg.solve(A, B)
        return float(intersection[0]), float(intersection[1])
    except np.linalg.LinAlgError:
        return (x1 + x2) / 2, (y1 + y2) / 2


def run_scheme2_detector(img: np.ndarray, guess_x: float, guess_y: float, sigma: float) -> tuple[float, float]:
    """Scheme 2 Line-Intersection detector."""
    # Crop a local patch
    box_half = 50
    ix, iy = int(round(guess_x)), int(round(guess_y))
    patch = img[iy - box_half : iy + box_half, ix - box_half : ix + box_half].astype(np.float32)
    ph, pw = patch.shape
    
    local_rx = guess_x - (ix - box_half)
    local_ry = guess_y - (iy - box_half)
    
    # Compute Sobel gradients
    sobelx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx**2 + sobely**2)
    
    # Threshold for edge points
    mag_thresh = 0.20 * np.max(mag)
    edge_mask = mag > mag_thresh
    
    # Exclude rounded corner region
    yy, xx = np.meshgrid(np.arange(ph), np.arange(pw), indexing='ij')
    dist_to_corner = np.sqrt((xx - local_rx)**2 + (yy - local_ry)**2)
    
    # Exclude more pixels as blur increases to completely avoid rounded regions
    r_core = max(6.0, int(2.5 * sigma))
    keep_mask = edge_mask & (dist_to_corner > r_core) & (dist_to_corner < 40)
    
    y_indices, x_indices = np.where(keep_mask)
    if len(y_indices) < 15:
        # Fallback if too blurry
        return guess_x, guess_y
        
    angles = np.arctan2(sobely[y_indices, x_indices], sobelx[y_indices, x_indices])
    angles_mod = angles % np.pi
    
    median_angle = np.median(angles_mod)
    group1_mask = angles_mod < median_angle
    group2_mask = ~group1_mask
    
    pts1 = np.column_stack([x_indices[group1_mask], y_indices[group1_mask]]).astype(np.float32)
    pts2 = np.column_stack([x_indices[group2_mask], y_indices[group2_mask]]).astype(np.float32)
    
    if len(pts1) < 5 or len(pts2) < 5:
        return guess_x, guess_y
        
    line1_params = cv2.fitLine(pts1, distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
    line2_params = cv2.fitLine(pts2, distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
    
    vx1, vy1, x0_1, y0_1 = [float(val) for val in line1_params]
    vx2, vy2, x0_2, y0_2 = [float(val) for val in line2_params]
    
    local_cx, local_cy = solve_line_intersection((x0_1, y0_1), (vx1, vy1), (x0_2, y0_2), (vx2, vy2))
    return (ix - box_half) + local_cx, (iy - box_half) + local_cy


def main() -> None:
    print("==================================================")
    print("Defocus Blur Corner Detection Simulation Experiment")
    print("==================================================")
    
    # Set Ground-Truth Sub-pixel Coordinate
    gt_x, gt_y = 250.34, 250.68
    print(f"Ground-Truth Corner Coordinate: ({gt_x:.4f}, {gt_y:.4f})")
    
    width, height = 500, 500
    
    # Sigmas for Gaussian Blur simulating defocus
    sigmas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    opencv_errors = []
    scheme2_errors = []
    
    # We will save the visualizations for a highly blurred case (sigma = 5.0)
    vis_sigma = 5.0
    vis_patch = None
    vis_pts1, vis_pts2 = None, None
    vis_line1, vis_line2 = None, None
    vis_cx_scheme2, vis_cy_scheme2 = None, None
    vis_cx_opencv, vis_cy_opencv = None, None
    
    for sigma in sigmas:
        # 1. Generate perfect sub-pixel checkerboard
        img = generate_subpixel_checkerboard(width, height, gt_x, gt_y)
        
        # 2. Apply Gaussian Blur
        if sigma > 0:
            ksize = int(6 * sigma) | 1  # must be odd
            img_blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
        else:
            img_blurred = img.copy()
            
        # Initial rough guess (Harris level)
        guess_x, guess_y = 250.0, 250.0
        
        # 3. Method 1: OpenCV cornerSubPix
        guess_pts = np.array([[[guess_x, guess_y]]], dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.0001)
        # We increase winSize to handle larger blur robustly
        win_size = int(max(11, 3 * sigma))
        cv2.cornerSubPix(img_blurred, guess_pts, winSize=(win_size, win_size), zeroZone=(-1, -1), criteria=criteria)
        cv_x, cv_y = float(guess_pts[0][0][0]), float(guess_pts[0][0][1])
        cv_err = np.sqrt((cv_x - gt_x)**2 + (cv_y - gt_y)**2)
        opencv_errors.append(cv_err)
        
        # 4. Method 2: Scheme 2 Line Intersection
        s2_x, s2_y = run_scheme2_detector(img_blurred, guess_x, guess_y, sigma)
        s2_err = np.sqrt((s2_x - gt_x)**2 + (s2_y - gt_y)**2)
        scheme2_errors.append(s2_err)
        
        print(f"Sigma={sigma:.1f} | OpenCV Err: {cv_err:.4f} px | Scheme 2 Err: {s2_err:.4f} px")
        
        # Keep data for visualization at sigma = 5.0
        if sigma == vis_sigma:
            box_half = 50
            ix, iy = int(round(guess_x)), int(round(guess_y))
            vis_patch = img_blurred[iy - box_half : iy + box_half, ix - box_half : ix + box_half].copy()
            
            # Re-run local steps to get plotting points
            local_rx = guess_x - (ix - box_half)
            local_ry = guess_y - (iy - box_half)
            sobelx = cv2.Sobel(vis_patch, cv2.CV_32F, 1, 0, ksize=3)
            sobely = cv2.Sobel(vis_patch, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(sobelx**2 + sobely**2)
            mag_thresh = 0.20 * np.max(mag)
            edge_mask = mag > mag_thresh
            yy, xx = np.meshgrid(np.arange(2*box_half), np.arange(2*box_half), indexing='ij')
            dist_to_corner = np.sqrt((xx - local_rx)**2 + (yy - local_ry)**2)
            r_core = max(6.0, int(2.5 * sigma))
            keep_mask = edge_mask & (dist_to_corner > r_core) & (dist_to_corner < 40)
            y_indices, x_indices = np.where(keep_mask)
            angles = np.arctan2(sobely[y_indices, x_indices], sobelx[y_indices, x_indices])
            angles_mod = angles % np.pi
            median_angle = np.median(angles_mod)
            group1_mask = angles_mod < median_angle
            group2_mask = ~group1_mask
            vis_pts1 = np.column_stack([x_indices[group1_mask], y_indices[group1_mask]])
            vis_pts2 = np.column_stack([x_indices[group2_mask], y_indices[group2_mask]])
            
            line1_params = cv2.fitLine(vis_pts1.astype(np.float32), distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
            line2_params = cv2.fitLine(vis_pts2.astype(np.float32), distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
            vx1, vy1, x0_1, y0_1 = [float(val) for val in line1_params]
            vx2, vy2, x0_2, y0_2 = [float(val) for val in line2_params]
            vis_line1 = (vx1, vy1, x0_1, y0_1)
            vis_line2 = (vx2, vy2, x0_2, y0_2)
            
            vis_cx_scheme2 = s2_x - (ix - box_half)
            vis_cy_scheme2 = s2_y - (iy - box_half)
            vis_cx_opencv = cv_x - (ix - box_half)
            vis_cy_opencv = cv_y - (iy - box_half)

    # Save quantitative results plot
    output_dir = REPO_ROOT / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot 1: Errors vs Blur Sigmas
    plt.figure(figsize=(8, 5))
    plt.plot(sigmas, opencv_errors, 'bo-', linewidth=2.0, label='OpenCV sub-pixel (cornerSubPix)')
    plt.plot(sigmas, scheme2_errors, 'ro-', linewidth=2.0, label='Scheme 2 (Line-Intersection)')
    plt.xlabel('Gaussian Blur Sigma (defocus level in pixels)')
    plt.ylabel('Absolute Sub-pixel Error (pixels)')
    plt.title('Sub-pixel Corner Accuracy under Defocus Blur')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plot1_path = output_dir / "defocus_simulation_errors.png"
    plt.savefig(str(plot1_path), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Visual comparison of fitting at Sigma = 5.0
    if vis_patch is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Left subplot: Edge pixels and fitted lines
        ax = axes[0]
        ax.imshow(vis_patch, cmap='gray', extent=[-0.5, 99.5, 99.5, -0.5])
        ax.scatter(vis_pts1[:, 0], vis_pts1[:, 1], c='lime', s=4, alpha=0.7, label='Line 1 Edges')
        ax.scatter(vis_pts2[:, 0], vis_pts2[:, 1], c='cyan', s=4, alpha=0.7, label='Line 2 Edges')
        
        vx1, vy1, x0_1, y0_1 = vis_line1
        vx2, vy2, x0_2, y0_2 = vis_line2
        t_vals = np.linspace(-45, 45, 100)
        ax.plot(x0_1 + t_vals * vx1, y0_1 + t_vals * vy1, 'g-', linewidth=2.5, label='Fitted Line 1')
        ax.plot(x0_2 + t_vals * vx2, y0_2 + t_vals * vy2, 'b-', linewidth=2.5, label='Fitted Line 2')
        
        ax.plot(vis_cx_scheme2, vis_cy_scheme2, 'ro', markersize=8, markeredgewidth=2, label='Scheme 2 Corner')
        ax.plot(gt_x - (int(round(guess_x)) - 50), gt_y - (int(round(guess_y)) - 50), 'y*', markersize=12, label='Ground Truth (Yellow Star)')
        
        ax.set_xlim(-0.5, 99.5)
        ax.set_ylim(99.5, -0.5)
        ax.set_title(f"Scheme 2 Fitting (Blur Sigma = {vis_sigma})")
        ax.legend(loc='lower left')
        
        # Right subplot: Zoom in on corner comparison
        ax = axes[1]
        ax.imshow(vis_patch, cmap='gray', extent=[-0.5, 99.5, 99.5, -0.5])
        
        local_gt_x = gt_x - (int(round(guess_x)) - 50)
        local_gt_y = gt_y - (int(round(guess_y)) - 50)
        
        ax.plot(local_gt_x, local_gt_y, 'y*', markersize=14, markeredgecolor='black', markeredgewidth=1.0, label='Ground Truth (Star)')
        ax.plot(vis_cx_scheme2, vis_cy_scheme2, 'ro', markersize=10, fillstyle='none', markeredgewidth=2.5, label='Scheme 2 Intersection')
        ax.plot(vis_cx_opencv, vis_cy_opencv, 'bx', markersize=10, markeredgewidth=2.5, label='OpenCV cornerSubPix')
        
        zoom_h = 10
        ax.set_xlim(local_gt_x - zoom_h, local_gt_x + zoom_h)
        ax.set_ylim(local_gt_y + zoom_h, local_gt_y - zoom_h)
        ax.set_title("Zoomed View: Sub-pixel Accuracy Comparison")
        ax.legend(loc='lower left')
        
        plt.tight_layout()
        plot2_path = output_dir / "defocus_simulation_vis.png"
        plt.savefig(str(plot2_path), dpi=200, bbox_inches='tight')
        plt.close()
        
    print("\nSUCCESS: Simulation experiment successfully completed!")
    print(f"  - Saved error curve to: {plot1_path}")
    print(f"  - Saved visualization to: {plot2_path}")


if __name__ == "__main__":
    main()
