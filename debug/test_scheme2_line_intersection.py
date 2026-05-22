from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def solve_line_intersection(p1: tuple[float, float], v1: tuple[float, float], 
                            p2: tuple[float, float], v2: tuple[float, float]) -> tuple[float, float]:
    """Solve the intersection point of two lines.
    Each line is defined by a point p=(x,y) and a direction vector v=(vx,vy).
    """
    x1, y1 = p1
    vx1, vy1 = v1
    x2, y2 = p2
    vx2, vy2 = v2
    
    # Line 1:  vy1 * (x - x1) - vx1 * (y - y1) = 0  =>  vy1 * x - vx1 * y = vy1 * x1 - vx1 * y1
    # Line 2:  vy2 * (x - x2) - vx2 * (y - y2) = 0  =>  vy2 * x - vx2 * y = vy2 * x2 - vx2 * y2
    
    A = np.array([
        [vy1, -vx1],
        [vy2, -vx2]
    ], dtype=np.float64)
    
    B = np.array([
        vy1 * x1 - vx1 * y1,
        vy2 * x2 - vx2 * y2
    ], dtype=np.float64)
    
    try:
        intersection = np.linalg.solve(A, B)
        return float(intersection[0]), float(intersection[1])
    except np.linalg.LinAlgError:
        return (x1 + x2) / 2, (y1 + y2) / 2


def main() -> None:
    print("==================================================")
    print("Testing Scheme 2: Line-Intersection Corner Fitting")
    print("Dataset: 00002 Checkerboard (Defocused Center View)")
    print("==================================================")
    
    box_half = 40
    
    # 1. Load the center view directly from the correct TIF stack
    tif_path = REPO_ROOT / "debug" / "preview_preprocess" / "checkerboard_00002_remapped.tif"
    if not tif_path.exists():
        print(f"Error: {tif_path} does not exist. Please run the preprocess preview first.")
        return
        
    stack = tiff.imread(str(tif_path))
    view_40 = stack[40]  # Center view
    
    # Scale float [0, 1] to [0, 255] uint8
    img = np.clip(view_40 * 255.0, 0.0, 255.0)
    img_uint8 = (img + 0.5).astype(np.uint8)
    print(f"Loaded TIF center view 40 (shape {img.shape})")
    
    # Save the corrected BGR center view PNG to replace the black one!
    cv2.imwrite(str(REPO_ROOT / "debug" / "preview_preprocess" / "checkerboard_00002_center_view.png"), cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR))
    print("Successfully replaced checkerboard_00002_center_view.png with corrected scaled version!")
    
    # 2. Use cv2.findChessboardCorners to find a high-quality interior corner
    ret, corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
    if not ret or corners is None or len(corners) == 0:
        print("Chessboard grid detection failed; falling back to goodFeaturesToTrack...")
        corners = cv2.goodFeaturesToTrack(img_uint8, maxCorners=100, qualityLevel=0.01, minDistance=30)
        
    if corners is None or len(corners) == 0:
        print("Error: No corners detected.")
        return
        
    # Pick a corner near the center of the image
    h, w = img.shape
    valid_candidates = []
    for c in corners:
        cx, cy = float(c[0][0]), float(c[0][1])
        if (box_half + 10) <= cx <= (w - box_half - 10) and (box_half + 10) <= cy <= (h - box_half - 10):
            valid_candidates.append((cx, cy))
            
    if not valid_candidates:
        print("Error: No valid candidate corners found far from the image borders.")
        return
        
    center_y, center_x = h / 2, w / 2
    distances = [np.sqrt((cx - center_x)**2 + (cy - center_y)**2) for (cx, cy) in valid_candidates]
    best_idx = np.argmin(distances)
    rx, ry = valid_candidates[best_idx]
    print(f"Selected rough corner candidate at: ({rx:.2f}, {ry:.2f})")
    
    # 3. Crop a 80x80 patch around the corner
    ix, iy = int(round(rx)), int(round(ry))
    patch = img[iy - box_half : iy + box_half, ix - box_half : ix + box_half].astype(np.float32)
    ph, pw = patch.shape
    
    # Local coordinate of the rough corner in the patch
    local_rx = rx - (ix - box_half)
    local_ry = ry - (iy - box_half)
    
    # 4. Compute local gradients and edge pixels
    sobelx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx**2 + sobely**2)
    
    # Threshold to find strong edge pixels
    mag_thresh = 0.20 * np.max(mag)
    edge_mask = mag > mag_thresh
    
    # CRITICAL SCHEME 2 RULE: Exclude the rounded corner region to avoid defocus artifacts!
    # Create a distance map to the rough corner inside the patch
    yy, xx = np.meshgrid(np.arange(ph), np.arange(pw), indexing='ij')
    dist_to_corner = np.sqrt((xx - local_rx)**2 + (yy - local_ry)**2)
    
    # Only keep edge pixels that are far away (between 6 and 28 pixels) from the corner
    keep_mask = edge_mask & (dist_to_corner > 6) & (dist_to_corner < 28)
    
    y_indices, x_indices = np.where(keep_mask)
    if len(y_indices) < 20:
        print("Error: Too few valid edge pixels far from corner.")
        return
        
    # 5. Group edge pixels by gradient angle to separate the two lines
    angles = np.arctan2(sobely[y_indices, x_indices], sobelx[y_indices, x_indices])
    # Normalize angles to [0, pi)
    angles_mod = angles % np.pi
    
    # Use 2-class clustering on the angles
    # Since angles of a checkerboard square are typically separated by ~90 degrees,
    # we can easily cluster them by checking if the angle is above or below the median
    median_angle = np.median(angles_mod)
    group1_mask = angles_mod < median_angle
    group2_mask = ~group1_mask
    
    pts1 = np.column_stack([x_indices[group1_mask], y_indices[group1_mask]]).astype(np.float32)
    pts2 = np.column_stack([x_indices[group2_mask], y_indices[group2_mask]]).astype(np.float32)
    
    # 6. Fit straight lines using robust M-estimator (cv2.fitLine)
    # cv2.fitLine returns (vx, vy, x0, y0)
    line1_params = cv2.fitLine(pts1, distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
    line2_params = cv2.fitLine(pts2, distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)
    
    vx1, vy1, x0_1, y0_1 = [float(val) for val in line1_params]
    vx2, vy2, x0_2, y0_2 = [float(val) for val in line2_params]
    
    # 7. Solve the mathematical intersection
    local_cx, local_cy = solve_line_intersection((x0_1, y0_1), (vx1, vy1), (x0_2, y0_2), (vx2, vy2))
    global_cx = (ix - box_half) + local_cx
    global_cy = (iy - box_half) + local_cy
    
    # 8. Standard OpenCV cv2.cornerSubPix for comparison
    # Initial guess is the rough corner
    guess_pts = np.array([[[rx, ry]]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cv2.cornerSubPix(img_uint8, guess_pts, winSize=(11, 11), zeroZone=(-1, -1), criteria=criteria)
    subpix_x, subpix_y = float(guess_pts[0][0][0]), float(guess_pts[0][0][1])
    
    print("\n--- Fitting Results ---")
    print(f"Rough Corner Guess:     ({rx:.4f}, {ry:.4f})")
    print(f"OpenCV sub-pixel:       ({subpix_x:.4f}, {subpix_y:.4f})")
    print(f"Scheme 2 Intersection:  ({global_cx:.4f}, {global_cy:.4f})")
    print(f"Difference (pixels):    ({global_cx - subpix_x:.4f}, {global_cy - subpix_y:.4f})")
    
    # 9. Plot the beautiful visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left subplot: Cropped image and fitted lines
    ax = axes[0]
    ax.imshow(patch, cmap='gray', extent=[-0.5, pw - 0.5, ph - 0.5, -0.5])
    
    # Plot edge pixels color-coded by line group
    ax.scatter(pts1[:, 0], pts1[:, 1], c='lime', s=4, alpha=0.8, label='Line 1 Edges')
    ax.scatter(pts2[:, 0], pts2[:, 1], c='cyan', s=4, alpha=0.8, label='Line 2 Edges')
    
    # Draw the fitted lines over the crop
    t_vals = np.linspace(-35, 35, 100)
    line1_x = x0_1 + t_vals * vx1
    line1_y = y0_1 + t_vals * vy1
    line2_x = x0_2 + t_vals * vx2
    line2_y = y0_2 + t_vals * vy2
    
    ax.plot(line1_x, line1_y, 'g-', linewidth=2.5, label='Fitted Line 1')
    ax.plot(line2_x, line2_y, 'b-', linewidth=2.5, label='Fitted Line 2')
    
    # Plot the calculated corner intersection point
    ax.plot(local_cx, local_cy, 'ro', markersize=8, markeredgewidth=2, label='Scheme 2 Corner (Red)')
    ax.plot(local_rx, local_ry, 'k+', markersize=10, markeredgewidth=2, label='Initial Rough Guess')
    
    ax.set_xlim(-0.5, pw - 0.5)
    ax.set_ylim(ph - 0.5, -0.5)
    ax.set_title("Scheme 2: Edge Extraction & Line Intersection")
    ax.legend(loc='lower left', framealpha=0.8)
    
    # Right subplot: Zoom in on the corner region comparing OpenCV vs Scheme 2
    ax = axes[1]
    ax.imshow(patch, cmap='gray', extent=[-0.5, pw - 0.5, ph - 0.5, -0.5])
    
    # Crop to zoom in on the 20x20 around the corner
    ax.plot(local_cx, local_cy, 'ro', markersize=10, fillstyle='none', markeredgewidth=2.5, label='Scheme 2 Intersection (Red)')
    ax.plot(subpix_x - (ix - box_half), subpix_y - (iy - box_half), 'bx', markersize=10, markeredgewidth=2.5, label='OpenCV sub-pixel (Blue)')
    ax.plot(local_rx, local_ry, 'k+', markersize=8, markeredgewidth=2, label='Rough Guess')
    
    zoom_half = 10
    ax.set_xlim(local_cx - zoom_half, local_cx + zoom_half)
    ax.set_ylim(local_cy + zoom_half, local_cy - zoom_half)
    ax.set_title("Zoomed View: Sub-pixel Corner Location Comparison")
    ax.legend(loc='lower left', framealpha=0.8)
    
    plt.tight_layout()
    
    # Save the output image
    output_dir = REPO_ROOT / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "scheme2_line_intersection_verify.png"
    plt.savefig(str(plot_path), dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"\nSUCCESS: Scheme 2 demonstration successfully complete! Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
