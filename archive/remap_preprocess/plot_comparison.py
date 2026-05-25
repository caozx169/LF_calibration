import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat
import matplotlib.pyplot as plt

# 1. Load exported MATLAB corners
exported_mat = loadmat(r"d:\BBNC\LF_calibration_v2\debug\exported_camParams.mat")
reproj_pts = exported_mat["ReprojectedPoints"]
reproj_errs = exported_mat["ReprojectionErrors"]

# Since 00002 is the 2nd alphabetical file, it is index 1
mat_corners_00002 = reproj_pts[:, :, 1] + reproj_errs[:, :, 1]

# 2. Load 00002 center view and run OpenCV cornerSubPix
tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)

ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
if not ret:
    print("OpenCV chessboard detection failed!")
    exit(1)
cv_corners = cv_corners.reshape(-1, 2)

# Sub-pixel refine
cv_subpix = cv_corners.copy()
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
cv2.cornerSubPix(img_uint8, cv_subpix.reshape(-1, 1, 2), winSize=(11, 11), zeroZone=(-1, -1), criteria=criteria)
cv_subpix = cv_subpix.reshape(-1, 2)

# Find a corner index that is valid (non-NaN) in MATLAB
valid_mat_indices = np.where(~np.isnan(mat_corners_00002[:, 0]))[0]
if len(valid_mat_indices) == 0:
    print("All MATLAB corners in this pattern are NaN!")
    exit(1)

# Find the valid MATLAB corner that is closest to our center view middle region
# Let's say we target one near the middle of the grid, e.g., index 44
target_ref = np.array([500.0, 400.0])
best_valid_mat_idx = valid_mat_indices[np.argmin(np.sqrt(np.sum((mat_corners_00002[valid_mat_indices] - target_ref)**2, axis=1)))]

mat_corner_pt = mat_corners_00002[best_valid_mat_idx]

# Find the closest OpenCV corner to this valid MATLAB corner
cv_dists = np.sqrt(np.sum((cv_subpix - mat_corner_pt)**2, axis=1))
best_idx = np.argmin(cv_dists)
cv_corner_pt = cv_subpix[best_idx]


# 3. Scheme 2: Line Intersection around target area
guess_x, guess_y = float(cv_corner_pt[0]), float(cv_corner_pt[1])
crop_r = 15
roi = img_uint8[int(guess_y)-crop_r : int(guess_y)+crop_r, int(guess_x)-crop_r : int(guess_x)+crop_r]

# Compute Sobel gradients in the ROI
sobelx = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
mag = np.sqrt(sobelx**2 + sobely**2)
ang = np.arctan2(sobely, sobelx)

# Threshold edges
edge_mask = mag > (np.max(mag) * 0.4)
# Exclude the round core area in the center (radius 4)
yy, xx = np.meshgrid(np.arange(roi.shape[0]), np.arange(roi.shape[1]), indexing='ij')
dist_to_center = np.sqrt((xx - crop_r)**2 + (yy - crop_r)**2)
edge_mask = edge_mask & (dist_to_center > 4.0)

edge_y, edge_x = np.where(edge_mask)
edge_pts = np.column_stack([edge_x, edge_y])
edge_ang = ang[edge_mask]

# Separate into two orthogonal lines based on gradient angle
angle_deg = np.rad2deg(edge_ang) % 180
# Cluster into two groups around 45 and 135 degrees
group1 = (angle_deg > 0) & (angle_deg < 90)
group2 = (angle_deg >= 90) & (angle_deg < 180)

# Fit lines
pts1 = edge_pts[group1]
pts2 = edge_pts[group2]

line1 = cv2.fitLine(pts1.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
line2 = cv2.fitLine(pts2.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)

vx1, vy1, x0_1, y0_1 = [float(val) for val in line1]
vx2, vy2, x0_2, y0_2 = [float(val) for val in line2]

# Solve intersection
A = np.array([[-vy1, vx1], [-vy2, vx2]])
B = np.array([x0_1 * (-vy1) + y0_1 * vx1, x0_2 * (-vy2) + y0_2 * vx2])
intersection_roi = np.linalg.solve(A, B)

# Transform back to global image coordinates
scheme2_pt = intersection_roi + np.array([int(guess_x)-crop_r, int(guess_y)-crop_r])

print("Target Corner Coordinates:")
print(f"  MATLAB corner:      ({mat_corner_pt[0]:.4f}, {mat_corner_pt[1]:.4f})")
print(f"  OpenCV sub-pixel:   ({cv_corner_pt[0]:.4f}, {cv_corner_pt[1]:.4f})")
print(f"  Scheme 2 (Line-Int): ({scheme2_pt[0]:.4f}, {scheme2_pt[1]:.4f})")

# 4. Plot comparison
fig, ax = plt.subplots(figsize=(6, 6))
# Zoom in very close
zoom_r = 10
ax.imshow(img_uint8, cmap='gray')
ax.set_xlim(guess_x - zoom_r, guess_x + zoom_r)
ax.set_ylim(guess_y + zoom_r, guess_y - zoom_r)  # Flipped Y for image coord

# Plot dots
ax.plot(mat_corner_pt[0], mat_corner_pt[1], 'bs', markersize=8, label=f'MATLAB: ({mat_corner_pt[0]:.2f}, {mat_corner_pt[1]:.2f})', fillstyle='none', markeredgewidth=2)
ax.plot(cv_corner_pt[0], cv_corner_pt[1], 'ro', markersize=8, label=f'OpenCV: ({cv_corner_pt[0]:.2f}, {cv_corner_pt[1]:.2f})', fillstyle='none', markeredgewidth=2)
ax.plot(scheme2_pt[0], scheme2_pt[1], 'g*', markersize=10, label=f'Scheme 2: ({scheme2_pt[0]:.2f}, {scheme2_pt[1]:.2f})', markeredgewidth=2)

ax.legend(loc='upper right')
ax.set_title('00002 Defocus Checkerboard Corner: Subpixel Comparison')
plt.tight_layout()

# Save
output_path = r"C:\Users\Admin\.gemini\antigravity\brain\192c2f36-bc74-4af1-91e0-03897d4c368f\artifacts\checkerboard_00002_corner_comparison.png"
plt.savefig(output_path, dpi=200)
print(f"Saved comparison plot to {output_path}")
