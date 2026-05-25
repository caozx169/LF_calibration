import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat
import matplotlib.pyplot as plt

# 1. Load MATLAB corners (Set 2 from exported_camParams)
exported_mat = loadmat(r"d:\BBNC\LF_calibration_v2\debug\exported_camParams.mat")
reproj_pts = exported_mat["ReprojectedPoints"]
reproj_errs = exported_mat["ReprojectionErrors"]
mat_corners = reproj_pts[:, :, 1] + reproj_errs[:, :, 1]  # (88, 2)

# Filter out NaNs from MATLAB corners
valid_mask = ~np.isnan(mat_corners[:, 0])
valid_mat_corners = mat_corners[valid_mask]
print(f"Number of valid non-NaN MATLAB corners: {len(valid_mat_corners)} / 88")

# 2. Load OpenCV corners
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

# 3. Closest neighbor pairing (excluding NaNs)
paired_mat = []
distances = []

for pt in cv_subpix:
    dists = np.sqrt(np.sum((valid_mat_corners - pt)**2, axis=1))
    min_idx = np.argmin(dists)
    paired_mat.append(valid_mat_corners[min_idx])
    distances.append(dists[min_idx])

paired_mat = np.array(paired_mat)
distances = np.array(distances)

# Print matching statistics
print(f"Grid Pairing Stats (Closest Neighbor, Excluded NaNs):")
print(f"  Mean Distance: {np.mean(distances):.4f} px")
print(f"  Min Distance:  {np.min(distances):.4f} px")
print(f"  Max Distance:  {np.max(distances):.4f} px")
print(f"  Std Dev:       {np.std(distances):.4f} px")

# Print the top 5 largest distance pairings to see what is happening
largest_indices = np.argsort(distances)[::-1][:10]
print("\nTop 10 Largest Pairing Distances:")
for idx in largest_indices:
    print(f"  CV Corner ({cv_subpix[idx, 0]:.2f}, {cv_subpix[idx, 1]:.2f}) matched to MAT Corner ({paired_mat[idx, 0]:.2f}, {paired_mat[idx, 1]:.2f}) with distance {distances[idx]:.4f} px")

# 4. Plot full overlay
fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(img_uint8, cmap='gray')

# Plot OpenCV corners
ax.scatter(cv_subpix[:, 0], cv_subpix[:, 1], c='r', s=15, label='OpenCV sub-pixel')
# Plot MATLAB corners
ax.scatter(valid_mat_corners[:, 0], valid_mat_corners[:, 1], c='b', marker='x', s=20, label='MATLAB detected')

# Draw lines between paired points
for i in range(len(cv_subpix)):
    ax.plot([cv_subpix[i, 0], paired_mat[i, 0]], [cv_subpix[i, 1], paired_mat[i, 1]], 'g-', alpha=0.6)

ax.legend()
ax.set_title("Global Checkerboard Corners Overlay & Pairing (Sample 00002 View 40)")

# Save plot to artifacts
output_path = r"C:\Users\Admin\.gemini\antigravity\brain\192c2f36-bc74-4af1-91e0-03897d4c368f\artifacts\checkerboard_00002_global_overlay.png"
plt.savefig(output_path, dpi=200)
print(f"Saved global overlay plot to {output_path}")
