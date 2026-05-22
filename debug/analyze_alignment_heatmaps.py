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

# Filter out NaNs
valid_mask = ~np.isnan(mat_corners[:, 0])
valid_mat_corners = mat_corners[valid_mask]
print(f"Loaded {len(valid_mat_corners)} valid MATLAB corners.")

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

# 3. Robust Pairing:
# For each OpenCV corner, find the closest MATLAB corner.
# If the distance is less than 15 pixels, they are the same physical corner!
# If the distance is larger, it means they don't correspond to the same corner (grid indexing shift or missing row).
paired_cv = []
paired_mat = []
distances = []

for pt in cv_subpix:
    dists = np.sqrt(np.sum((valid_mat_corners - pt)**2, axis=1))
    min_idx = np.argmin(dists)
    min_dist = dists[min_idx]
    
    if min_dist < 15.0:  # Valid physical corner match threshold
        paired_cv.append(pt)
        paired_mat.append(valid_mat_corners[min_idx])
        distances.append(min_dist)

paired_cv = np.array(paired_cv)
paired_mat = np.array(paired_mat)
distances = np.array(distances)

print(f"Successfully matched {len(paired_cv)} physical corners!")
print(f"Matching Statistics (Aligned physical corners):")
print(f"  Mean Distance: {np.mean(distances):.4f} px")
print(f"  Min Distance:  {np.min(distances):.4f} px")
print(f"  Max Distance:  {np.max(distances):.4f} px")
print(f"  Std Dev:       {np.std(distances):.4f} px")

# 4. Compute dx and dy
dx = paired_mat[:, 0] - paired_cv[:, 0]
dy = paired_mat[:, 1] - paired_cv[:, 1]

print(f"\nDisplacement stats:")
print(f"  Mean dx: {np.mean(dx):.4f} px (std: {np.std(dx):.4f})")
print(f"  Mean dy: {np.mean(dy):.4f} px (std: {np.std(dy):.4f})")

# 5. Let's fit an affine transformation on these physically matched corners!
retval, inliers = cv2.estimateAffine2D(paired_cv, paired_mat)
print(f"\nEstimated Affine Transformation between OpenCV and MATLAB:")
print(retval)

# Apply affine and compute residual
paired_cv_trans = cv2.transform(paired_cv.reshape(-1, 1, 2), retval).reshape(-1, 2)
residual = np.sqrt(np.sum((paired_mat - paired_cv_trans)**2, axis=1))
print(f"  Affine Fit RMSE: {np.mean(residual):.4f} px (max: {np.max(residual):.4f} px)")

# 6. Plot the overlay, heatmaps of dx and dy, and vector field of displacements!
fig, axs = plt.subplots(2, 2, figsize=(14, 12))

# Subplot 1: Image overlay of matched corners
axs[0, 0].imshow(img_uint8, cmap='gray')
axs[0, 0].scatter(paired_cv[:, 0], paired_cv[:, 1], c='r', s=15, label='OpenCV')
axs[0, 0].scatter(paired_mat[:, 0], paired_mat[:, 1], c='b', marker='x', s=20, label='MATLAB')
axs[0, 0].legend()
axs[0, 0].set_title("Matched Physical Corners")

# Subplot 2: Displacement Vectors (Quiver plot)
axs[0, 1].imshow(img_uint8, cmap='gray')
# Scale quiver arrows for visibility
axs[0, 1].quiver(paired_cv[:, 0], paired_cv[:, 1], dx, dy, color='yellow', scale=50, width=0.005, label='dx, dy x10')
axs[0, 1].set_title("Corner Displacements (Scaled 10x)")

# Subplot 3: dx heatmap
sc1 = axs[1, 0].scatter(paired_cv[:, 0], paired_cv[:, 1], c=dx, cmap='coolwarm', s=60, edgecolor='k')
fig.colorbar(sc1, ax=axs[1, 0])
axs[1, 0].set_title("dx Heatmap (MATLAB - OpenCV)")
axs[1, 0].invert_yaxis()

# Subplot 4: dy heatmap
sc2 = axs[1, 1].scatter(paired_cv[:, 0], paired_cv[:, 1], c=dy, cmap='coolwarm', s=60, edgecolor='k')
fig.colorbar(sc2, ax=axs[1, 1])
axs[1, 1].set_title("dy Heatmap (MATLAB - OpenCV)")
axs[1, 1].invert_yaxis()

plt.tight_layout()
output_path = r"C:\Users\Admin\.gemini\antigravity\brain\192c2f36-bc74-4af1-91e0-03897d4c368f\artifacts\checkerboard_00002_displacement_analysis.png"
plt.savefig(output_path, dpi=200)
print(f"Saved displacement analysis plots to {output_path}")
