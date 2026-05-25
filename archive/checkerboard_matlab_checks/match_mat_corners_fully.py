import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat

# 1. Load MATLAB corners from iniCamPose.mat
mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]
print(f"Loaded {len(camCoord)} accumulated corners from MATLAB.")

# 2. Load and detect OpenCV corners on checkerboard 00002 center view
tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)
ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
if not ret:
    print("Failed to detect OpenCV corners!")
    exit(1)
cv_corners = cv_corners.reshape(-1, 2)

# Sort cv_corners by y, then by x to establish a standard grid order
cv_sorted = cv_corners[np.lexsort((cv_corners[:, 0], cv_corners[:, 1]))]

# 3. For each of the 40 potential images, let's see if we can find a group of ~88 points that matches perfectly
# Since the MATLAB code loops through images 1 to filenum, and inside it loops j = 1:88,
# the points are grouped in blocks of 88 in camCoord!
# Let's check each block of 88 points in camCoord and find the one that has the smallest matching error.
best_block_idx = -1
best_error = 9e9
best_mat_sorted = None

for block_idx in range(len(camCoord) // 88):
    block_pts = camCoord[block_idx*88 : (block_idx+1)*88]
    
    # Sort block_pts in the same lexsort order as cv_sorted
    block_sorted = block_pts[np.lexsort((block_pts[:, 0], block_pts[:, 1]))]
    
    # Compute mean distance between sorted points
    dists = np.sqrt(np.sum((cv_sorted - block_sorted)**2, axis=1))
    mean_dist = np.mean(dists)
    max_dist = np.max(dists)
    
    print(f"Block {block_idx+1:02d} (indices {block_idx*88:4d} to {(block_idx+1)*88:4d}): mean_dist = {mean_dist:7.4f} px, max_dist = {max_dist:7.4f} px")
    
    if mean_dist < best_error:
        best_error = mean_dist
        best_block_idx = block_idx + 1
        best_mat_sorted = block_sorted

print(f"\n==================================================")
print(f"BEST MATCHING BLOCK: Block {best_block_idx}")
print(f"Mean distance: {best_error:.4f} pixels")
print(f"==================================================")

if best_error < 2.0:
    print("MATCH CONFIRMED! This block corresponds to sample 00002!")
else:
    print("Warning: Best match error is too large. Let's do a global closest-point search instead.")
