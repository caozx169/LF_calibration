import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat

# 1. Load MATLAB corners from iniCamPose.mat
mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]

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

best_block = -1
best_mean_dist = 999.0

# 3. For each block of 88, find closest-point matching error
for block_idx in range(len(camCoord) // 88):
    block_pts = camCoord[block_idx*88 : (block_idx+1)*88]
    
    dists_list = []
    for pt in cv_corners:
        dists = np.sqrt(np.sum((block_pts - pt)**2, axis=1))
        dists_list.append(np.min(dists))
        
    mean_dist = np.mean(dists_list)
    max_dist = np.max(dists_list)
    
    print(f"Block {block_idx+1:02d}: closest_mean_dist = {mean_dist:7.4f} px, max_dist = {max_dist:7.4f} px")
    
    if mean_dist < best_mean_dist:
        best_mean_dist = mean_dist
        best_block = block_idx + 1

print(f"\nBest matching block: Block {best_block} with closest mean distance of {best_mean_dist:.4f} pixels!")
