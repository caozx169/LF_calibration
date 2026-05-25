import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat

# 1. Load MATLAB corners (Set 2)
mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]
mat_corners = camCoord[88:176]  # Set 2

# 2. Load OpenCV corners
tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)
ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
if not ret:
    print("Failed to detect OpenCV corners!")
    exit(1)
cv_corners = cv_corners.reshape(-1, 2)

# Sort both sets by lexicographical order (y, x) to align them point-for-point
cv_sorted = cv_corners[np.lexsort((cv_corners[:, 0], cv_corners[:, 1]))]

# We need to find if there is a permutation/matching that aligns them.
# Let's do a rigid alignment (ICP / Procrustes analysis) or simple translation estimation.
# Since a grid has strict row/col order, let's find the best translation between each point and its closest match.
# Better yet, let's just solve the optimal translation (dx, dy) to align cv_sorted to mat_corners:
# dx = mean(mat_x) - mean(cv_x)
# dy = mean(mat_y) - mean(cv_y)

mean_cv = np.mean(cv_sorted, axis=0)

for block_idx in range(len(camCoord) // 88):
    block_pts = camCoord[block_idx*88 : (block_idx+1)*88]
    mean_block = np.mean(block_pts, axis=0)
    
    # Translation vector
    t = mean_block - mean_cv
    
    # Translate CV corners
    cv_translated = cv_sorted + t
    
    # Compute closest matching distance after translation
    dists_list = []
    for pt in cv_translated:
        dists = np.sqrt(np.sum((block_pts - pt)**2, axis=1))
        dists_list.append(np.min(dists))
        
    mean_dist = np.mean(dists_list)
    max_dist = np.max(dists_list)
    
    if mean_dist < 1.0:
        print(f"Block {block_idx+1:02d} MATCHES PERFECTLY UP TO TRANSLATION! Translation={t} | mean_dist={mean_dist:.4f} px, max_dist={max_dist:.4f} px")
