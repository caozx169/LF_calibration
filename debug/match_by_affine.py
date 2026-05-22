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

# Sort cv_corners for a consistent reference
cv_sorted = cv_corners[np.lexsort((cv_corners[:, 0], cv_corners[:, 1]))]

print("Matching blocks using Affine transformation fitting:")
best_block = -1
best_rmse = 999.0
best_block_pts = None

for block_idx in range(len(camCoord) // 88):
    block_pts = camCoord[block_idx*88 : (block_idx+1)*88]
    
    # Sort the block points in lexicographical order to align with cv_sorted
    block_sorted = block_pts[np.lexsort((block_pts[:, 0], block_pts[:, 1]))]
    
    # Estimate Affine Transform using cv2.estimateAffine2D or standard least squares
    # (since we have point-for-point correspondence after sorting)
    # Let's solve: X_mat = A * X_cv + T
    # We can use cv2.estimateAffine2D
    retval, inliers = cv2.estimateAffine2D(cv_sorted, block_sorted)
    
    if retval is not None:
        # Transform cv_sorted using the estimated affine transform
        cv_trans = cv2.transform(cv_sorted.reshape(-1, 1, 2), retval).reshape(-1, 2)
        # Compute RMSE
        rmse = np.sqrt(np.mean(np.sum((block_sorted - cv_trans)**2, axis=1)))
        
        if rmse < 5.0:
            print(f"--> Block {block_idx+1:02d}: Affine RMSE = {rmse:7.4f} pixels - MATCH candidate!")
        else:
            print(f"    Block {block_idx+1:02d}: Affine RMSE = {rmse:7.4f} pixels")
            
        if rmse < best_rmse:
            best_rmse = rmse
            best_block = block_idx + 1
            best_block_pts = block_sorted
    else:
        print(f"    Block {block_idx+1:02d}: Affine estimation failed")

print(f"\n==================================================")
print(f"BEST MATCHING BLOCK: Block {best_block}")
print(f"Affine Fit RMSE: {best_rmse:.4f} pixels")
print(f"==================================================")
