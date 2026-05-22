import tifffile as tiff
import cv2
import numpy as np
from scipy.io import loadmat

# 1. Load MATLAB corners (Set 2, representing sample 00002)
mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]
mat_corners = camCoord[88:176]  # Set 2 shape (88, 2)

# 2. Load TIF center view and detect OpenCV corners
tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)

ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
if not ret:
    print("Failed to find checkerboard corners with OpenCV!")
    exit(1)
cv_corners = cv_corners.reshape(-1, 2)

# Run standard sub-pixel corner detection
cv_subpix = cv_corners.copy()
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
cv2.cornerSubPix(img_uint8, cv_subpix.reshape(-1, 1, 2), winSize=(11, 11), zeroZone=(-1, -1), criteria=criteria)
cv_subpix = cv_subpix.reshape(-1, 2)

print(f"Detected {len(cv_subpix)} corners with OpenCV and loaded {len(mat_corners)} from MATLAB.")

# Find the closest pairs to confirm identity
distances = []
for pt in cv_subpix:
    dists = np.sqrt(np.sum((mat_corners - pt)**2, axis=1))
    min_idx = np.argmin(dists)
    distances.append((pt, mat_corners[min_idx], dists[min_idx]))

mean_match_dist = np.mean([item[2] for item in distances])
print(f"Mean distance between closest OpenCV and MATLAB corners: {mean_match_dist:.4f} pixels")

# Find a representative corner near the center to plot
# Let's target the one closest to (541, 360)
target_rough = np.array([540.50, 360.50])
dists_to_target = np.sqrt(np.sum((cv_subpix - target_rough)**2, axis=1))
best_idx = np.argmin(dists_to_target)

cv_pt = cv_subpix[best_idx]
# Find corresponding matlab corner
mat_dists = np.sqrt(np.sum((mat_corners - cv_pt)**2, axis=1))
best_mat_idx = np.argmin(mat_dists)
mat_pt = mat_corners[best_mat_idx]

print(f"\nTarget Corner Matching:")
print(f"  OpenCV sub-pixel:  ({cv_pt[0]:.4f}, {cv_pt[1]:.4f})")
print(f"  MATLAB corner:     ({mat_pt[0]:.4f}, {mat_pt[1]:.4f})")
print(f"  Distance (pixels): {mat_dists[best_mat_idx]:.4f}")
