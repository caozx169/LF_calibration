import cv2
import numpy as np
import tifffile as tiff
from scipy.io import loadmat

# 1. Load MATLAB corners
exported_mat = loadmat(r"d:\BBNC\LF_calibration_v2\debug\exported_camParams.mat")
reproj_pts = exported_mat["ReprojectedPoints"]
reproj_errs = exported_mat["ReprojectionErrors"]
mat_corners = reproj_pts[:, :, 1] + reproj_errs[:, :, 1]

valid_mask = ~np.isnan(mat_corners[:, 0])
valid_mat_corners = mat_corners[valid_mask]

# 2. Load OpenCV corners
tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)
ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
cv_corners = cv_corners.reshape(-1, 2)

# Sub-pixel refine
cv_subpix = cv_corners.copy()
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
cv2.cornerSubPix(img_uint8, cv_subpix.reshape(-1, 1, 2), winSize=(11, 11), zeroZone=(-1, -1), criteria=criteria)
cv_subpix = cv_subpix.reshape(-1, 2)

# 3. Match
paired_cv = []
paired_mat = []
distances = []

for pt in cv_subpix:
    dists = np.sqrt(np.sum((valid_mat_corners - pt)**2, axis=1))
    min_idx = np.argmin(dists)
    min_dist = dists[min_idx]
    if min_dist < 15.0:
        paired_cv.append(pt)
        paired_mat.append(valid_mat_corners[min_idx])
        distances.append(min_dist)

paired_cv = np.array(paired_cv)
paired_mat = np.array(paired_mat)

# Let's print some points along a horizontal line (e.g. y around 360)
print("Points along a horizontal band (y ~ 360):")
band_mask = (paired_cv[:, 1] > 340) & (paired_cv[:, 1] < 380)
cv_band = paired_cv[band_mask]
mat_band = paired_mat[band_mask]

# Sort by x
sort_idx = np.argsort(cv_band[:, 0])
cv_band = cv_band[sort_idx]
mat_band = mat_band[sort_idx]

for i in range(len(cv_band)):
    dx = mat_band[i, 0] - cv_band[i, 0]
    dy = mat_band[i, 1] - cv_band[i, 1]
    print(f"  CV: ({cv_band[i, 0]:.2f}, {cv_band[i, 1]:.2f}) -> MAT: ({mat_band[i, 0]:.2f}, {mat_band[i, 1]:.2f}) | dx={dx:.4f}, dy={dy:.4f}")
