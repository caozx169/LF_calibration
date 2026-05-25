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

# Print some corners of both
print("First 10 MATLAB corners of Set 2:")
for i in range(10):
    print(f"  MAT {i}: ({mat_corners[i, 0]:.4f}, {mat_corners[i, 1]:.4f})")

print("\nFirst 10 OpenCV corners:")
for i in range(10):
    print(f"  CV  {i}: ({cv_corners[i, 0]:.4f}, {cv_corners[i, 1]:.4f})")
    
# Let's print their bounding box limits
print("\nMATLAB Set 2 Bounding Box:")
print(f"  X: [{np.min(mat_corners[:, 0]):.2f}, {np.max(mat_corners[:, 0]):.2f}]")
print(f"  Y: [{np.min(mat_corners[:, 1]):.2f}, {np.max(mat_corners[:, 1]):.2f}]")

print("\nOpenCV Bounding Box:")
print(f"  X: [{np.min(cv_corners[:, 0]):.2f}, {np.max(cv_corners[:, 0]):.2f}]")
print(f"  Y: [{np.min(cv_corners[:, 1]):.2f}, {np.max(cv_corners[:, 1]):.2f}]")
