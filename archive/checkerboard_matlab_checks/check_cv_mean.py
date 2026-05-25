import cv2
import numpy as np
import tifffile as tiff

tif_path = r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif"
stack = tiff.imread(tif_path)
view_40 = stack[40]
img_uint8 = np.clip(view_40 * 255.0, 0.0, 255.0).astype(np.uint8)

ret, cv_corners = cv2.findChessboardCorners(img_uint8, (11, 8), None)
if not ret:
    print("Failed!")
    exit(1)
cv_corners = cv_corners.reshape(-1, 2)
mean_x = np.mean(cv_corners[:, 0])
mean_y = np.mean(cv_corners[:, 1])
min_x, max_x = np.min(cv_corners[:, 0]), np.max(cv_corners[:, 0])
min_y, max_y = np.min(cv_corners[:, 1]), np.max(cv_corners[:, 1])
print(f"OpenCV Corners mean=({mean_x:.2f}, {mean_y:.2f}), x_range=[{min_x:.2f}, {max_x:.2f}], y_range=[{min_y:.2f}, {max_y:.2f}]")
