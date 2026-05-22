import cv2
import numpy as np

img = cv2.imread(r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_center_view_fixed.png", cv2.IMREAD_GRAYSCALE)
print("Image shape:", img.shape)

# Let's try to detect a chessboard pattern (e.g. 11x11 or 10x10 or 8x8 or 9x9 or 7x7)
for rows in range(5, 12):
    for cols in range(5, 12):
        ret, corners = cv2.findChessboardCorners(img, (cols, rows), None)
        if ret:
            print(f"SUCCESS: Found chessboard grid of size {cols}x{rows}!")
            break
    if ret:
        break
else:
    print("Failed to find any chessboard corners with cv2.findChessboardCorners.")

# Let's count corners detected by goodFeaturesToTrack with standard parameters
corners_gftt = cv2.goodFeaturesToTrack(img, maxCorners=200, qualityLevel=0.01, minDistance=10)
if corners_gftt is not None:
    print(f"Detected {len(corners_gftt)} corners with goodFeaturesToTrack.")
    for i, c in enumerate(corners_gftt[:10]):
        print(f"  Candidate {i}: ({c[0][0]:.2f}, {c[0][1]:.2f})")
else:
    print("No corners detected with goodFeaturesToTrack.")
