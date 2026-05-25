import cv2
import numpy as np

img = cv2.imread(r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_center_view.png", cv2.IMREAD_GRAYSCALE)
print("Image shape:", img.shape)
print("Image min/max/mean:", img.min(), img.max(), img.mean())

# Find some dark spots (background is bright white, dots are dark)
_, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)
print(f"Detected {num_labels} connected components.")

# Print the largest 10 components (excluding background)
large_indices = np.argsort(stats[:, cv2.CC_STAT_AREA])[::-1]
count = 0
for idx in large_indices:
    if idx == 0:  # Skip background
        continue
    area = stats[idx, cv2.CC_STAT_AREA]
    if area < 10:
        continue
    cx, cy = centroids[idx]
    w, h = stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT]
    print(f"Blob {count}: Centroid=({cx:.2f}, {cy:.2f}), Area={area}, Width={w}, Height={h}")
    count += 1
    if count >= 10:
        break
