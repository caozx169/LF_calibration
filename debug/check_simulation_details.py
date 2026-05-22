import cv2
import numpy as np

# Let's generate the checkerboard
width, height = 500, 500
gt_x, gt_y = 250.34, 250.68
scale = 16
sw, sh = width * scale, height * scale
scx, scy = gt_x * scale, gt_y * scale
yy, xx = np.meshgrid(np.arange(sh), np.arange(sw), indexing='ij')
mask_x = xx >= scx
mask_y = yy >= scy
large_img = np.zeros((sh, sw), dtype=np.uint8)
large_img[mask_x ^ mask_y] = 255
img = cv2.resize(large_img, (width, height), interpolation=cv2.INTER_AREA)

# Run OpenCV
guess_x, guess_y = 250.0, 250.0
guess_pts = np.array([[[guess_x, guess_y]]], dtype=np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.0001)
cv2.cornerSubPix(img, guess_pts, winSize=(11, 11), zeroZone=(-1, -1), criteria=criteria)
cv_x, cv_y = float(guess_pts[0][0][0]), float(guess_pts[0][0][1])

print("Ground Truth:", gt_x, gt_y)
print("OpenCV Returned:", cv_x, cv_y)
print("OpenCV Error:", np.sqrt((cv_x - gt_x)**2 + (cv_y - gt_y)**2))
print("Distance from guess:", np.sqrt((cv_x - guess_x)**2 + (cv_y - guess_y)**2))
