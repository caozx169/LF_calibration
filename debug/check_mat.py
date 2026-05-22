import numpy as np
import scipy.io as sio

# Let's load the aggregated Python data!
# Wait, we can just run the disparity calculation for 5x5 views on the real stack!
# Let's write a quick script to calculate the Python pre-calibration RMSE for 5x5 views.
# In a 9x9 grid, center view is 40 (row=4, col=4).
# 5x5 center grid views are row in [2,3,4,5,6] and col in [2,3,4,5,6].
# Let's see: how many views is that? 25 views!
# Let's run a test on stack 00002.tif
import tifffile as tif
import cv2
from pathlib import Path

stack_path = Path(r'D:\BBNC\Dataset\20251222\checkboard_remap\00002.tif')
stack = tif.imread(stack_path)
n_views = len(stack)

# Detect corners in center view (40)
gray_center = stack[40]
ok_c, center_corners = cv2.findChessboardCornersSB(gray_center, (11, 8), flags=cv2.CALIB_CB_ACCURACY)
center_corners = center_corners.reshape(-1, 2)

# Select only center 5x5 views
non_center_5x5 = []
uv_offsets = []

for r in range(2, 7):
    for c in range(2, 7):
        idx = r * 9 + c
        if idx == 40:
            continue
        non_center_5x5.append(idx)
        uv_offsets.append([r - 4, c - 4])

uv_offsets = np.array(uv_offsets)

# Detect and match
values = []
for i, idx in enumerate(non_center_5x5):
    gray = stack[idx]
    ok, corners = cv2.findChessboardCornersSB(gray, (11, 8), flags=cv2.CALIB_CB_ACCURACY)
    if ok:
        corners = corners.reshape(-1, 2)
        dist_normal = np.max(np.abs(corners - center_corners))
        dist_flipped = np.max(np.abs(corners[::-1] - center_corners))
        if dist_flipped < dist_normal:
            corners = corners[::-1]
        
        disp = corners - center_corners
        uv = uv_offsets[i].astype(np.float32)
        uv_norm = np.linalg.norm(uv)
        uv_dir = uv / uv_norm
        
        norm_disp = (disp[:, 0] * uv_dir[1] + disp[:, 1] * uv_dir[0]) / uv_norm
        values.append(norm_disp)

all_disparities = np.concatenate(values)

# Get the exact projected depths for these corners in stack 00002
depth_proj_path = Path(r'D:\BBNC\Dataset\20251222\checkboard_remap\00002_z_proj.tif')
depth_proj = tif.imread(depth_proj_path)

# Sample depths (Bilinear)
def sample_depth_bilinear(depth, points):
    values = np.full((len(points),), np.nan, dtype=np.float32)
    height, width = depth.shape
    for idx, (x, y) in enumerate(points):
        xf, yf = float(x), float(y)
        if 0 <= xf < width - 1 and 0 <= yf < height - 1:
            x0, y0 = int(np.floor(xf)), int(np.floor(yf))
            x1, y1 = x0 + 1, y0 + 1
            wx, wy = xf - x0, yf - y0
            v00, v01 = depth[y0, x0], depth[y0, x1]
            v10, v11 = depth[y1, x0], depth[y1, x1]
            if np.all(np.isfinite([v00, v01, v10, v11])):
                values[idx] = (1.0 - wx) * (1.0 - wy) * v00 + wx * (1.0 - wy) * v01 + (1.0 - wx) * wy * v10 + wx * wy * v11
    return values

sampled_depths = sample_depth_bilinear(depth_proj, center_corners)
all_depths = np.tile(sampled_depths, len(non_center_5x5))

# Fit and calculate RMSE
mask = np.isfinite(all_depths) & np.isfinite(all_disparities)
zs = all_depths[mask]
ds = all_disparities[mask]

popt = np.polyfit(1.0 / zs, ds, 1)
a, c = popt
rmse = np.sqrt(np.mean((ds - (a / zs + c)) ** 2))
print("Python 5x5 center views RMSE on stack 00002:", rmse)
