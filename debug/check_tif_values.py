import tifffile as tiff
import cv2
import numpy as np

# Load the TIF file which is 81-view float32 stack
stack = tiff.imread(r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_remapped.tif")
print("TIF stack shape:", stack.shape)
print("TIF stack min/max/mean:", stack.min(), stack.max(), stack.mean())

# View 40 is the center view
view40 = stack[40]
print("View 40 min/max/mean:", view40.min(), view40.max(), view40.mean())

# Save correct PNG
scaled = np.clip(view40 * 255.0, 0.0, 255.0)
bgr = (scaled + 0.5).astype(np.uint8)
cv2.imwrite(r"d:\BBNC\LF_calibration_v2\debug\preview_preprocess\checkerboard_00002_center_view_fixed.png", bgr)
print("Saved fixed PNG successfully!")
