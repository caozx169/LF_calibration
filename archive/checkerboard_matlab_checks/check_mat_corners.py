from scipy.io import loadmat
import numpy as np

mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]
print("camCoord shape:", camCoord.shape)

# Let's inspect the first few sets of 88 corners
for i in range(10):
    corners_set = camCoord[i*88 : (i+1)*88]
    mean_x = np.mean(corners_set[:, 0])
    mean_y = np.mean(corners_set[:, 1])
    min_x, max_x = np.min(corners_set[:, 0]), np.max(corners_set[:, 0])
    min_y, max_y = np.min(corners_set[:, 1]), np.max(corners_set[:, 1])
    print(f"Set {i+1} (idx {i*88}-{ (i+1)*88 }): mean=({mean_x:.2f}, {mean_y:.2f}), x_range=[{min_x:.2f}, {max_x:.2f}], y_range=[{min_y:.2f}, {max_y:.2f}]")
