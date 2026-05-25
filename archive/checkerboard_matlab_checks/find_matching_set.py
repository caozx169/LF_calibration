from scipy.io import loadmat
import numpy as np

mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]

# Target stats from OpenCV
target_mean = np.array([540.73, 400.16])

print("Searching for the set that matches the OpenCV corners of 00002:")
best_set = -1
best_diff = 999.0

for i in range(40):
    corners_set = camCoord[i*88 : (i+1)*88]
    mean_x = np.mean(corners_set[:, 0])
    mean_y = np.mean(corners_set[:, 1])
    diff = np.sqrt((mean_x - target_mean[0])**2 + (mean_y - target_mean[1])**2)
    
    # Check if ranges are also very close
    min_x, max_x = np.min(corners_set[:, 0]), np.max(corners_set[:, 0])
    min_y, max_y = np.min(corners_set[:, 1]), np.max(corners_set[:, 1])
    
    # We want to find the one with the smallest difference
    if diff < best_diff:
        best_diff = diff
        best_set = i + 1
        
    print(f"Set {i+1:02d}: mean=({mean_x:.2f}, {mean_y:.2f}), diff={diff:.2f} | x_range=[{min_x:.2f}, {max_x:.2f}], y_range=[{min_y:.2f}, {max_y:.2f}]")

print(f"\nBest matching Set is Set {best_set} with mean difference of {best_diff:.4f} pixels!")
