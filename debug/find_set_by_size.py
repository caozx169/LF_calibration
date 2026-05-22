from scipy.io import loadmat
import numpy as np

mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camCoord = mat["camCoord"]

# Target sizes from OpenCV on 00002
target_w = 935.50 - 148.00  # 787.50
target_h = 676.11 - 125.00  # 551.11

print("Searching for block matching sizes: Width=787.50, Height=551.11")
for i in range(len(camCoord) // 88):
    block_pts = camCoord[i*88 : (i+1)*88]
    min_x, max_x = np.min(block_pts[:, 0]), np.max(block_pts[:, 0])
    min_y, max_y = np.min(block_pts[:, 1]), np.max(block_pts[:, 1])
    
    w = max_x - min_x
    h = max_y - min_y
    
    diff_w = abs(w - target_w)
    diff_h = abs(h - target_h)
    total_diff = diff_w + diff_h
    
    if total_diff < 15.0:
        print(f"--> Block {i+1:02d}: size = ({w:.2f}, {h:.2f}), DIFF = ({diff_w:.2f}, {diff_h:.2f}) - MATCH candidate!")
    else:
        print(f"    Block {i+1:02d}: size = ({w:.2f}, {h:.2f}), DIFF = ({diff_w:.2f}, {diff_h:.2f})")
