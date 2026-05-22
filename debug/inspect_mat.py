from scipy.io import loadmat
import numpy as np

mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
print("Keys in iniCamPose.mat:")
for k, v in mat.items():
    if not k.startswith("__"):
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape {v.shape}, dtype {v.dtype}")
        else:
            print(f"  {k}: {type(v)}")
