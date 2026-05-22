from scipy.io import loadmat
import numpy as np

mat_path = r"D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat"
mat = loadmat(mat_path)
camParams = mat["camParams"]

# camParams is a MATLAB object array, let's look at its fields
print("camParams structure fields and types:")
if isinstance(camParams, np.ndarray):
    print("Shape:", camParams.shape)
    print("Dtype:", camParams.dtype)
