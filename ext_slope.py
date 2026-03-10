import os
import glob
import numpy as np
import tifffile

# =========================================================
# 主流程：提取 Slope Map, Bias Map, Fit Map 等基础变量
# =========================================================
def main():
    # ---------------------------------------------------------
    # 1. 路径设置与数据加载
    # ---------------------------------------------------------
    rootpath = r'E:\rawdata\20251203\sum'
    output_dir = os.path.dirname(rootpath) # 统一输出到上一级目录
    
    filenames = sorted(glob.glob(os.path.join(rootpath, '*.tif')))
    exposure_time = np.arange(1, 21, dtype=np.float32)
    num_exp = len(exposure_time)

    print('Loading images...')
    info = tifffile.imread(filenames[0])
    H, W = info.shape
    pixels = np.zeros((H, W, num_exp), dtype=np.float32)

    for i, filename in enumerate(filenames):
        if i >= num_exp: 
            break
        pixels[:, :, i] = tifffile.imread(filename).astype(np.float32)

    sat_threshold = 250
    low_threshold = 10
    linear_R2_thresh = 0.99

    # ---------------------------------------------------------
    # 2. 向量化预计算 Start / Saturation 索引
    # ---------------------------------------------------------
    print('\nCalculating indices vectorized...')
    pixels_flat = pixels.reshape(-1, num_exp)
    num_pixels = pixels_flat.shape[0]

    is_above_low = pixels_flat > low_threshold
    is_saturated = pixels_flat >= sat_threshold

    valid_start = is_above_low.any(axis=1)
    idx_start = np.argmax(is_above_low, axis=1)
    idx_start[~valid_start] = -1  

    valid_sat = is_saturated.any(axis=1)
    idx_sat = np.argmax(is_saturated, axis=1)
    idx_sat[~valid_sat] = num_exp

    valid_pixel_mask = (idx_start >= 0) & (idx_start < idx_sat)

    # ---------------------------------------------------------
    # 3. 分组批量线性回归
    # ---------------------------------------------------------
    print('\nPerforming grouped linear regression...')
    slope_flat = np.zeros(num_pixels, dtype=np.float32)
    bias_flat = np.zeros(num_pixels, dtype=np.float32)
    fits_flat = np.zeros(num_pixels, dtype=np.float32)
    t_min_flat = np.zeros(num_pixels, dtype=np.float32)
    t_sat_flat = np.zeros(num_pixels, dtype=np.float32)

    valid_indices = np.where(valid_pixel_mask)[0]

    if len(valid_indices) > 0:
        t_min_flat[valid_indices] = exposure_time[idx_start[valid_indices]]
        sat_display_idx = np.clip(idx_sat[valid_indices], 0, num_exp - 1)
        t_sat_flat[valid_indices] = exposure_time[sat_display_idx]

    range_pairs = np.column_stack((idx_start[valid_indices], idx_sat[valid_indices]))
    unique_pairs, group_idx = np.unique(range_pairs, axis=0, return_inverse=True)
    print(f'Found {len(unique_pairs)} unique exposure ranges for regression.')

    for k in range(len(unique_pairs)):
        s_idx, sat_idx = unique_pairs[k, 0], unique_pairs[k, 1] 
        if (sat_idx - s_idx) < 3:
            continue
            
        current_group_mask = (group_idx == k)
        pixel_indices = valid_indices[current_group_mask]
        
        t_lin = exposure_time[s_idx : sat_idx]
        Y_group = pixels_flat[pixel_indices, s_idx : sat_idx]
        X_design = np.column_stack((t_lin, np.ones(len(t_lin), dtype=np.float32)))
        
        Beta, _, _, _ = np.linalg.lstsq(X_design, Y_group.T, rcond=None)
        slopes = Beta[0, :]
        intercepts = Beta[1, :]
        
        Y_pred = (X_design @ Beta).T 
        Y_mean = np.mean(Y_group, axis=1, keepdims=True)
        SS_res = np.sum((Y_group - Y_pred)**2, axis=1)
        SS_tot = np.sum((Y_group - Y_mean)**2, axis=1)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            R2 = 1.0 - SS_res / SS_tot
        R2[np.isnan(R2)] = 0.0 
        
        fits_flat[pixel_indices] = R2
        slope_flat[pixel_indices] = slopes
        bias_flat[pixel_indices] = intercepts

    # ---------------------------------------------------------
    # 4. 还原矩阵并保存基础 Map
    # ---------------------------------------------------------
    print('\nReshaping and saving base maps...')
    slope_map = slope_flat.reshape((H, W))
    bias_map = bias_flat.reshape((H, W))
    fits_map = fits_flat.reshape((H, W))

    error_map = (slope_map > 30) | (slope_map < 10) | (fits_map < 0.99)
    
    slope_path = os.path.join(output_dir, 'slope_map.tif')
    bias_path = os.path.join(output_dir, 'bias_map.tif')
    fits_path = os.path.join(output_dir, 'fits_map.tif')
    
    tifffile.imwrite(slope_path, slope_map.astype(np.float32))
    tifffile.imwrite(bias_path, bias_map.astype(np.float32))
    tifffile.imwrite(fits_path, fits_map.astype(np.float32))
    
    print(f"Saved: {slope_path}")
    print(f"Saved: {bias_path}")
    print(f"Saved: {fits_path}")

    print('\nAll base maps extracted successfully!')

if __name__ == '__main__':
    main()
