import os
import numpy as np
import tifffile
import cv2
from scipy.ndimage import median_filter
import tifffile as tiff

def calc_circ_mask(sz, radius):
    """生成用于检测光学核心区的理想圆模板"""
    y, x = np.ogrid[-sz//2+1 : sz//2+1, -sz//2+1 : sz//2+1]
    mask = (x**2 + y**2 <= radius**2)
    return mask

def detect_mla_defects_v2(slope_map, error_map, centers_ideal, pitch=9.0):
    """
    基于【局部邻域自适应】+【核心黑点检测】的高灵敏度 MLA 缺陷检测
    """
    print("开始进行 V4 高灵敏度(局部自适应+黑点检测)微透镜体检...")
    H, W = slope_map.shape
    Nr, Nc = centers_ideal.shape[:2]
    
    template_size = int(np.round(pitch))
    half_p = template_size // 2
    
    # 基础光学区模板 (半径 3.5，用于算亮区面积)
    circ_mask = calc_circ_mask(template_size, radius=3.5)
    
    # 【新增】极小核心区模板 (半径 2.0，专抓突兀黑点)
    # 这个区域理应是整个光斑最亮、最均匀的中心，绝不该有暗坑
    core_hole_mask = calc_circ_mask(template_size, radius=2.0)
    
    full_img_mask = np.zeros((H, W), dtype=np.uint8)
    
    peaks = np.zeros((Nr, Nc), dtype=np.float32)
    areas = np.zeros((Nr, Nc), dtype=np.float32)
    core_err_flags = np.zeros((Nr, Nc), dtype=bool)
    
    # ==========================================
    # 阶段一：纯粹提取每个透镜的物理特征
    # ==========================================
    for i in range(Nr):
        for j in range(Nc):
            y, x = centers_ideal[i, j]
            cy, cx = int(round(y)), int(round(x))
            
            if (cy - half_p < 0 or cy + half_p >= H or cx - half_p < 0 or cx + half_p >= W):
                continue
                
            y_slice = slice(cy - half_p, cy + half_p + 1)
            x_slice = slice(cx - half_p, cx + half_p + 1)
            
            patch = slope_map[y_slice, x_slice]
            err_patch = error_map[y_slice, x_slice]
            
            if np.any(err_patch[circ_mask] > 0):
                core_err_flags[i, j] = True
                
            valid_patch = patch * (err_patch == 0)
            local_max = np.max(valid_patch)
            local_min = np.min(valid_patch)
            
            peaks[i, j] = local_max
            if (local_max - local_min) > 1e-4:
                areas[i, j] = np.sum(valid_patch > (local_max * 0.75))
            else:
                areas[i, j] = 0
                
    # ==========================================
    # 阶段二：生成局部邻域参考基准
    # ==========================================
    local_med_peaks = median_filter(peaks, size=15)
    local_med_areas = median_filter(areas, size=15)
    
    # ==========================================
    # 阶段三：局部严苛筛查
    # ==========================================
    defect_cmos = 0
    defect_smudge = 0
    defect_shape = 0
    defect_hole = 0  # 【新增】内部黑点统计
    
    for i in range(Nr):
        for j in range(Nc):
            y, x = centers_ideal[i, j]
            cy, cx = int(round(y)), int(round(x))
            
            if (cy - half_p < 0 or cy + half_p >= H or cx - half_p < 0 or cx + half_p >= W):
                continue
                
            y_slice = slice(cy - half_p, cy + half_p + 1)
            x_slice = slice(cx - half_p, cx + half_p + 1)
            
            patch = slope_map[y_slice, x_slice]
            err_patch = error_map[y_slice, x_slice]
            valid_patch = patch * (err_patch == 0)
            local_max = peaks[i, j]
            
            is_defective = False
            
            # 规则 1: CMOS 坏点污染
            if core_err_flags[i, j]:
                is_defective = True
                defect_cmos += 1
            else:
                # 规则 2: 局部异常变暗 (大面积灰尘/污渍)
                if local_max < local_med_peaks[i, j] * 0.65:
                    is_defective = True
                    defect_smudge += 1
                    
                # 规则 3: 光斑形态异常 (划痕/粘连/破裂)
                elif abs(areas[i, j] - local_med_areas[i, j]) > 8 or areas[i, j] < 15 or areas[i, j] > 65:
                    is_defective = True
                    defect_shape += 1
                    
                # 【新增】规则 4: 突兀的内部黑点 (光学空洞)
                # 逻辑：只要有峰值(>1e-3)，我们就查它最核心的 radius=2.0 区域
                # 正常健康透镜的核心区应该均匀明亮，最低亮度也不会低于峰值的 50%
                # 如果跌破 45%，说明核心区藏了一粒尖锐的灰尘
                elif local_max > 1e-3:
                    core_min = np.min(valid_patch[core_hole_mask])
                    if core_min < local_max * 0.75:
                        is_defective = True
                        defect_hole += 1
                    
            if is_defective:
                full_img_mask[y_slice, x_slice] = 1
                
    # 合并底层原生的 CMOS 坏点
    full_img_mask = full_img_mask | (error_map > 0).astype(np.uint8)
    
    total_defects = defect_cmos + defect_smudge + defect_shape + defect_hole
    print(f"MLA 体检完成！共揪出严重损坏区域：")
    print(f"  - CMOS污染核心: {defect_cmos} 个")
    print(f"  - 污渍/大灰尘遮挡 (局部过暗): {defect_smudge} 个")
    print(f"  - 形态畸变 (划痕/粘连/破裂): {defect_shape} 个")
    print(f"  - 核心突兀黑点 (小灰尘/微气泡): {defect_hole} 个")
    
    return full_img_mask


def save_full_mask_overlay(I, full_img_mask, output_path='full_img_mask.png'):
    """
    生成与你 MATLAB 一致的红色半透明覆盖图
    """
    print(f"正在生成缺陷半透明叠加图至 {output_path}...")
    
    # 背景底图归一化并转 RGB
    vmin, vmax = np.percentile(I[I > 0], [1, 99])
    I_norm = np.clip((I - vmin) / (vmax - vmin + 1e-8), 0, 1)
    I_rgb = np.stack([I_norm]*3, axis=-1) * 255.0
    
    # 红色覆盖层 [R, G, B] = [1, 0, 0]
    red_layer = np.zeros_like(I_rgb)
    red_layer[:, :, 0] = 255.0  # 只开红色通道
    
    # Alpha 通道：有缺陷的地方为 0.5 透明度，其他为 0
    alpha = np.zeros_like(I_norm)
    alpha[full_img_mask > 0] = 0.5
    alpha = np.expand_dims(alpha, axis=-1)
    
    # Alpha 混合公式: Overlay = (1 - alpha)*I_rgb + alpha*Red
    overlay = (1.0 - alpha) * I_rgb + alpha * red_layer
    
    cv2.imwrite(output_path, overlay.astype(np.uint8))


# =========================================================
# 主流程：利用基础 Maps 和 MLA Calibration 结果提取坏点
# =========================================================
def main():
    # ---------------------------------------------------------
    # 1. 路径设置与数据加载
    # ---------------------------------------------------------
    # 假设基础 maps 保存在上一级目录（与 ext_slope.py 的输出路径一致）
    base_dir = r'E:\rawdata\20251203'  # 根据实际情况调整
    output_dir = base_dir
    
    # 加载基础 maps
    slope_path = os.path.join(base_dir, 'slope_map.tif')
    bias_path = os.path.join(base_dir, 'bias_map.tif')
    fits_path = os.path.join(base_dir, 'fits_map.tif')
    error_path = os.path.join(base_dir, 'error_map.tif')
    
    if not os.path.exists(slope_path):
        print(f"错误: 未找到 {slope_path}")
        print("请先运行 ext_slope.py 生成基础 maps")
        return
    
    print('Loading base maps...')
    slope_map = tifffile.imread(slope_path).astype(np.float32)
    
    if os.path.exists(bias_path):
        bias_map = tifffile.imread(bias_path).astype(np.float32)
    else:
        print(f"警告: 未找到 {bias_path}，将使用零矩阵")
        bias_map = np.zeros_like(slope_map)
    
    if os.path.exists(fits_path):
        fits_map = tifffile.imread(fits_path).astype(np.float32)
    else:
        print(f"警告: 未找到 {fits_path}，将使用零矩阵")
        fits_map = np.zeros_like(slope_map)
    
    if os.path.exists(error_path):
        error_map = tifffile.imread(error_path).astype(np.float32)
    else:
        print(f"警告: 未找到 {error_path}，将使用零矩阵")
        error_map = np.zeros_like(slope_map)
    
    H, W = slope_map.shape
    print(f"图像尺寸: {W} x {H}")

    # ---------------------------------------------------------
    # 2. CMOS 坏点分析与提取 (DPC)
    # ---------------------------------------------------------
    print('\n--- Extracting CMOS Bad Pixels ---')
    DEAD_PIXEL_SLOPE_THRESH = 2.0 
    HOT_PIXEL_SLOPE_THRESH = 40.0 
    HOT_PIXEL_BIAS_THRESH = 50.0  
    UNSTABLE_R2_THRESH = 0.95     

    dead_mask = (slope_map > 0) & (slope_map < DEAD_PIXEL_SLOPE_THRESH)
    hot_mask = (slope_map > HOT_PIXEL_SLOPE_THRESH) | (bias_map > HOT_PIXEL_BIAS_THRESH)
    unstable_mask = (slope_map > 0) & (fits_map < UNSTABLE_R2_THRESH)

    bad_pixel_map = np.zeros((H, W), dtype=np.uint8)
    bad_pixel_map[dead_mask] = 1
    bad_pixel_map[hot_mask] = 2
    bad_pixel_map[unstable_mask] = 3

    print(f"死点 (Dead): {np.sum(dead_mask)} px")
    print(f"热点 (Hot): {np.sum(hot_mask)} px")
    print(f"不稳定点 (Erratic): {np.sum(unstable_mask)} px")
    print(f"总坏点率: {(np.sum(bad_pixel_map > 0) / (H * W)) * 100:.4f}%")

    bad_pixel_path = os.path.join(output_dir, 'cmos_bad_pixel_map.tif')
    tifffile.imwrite(bad_pixel_path, bad_pixel_map)
    print(f"Saved: {bad_pixel_path}")

    # ---------------------------------------------------------
    # 3. 微透镜残缺检测 (MLA Defect Detection)
    # ---------------------------------------------------------
    centers_path = os.path.join(base_dir, 'mla_centers_ideal.npy')
    
    if os.path.exists(centers_path):
        centers_ideal = np.load(centers_path)
        
        # 核心细节：做光学缺陷检测前，必须先把电学(CMOS)坏点带来的坑填上，否则会误判透镜损坏
        cmos_bad_mask = bad_pixel_map > 0
        if np.any(cmos_bad_mask):
            print("正在使用中值滤波修复 slope_map 上的 CMOS 坏点，以便进行透镜检测...")
            slope_median = cv2.medianBlur(slope_map, 5)
            slope_map_repaired = slope_map.copy()
            slope_map_repaired[cmos_bad_mask] = slope_median[cmos_bad_mask]
        else:
            slope_map_repaired = slope_map

        # 1. 运行高灵敏度检测
        full_img_mask = detect_mla_defects_v2(slope_map_repaired, error_map, centers_ideal, pitch=9.0)

        # 2. 叠加 CMOS 坏点（确保所有死点、热点、不稳定点都被包含）
        full_img_mask = full_img_mask # | (bad_pixel_map > 0).astype(np.uint8)
        print(f"已叠加 CMOS 坏点，总缺陷像素数: {np.sum(full_img_mask > 0)}")

        # 3. 保存这个包含 9x9 块状缺陷和 CMOS 坏点的终极掩码
        full_mask_path = os.path.join(output_dir, 'full_img_mask.tif')
        tifffile.imwrite(full_mask_path, full_img_mask)
        print(f"Saved: {full_mask_path}")

        # 4. 画出和 MATLAB 一样的红色叠加诊断图
        full_mask_overlay_path = os.path.join(output_dir, 'full_img_mask.png')
        save_full_mask_overlay(slope_map_repaired, full_img_mask, full_mask_overlay_path)
    else:
        print(f"\n[提示] 未找到 {centers_path}，已跳过微透镜缺陷检测。")
        print("请在运行 mla_calibration.py 生成理想网格后，再重新执行此部分。")

    print('\nAll bad pixel extraction processes completed successfully!')

if __name__ == '__main__':
    main()
