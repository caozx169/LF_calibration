import os
import numpy as np
import cv2
import tifffile as tiff
from tqdm import tqdm
import matplotlib.pyplot as plt

# =========================================================
# 参数设置
# =========================================================
SLOPE_MAP_PATH = r'E:\rawdata\20251203\slope_map.tif'

TEMPLATE_SIZE = 9
RADIUS = TEMPLATE_SIZE / 2 - 0.5

REFINE_SIZE = 11
REFINE_RADIUS = REFINE_SIZE // 2

# 峰值检测参数（可以微调）
CORR_THRESHOLD = 0.5
NMS_SIZE = TEMPLATE_SIZE  # 非极大值抑制窗口

# =========================================================
# 工具函数
# =========================================================
def calc_circ_mask(sz, radius):
    """生成理想圆模板"""
    y, x = np.ogrid[-sz//2+1 : sz//2+1, -sz//2+1 : sz//2+1]
    mask = (x**2 + y**2 <= radius**2).astype(np.float32)
    return mask


def fit_circle_algebraic(patch):
    """局部加权最小二乘圆拟合"""
    h, w = patch.shape

    # 1. 平滑 + Sobel
    smooth = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0.8)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    max_g = grad_mag.max()
    if max_g < 1e-5:
        return 0, 0, 0, False

    # 2. 边缘点
    mask = grad_mag > (max_g * 0.2)
    yy, xx = np.mgrid[:h, :w]
    ex = xx[mask].astype(np.float64)
    ey = yy[mask].astype(np.float64)
    ew = grad_mag[mask].astype(np.float64)

    if len(ex) < 5:
        return 0, 0, 0, False

    # 3. 加权代数拟合
    A = np.column_stack([2 * ex, 2 * ey, np.ones(len(ex))])
    b = ex**2 + ey**2

    w_sqrt = np.sqrt(ew)
    A *= w_sqrt[:, None]
    b *= w_sqrt

    try:
        res, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = res[0], res[1]
        R_sq = res[2] + cx**2 + cy**2
        if R_sq <= 0:
            return 0, 0, 0, False
        return cx, cy, np.sqrt(R_sq), True
    except np.linalg.LinAlgError:
        return 0, 0, 0, False


def detect_peaks_nms(corr, threshold, nms_size):
    """阈值 + 非极大值抑制"""
    # 阈值
    mask = corr > threshold

    # 非极大值抑制
    kernel = np.ones((nms_size, nms_size), np.uint8)
    local_max = corr == cv2.dilate(corr, kernel)

    peak_mask = mask & local_max
    ys, xs = np.where(peak_mask)

    return ys, xs


def process_full_image(I):
    """全图检测流程"""
    H, W = I.shape

    print("生成模板...")
    template = calc_circ_mask(TEMPLATE_SIZE, RADIUS)

    print("全图模板匹配...")
    corr = cv2.matchTemplate(I, template, cv2.TM_CCOEFF_NORMED)

    print("峰值检测...")
    peak_ys, peak_xs = detect_peaks_nms(corr, CORR_THRESHOLD, NMS_SIZE)

    print(f"粗检测数量: {len(peak_xs)}")

    results = []

    # corr坐标 → 原图中心坐标偏移
    offset = TEMPLATE_SIZE // 2

    total_peaks = len(peak_xs)
    print("开始11x11精拟合...")

    for py, px in tqdm(
            zip(peak_ys, peak_xs),
            total=total_peaks,
            desc="11x11 circle fitting",
            ncols=80):
        ry = py + offset
        rx = px + offset

        # 边界检查
        if ry - REFINE_RADIUS < 0 or ry + REFINE_RADIUS >= H or \
           rx - REFINE_RADIUS < 0 or rx + REFINE_RADIUS >= W:
            continue

        patch = I[
            ry - REFINE_RADIUS : ry + REFINE_RADIUS + 1,
            rx - REFINE_RADIUS : rx + REFINE_RADIUS + 1
        ]

        cx_local, cy_local, R, success = fit_circle_algebraic(patch)

        if success:
            fx = (rx - REFINE_RADIUS) + cx_local
            fy = (ry - REFINE_RADIUS) + cy_local
        else:
            fx, fy, R = rx, ry, 0.0

        results.append((rx, ry, fx, fy, R, success))

    print(f"精拟合完成，有效点数: {len(results)}")
    return results

def visualize_rois(I, results, output_name='roi_check.png'):
    """从全图结果中提取5个ROI进行可视化（与原脚本风格一致）"""
    H, W = I.shape
    half_box = 50  # ROI大小 = 100x100

    # 五个位置
    margin = 100
    positions = {
        'Center': (H // 2, W // 2),
        'TopLeft': (margin, margin),
        'TopRight': (margin, W - margin),
        'BottomLeft': (H - margin, margin),
        'BottomRight': (H - margin, W - margin)
    }

    # 转成数组方便筛选
    results_np = np.array(results, dtype=float)
    # columns: rx, ry, fx, fy, R, success

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes_flat = axes.ravel()

    # =====================================================
    # Overview
    # =====================================================
    disp_overview = cv2.resize(I, (W//10, H//10))
    vmin, vmax = np.percentile(disp_overview[disp_overview > 0], [1, 99])
    disp_overview = np.clip((disp_overview - vmin)/(vmax - vmin + 1e-8), 0, 1)

    ax0 = axes_flat[0]
    ax0.imshow(disp_overview, cmap='gray')
    ax0.set_title('Overview')
    ax0.axis('off')

    # =====================================================
    # 每个ROI
    # =====================================================
    idx = 1
    for name, (cy, cx) in positions.items():

        # Overview标点
        ax0.plot(cx//10, cy//10, 'rs', markersize=8)
        ax0.annotate(name, (cx//10, cy//10), color='red', fontsize=10)

        # ROI范围
        y1 = max(0, cy - half_box)
        y2 = min(H, cy + half_box)
        x1 = max(0, cx - half_box)
        x2 = min(W, cx + half_box)

        I_crop = I[y1:y2, x1:x2]
        crop_h, crop_w = I_crop.shape

        # ROI归一化
        vmin, vmax = np.percentile(I_crop, [1, 99])
        disp_crop = np.clip((I_crop - vmin)/(vmax - vmin + 1e-8), 0, 1)

        ax = axes_flat[idx]
        ax.imshow(disp_crop, cmap='gray',
                  extent=[-0.5, crop_w-0.5, crop_h-0.5, -0.5])

        # =================================================
        # 从全图结果筛选落在ROI里的点
        # =================================================
        mask = (
            (results_np[:,0] >= x1) &
            (results_np[:,0] <  x2) &
            (results_np[:,1] >= y1) &
            (results_np[:,1] <  y2)
        )

        roi_pts = results_np[mask]

        for rx, ry, fx, fy, R, success in roi_pts:
            # 转ROI坐标
            rx_l = rx - x1
            ry_l = ry - y1
            fx_l = fx - x1
            fy_l = fy - y1

            # 粗中心（蓝）
            ax.plot(rx_l, ry_l, 'b.', markersize=6)

            if success:
                # 精中心（红）
                ax.plot(fx_l, fy_l, 'r+', markersize=8, markeredgewidth=1.5)

                # 半径（青）
                circle = plt.Circle((fx_l, fy_l), R,
                                    color='cyan',
                                    fill=False,
                                    linestyle='--',
                                    linewidth=1)
                ax.add_patch(circle)

                # 漂移连线（绿）
                ax.plot([rx_l, fx_l], [ry_l, fy_l], 'g-', alpha=0.4)

        ax.set_xlim(-0.5, crop_w-0.5)
        ax.set_ylim(crop_h-0.5, -0.5)
        ax.set_title(name)
        ax.axis('off')

        idx += 1

    plt.tight_layout()
    plt.savefig(output_name, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"ROI可视化已保存: {output_name}")

def save_centers_npy(results, output_path='mla_centers.npy'):
    """
    将检测结果转换为规则网格并保存为 (N_rows, N_cols, 2)
    格式: [:,:,0]=y, [:,:,1]=x
    v3版: Y轴动态聚类分行 + X轴聚类分列，彻底解决累积误差导致的空列问题
    """
    pts = []
    for rx, ry, fx, fy, R, success in results:
        if success:
            pts.append([fy, fx])
            
    pts = np.array(pts, dtype=np.float32)
    if len(pts) == 0:
        return
        
    # -------------------------------------------------
    # 1. 自动估算垂直(Y)和水平(X)的 Pitch
    # -------------------------------------------------
    y_sorted = np.sort(pts[:, 0])
    y_diffs = np.diff(y_sorted)
    row_pitch = np.median(y_diffs[y_diffs > 5.0]) if len(y_diffs[y_diffs > 5.0]) > 0 else 10.0

    x_sorted = np.sort(pts[:, 1])
    x_diffs = np.diff(x_sorted)
    col_pitch = np.median(x_diffs[x_diffs > 5.0]) if len(x_diffs[x_diffs > 5.0]) > 0 else 10.0

    # -------------------------------------------------
    # 2. Y轴聚类划分行
    # -------------------------------------------------
    pts_y_sorted = pts[np.argsort(pts[:, 0])]
    rows = []
    current_row = [pts_y_sorted[0]]
    current_y_mean = pts_y_sorted[0, 0]
    row_tol = row_pitch * 0.4  # 容忍度设为间距的40%

    for pt in pts_y_sorted[1:]:
        if abs(pt[0] - current_y_mean) <= row_tol:
            current_row.append(pt)
            current_y_mean = np.mean([p[0] for p in current_row])
        else:
            rows.append(np.array(current_row))
            current_row = [pt]
            current_y_mean = pt[0]
            
    if current_row:
        rows.append(np.array(current_row))

    N_rows = len(rows)

    # -------------------------------------------------
    # 3. X轴聚类划分列 (解决空列的核心逻辑)
    # -------------------------------------------------
    # 提取所有的 X 坐标，寻找实际存在的列的“中心位置”
    cols_x = []
    current_col_x = [x_sorted[0]]
    col_tol = col_pitch * 0.4

    for x_val in x_sorted[1:]:
        if abs(x_val - np.mean(current_col_x)) <= col_tol:
            current_col_x.append(x_val)
        else:
            cols_x.append(np.mean(current_col_x))
            current_col_x = [x_val]
            
    if current_col_x:
        cols_x.append(np.mean(current_col_x))
        
    cols_x = np.array(cols_x)
    N_cols = len(cols_x)
    print(f"聚类检测到网格规模: 行 {N_rows} x 列 {N_cols}")

    # -------------------------------------------------
    # 4. 根据最近邻分配到网格
    # -------------------------------------------------
    centers = np.full((N_rows, N_cols, 2), np.nan, dtype=np.float32)

    for i, row in enumerate(rows):
        for pt in row:
            y, x = pt
            # 找当前 x 离哪个聚类列中心最近，就分到哪一列
            col_idx = np.argmin(np.abs(cols_x - x))
            centers[i, col_idx] = [y, x]

    # -------------------------------------------------
    # 5. 清理完全为空的边缘行列并保存
    # -------------------------------------------------
    valid_row_mask = ~np.all(np.isnan(centers[:,:,0]), axis=1)
    valid_col_mask = ~np.all(np.isnan(centers[:,:,0]), axis=0)
    
    if np.any(valid_row_mask) and np.any(valid_col_mask):
        valid_rows_idx = np.where(valid_row_mask)[0]
        valid_cols_idx = np.where(valid_col_mask)[0]
        centers = centers[
            valid_rows_idx[0] : valid_rows_idx[-1] + 1, 
            valid_cols_idx[0] : valid_cols_idx[-1] + 1, 
            :
        ]

    np.save(output_path, centers)
    print(f"最终网格尺寸: {centers.shape}，已保存至 {output_path}")
    return centers


def fit_global_lattice(centers):
    """
    利用局部检测结果拟合全局完美晶格，自动填补 NaN 空洞
     centers: (N_rows, N_cols, 2) 包含 [y, x]，有 NaN
    """
    print("\n--- 开始全局晶格拟合 ---")
    Nr, Nc = centers.shape[:2]

    # 1. 提取所有有效点的坐标和对应的行列索引
    valid_mask = ~np.isnan(centers[:, :, 0])
    i_idx, j_idx = np.where(valid_mask)
    
    y_valid = centers[i_idx, j_idx, 0]
    x_valid = centers[i_idx, j_idx, 1]

    # 2. 最小二乘法拟合 X 轴: X = X0 + j * Px
    # 构建超定方程组的矩阵 A_x: [1, j]
    A_x = np.vstack([np.ones_like(j_idx), j_idx]).T
    res_x, _, _, _ = np.linalg.lstsq(A_x, x_valid, rcond=None)
    X0, Px = res_x[0], res_x[1]

    # 3. 最小二乘法拟合 Y 轴: Y = Y0 + i * Py
    # 构建超定方程组的矩阵 A_y: [1, i]
    A_y = np.vstack([np.ones_like(i_idx), i_idx]).T
    res_y, _, _, _ = np.linalg.lstsq(A_y, y_valid, rcond=None)
    Y0, Py = res_y[0], res_y[1]

    print(f"完美晶格参数:")
    print(f"X原点: {X0:.2f} px, X间距(Px): {Px:.3f} px")
    print(f"Y原点: {Y0:.2f} px, Y间距(Py): {Py:.3f} px")

    # 4. 根据拟合出的参数，生成一张全新的无缝完美网格
    centers_ideal = np.zeros((Nr, Nc, 2), dtype=np.float32)
    for i in range(Nr):
        for j in range(Nc):
            centers_ideal[i, j, 0] = Y0 + i * Py
            centers_ideal[i, j, 1] = X0 + j * Px

    return centers_ideal, (X0, Y0, Px, Py)


def visualize_ideal_lattice_grid(slope_map, centers_ideal, output_path='mla_ideal_check.png'):
    """
    在 slope_map 上绘制全局拟合的完美晶格 (centers_ideal)
    使用 OpenCV 直接绘制，避免 Matplotlib 在超大图像上卡顿
    绿色线连接相邻点，黄色点标记交叉中心
    """
    print(f"正在使用 OpenCV 绘制并保存完美晶格至 {output_path} ...")
    H, W = slope_map.shape
    
    # 归一化图像到 [0, 255]
    vmin, vmax = np.percentile(slope_map[slope_map > 0], [1, 99])
    img_norm = np.clip((slope_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
    img_gray = (img_norm * 255).astype(np.uint8)
    
    # 转换为 RGB 方便画彩色线
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    
    Nr, Nc = centers_ideal.shape[:2]
    
    # 1. 绘制绿色连接线
    for i in range(Nr):
        for j in range(Nc):
            y1, x1 = centers_ideal[i, j]
            x1, y1 = int(round(x1)), int(round(y1))
            
            # 检查边界 (因为是数学推导的全局网格，边缘可能会有一两个像素越界)
            if not (0 <= x1 < W and 0 <= y1 < H):
                continue
            
            # 连接右侧邻居
            if j + 1 < Nc:
                y2, x2 = centers_ideal[i, j + 1]
                x2, y2 = int(round(x2)), int(round(y2))
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.line(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 1)  # 绿色 (BGR: 0, 255, 0)
            
            # 连接下方邻居
            if i + 1 < Nr:
                y2, x2 = centers_ideal[i + 1, j]
                x2, y2 = int(round(x2)), int(round(y2))
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.line(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 1)  # 绿色 (BGR: 0, 255, 0)
    
    # 2. 绘制黄色中心点
    for i in range(Nr):
        for j in range(Nc):
            y, x = centers_ideal[i, j]
            x, y = int(round(x)), int(round(y))
            
            if 0 <= x < W and 0 <= y < H:
                # 黄色点 (BGR: B=0, G=255, R=255)
                # 为了在 9k 图像上稍微明显一点，我们画一个极小的实心圆
                cv2.circle(img_rgb, (x, y), radius=1, color=(0, 255, 255), thickness=-1)
                
    # 保存结果
    cv2.imwrite(output_path, img_rgb)
    print(f"完美网格可视化已保存: {output_path}")

def visualize_distortion(slope_map, centers_local, centers_ideal, output_path='distortion_field.png', step=30):
    """
    可视化局部检测网格与理想晶格的偏差，绘制误差矢量图（加入降采样防止卡死）
    step: 降采样步长。默认30，即每 30x30 个网格抽取1个点进行可视化
    """
    print(f"绘制畸变场 (降采样步长: {step}x{step})...")
    
    # 1. 计算全局真实的最大偏差（用全量数据算，保证准确）
    full_valid = ~np.isnan(centers_local[:, :, 0])
    dx_full = centers_local[full_valid, 1] - centers_ideal[full_valid, 1]
    dy_full = centers_local[full_valid, 0] - centers_ideal[full_valid, 0]
    max_err = np.max(np.hypot(dx_full, dy_full))
    print(f"全局最大绝对位置偏差: {max_err:.2f} 像素")

    # 2. 对网格进行降采样
    centers_local_sub = centers_local[::step, ::step, :]
    centers_ideal_sub = centers_ideal[::step, ::step, :]
    
    valid_mask = ~np.isnan(centers_local_sub[:, :, 0])
    
    # 获取降采样后的有效点
    y_loc = centers_local_sub[valid_mask, 0]
    x_loc = centers_local_sub[valid_mask, 1]
    y_ide = centers_ideal_sub[valid_mask, 0]
    x_ide = centers_ideal_sub[valid_mask, 1]
    
    dx = x_loc - x_ide
    dy = y_loc - y_ide

    # 3. 开始绘图
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # ==========================================
    # 子图 1: 误差矢量场 (放大显示趋势)
    # ==========================================
    ax1 = axes[0]
    scale_factor = 10  # 将误差箭头放大10倍
    
    ax1.scatter(x_ide, y_ide, c='blue', s=4, alpha=0.5, label='Ideal Grid')
    ax1.quiver(x_ide, y_ide, dx, dy, 
               angles='xy', scale_units='xy', scale=1/scale_factor, 
               color='red', alpha=0.8, width=0.003,
               label=f'Error Vector (x{scale_factor})')
               
    ax1.set_title(f'Distortion Field (Subsampled {step}x, Scaled {scale_factor}x)')
    ax1.invert_yaxis()  # 图像坐标系 Y轴向下
    ax1.legend(loc='upper right') # 固定位置，避免 'best' 计算卡顿
    ax1.axis('equal')
    
    # ==========================================
    # 子图 2: 原始图像上的局部叠加 (同样降采样显示)
    # ==========================================
    ax2 = axes[1]
    # 对庞大的原图也进行降采样显示，避免 imshow 卡顿
    img_step = 10
    disp_img = cv2.resize(slope_map, (slope_map.shape[1]//img_step, slope_map.shape[0]//img_step))
    vmin, vmax = np.percentile(disp_img[disp_img > 0], [1, 99])
    disp_img = np.clip((disp_img - vmin)/(vmax - vmin + 1e-8), 0, 1)
    
    ax2.imshow(disp_img, cmap='gray', extent=[0, slope_map.shape[1], slope_map.shape[0], 0])
    
    ax2.scatter(x_loc, y_loc, c='red', s=15, marker='+', label='Local Detected')
    ax2.scatter(x_ide, y_ide, c='cyan', s=15, marker='.', label='Ideal Fitted')
    
    ax2.set_title(f'Overlay on Image (Subsampled)')
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"畸变对比场图已保存: {output_path}")
def visualize_centers_grid(slope_map, centers, output_path='mla_centers_check.png'):
    """
    在 slope_map 上绘制检测到的 centers 网格，保存为 PNG
    使用 OpenCV 直接绘制：红色点标记 centers，蓝色线连接相邻点
    """
    H, W = slope_map.shape
    
    # 归一化图像到 [0, 255]
    vmin, vmax = np.percentile(slope_map[slope_map > 0], [1, 99])
    img_norm = np.clip((slope_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
    img_gray = (img_norm * 255).astype(np.uint8)
    
    # 转换为 RGB
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    
    # 提取所有有效的中心点坐标
    Nr, Nc = centers.shape[:2]
    valid_mask = ~np.isnan(centers[:, :, 0])
    
    # 1. 绘制蓝色连接线（连接相邻的 centers）
    # 遍历网格，连接水平和垂直相邻的点
    for i in range(Nr):
        for j in range(Nc):
            if not valid_mask[i, j]:
                continue
            
            y1, x1 = centers[i, j]  # centers 格式: [:,:,0]=y, [:,:,1]=x
            x1, y1 = int(round(x1)), int(round(y1))
            
            # 检查边界
            if not (0 <= x1 < W and 0 <= y1 < H):
                continue
            
            # 连接右侧邻居
            if j + 1 < Nc and valid_mask[i, j + 1]:
                y2, x2 = centers[i, j + 1]
                x2, y2 = int(round(x2)), int(round(y2))
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.line(img_rgb, (x1, y1), (x2, y2), (255, 0, 0), 1)  # 蓝色 (BGR格式)
            
            # 连接下方邻居
            if i + 1 < Nr and valid_mask[i + 1, j]:
                y2, x2 = centers[i + 1, j]
                x2, y2 = int(round(x2)), int(round(y2))
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.line(img_rgb, (x1, y1), (x2, y2), (255, 0, 0), 1)  # 蓝色 (BGR格式)
    
    # 2. 绘制红色点（centers）
    for i in range(Nr):
        for j in range(Nc):
            if not valid_mask[i, j]:
                continue
            
            y, x = centers[i, j]  # centers 格式: [:,:,0]=y, [:,:,1]=x
            x, y = int(round(x)), int(round(y))
            
            if 0 <= x < W and 0 <= y < H:
                img_rgb[y, x] = [0, 0, 255]  # 红色点 (BGR格式: B=0, G=0, R=255)
    
    # 保存
    cv2.imwrite(output_path, img_rgb)
    print(f"网格可视化已保存: {output_path}")

def main():
    print("加载图像...")
    I = tiff.imread(SLOPE_MAP_PATH).astype(np.float32)
    H, W = I.shape
    print(f"图像尺寸: {W} x {H}")

    # 从 SLOPE_MAP_PATH 提取输出目录
    output_dir = os.path.dirname(SLOPE_MAP_PATH)
    if not output_dir:
        output_dir = '.'  # 如果路径中没有目录，使用当前目录
    
    print(f"输出目录: {output_dir}")

    # 1. 局部检测流程
    results = process_full_image(I)
    centers_local_path = os.path.join(output_dir, 'mla_centers_local.npy')
    centers_local = save_centers_npy(results, centers_local_path)
    
    roi_check_path = os.path.join(output_dir, 'roi_fit_check.png')
    visualize_rois(I, results, roi_check_path)
    
    if centers_local is not None:
        # 画局部原始网格 (蓝色/红色)
        centers_check_path = os.path.join(output_dir, 'mla_centers_check.png')
        visualize_centers_grid(I, centers_local, centers_check_path)
        
        # 2. 全局完美晶格拟合
        centers_ideal, lattice_params = fit_global_lattice(centers_local)
        
        # 将完美的晶格也保存为 numpy 数组供下游科学计算使用
        centers_ideal_path = os.path.join(output_dir, 'mla_centers_ideal.npy')
        np.save(centers_ideal_path, centers_ideal)
        print(f"完美晶格数据已保存: {centers_ideal_path}")
        
        # 3. 使用 OpenCV 极速绘制完美网格图 (绿色/黄色)
        ideal_check_path = os.path.join(output_dir, 'mla_ideal_check.png')
        visualize_ideal_lattice_grid(I, centers_ideal, ideal_check_path)

if __name__ == '__main__':
    main()