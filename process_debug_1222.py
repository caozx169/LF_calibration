import os
import cv2
import tifffile as tiff
import numpy as np
from loguru import logger

import PyMps as mps


def extract_selected_subapertures(balanced_raw, centers_npy, dvs, dus, flip_h=False, flip_w=False):
    """
    基于标定中心的子孔径精准提取：只提取指定的视角序列
    """
    centers = np.load(centers_npy) if isinstance(centers_npy, str) else centers_npy
    N_rows, N_cols, _ = centers.shape
    
    center_y = centers[:, :, 0].astype(np.float32)
    center_x = centers[:, :, 1].astype(np.float32)
    
    N_views = len(dvs)
    sub_views = np.zeros((N_views, N_rows, N_cols), dtype=np.float32)
    H, W = balanced_raw.shape[:2]
    for i in range(N_views):
        # Normal
        sample_y = center_y + dvs[i] if not flip_h else np.flip(center_y - dvs[i], axis=0)
        sample_x = center_x + dus[i] if not flip_w else np.flip(center_x - dus[i], axis=1)
        sub_img = cv2.remap(balanced_raw, 
                            sample_x, 
                            sample_y, 
                            interpolation=cv2.INTER_LINEAR, 
                            borderMode=cv2.BORDER_REPLICATE)
        
        sub_views[i] = sub_img
            
    return sub_views


def fill_nan_weighted(arr):
    """
    使用 OpenCV filter2D 和 8 邻域距离加权均值填补 NaN，速度极快
    """
    kernel = np.array([
        [1/np.sqrt(2), 1.0, 1/np.sqrt(2)],
        [1.0,          0.0, 1.0],
        [1/np.sqrt(2), 1.0, 1/np.sqrt(2)]
    ], dtype=np.float32)

    ndim = arr.ndim
    
    if ndim == 2:
        valid = (~np.isnan(arr)).astype(np.float32)
        arr0 = np.nan_to_num(arr, nan=0.0)
        
        # 使用 OpenCV 底层 C++ 加速卷积
        weighted_sum = cv2.filter2D(arr0, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        weight_sum = cv2.filter2D(valid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        
        out = arr.copy()
        mask = (weight_sum > 0) & np.isnan(arr)
        out[mask] = weighted_sum[mask] / weight_sum[mask]
        return out
        
    elif ndim == 3:
        out = arr.copy()
        for i in range(arr.shape[0]):
            out[i] = fill_nan_weighted(arr[i])
        return out
            
    elif ndim == 4:
        out = arr.copy()
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                out[i, j] = fill_nan_weighted(arr[i, j])
        return out
    else:
        raise ValueError(f"不支持 {ndim}D 数组，只支持 2D/3D/4D")


def process_mpdat(mpdat_path):
    mpdat, colorrange = mps.Uitls_LoadLoaclMpdata(bytes(mpdat_path, 'utf-8'))
    mps.Uitls_PostProcessRemoveBurrps(mpdat)
    mpdat = mps.Uitls_ConvertTFloat3DDataFrame(mpdat)
    ans = mps.Np_MatPoints_Create_MpFpc(mpdat)
    depth = ans[:, :, -1]
    depth = 1500 - depth
    x = ans[:, :, -3]
    y = ans[:, :, -2]
    img = ans[:, :, 0]
    return img, depth, x, y


def build_center_grid_viewidxs(Nnum, grid_size=5):
    if grid_size <= 0 or grid_size > Nnum:
        raise ValueError(f"grid_size 非法: {grid_size}")

    start = (Nnum - grid_size) // 2
    end = start + grid_size
    viewidxs = []
    for v in range(start, end):
        for u in range(start, end):
            viewidxs.append(v * Nnum + u)
    return viewidxs


class NoScanPreprocessorV2:
    def __init__(self, 
                 slope_map_path=None,
                 error_map_path=None,
                 centers_npy_path=None,
                 data_dir=None,
                 Nnum=9,
                 viewidxs=None,
                 overexposed_grid_size=5,
                 crop_h=768,
                 crop_w=1024,
                 flip_h=False,
                 flip_w=False):
        """
        overexposed_grid_size: 过曝处理的角度支持域，仅对中心 overexposed_grid_size x overexposed_grid_size 视角做过曝补偿；
            归一化统计也仅用该支持域内像素。其余视角不参与过曝检测与补偿。默认 5 表示中心 5x5。设为 None 或 >= Nnum 表示全部视角。
        """
        self.Nnum = Nnum
        if viewidxs is None:
            viewidxs = build_center_grid_viewidxs(Nnum, grid_size=9)
        self.viewidxs = viewidxs
        self.overexposed_grid_size = overexposed_grid_size
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.flip_h = flip_h
        self.flip_w = flip_w
        if data_dir is None:
            data_dir = r'E:\rawdata\20251203'
        
        if slope_map_path is None:
            slope_map_path = os.path.join(data_dir, 'slope_map.tif')
        if error_map_path is None:
            error_map_path = os.path.join(data_dir, 'full_img_mask.tif')
        if centers_npy_path is None:
            centers_npy_path = os.path.join(data_dir, 'mla_centers_ideal.npy')
        
        if not os.path.exists(slope_map_path):
            raise FileNotFoundError(f"slope_map 文件不存在: {slope_map_path}")
        if not os.path.exists(error_map_path):
            raise FileNotFoundError(f"full_img_mask 文件不存在: {error_map_path}")
        if not os.path.exists(centers_npy_path):
            raise FileNotFoundError(f"标定中心文件不存在: {centers_npy_path}")
        
        logger.info(f"加载 slope_map: {slope_map_path}")
        slope_map = tiff.imread(slope_map_path)
        logger.info(f"加载 full_img_mask: {error_map_path}")
        error_map = tiff.imread(error_map_path)
        
        error_map = (error_map > 0).astype(np.float32)
        
        self.white = slope_map * (1 - error_map)
        if self.white.max() > 0:
            self.white = self.white / np.median(self.white[self.white > 0])
        else:
            logger.warning("警告: white 图像全为0，可能导致除零错误")
        
        logger.info(f"加载 centers: {centers_npy_path}")
        self.centers = np.load(centers_npy_path)
        
        # 将 viewidxs 映射为实际的 (dv, du) 物理偏移坐标
        v_indices, u_indices = np.unravel_index(viewidxs, (Nnum, Nnum))
        half_N = Nnum // 2
        self.dvs = (v_indices - half_N).astype('float32')
        self.dus = (u_indices - half_N).astype('float32')
        print(np.stack([self.dvs, self.dus], axis=1))
        self.N_views = len(viewidxs)
        
        # 过曝处理角度支持域：仅中心 overexposed_grid_size x overexposed_grid_size 参与
        if overexposed_grid_size is None or overexposed_grid_size >= Nnum or overexposed_grid_size <= 0:
            self.overexposed_view_mask = np.ones(self.N_views, dtype=bool)
            logger.info("  过曝支持域: 使用全部视角")
        else:
            center_set = set(build_center_grid_viewidxs(Nnum, overexposed_grid_size))
            self.overexposed_view_mask = np.array([idx in center_set for idx in viewidxs], dtype=bool)
            logger.info(f"  过曝支持域: 仅中心 {overexposed_grid_size}x{overexposed_grid_size} 视角 (共 {self.overexposed_view_mask.sum()} 个)")
        
        # ======================================================================
        # 【性能优化 1】：在初始化时提前算好静态的 mask 和 white 视角缓存
        # ======================================================================
        logger.info("预计算静态白图和掩码视角 (仅需一次)...")
        valid_mask = (self.white > 0).astype(np.float32)
        self.cached_sub_mask = extract_selected_subapertures(
            valid_mask, self.centers, self.dvs, self.dus, self.flip_h, self.flip_w)
        self.cached_sub_white = extract_selected_subapertures(
            self.white.astype(np.float32) * valid_mask, self.centers, self.dvs, self.dus, self.flip_h, self.flip_w)
        
        logger.info(f"NoScanPreprocessorV2 初始化完成")
        logger.info(f"  - 选择视图数量: {self.N_views}")
        logger.info(f"  - 裁剪尺寸: {crop_h} x {crop_w}")
    
    def process(self, input_data, postfix='.bmp'):
        if isinstance(input_data, str):
            if os.path.isdir(input_data):
                img_paths = [os.path.join(input_data, f) 
                            for f in os.listdir(input_data) if f.endswith(postfix)]
                if len(img_paths) == 0:
                    raise ValueError(f"文件夹 {input_data} 中没有 {postfix} 文件")
                img_paths.sort(key=lambda x: os.path.getmtime(x))
                img = cv2.imread(img_paths[0], cv2.IMREAD_GRAYSCALE)
            else:
                img = cv2.imread(input_data, cv2.IMREAD_GRAYSCALE)
        elif isinstance(input_data, np.ndarray):
            img = input_data
            
        return self._preprocess_image(img)
    
    def _preprocess_image(self, img):
        valid_mask = self.white > 0
        balanced_raw = img.astype(np.float32)
        
        # 1. 直接提取目标视图阵列 (仅提取当前图像，mask和white使用缓存)
        sub_views = extract_selected_subapertures(
            balanced_raw * valid_mask, self.centers, self.dvs, self.dus, self.flip_h, self.flip_w
        )
        
        sub_raw = sub_views.copy()
        
        # 2. 白平衡处理 (直接使用类中预缓存的 mask 和 white)
        valid_pixels = self.cached_sub_mask > 0
        sub_views[valid_pixels] = sub_views[valid_pixels] / self.cached_sub_white[valid_pixels]
        
        # ==================== 3. 高光连通域视差合并与极值平移补偿 ====================
        # 仅在 overexposed_view_mask 指定的视角支持域内做，其余视角不参与、不回填
        # (N_views, H, W)
        sat_mask_3d = (sub_raw > 250).astype(np.uint8)
        morph_kernel = np.ones((3, 3), np.uint8)
        
        # 形态学开运算：过滤单视角内的孤立噪点
        for k in range(self.N_views):
            sat_mask_3d[k] = cv2.morphologyEx(sat_mask_3d[k], cv2.MORPH_OPEN, morph_kernel)
        
        sat_mask_3d = sat_mask_3d > 0
        
        # 角度域投影求 max (2D 投影)，仅用支持域内视角
        max_sat_proj = np.max(sat_mask_3d[self.overexposed_view_mask], axis=0).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(max_sat_proj, connectivity=8)
        max_vals = 0
        for i in range(1, num_labels):
            blob_mask_2d = (labels == i)
            if blob_mask_2d.sum() < 100:
                continue
            
            # ======================================================================
            # 【性能优化 2】：获取 ROI 包围盒，避免全图高斯模糊计算
            # ======================================================================
            x, y, w, h = cv2.boundingRect(blob_mask_2d.astype(np.uint8))
            pad = 6  # 留出高斯模糊晕染的空间
            H_full, W_full = blob_mask_2d.shape
            y1, y2 = max(0, y - pad), min(H_full, y + h + pad)
            x1, x2 = max(0, x - pad), min(W_full, x + w + pad)
            
            # 当前团块在各视角下的实际高光分布 (N_views, H, W)
            current_blob_sat_mask_3d = sat_mask_3d & blob_mask_2d
            
            # 仅统计支持域内视角：若一半以上支持域视角几乎无高光，丢弃该团块
            n_overexposed_views = self.overexposed_view_mask.sum()
            sat_per_view = current_blob_sat_mask_3d.sum(axis=(-1, -2))
            n_weak_in_domain = np.sum((sat_per_view < 5) & self.overexposed_view_mask)
            if n_weak_in_domain > (n_overexposed_views // 2):
                continue
            
            # 计算基准目标值（仅用支持域内视角）
            vals = []
            for k in range(self.N_views):
                if not self.overexposed_view_mask[k]:
                    continue
                pixels = sub_views[k][current_blob_sat_mask_3d[k]]
                if len(pixels) > 0:
                    vals.append(np.median(pixels))
            
            if not vals:
                continue
            max_target = np.median(vals)
            max_vals = max(max_vals, max_target)
            # ROI 羽化回填：仅对支持域内视角回填，其余视角不动
            for k in range(self.N_views):
                if not self.overexposed_view_mask[k]:
                    continue
                pixels = sub_views[k][current_blob_sat_mask_3d[k]]
                if len(pixels) == 0:
                    continue
                
                offset = max_target - np.median(pixels)
                
                # 切出 ROI 小区域
                roi_mask = current_blob_sat_mask_3d[k, y1:y2, x1:x2].astype(np.float32)
                
                # 【性能优化 3】：使用 OpenCV 的 GaussianBlur 替代 SciPy，速度极快
                soft_weight_roi = cv2.GaussianBlur(roi_mask, (0, 0), sigmaX=2.0)
                soft_weight_roi = np.clip(soft_weight_roi + roi_mask, 0.0, 1.0)
                
                blend_region_roi = soft_weight_roi > 0.01
                
                # 加回原图的 ROI 区域
                roi_view = sub_views[k, y1:y2, x1:x2]
                roi_view[blend_region_roi] += offset * soft_weight_roi[blend_region_roi]
        # ==============================================================================

        # 4. NaN 处理与裁剪
        sub_views[self.cached_sub_mask < 0.5] = np.nan
        sub_views = sub_views[:, :self.crop_h, :self.crop_w]
        
        for _ in range(5):
            if np.isnan(sub_views).any():
                sub_views = fill_nan_weighted(sub_views)
            else:
                break
                
        # 5. 全局一致性分位数归一化（仅用支持域内视角的像素做统计）
        sub_views_domain = sub_views[self.overexposed_view_mask]
        # tiff.imwrite('check.tif', sub_views_domain.astype('float32'))
        global_max = max_vals
        if global_max > 0:
            sub_views = sub_views / global_max
            
        sub_views = np.clip(sub_views, 0.0, 1.0)
        # sub_views = np.flip(np.flip(sub_views, axis=0), axis=2)
        # tiff.imwrite('check.tif', sub_views.astype('float32'))
        # 6. 计算 Wigner 投影图
        # wigner = np.nansum(np.nansum(sub_raw, axis=-1), axis=-1).reshape(9,9) # 对 N_views 维度求和
        # wigner = wigner / wigner.max() * 255.0 if wigner.max() > 0 else wigner
        # wigner = cv2.resize(wigner.astype(np.uint8), None, fx=100, fy=100, 
        #                     interpolation=cv2.INTER_NEAREST)
        
        return sub_views


def main():
    data_dir = r'E:\rawdata\20251203'
    # preprocessor = NoScanPreprocessorV2(data_dir=data_dir, flip_h=True, flip_w=True, viewidxs=[22, 31, 38, 39, 40, 41, 42, 49, 58])
    preprocessor = NoScanPreprocessorV2(data_dir=data_dir, flip_h=True, flip_w=True)
    
    # rootpath = r'D:\20251031\real'
    rootpath = r'E:\rawdata\20251222\checkboard'
    savepath = r'D:\BBNC\Dataset\20251222\checkboard_remap'
    
    if not os.path.exists(savepath):
        os.makedirs(savepath)
        
    folders = os.listdir(rootpath)
    for folder in folders:
        folder_path = os.path.join(rootpath, folder)
        if not os.path.isdir(folder_path):
            continue
        
        try:
            viewimg = preprocessor.process(folder_path)
            mpdat_path = [f for f in os.listdir(folder_path) if f.endswith('.mpdat')][0]
            
            mpdat_path = os.path.join(folder_path, mpdat_path)
            img, depth, x, y = process_mpdat(mpdat_path)
            tiff.imwrite(os.path.join(savepath, f'{folder}.tif'), viewimg)
            tiff.imwrite(os.path.join(savepath,  f'{folder}_x.tif'), x)
            tiff.imwrite(os.path.join(savepath,  f'{folder}_y.tif'), y)
            tiff.imwrite(os.path.join(savepath,  f'{folder}_z.tif'), depth)
            cv2.imwrite(os.path.join(savepath,  f'{folder}.png'), img)
            logger.info(f'{folder} done')
        except Exception as e:
            logger.error(f'处理 {folder} 时出错: {e}')


if __name__ == '__main__':
    main()

