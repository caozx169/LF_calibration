import os
import cv2
import tifffile as tiff
import numpy as np

from scipy.ndimage import convolve
from loguru import logger

import PyMps as mps


def extract_subapertures_from_centers(balanced_raw, centers_npy, Nnum=9):
    """
    基于标定中心的子孔径完美提取
    
    参数:
        balanced_raw: 已经除过白图的原始光场照片 (H, W), np.float32 格式
        centers_npy: 标定好的中心坐标 (N_rows, N_cols, 2)，注意格式是 (row, col) = (y, x)
        Nnum: 微透镜的角度分辨率，比如 9x9
        
    返回:
        sub_views: 形状为 (Nnum, Nnum, N_rows, N_cols) 的多视角子图矩阵
    """
    # 加载中心坐标
    centers = np.load(centers_npy) if isinstance(centers_npy, str) else centers_npy
    N_rows, N_cols, _ = centers.shape
    
    # 拆分出真实的 Y (row) 和 X (col) 坐标矩阵 (float32)
    center_y = centers[:, :, 0].astype(np.float32)
    center_x = centers[:, :, 1].astype(np.float32)
    
    # 初始化输出的多视角矩阵
    sub_views = np.zeros((Nnum, Nnum, N_rows, N_cols), dtype=np.float32)
    
    half_N = Nnum // 2  # 对于 Nnum=9, half_N=4, 偏移范围是 -4 到 +4
    
    # 遍历所有的视角 (dv, du)
    for v_idx, dv in enumerate(range(-half_N, half_N + 1)):
        for u_idx, du in enumerate(range(-half_N, half_N + 1)):
            
            # 计算当前视角在原图上的精确物理采样坐标
            # (真正的物理提取逻辑，自带畸变矫正！)
            sample_y = center_y + dv
            sample_x = center_x + du
            
            # 使用 cv2.remap 进行亚像素双三次插值极速采样
            # 它会把那些带有小数点的坐标，从 balanced_raw 中完美抠出来，并拼成一张 N_rows x N_cols 的图
            sub_img = cv2.remap(balanced_raw, 
                                sample_x, 
                                sample_y, 
                                interpolation=cv2.INTER_LINEAR, 
                                borderMode=cv2.BORDER_REPLICATE)
            
            # 存储该视角图像
            sub_views[v_idx, u_idx] = sub_img

    # 注意：微透镜成像是倒立的，通常右边的像素对应左边的视角。
    # 根据你具体的光学架构，你可能需要做一次视角的翻转以符合人类直觉。
    # 比如： sub_views = np.flip(sub_views, axis=(0, 1))
    
    return sub_views


def fill_nan_weighted(arr):
    """
    使用 8 邻域距离加权均值填补 NaN
    距离越近权重越大
    若邻域全 NaN，则不填补
    
    支持维度:
    - 2D: (H, W)
    - 3D: (B, H, W) 或 (C, H, W)
    - 4D: (B, C, H, W)
    """
    # 距离加权 kernel
    kernel = np.array([
        [1/np.sqrt(2), 1.0, 1/np.sqrt(2)],
        [1.0,          0.0, 1.0],
        [1/np.sqrt(2), 1.0, 1/np.sqrt(2)]
    ], dtype=np.float32)

    ndim = arr.ndim
    
    if ndim == 2:
        # 2D: (H, W) - 直接处理
        valid = ~np.isnan(arr)
        arr0 = np.nan_to_num(arr, nan=0.0)
        
        weighted_sum = convolve(arr0, kernel, mode='constant', cval=0.0)
        weight_sum = convolve(valid.astype(np.float32), kernel, mode='constant', cval=0.0)
        
        out = arr.copy()
        mask = (weight_sum > 0) & np.isnan(arr)
        out[mask] = weighted_sum[mask] / weight_sum[mask]
        
    elif ndim == 3:
        # 3D: (B/C, H, W) - 循环处理每个 2D 切片
        out = arr.copy()
        for i in range(arr.shape[0]):
            out[i] = fill_nan_weighted(arr[i])
            
    elif ndim == 4:
        # 4D: (B, C, H, W) - 嵌套循环处理每个 2D 切片
        out = arr.copy()
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                out[i, j] = fill_nan_weighted(arr[i, j])
    else:
        raise ValueError(f"不支持 {ndim}D 数组，只支持 2D/3D/4D")

    return out


def process_mpdat(mpdat_path):
    mpdat,colorrange=mps.Uitls_LoadLoaclMpdata(bytes(mpdat_path, 'utf-8'))
    mps.Uitls_PostProcessRemoveBurrps(mpdat)
    mpdat = mps.Uitls_ConvertTFloat3DDataFrame(mpdat)
    ans = mps.Np_MatPoints_Create_MpFpc(mpdat)
    depth = ans[:,:,-1]
    depth = 1500 - depth
    x = ans[:,:,-3]
    y = ans[:,:,-2]
    img = ans[:,:,0]
    return img, depth, x, y


def build_center_grid_viewidxs(Nnum, grid_size=5):
    """
    生成中心 grid 的线性视图索引（按行优先展开）
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size 必须 > 0，当前: {grid_size}")
    if grid_size > Nnum:
        raise ValueError(f"grid_size({grid_size}) 不能大于 Nnum({Nnum})")

    start = (Nnum - grid_size) // 2
    end = start + grid_size
    viewidxs = []
    for v in range(start, end):
        for u in range(start, end):
            viewidxs.append(v * Nnum + u)
    return viewidxs


class NoScanPreprocessorV2:
    """
    无扫描预处理类 V2
    使用基于标定中心的子视角提取方法，替代原有的 realign_numba 方法
    """
    
    def __init__(self, 
                 slope_map_path=None,
                 error_map_path=None,
                 centers_npy_path=None,
                 data_dir=None,
                 Nnum=9,
                 viewidxs=None,
                 crop_h=768,
                 crop_w=1024):
        """
        初始化预处理器 V2
        
        参数:
        slope_map_path: slope_map文件路径（如果为None，将从data_dir自动查找）
        error_map_path: full_img_mask文件路径（如果为None，将从data_dir自动查找）
        centers_npy_path: 标定中心坐标文件路径（如果为None，将从data_dir自动查找）
        data_dir: 数据目录，用于自动查找校准文件（默认: E:\\rawdata\\20251203）
        Nnum: 微透镜角度分辨率（如 9x9）
        viewidxs: 选择的视图索引（线性索引）
        crop_h, crop_w: 裁剪尺寸
        """
        # 保存参数
        self.Nnum = Nnum
        if viewidxs is None:
            viewidxs = build_center_grid_viewidxs(Nnum, grid_size=5)
        self.viewidxs = viewidxs
        self.crop_h = crop_h
        self.crop_w = crop_w
        
        # 自动确定数据目录
        if data_dir is None:
            data_dir = r'E:\rawdata\20251203'
        
        # 自动设置文件路径（如果未指定）
        if slope_map_path is None:
            slope_map_path = os.path.join(data_dir, 'slope_map.tif')
        if error_map_path is None:
            error_map_path = os.path.join(data_dir, 'full_img_mask.tif')
        if centers_npy_path is None:
            centers_npy_path = os.path.join(data_dir, 'mla_centers_ideal.npy')
        
        # 检查文件是否存在
        if not os.path.exists(slope_map_path):
            raise FileNotFoundError(f"slope_map 文件不存在: {slope_map_path}")
        if not os.path.exists(error_map_path):
            raise FileNotFoundError(f"full_img_mask 文件不存在: {error_map_path}")
        if not os.path.exists(centers_npy_path):
            raise FileNotFoundError(f"标定中心文件不存在: {centers_npy_path}")
        
        # 加载 white 图像
        logger.info(f"加载 slope_map: {slope_map_path}")
        slope_map = tiff.imread(slope_map_path)
        logger.info(f"加载 full_img_mask: {error_map_path}")
        error_map = tiff.imread(error_map_path)
        
        # 确保 error_map 是二值化的（0或1）
        error_map = (error_map > 0).astype(np.float32)
        
        self.white = slope_map * (1 - error_map)
        if self.white.max() > 0:
            self.white = self.white / np.median(self.white)
        else:
            logger.warning("警告: white 图像全为0，可能导致除零错误")
        
        # 加载 centers 坐标
        logger.info(f"加载 centers: {centers_npy_path}")
        self.centers = np.load(centers_npy_path)
        if self.centers.ndim != 3 or self.centers.shape[2] != 2:
            raise ValueError(f"centers 格式错误，期望 (N_rows, N_cols, 2)，实际: {self.centers.shape}")
        
        # 计算 uvs（用于后续视图选择）
        self.uvs = np.unravel_index(viewidxs, (Nnum, Nnum))
        
        logger.info(f"NoScanPreprocessorV2 初始化完成")
        logger.info(f"  - Centers 形状: {self.centers.shape}")
        logger.info(f"  - 选择视图数量: {len(viewidxs)}")
        logger.info(f"  - 裁剪尺寸: {crop_h} x {crop_w}")
    
    def process(self, input_data, postfix='.bmp'):
        """
        处理输入数据
        
        参数:
        input_data: 可以是以下三种类型之一:
            - str: 文件夹路径
            - str: 图片文件路径
            - np.ndarray: uint8图像数组 (H, W)
        postfix: 当input_data是文件夹时，使用的文件后缀
        
        返回:
        chosen_views: 处理后的视图数组 (len(viewidxs), crop_h, crop_w)
        wigner: Wigner 图（可选）
        """
        # 根据输入类型加载图像
        if isinstance(input_data, str):
            if os.path.isdir(input_data):
                # 文件夹路径
                img_paths = [os.path.join(input_data, f) 
                            for f in os.listdir(input_data) 
                            if f.endswith(postfix)]
                if len(img_paths) == 0:
                    raise ValueError(f"文件夹 {input_data} 中没有找到 {postfix} 文件")
                img_paths.sort(key=lambda x: os.path.getmtime(x))
                img = cv2.imread(img_paths[0], cv2.IMREAD_GRAYSCALE)
                logger.warning(os.path.basename(img_paths[0]))
                if len(img_paths) > 1:
                    for img_path in img_paths[1:]:
                        logger.info(os.path.basename(img_path))
            else:
                # 图片文件路径
                img = cv2.imread(input_data, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"无法读取图片: {input_data}")
        elif isinstance(input_data, np.ndarray):
            # numpy数组
            if input_data.dtype != np.uint8:
                raise ValueError(f"输入数组必须是uint8类型，当前类型: {input_data.dtype}")
            img = input_data
        else:
            raise TypeError(f"不支持的输入类型: {type(input_data)}")
        
        # 执行预处理
        return self._preprocess_image(img)
    
    def _preprocess_image(self, img):
        """
        内部方法：处理单张图像
        
        参数:
        img: uint8灰度图像 (H, W)
        
        返回:
        chosen_views: 处理后的视图数组 (len(viewidxs), crop_h, crop_w)
        wigner: Wigner 图
        """
        # 1. 光学预处理：除以 white（不做 resize）
        satured_mask = img >= 255
        balanced_raw = img.astype(np.float32) / self.white
        balanced_raw[self.white == 0] = np.nan
        
        # 2. 提取所有视角
        logger.info("开始提取所有子视角...")
        sub_views = extract_subapertures_from_centers(
            balanced_raw, self.centers, self.Nnum
        )  # 形状: (Nnum, Nnum, N_rows, N_cols)
        sub_mask = extract_subapertures_from_centers(
            satured_mask.astype(np.float32), self.centers, self.Nnum
        )
        sub_mask = sub_mask >= 0.9
        # sub_views[sub_mask] = np.median(sub_views[sub_mask])
        N_rows, N_cols = sub_views.shape[2], sub_views.shape[3]
        logger.info(f"提取完成，视角矩阵形状: {sub_views.shape}")
        
        # 3. 选择指定视图
        chosen_views = np.zeros((len(self.viewidxs), N_rows, N_cols), dtype=np.float32)
        for i, idx in enumerate(self.viewidxs):
            u, v = np.unravel_index(idx, (self.Nnum, self.Nnum))
            chosen_views[i] = sub_views[v, u]
        
        # 4. 裁剪到指定尺寸
        chosen_views = chosen_views[..., :self.crop_h, :self.crop_w]
        
        # 5. 填补 NaN
        logger.info("填补 NaN...")
        for i in range(5):
            if np.isnan(chosen_views).any():
                chosen_views = fill_nan_weighted(chosen_views)
            else:
                break
        
        # 6. 归一化到 [0, 1]
        # 使用分位数归一化，避免极值影响
        # max_vals = []
        # for i in range(chosen_views.shape[0]):
        #     max_vals.append(np.nanpercentile(chosen_views[i], 99.9))
        # max_val = np.min(max_vals)
        # if max_val > 0:
        #     chosen_views = chosen_views / max_val
        # chosen_views = chosen_views.clip(0, 1)
        
        # 7. 计算 Wigner 图（对所有视角求和）
        wigner = np.nansum(np.nansum(sub_views, axis=-1), axis=-1)  # 对所有视角求和
        wigner = wigner / wigner.max() * 255.0 if wigner.max() > 0 else wigner
        wigner = cv2.resize(wigner.astype(np.uint8), None, fx=100, fy=100, 
                           interpolation=cv2.INTER_NEAREST)
        
        logger.info(f"预处理完成，输出形状: {chosen_views.shape}")
        return chosen_views, wigner


def main():
    """主函数：处理文件夹中的所有数据"""
    # 设置数据目录（校准文件所在目录）
    data_dir = r'E:\rawdata\20251203'  # slope_map.tif, full_img_mask.tif, mla_centers_ideal.npy 所在目录
    
    # 初始化预处理器 V2（自动从 data_dir 读取校准文件）
    preprocessor = NoScanPreprocessorV2(data_dir=data_dir)
    
    # 设置路径
    rootpath = r'E:\rawdata\20251031\real'
    savepath = r'D:\BBNC\Dataset\20251031\tmp'
    
    if not os.path.exists(savepath):
        os.makedirs(savepath)
    
    # 处理每个文件夹
    folders = os.listdir(rootpath)
    for folder in folders:
        folder_path = os.path.join(rootpath, folder)
        if not os.path.isdir(folder_path):
            continue
        
        # try:
        viewimg, wigner = preprocessor.process(folder_path)
        # mpdat_path = [f for f in os.listdir(folder_path) if f.endswith('.mpdat')][0]
        
        # mpdat_path = os.path.join(folder_path, mpdat_path)
        # img, depth, x, y = process_mpdat(mpdat_path)
        tiff.imwrite(os.path.join(savepath, f'{folder}.tif'), viewimg)
        # tiff.imwrite(os.path.join(savepath,  f'{folder}_x.tif'), x)
        # tiff.imwrite(os.path.join(savepath,  f'{folder}_y.tif'), y)
        # tiff.imwrite(os.path.join(savepath,  f'{folder}_z.tif'), depth)
        # cv2.imwrite(os.path.join(savepath,  f'{folder}.png'), img)
        # cv2.imwrite(os.path.join(savepath,  f'{folder}_wigner.png'), wigner)
        logger.info(f'{folder} done')
        # except Exception as e:
        #     logger.error(f'处理 {folder} 时出错: {e}')


if __name__ == '__main__':
    main()
