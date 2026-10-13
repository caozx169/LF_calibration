import os
import re
import torch
import numpy as np
import tifffile as tiff

from tqdm import tqdm
from loguru import logger
from scipy.io import loadmat
from torch.utils.data import Dataset
from dataset.common import as_geometry_tensors
from utils.depth_ops import depth2normal, disp2depth, depth2disp
from utils.transforms import mask_guided_randomcrop

default_viewspos = ((-2, 0), (-1, 0), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, 0), (2, 0))
# default_viewspos = ((-1, 0), (0, -1), (0, 0), (0, 1), (1, 0))


def _normalize_viewspos(viewspos):
    return tuple(tuple(int(v) for v in pos) for pos in viewspos)


def _resolve_view_indices(requested_viewspos, source_viewspos):
    source_map = {pos: i for i, pos in enumerate(_normalize_viewspos(source_viewspos))}
    requested = _normalize_viewspos(requested_viewspos)
    missing = [pos for pos in requested if pos not in source_map]
    if missing:
        raise ValueError(f"Requested viewspos not found in real LF source grid: {missing}")
    return [source_map[pos] for pos in requested]


def _validate_lf_view_count(img, expected_view_count, path):
    if expected_view_count is None:
        return
    if img.ndim < 3 or img.shape[0] != expected_view_count:
        raise ValueError(
            f"Expected real LF tif with {expected_view_count} views on axis 0, "
            f"got shape {tuple(img.shape)} at {path}. "
            "Use the matching real dataset config; current cross-9 files must not be used as dense 9x9 input."
        )


def _read_image_names(rootpath, file_suffix):
    if rootpath.endswith('.txt'):
        with open(rootpath, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        return os.path.dirname(rootpath), names

    pattern = rf'.*_{file_suffix}\.tif$' if file_suffix else r'\d+\.tif$'
    names = sorted(f for f in os.listdir(rootpath) if re.match(pattern, f))
    return rootpath, names


def _fmt_float(x):
    return f'{float(x):.6g}'


def _fmt_float_list(values):
    return '[' + ', '.join(_fmt_float(v) for v in values) + ']'


def _preview_names(names, n=3):
    if len(names) <= 2 * n:
        return names
    return names[:n] + ['...'] + names[-n:]


def _validate_real_rotaug(randomrotaug, cropsize, dataset_name, rootpath):
    if not randomrotaug:
        return
    if int(cropsize[0]) == int(cropsize[1]):
        return
    raise ValueError(
        "Real randomrotaug can rotate crops by 90/270 degrees and swap H/W. "
        f"Use square crops or set randomrotaug=false for {dataset_name} ({rootpath}); "
        f"got cropsize={list(cropsize)}."
    )


def _image_to_tensor(img_np, path):
    if img_np.ndim != 3:
        raise ValueError(f"Expected real LF image stack shaped [views, H, W], got {img_np.shape} at {path}")

    img = torch.from_numpy(np.ascontiguousarray(img_np)).float()
    if np.issubdtype(img_np.dtype, np.integer):
        img /= float(np.iinfo(img_np.dtype).max)

    img[~torch.isfinite(img)] = 0
    return img[:, None]


class RealMetaDataset(Dataset):
    def __init__(
            self, rootpath, mindisp, maxdisp, viewspos, cropsize, downsample_factor,
            ispreload=True, randomrotaug=False, istrain=True, file_suffix=None,
            name=None, source_viewspos=None, expected_view_count=None,
            image_mode='L', skip_gpuaug=False, **kwargs):
        '''
        coef: [a, b, c] or None (如果为None，将从rootpath的父目录加载coef.mat，如果文件不存在会报错)
        disparity (px) = a / (depth + b) + c
        minz: minimum depth
        maxz: maximum depth
        cropsize: [crop_h, crop_w] (px)
        resize_factor: img downsample factor
        file_suffix: 'warp', 'interp' or None
        name: dataset name (from config key). If None, falls back to basename of rootpath.
        '''
        super(RealMetaDataset, self).__init__()
        self.name = name if name is not None else os.path.basename(rootpath).replace('.txt', '')
        self.istrain = istrain
        self.ispreload = ispreload
        self.randomrotaug = randomrotaug
        self.image_mode = image_mode
        self.skip_gpuaug = bool(skip_gpuaug)

        # 如果 coef 为 None，从 rootpath 的父目录加载 coef.mat

        coef_dir = os.path.dirname(rootpath)
        coef_path = os.path.join(coef_dir, 'coef.mat')
        if not os.path.exists(coef_path):
            raise FileNotFoundError(f'coef.mat not found at {coef_path}')
        data = loadmat(coef_path)
        coef = [float(data['a'].item()), float(data['b'].item()), float(data['c'].item())]

        # 加载相机内参 K（原始分辨率），按 downsample_factor 缩放
        cam_path = os.path.join(coef_dir, 'iniCamPose.mat')
        if os.path.exists(cam_path):
            K_raw = loadmat(cam_path)['K'].astype(np.float32)
            self.K_scaled = K_raw.copy()
            self.K_scaled[0, :] /= downsample_factor  # fx, s, cx
            self.K_scaled[1, :] /= downsample_factor  # fy, cy
        else:
            self.K_scaled = None
            logger.warning(f'iniCamPose.mat not found at {cam_path}, K unavailable')

        self.coef = coef
        self.mindisp = mindisp
        self.maxdisp = maxdisp

        self.rootpath = rootpath
        self.downsample_factor = downsample_factor
        self.viewspos = torch.tensor(viewspos, dtype=torch.float32)
        source_viewspos = default_viewspos if source_viewspos is None else source_viewspos
        self.source_viewspos = _normalize_viewspos(source_viewspos)
        self.expected_view_count = (
            len(self.source_viewspos) if expected_view_count is None else int(expected_view_count)
        )
        self.view_indices = _resolve_view_indices(viewspos, self.source_viewspos)
        self.cropsize = cropsize
        _validate_real_rotaug(self.randomrotaug, self.cropsize, self.name, rootpath)
        self.rootpath, self.imgnames = _read_image_names(rootpath, file_suffix)
        if len(self.imgnames) == 0:
            raise ValueError(f'No images found in {rootpath}')
        first_img_path = os.path.join(self.rootpath, self.imgnames[0])
        first_img = tiff.imread(first_img_path)
        _validate_lf_view_count(first_img, self.expected_view_count, first_img_path)
        img = first_img[..., ::downsample_factor,::downsample_factor][self.view_indices]
        self.imgsize = img.shape[-2:]
        self.sample_num = round(self.imgsize[0]*self.imgsize[1]/cropsize[0]/cropsize[1])
        if file_suffix:
            self.depthnames = [f.replace(f'_{file_suffix}.tif', '_z_proj.tif') for f in self.imgnames]
        else:
            self.depthnames = [f.replace('.tif', '_z_proj.tif') for f in self.imgnames]
        if self.ispreload:
            self.viewimgs = []
            self.disparitys = []
            self.masks = []
            
            for i in tqdm(range(len(self.imgnames)), desc='Preloading images'):
                img, disparity, mask = self._read_data(i)
                self.viewimgs.append(img.clone())
                self.disparitys.append(disparity.clone())
                self.masks.append(mask.clone())
                H, W = img.shape[-2:]
                self.sample_num = round(H*W/cropsize[0]/cropsize[1])
        self._log_init_summary(rootpath, coef_path, cam_path)

    def _log_init_summary(self, source_path, coef_path, cam_path):
        mode = 'train' if self.istrain else 'eval'
        image_hw = f'{self.imgsize[0]}x{self.imgsize[1]}'
        if self.istrain:
            sample_desc = f'train_crops={self.sample_num}/image crop={self.cropsize[0]}x{self.cropsize[1]}'
        else:
            sample_desc = f'eval_full_frames={len(self.imgnames)}'

        source_desc = f'source={source_path}'
        if source_path != self.rootpath:
            source_desc += f' image_root={self.rootpath}'

        logger.info(
            f'RealMetaDataset[{self.name}] {mode}: {source_desc} files={len(self.imgnames)} '
            f'image_hw={image_hw} {sample_desc}'
        )
        logger.info(
            f'RealMetaDataset[{self.name}] views={len(self.viewspos)}/{self.expected_view_count} '
            f'viewspos={_normalize_viewspos(self.viewspos.tolist())} '
            f'downsample={self.downsample_factor} image_mode={self.image_mode} '
            f'preload={self.ispreload} rotaug={self.randomrotaug}'
        )

        depth_min = disp2depth(self.mindisp, self.coef)
        depth_max = disp2depth(self.maxdisp, self.coef)
        k_desc = f'K={cam_path} scaled=1/{self.downsample_factor}' if self.K_scaled is not None else 'K=unavailable'
        disp_desc = (
            f'disp_range={_fmt_float_list([self.mindisp, self.maxdisp])} '
            f'depth_range={_fmt_float_list([depth_min, depth_max])}'
        )
        if self.ispreload:
            disp_min = min(float(d.min()) for d in self.disparitys)
            disp_max = max(float(d.max()) for d in self.disparitys)
            disp_desc += f' cached_disp_range={_fmt_float_list([disp_min, disp_max])}'
        logger.info(
            f'RealMetaDataset[{self.name}] {disp_desc} coef={_fmt_float_list(self.coef)} '
            f'coef_path={coef_path} {k_desc}'
        )
        logger.debug(f'RealMetaDataset[{self.name}] image_preview={_preview_names(self.imgnames)}')

    def _scaled_coef(self):
        return [self.coef[0] / self.downsample_factor, self.coef[1], self.coef[2] / self.downsample_factor]

    def _get_data(self, index):
        if self.ispreload:
            return self.viewimgs[index], self.disparitys[index], self.masks[index]
        return self._read_data(index)

    def _make_sample(self, name, viewimgs, disparitys, masks, viewspos):
        coef, K = as_geometry_tensors(self._scaled_coef(), self.K_scaled, dtype=disparitys.dtype, device=disparitys.device)
        return {
            'dataset': self.name,
            'name': name,
            'viewimgs': viewimgs,
            'disp': disparitys,
            'masks': masks.bool(),
            'viewspos': viewspos.float(),
            'coef': coef,
            'K': K,
            'skip_gpuaug': torch.tensor(self.skip_gpuaug, dtype=torch.bool),
        }

    def _read_data(self, index):
        imgpath = os.path.join(self.rootpath, self.imgnames[index])
        img_raw = tiff.imread(imgpath)
        _validate_lf_view_count(img_raw, self.expected_view_count, imgpath)
        img_np = img_raw[..., ::self.downsample_factor, ::self.downsample_factor][self.view_indices]
        img = _image_to_tensor(img_np, imgpath)
        if str(self.image_mode).upper() == 'RGB':
            img = img.repeat(1, 3, 1, 1)

        depthpath = os.path.join(self.rootpath, self.depthnames[index])
        if os.path.exists(depthpath):
            depth = torch.tensor(
                tiff.imread(depthpath)[::self.downsample_factor, ::self.downsample_factor],
                dtype=torch.float32,
            )
        else:
            logger.warning(f'depth path not found: {depthpath}')
            depth = torch.zeros(img.shape[-2:], dtype=torch.float32)

        disparity = depth2disp(depth, self.coef)
        mask = (disparity >= self.mindisp) & (disparity <= self.maxdisp) & disparity.isfinite()
        disparity = torch.where(mask, disparity, torch.zeros_like(disparity))
        return img, disparity[None, ...] / self.downsample_factor, mask[None, ...]
    
    def randomrotation(self, viewimgs, disparitys, masks):
        viewspos = self.viewspos.clone()
        p = torch.rand(1)
        if p > 0.333:
            # 随机执行horizontal flip或vertical flip
            flip_dim = torch.randint(1, 3, (1,)).item()
            viewimgs = torch.flip(viewimgs, [-flip_dim])
            disparitys = torch.flip(disparitys, [-flip_dim])
            masks = torch.flip(masks, [-flip_dim])
            viewspos[:, -flip_dim] = - viewspos[:, -flip_dim]
        p = torch.rand(1)
        if p > 0.25:
            k = torch.randint(1, 4, (1,)).item()  # 随机选择旋转90°、180°或270°
            viewimgs = torch.rot90(viewimgs, k=k, dims=(-2, -1))
            disparitys = torch.rot90(disparitys, k=k, dims=(-2, -1))
            masks = torch.rot90(masks, k=k, dims=(-2, -1))
            if k == 1:
                viewspos[:, 1] = - viewspos[:, 1]
                viewspos = viewspos[:, [1, 0]]
            elif k == 2:
                viewspos[:, 0] = - viewspos[:, 0]
                viewspos[:, 1] = - viewspos[:, 1]
            elif k == 3:
                viewspos[:, 0] = - viewspos[:, 0]
                viewspos = viewspos[:, [1, 0]]

        return viewimgs, disparitys, masks, viewspos

    def __getitem__(self, index):
        # TODO flip
        if self.istrain:
            index = index % len(self.imgnames)
            viewimgs, disparitys, masks = self._get_data(index)
            # while True:
                # viewimgs_crop, disparitys_crop, masks_crop = randomcrop(self.cropsize, viewimgs, disparitys, masks)
            viewimgs_crop, disparitys_crop, masks_crop = mask_guided_randomcrop(self.cropsize, masks.squeeze(), viewimgs, disparitys, masks)
                # if masks_crop.sum() / masks_crop.numel() > 0.25:  # 有效值比例阈值设为0.25
                    # break
            viewimgs, disparitys, masks = viewimgs_crop, disparitys_crop, masks_crop
            viewspos = self.viewspos.clone()
            if self.randomrotaug:
                viewimgs, disparitys, masks, viewspos = self.randomrotation(viewimgs, disparitys, masks)
            return self._make_sample(self.imgnames[index], viewimgs, disparitys, masks, viewspos)
            
        viewimgs, disparitys, masks = self._get_data(index)
        name = '_'.join(self.imgnames[index].split('/')[-2:])
        return self._make_sample(name, viewimgs, disparitys, masks, self.viewspos)
    
    def __len__(self):
        return len(self.imgnames) if not self.istrain else len(self.imgnames) * self.sample_num
    

    def set_cropsize(self, cropsize):
        self.cropsize = cropsize
        self.sample_num = round(self.imgsize[0]*self.imgsize[1]/cropsize[0]/cropsize[1])
        if self.istrain:
            logger.info(
                f'{len(self.imgnames)} {self.imgsize[0]}x{self.imgsize[1]} images, '
                f'train crops: {self.sample_num} per image at {self.cropsize[0]}x{self.cropsize[1]}'
            )
        else:
            logger.info(
                f'{len(self.imgnames)} {self.imgsize[0]}x{self.imgsize[1]} images, '
                f'eval full-frame samples: {len(self.imgnames)}'
            )



class Real766Dataset(Dataset):
    def __init__(self, rootpath, mindisp, maxdisp, viewspos, cropsize, downsample_factor, ispreload=True, randomrotaug=False, istrain=True, file_suffix=None, name=None):
        '''
        coef: [a, b, c] or None (如果为None，将从rootpath的父目录加载coef.mat，如果文件不存在会报错)
        disparity (px) = a / (depth + b) + c
        minz: minimum depth
        maxz: maximum depth
        cropsize: [crop_h, crop_w] (px)
        resize_factor: img downsample factor
        file_suffix: 'warp', 'interp' or None
        name: dataset name (from config key). If None, falls back to basename of rootpath.
        '''
        super(Real766Dataset, self).__init__()
        self.name = name if name is not None else os.path.basename(rootpath).replace('.txt', '')
        self.istrain = istrain
        self.ispreload = ispreload
        self.randomrotaug = randomrotaug

        # 如果 coef 为 None，从 rootpath 的父目录加载 coef.mat
        coef_dir = os.path.dirname(rootpath) if not rootpath.endswith('.txt') else os.path.dirname(rootpath)
        coef_path = os.path.join(coef_dir, 'coef.mat')
        if not os.path.exists(coef_path):
            raise FileNotFoundError(f'coef.mat not found at {coef_path}')
        data = loadmat(coef_path)
        coef = [float(data['a'].item()), float(data['b'].item()), float(data['c'].item())]
        logger.info(f'Loaded coef from {coef_path}: {coef}')

        # 加载相机内参 K（原始分辨率），按 downsample_factor 缩放
        cam_path = os.path.join(coef_dir, 'iniCamPose.mat')
        if os.path.exists(cam_path):
            K_raw = loadmat(cam_path)['K'].astype(np.float32)
            self.K_scaled = K_raw.copy()
            self.K_scaled[0, :] /= downsample_factor  # fx, s, cx
            self.K_scaled[1, :] /= downsample_factor  # fy, cy
            logger.info(f'Loaded K from {cam_path}, scaled by 1/{downsample_factor}')
        else:
            self.K_scaled = None
            logger.warning(f'iniCamPose.mat not found at {cam_path}, K unavailable')

        self.coef = coef
        self.mindisp = mindisp
        self.maxdisp = maxdisp
        
        self.rootpath = rootpath
        self.downsample_factor = downsample_factor
        self.viewspos = torch.tensor(viewspos, dtype=torch.float32)
        self.cropsize = cropsize
        _validate_real_rotaug(self.randomrotaug, self.cropsize, self.name, rootpath)
        logger.warning(f'rootpath: {rootpath}')
        if rootpath.endswith('.txt'):
            self.rootpath = os.path.dirname(rootpath)
            with open(rootpath, 'r') as f:
                self.imgnames = [line.strip() for line in f.readlines()]
        else:
            if file_suffix:
                self.imgnames = [f for f in os.listdir(rootpath) if re.match(rf'.*_{file_suffix}\.tif$', f)]
            if file_suffix is None:
                self.imgnames = [f for f in os.listdir(rootpath) if re.match(r'\d+\.tif$', f)]
        if len(self.imgnames) == 0:
            raise ValueError(f'No images found in {rootpath}')
        img = tiff.imread(os.path.join(self.rootpath, self.imgnames[0]))[..., ::downsample_factor,::downsample_factor]
        self.imgsize = img.shape[-2:]
        self.sample_num = round(self.imgsize[0]*self.imgsize[1]/cropsize[0]/cropsize[1])
        if file_suffix:
            self.depthnames = [f.replace(f'_{file_suffix}.tif', '_z_proj.tif') for f in self.imgnames]
        else:
            self.depthnames = [f.replace('.tif', '_z_proj.tif') for f in self.imgnames]
        if self.ispreload:
            self.viewimgs = []
            self.disparitys = []
            self.masks = []
            
            for i in tqdm(range(len(self.imgnames)), desc='Preloading images'):
                imgpath = os.path.join(self.rootpath, self.imgnames[i])
                img = tiff.imread(imgpath)[..., ::downsample_factor,::downsample_factor]
                img = torch.tensor(img, dtype=torch.float32)[:,None]
                img[~img.isfinite()] = 0
                if img.max() > 10:
                    img = img.float() / 255.0
                self.viewimgs.append(img.clone())
                depthpath = os.path.join(self.rootpath, self.depthnames[i])
                if os.path.exists(depthpath):
                    depth = torch.tensor(tiff.imread(depthpath)[::downsample_factor,::downsample_factor], dtype=torch.float32)
                else:
                    logger.warning(f'depth path not found: {depthpath}')
                    depth = torch.zeros(img.shape[-2:], dtype=torch.float32)
                disparity = depth2disp(depth, self.coef)
                mask = (disparity >= self.mindisp) & (disparity <= self.maxdisp) & (disparity.isfinite())
                disparity = torch.where(mask, disparity, torch.tensor(0, dtype=torch.float32))
                self.disparitys.append(disparity[None, ...].clone() / downsample_factor)
                self.masks.append(mask[None, ...].clone())
                H, W = img.shape[-2:]
                self.sample_num = round(H*W/cropsize[0]/cropsize[1])
            logger.info(f'{len(self.imgnames)} images is preloaded')
            logger.info(f'disparity range: {min([d.min() for d in self.disparitys])} ~ {max([d.max() for d in self.disparitys])}')
        logger.info(f'{len(self.imgnames)} {self.imgsize[0]}x{self.imgsize[1]} images {self.sample_num} {self.cropsize[0]}x{self.cropsize[1]} samples per image')    
        logger.info(f'viewspos: {self.viewspos}')
        logger.info(f'coef: {self.coef} downsample_factor: {downsample_factor}')
        logger.info(f'disparity range: {mindisp} ~ {maxdisp}')
        logger.info(f'depth range: {disp2depth(self.mindisp, self.coef)} ~ {disp2depth(self.maxdisp, self.coef)}')
        logger.info(self.imgnames)
    
    def randomrotation(self, viewimgs, disparitys, masks):
        viewspos = self.viewspos.clone()
        p = torch.rand(1)
        if p > 0.333:
            # 随机执行horizontal flip或vertical flip
            flip_dim = torch.randint(1, 3, (1,)).item()
            viewimgs = torch.flip(viewimgs, [-flip_dim])
            disparitys = torch.flip(disparitys, [-flip_dim])
            masks = torch.flip(masks, [-flip_dim])
            viewspos[:, -flip_dim] = - viewspos[:, -flip_dim]
        p = torch.rand(1)
        if p > 0.25:
            k = torch.randint(1, 4, (1,)).item()  # 随机选择旋转90°、180°或270°
            viewimgs = torch.rot90(viewimgs, k=k, dims=(-2, -1))
            disparitys = torch.rot90(disparitys, k=k, dims=(-2, -1))
            masks = torch.rot90(masks, k=k, dims=(-2, -1))
            if k == 1:
                viewspos[:, 1] = - viewspos[:, 1]
                viewspos = viewspos[:, [1, 0]]
            elif k == 2:
                viewspos[:, 0] = - viewspos[:, 0]
                viewspos[:, 1] = - viewspos[:, 1]
            elif k == 3:
                viewspos[:, 0] = - viewspos[:, 0]
                viewspos = viewspos[:, [1, 0]]

        return viewimgs, disparitys, masks, viewspos

    def __getitem__(self, index):
        # TODO flip
        if self.istrain:
            index = index % len(self.imgnames)
            viewimgs = self.viewimgs[index]
            disparitys = self.disparitys[index]
            masks = self.masks[index]
            # while True:
                # viewimgs_crop, disparitys_crop, masks_crop = randomcrop(self.cropsize, viewimgs, disparitys, masks)
            viewimgs_crop, disparitys_crop, masks_crop = mask_guided_randomcrop(self.cropsize, masks.squeeze(), viewimgs, disparitys, masks)
                # if masks_crop.sum() / masks_crop.numel() > 0.25:  # 有效值比例阈值设为0.25
                    # break
            viewimgs, disparitys, masks = viewimgs_crop, disparitys_crop, masks_crop
            viewspos = self.viewspos.clone()
            if self.randomrotaug:
                viewimgs, disparitys, masks, viewspos = self.randomrotation(viewimgs, disparitys, masks)
            # 根据 downsample_factor 缩放 coef
            # coef 公式: disparity = a / (depth + b) + c
            # 当图像被下采样时，disparity 被除以 downsample_factor
            # 所以需要将 coef[0] (a) 除以 downsample_factor
            scaled_coef, K = as_geometry_tensors(
                [self.coef[0] / self.downsample_factor, self.coef[1], self.coef[2] / self.downsample_factor],
                self.K_scaled,
                dtype=disparitys.dtype,
                device=disparitys.device,
            )
            return {
                'dataset': self.name,
                'name': self.imgnames[index],
                'viewimgs': viewimgs,#.repeat(1, 3, 1, 1),
                'disp': disparitys,
                'masks': masks,
                'viewspos': viewspos,
                'coef': scaled_coef,  # 根据 downsample_factor 缩放后的 coef
                'K': K,  # 缩放后的相机内参 (may be None)
            }
            
        else:
            viewimgs = self.viewimgs[index]
            disparitys = self.disparitys[index]
            masks = self.masks[index]
            # 根据 downsample_factor 缩放 coef
            scaled_coef, K = as_geometry_tensors(
                [self.coef[0] / self.downsample_factor, self.coef[1], self.coef[2] / self.downsample_factor],
                self.K_scaled,
                dtype=disparitys.dtype,
                device=disparitys.device,
            )
            return {
                'dataset': self.name,
                'name': self.imgnames[index].split('/')[-1],
                'viewimgs': (viewimgs.clamp(0, 1)),
                'disp': disparitys,
                # 'pseudodepths': pseudodepths,
                'masks': masks.bool(),
                'viewspos': self.viewspos.float(),
                'coef': scaled_coef,  # 根据 downsample_factor 缩放后的 coef
                'K': K,  # 缩放后的相机内参 (may be None)
            }
    
    def __len__(self):
        return len(self.imgnames) if not self.istrain else len(self.imgnames) * self.sample_num
    

    def set_cropsize(self, cropsize):
        self.cropsize = cropsize
        self.sample_num = round(self.imgsize[0]*self.imgsize[1]/cropsize[0]/cropsize[1])
        logger.info(f'{len(self.imgnames)} {self.imgsize[0]}x{self.imgsize[1]} images {self.sample_num} {self.cropsize[0]}x{self.cropsize[1]} samples per image')    
