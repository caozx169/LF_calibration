from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff
from loguru import logger

import PyMps as mps

from algorithms.preprocess.view_sampling import extract_selected_subapertures


def fill_nan_weighted(arr):
    kernel = np.array([
        [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
        [1.0, 0.0, 1.0],
        [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
    ], dtype=np.float32)

    if arr.ndim == 2:
        valid = (~np.isnan(arr)).astype(np.float32)
        arr0 = np.nan_to_num(arr, nan=0.0)
        weighted_sum = cv2.filter2D(arr0, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        weight_sum = cv2.filter2D(valid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        out = arr.copy()
        mask = (weight_sum > 0) & np.isnan(arr)
        out[mask] = weighted_sum[mask] / weight_sum[mask]
        return out
    if arr.ndim == 3:
        out = arr.copy()
        for i in range(arr.shape[0]):
            out[i] = fill_nan_weighted(arr[i])
        return out
    if arr.ndim == 4:
        out = arr.copy()
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                out[i, j] = fill_nan_weighted(arr[i, j])
        return out
    raise ValueError(f'Unsupported ndarray rank: {arr.ndim}')


def process_mpdat(mpdat_path):
    mpdat, _ = mps.Uitls_LoadLoaclMpdata(bytes(str(mpdat_path), 'utf-8'))
    mps.Uitls_PostProcessRemoveBurrps(mpdat)
    mpdat = mps.Uitls_ConvertTFloat3DDataFrame(mpdat)
    ans = mps.Np_MatPoints_Create_MpFpc(mpdat)
    depth = 1500 - ans[:, :, -1]
    x = ans[:, :, -3]
    y = ans[:, :, -2]
    img = ans[:, :, 0]
    return img, depth, x, y


def build_center_grid_viewidxs(nnum, grid_size=5):
    if grid_size <= 0 or grid_size > nnum:
        raise ValueError(f'grid_size out of range: {grid_size}')
    start = (nnum - grid_size) // 2
    end = start + grid_size
    return [v * nnum + u for v in range(start, end) for u in range(start, end)]


class NoScanPreprocessorV2:
    def __init__(
        self,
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
        flip_w=False,
        apply_white_balance=True,
        apply_bad_pixel_mask=True,
        apply_grid_affine_rectification=False,
    ):
        self.Nnum = Nnum
        self.viewidxs = build_center_grid_viewidxs(Nnum, grid_size=9) if viewidxs is None else viewidxs
        self.overexposed_grid_size = overexposed_grid_size
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.flip_h = flip_h
        self.flip_w = flip_w
        self.apply_white_balance = apply_white_balance
        self.apply_bad_pixel_mask = apply_bad_pixel_mask
        if apply_grid_affine_rectification:
            logger.warning('apply_grid_affine_rectification is ignored; lattice-direction remap is used directly.')

        data_dir = Path(data_dir) if data_dir is not None else None
        slope_map_path = Path(slope_map_path) if slope_map_path is not None else (data_dir / 'slope_map.tif' if data_dir is not None else None)
        error_map_path = Path(error_map_path) if error_map_path is not None else (data_dir / 'full_img_mask.tif' if data_dir is not None else None)
        centers_npy_path = Path(centers_npy_path) if centers_npy_path is not None else (data_dir / 'mla_centers_ideal.npy' if data_dir is not None else None)

        if centers_npy_path is None or not centers_npy_path.exists():
            raise FileNotFoundError(f'centers file is required: {centers_npy_path}')
        if slope_map_path is None or not slope_map_path.exists():
            raise FileNotFoundError(f'slope_map file is required: {slope_map_path}')
        if error_map_path is None or not error_map_path.exists():
            raise FileNotFoundError(f'full_img_mask file is required: {error_map_path}')

        logger.info(f'Loading slope_map: {slope_map_path}')
        slope_map = tiff.imread(slope_map_path).astype(np.float32)
        logger.info(f'Loading full_img_mask: {error_map_path}')
        error_map = (tiff.imread(error_map_path) > 0).astype(np.float32)
        logger.info(f'Loading centers: {centers_npy_path}')
        self.centers = np.load(centers_npy_path)

        if self.apply_bad_pixel_mask:
            valid_mask = (1.0 - error_map).astype(np.float32)
        else:
            valid_mask = np.ones_like(slope_map, dtype=np.float32)
        self.valid_mask = valid_mask

        if self.apply_white_balance:
            white = slope_map.copy()
            if self.apply_bad_pixel_mask:
                white = white * valid_mask
            positive = white[white > 0]
            if positive.size == 0:
                logger.warning('white image is empty after masking; using ones instead')
                self.white = np.ones_like(white, dtype=np.float32)
            else:
                self.white = white / np.median(positive)
        else:
            self.white = np.ones_like(slope_map, dtype=np.float32)

        v_indices, u_indices = np.unravel_index(self.viewidxs, (Nnum, Nnum))
        half_n = Nnum // 2
        self.dvs = (v_indices - half_n).astype(np.float32)
        self.dus = (u_indices - half_n).astype(np.float32)
        self.N_views = len(self.viewidxs)

        if overexposed_grid_size is None or overexposed_grid_size >= Nnum or overexposed_grid_size <= 0:
            self.overexposed_view_mask = np.ones(self.N_views, dtype=bool)
        else:
            center_set = set(build_center_grid_viewidxs(Nnum, overexposed_grid_size))
            self.overexposed_view_mask = np.array([idx in center_set for idx in self.viewidxs], dtype=bool)

        logger.info('Precomputing cached mask and white views...')
        self.cached_sub_mask = extract_selected_subapertures(self.valid_mask, self.centers, self.dvs, self.dus, self.flip_h, self.flip_w)
        self.cached_sub_white = extract_selected_subapertures(
            self.white.astype(np.float32) * np.maximum(self.valid_mask, 1e-6),
            self.centers,
            self.dvs,
            self.dus,
            self.flip_h,
            self.flip_w,
        )
        self.cached_sub_white[self.cached_sub_white == 0] = 1.0
        logger.info(f'NoScanPreprocessorV2 initialized with {self.N_views} views')

    def process(self, input_data, postfix='.bmp'):
        if isinstance(input_data, (str, Path)):
            input_data = Path(input_data)
            if input_data.is_dir():
                img_paths = sorted(
                    [path for path in input_data.iterdir() if path.suffix.lower() == postfix.lower()],
                    key=lambda path: path.stat().st_mtime,
                )
                if not img_paths:
                    raise ValueError(f'No {postfix} file found in {input_data}')
                img = cv2.imread(str(img_paths[0]), cv2.IMREAD_GRAYSCALE)
            else:
                img = cv2.imread(str(input_data), cv2.IMREAD_GRAYSCALE)
        elif isinstance(input_data, np.ndarray):
            img = input_data
        else:
            raise TypeError(f'Unsupported input type: {type(input_data)}')
        return self._preprocess_image(img)

    def _preprocess_image(self, img):
        balanced_raw = img.astype(np.float32)
        sub_views = extract_selected_subapertures(
            balanced_raw * self.valid_mask,
            self.centers,
            self.dvs,
            self.dus,
            self.flip_h,
            self.flip_w,
        )
        sub_raw = sub_views.copy()

        if self.apply_white_balance:
            valid_pixels = self.cached_sub_mask > 0
            sub_views[valid_pixels] = sub_views[valid_pixels] / self.cached_sub_white[valid_pixels]

        sat_mask_3d = (sub_raw > 250).astype(np.uint8)
        morph_kernel = np.ones((3, 3), np.uint8)
        for k in range(self.N_views):
            sat_mask_3d[k] = cv2.morphologyEx(sat_mask_3d[k], cv2.MORPH_OPEN, morph_kernel)
        sat_mask_3d = sat_mask_3d > 0
        max_sat_proj = np.max(sat_mask_3d[self.overexposed_view_mask], axis=0).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(max_sat_proj, connectivity=8)
        max_vals = 0.0

        for i in range(1, num_labels):
            blob_mask_2d = labels == i
            if blob_mask_2d.sum() < 100:
                continue
            x, y, w, h = cv2.boundingRect(blob_mask_2d.astype(np.uint8))
            pad = 6
            h_full, w_full = blob_mask_2d.shape
            y1, y2 = max(0, y - pad), min(h_full, y + h + pad)
            x1, x2 = max(0, x - pad), min(w_full, x + w + pad)
            current_blob_sat_mask_3d = sat_mask_3d & blob_mask_2d
            sat_per_view = current_blob_sat_mask_3d.sum(axis=(-1, -2))
            n_overexposed_views = self.overexposed_view_mask.sum()
            n_weak_in_domain = np.sum((sat_per_view < 5) & self.overexposed_view_mask)
            if n_weak_in_domain > (n_overexposed_views // 2):
                continue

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
            max_vals = max(max_vals, float(max_target))
            for k in range(self.N_views):
                if not self.overexposed_view_mask[k]:
                    continue
                pixels = sub_views[k][current_blob_sat_mask_3d[k]]
                if len(pixels) == 0:
                    continue
                offset = max_target - np.median(pixels)
                roi_mask = current_blob_sat_mask_3d[k, y1:y2, x1:x2].astype(np.float32)
                soft_weight_roi = cv2.GaussianBlur(roi_mask, (0, 0), sigmaX=2.0)
                soft_weight_roi = np.clip(soft_weight_roi + roi_mask, 0.0, 1.0)
                blend_region_roi = soft_weight_roi > 0.01
                roi_view = sub_views[k, y1:y2, x1:x2]
                roi_view[blend_region_roi] += offset * soft_weight_roi[blend_region_roi]

        if self.apply_bad_pixel_mask:
            sub_views[self.cached_sub_mask < 0.5] = np.nan
        sub_views = sub_views[:, : self.crop_h, : self.crop_w]
        for _ in range(5):
            if np.isnan(sub_views).any():
                sub_views = fill_nan_weighted(sub_views)
            else:
                break

        global_max = max_vals if max_vals > 0 else np.nanpercentile(sub_views[self.overexposed_view_mask], 99.99)
        if global_max > 0:
            sub_views = sub_views / global_max
        sub_views = np.clip(sub_views, 0.0, 1.0)
        return sub_views



