from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff
from loguru import logger

from algorithms.preprocess.view_sampling import build_lattice_sampling_maps
from configs.contracts import build_center_grid_viewidxs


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


# Scanner per-point Mask byte, bits 0-2: 0 valid, 1 over-exposed, 2 reconstruction failed,
# 3 out of user range, 4 fixed-point overflow, 7 removed by the SDK burr filter.
MPDAT_VALID_BITS = 0x07


def process_mpdat(mpdat_path, return_valid=False):
    """Decode one mpdat file. With return_valid=True also return the scanner's own validity map.

    Points the scanner flags as invalid still carry X/Y/Z values, most of them with z > 0, so
    `z > 0` is not a validity test.
    """
    from third_party import PyMps as mps

    mpdat, _ = mps.Uitls_LoadLoaclMpdata(bytes(str(mpdat_path), 'utf-8'))
    mps.Uitls_PostProcessRemoveBurrps(mpdat)
    mpdat = mps.Uitls_ConvertTFloat3DDataFrame(mpdat)
    ans = mps.Np_MatPoints_Create_MpFpc(mpdat)
    depth = 1500 - ans[:, :, -1]
    x = ans[:, :, -3]
    y = ans[:, :, -2]
    img = ans[:, :, 0]
    if return_valid:
        valid = (ans[:, :, 1].astype(np.uint8) & MPDAT_VALID_BITS) == 0
        return img, depth, x, y, valid
    return img, depth, x, y




def _normalize_slope_views(slope_views, percentile):
    valid = slope_views[np.isfinite(slope_views) & (slope_views > 0)]
    if valid.size == 0:
        raise ValueError('slope_map has no positive finite samples for white gain normalization')
    scale = float(np.percentile(valid, percentile))
    if scale <= 0:
        raise ValueError(f'Invalid white gain scale: {scale}')
    return np.clip(slope_views / (scale + 1e-6), 0.0, 1.0).astype(np.float32), scale


def _center_view_stack_index(viewidxs, nnum):
    center_viewidx = (nnum // 2) * nnum + (nnum // 2)
    for idx, viewidx in enumerate(viewidxs):
        if int(viewidx) == center_viewidx:
            return idx
    fallback = len(viewidxs) // 2
    logger.warning(f'Center view {center_viewidx} is not in viewidxs; using stack index {fallback} as white-gain reference.')
    return fallback


def _format_output(sub_views, output_scale, output_dtype):
    normalized = np.clip(sub_views / float(output_scale), 0.0, 1.0)
    if output_dtype == 'float32':
        return normalized.astype(np.float32)
    if output_dtype == 'uint8':
        return np.rint(normalized * 255.0).astype(np.uint8)
    raise ValueError(f'Unsupported output_dtype: {output_dtype}')


def _remap_views(image, maps_x, maps_y, crop_h, crop_w):
    image_f32 = image.astype(np.float32, copy=False)
    views = np.empty_like(maps_x, dtype=np.float32)
    for idx in range(maps_x.shape[0]):
        views[idx] = cv2.remap(
            image_f32,
            maps_x[idx],
            maps_y[idx],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return views[:, :crop_h, :crop_w]


def _read_grayscale_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        return img

    if path.suffix.lower() in {'.tif', '.tiff'}:
        img = tiff.imread(path)
        if img.ndim == 2:
            return img
        if img.ndim == 3:
            return img[:, :, 0]

    raise ValueError(f'Failed to read grayscale image: {path}')


def _load_bad_mask_views(mask, centers, viewidxs, nnum, flip_h, flip_w, crop_h, crop_w):
    mask_bool = mask.astype(bool)
    n_rows, n_cols = centers.shape[:2]
    expected_shape = (n_rows * nnum, n_cols * nnum)

    if mask_bool.shape != expected_shape:
        raise ValueError(f'full_img_mask must be a local-domain MLA mosaic with shape {expected_shape}, got {mask_bool.shape}')

    local = mask_bool.reshape(n_rows, nnum, n_cols, nnum).transpose(0, 2, 1, 3)
    views = np.empty((len(viewidxs), n_rows, n_cols), dtype=bool)
    for stack_idx, viewidx in enumerate(viewidxs):
        view_v, view_u = np.unravel_index(int(viewidx), (nnum, nnum))
        local_v = nnum - 1 - view_v if flip_h else view_v
        local_u = nnum - 1 - view_u if flip_w else view_u
        view = local[:, :, local_v, local_u]
        if flip_h:
            view = np.flip(view, axis=0)
        if flip_w:
            view = np.flip(view, axis=1)
        views[stack_idx] = view
    logger.info('Loaded local-domain full_img_mask mosaic.')
    return views[:, :crop_h, :crop_w]


def _fill_nan_stack(stack, iterations):
    out = stack.copy()
    for _ in range(iterations):
        if np.isfinite(out).all():
            return out.astype(np.float32)
        out = fill_nan_weighted(out)
    if not np.isfinite(out).all():
        fallback = float(np.nanmedian(out)) if np.isfinite(out).any() else 0.0
        out = np.nan_to_num(out, nan=fallback, posinf=fallback, neginf=0.0)
    return out.astype(np.float32)


def _match_center_highlights(
    raw_views,
    corrected_views,
    center_view_mask,
    saturation_threshold=250.0,
    min_area=100,
    min_saturated_pixels_per_view=5,
    target_percentile=90.0,
    inner_feather_px=3.0,
    pad=6,
):
    out = corrected_views.copy()
    sat = raw_views > saturation_threshold
    morph_kernel = np.ones((3, 3), np.uint8)
    for idx in np.where(center_view_mask)[0]:
        sat[idx] = cv2.morphologyEx(sat[idx].astype(np.uint8), cv2.MORPH_OPEN, morph_kernel).astype(bool)

    sat_projection = np.max(sat[center_view_mask], axis=0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(sat_projection, connectivity=8)
    stats = {
        'candidate_blobs': max(0, int(num_labels) - 1),
        'area_kept_blobs': 0,
        'processed_blobs': 0,
        'adjusted_view_regions': 0,
    }

    for label_idx in range(1, num_labels):
        blob = labels == label_idx
        if int(blob.sum()) < min_area:
            continue
        stats['area_kept_blobs'] += 1

        x, y, w, h = cv2.boundingRect(blob.astype(np.uint8))
        y0 = max(0, y - int(pad))
        y1 = min(blob.shape[0], y + h + int(pad))
        x0 = max(0, x - int(pad))
        x1 = min(blob.shape[1], x + w + int(pad))

        values = []
        indices = []
        for idx in np.where(center_view_mask)[0]:
            view_sat = sat[idx] & blob
            if int(view_sat.sum()) < min_saturated_pixels_per_view:
                continue
            pixels = out[idx][view_sat]
            pixels = pixels[np.isfinite(pixels)]
            if pixels.size == 0:
                continue
            indices.append(idx)
            values.append(float(np.median(pixels)))
        if len(values) < 2:
            continue

        target = float(np.percentile(values, target_percentile))
        stats['processed_blobs'] += 1
        for idx, value in zip(indices, values):
            roi_sat = (sat[idx] & blob)[y0:y1, x0:x1].astype(np.uint8)
            distance = cv2.distanceTransform(roi_sat, cv2.DIST_L2, 3)
            weight = np.clip(distance / max(inner_feather_px, 1e-6), 0.0, 1.0).astype(np.float32)
            blend = weight > 0.0
            roi = out[idx, y0:y1, x0:x1]
            roi[blend] += (target - value) * weight[blend]
            stats['adjusted_view_regions'] += 1

    return out, stats


class NoScanPreprocessorV2:
    def __init__(
        self,
        slope_map_path=None,
        error_map_path=None,
        centers_npy_path=None,
        data_dir=None,
        Nnum=9,
        viewidxs=None,
        white_viewidxs=None,
        view_grid_size=9,
        overexposed_grid_size=5,
        crop_h=768,
        crop_w=1024,
        flip_h=False,
        flip_w=False,
        apply_white_balance=True,
        apply_bad_pixel_mask=True,
        apply_grid_affine_rectification=False,
        white_percentile=99.95,
        white_core_radius=2.0,
        white_patch_radius=4,
        white_relative_floor=0.8,
        min_valid_weight=0.5,
        output_scale=350.0,
        output_dtype='uint8',
        enable_highlight_processing=True,
        highlight_saturation_threshold=250.0,
        highlight_min_area=100,
        highlight_target_percentile=90.0,
        highlight_inner_feather_px=3.0,
        highlight_pad=6,
        nan_fill_iterations=20,
    ):
        self.Nnum = Nnum
        self.viewidxs = build_center_grid_viewidxs(Nnum, grid_size=view_grid_size) if viewidxs is None else viewidxs
        self.white_viewidxs = build_center_grid_viewidxs(Nnum, grid_size=5) if white_viewidxs is None else white_viewidxs
        self.overexposed_grid_size = overexposed_grid_size
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.flip_h = flip_h
        self.flip_w = flip_w
        self.apply_white_balance = apply_white_balance
        self.apply_bad_pixel_mask = apply_bad_pixel_mask
        self.min_valid_weight = min_valid_weight
        self.output_scale = float(output_scale)
        self.output_dtype = str(output_dtype).lower()
        self.enable_highlight_processing = bool(enable_highlight_processing)
        self.highlight_saturation_threshold = float(highlight_saturation_threshold)
        self.highlight_min_area = int(highlight_min_area)
        self.highlight_target_percentile = float(highlight_target_percentile)
        self.highlight_inner_feather_px = float(highlight_inner_feather_px)
        self.highlight_pad = int(highlight_pad)
        self.nan_fill_iterations = int(nan_fill_iterations)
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
        full_bad_mask = tiff.imread(error_map_path) > 0
        logger.info(f'Loading centers: {centers_npy_path}')
        self.centers = np.load(centers_npy_path)

        v_indices, u_indices = np.unravel_index(self.viewidxs, (Nnum, Nnum))
        half_n = Nnum // 2
        self.dvs = (v_indices - half_n).astype(np.float32)
        self.dus = (u_indices - half_n).astype(np.float32)
        self.N_views = len(self.viewidxs)
        self.center_stack_idx = _center_view_stack_index(self.viewidxs, Nnum)
        self.white_view_mask = np.array([idx in set(self.white_viewidxs) for idx in self.viewidxs], dtype=bool)
        self.maps_x, self.maps_y = build_lattice_sampling_maps(
            self.centers,
            self.dvs,
            self.dus,
            flip_h=self.flip_h,
            flip_w=self.flip_w,
        )

        if overexposed_grid_size is None or overexposed_grid_size >= Nnum or overexposed_grid_size <= 0:
            self.overexposed_view_mask = np.ones(self.N_views, dtype=bool)
        else:
            center_set = set(build_center_grid_viewidxs(Nnum, overexposed_grid_size))
            self.overexposed_view_mask = np.array([idx in center_set for idx in self.viewidxs], dtype=bool)

        logger.info('Precomputing view-domain white gain...')
        slope_views = _remap_views(slope_map, self.maps_x, self.maps_y, self.crop_h, self.crop_w)
        slope_norm, white_scale = _normalize_slope_views(slope_views, white_percentile)
        if self.apply_white_balance:
            center_slope = slope_norm[self.center_stack_idx:self.center_stack_idx + 1]
            white_views = np.ones_like(slope_norm, dtype=np.float32)
            white_views[self.white_view_mask] = np.maximum(
                slope_norm[self.white_view_mask],
                white_relative_floor * center_slope,
            ).astype(np.float32)
            self.white_views = white_views
            self.white_views = np.nan_to_num(self.white_views, nan=1.0, posinf=1.0, neginf=1.0)
            self.white_views = np.maximum(self.white_views, 1e-6).astype(np.float32)
        else:
            self.white_views = np.ones_like(slope_norm, dtype=np.float32)
        logger.info(
            'View-domain white gain: '
            f'white_scale={white_scale:.6g}, '
            f'relative_floor={white_relative_floor:.3g}, '
            f'white_views={int(self.white_view_mask.sum())}/{self.N_views}, '
            f'output_scale={self.output_scale:.6g}, '
            f'output_dtype={self.output_dtype}'
        )

        if self.apply_bad_pixel_mask:
            self.bad_mask_views = _load_bad_mask_views(
                full_bad_mask,
                self.centers,
                self.viewidxs,
                self.Nnum,
                self.flip_h,
                self.flip_w,
                self.crop_h,
                self.crop_w,
            )
        else:
            self.bad_mask_views = np.zeros_like(self.white_views, dtype=bool)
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
                img = _read_grayscale_image(img_paths[0])
            else:
                img = _read_grayscale_image(input_data)
        elif isinstance(input_data, np.ndarray):
            img = input_data
        else:
            raise TypeError(f'Unsupported input type: {type(input_data)}')
        return self._preprocess_image(img)

    def _preprocess_image(self, img):
        balanced_raw = img.astype(np.float32)
        raw_views = _remap_views(
            balanced_raw,
            self.maps_x,
            self.maps_y,
            self.crop_h,
            self.crop_w,
        )

        sub_views = raw_views / self.white_views

        if self.apply_bad_pixel_mask:
            sub_views[self.bad_mask_views] = np.nan

        sub_views = _fill_nan_stack(sub_views, self.nan_fill_iterations)

        if self.enable_highlight_processing and self.overexposed_view_mask.any():
            sub_views, stats = _match_center_highlights(
                raw_views,
                sub_views,
                self.overexposed_view_mask,
                saturation_threshold=self.highlight_saturation_threshold,
                min_area=self.highlight_min_area,
                target_percentile=self.highlight_target_percentile,
                inner_feather_px=self.highlight_inner_feather_px,
                pad=self.highlight_pad,
            )
            if stats['processed_blobs'] > 0:
                logger.debug(f'Highlight consistency stats: {stats}')

        return _format_output(sub_views, self.output_scale, self.output_dtype)



