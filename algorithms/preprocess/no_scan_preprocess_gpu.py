"""
GPU Light Field Preprocessor — center-based sub-aperture extraction.

Uses precomputed MLA center grid + F.grid_sample (replacing cv2.remap),
then applies bad-pixel NaN masking, NaN filling, /255 normalization,
and field offset warping.

Drop-in replacement for the old pixel-demux LFImagePreprocessor.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
import tifffile as tiff
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.preprocess.view_sampling import build_normalized_torch_grid


class LFImagePreprocessor(nn.Module):

    def __init__(
        self,
        centers_npy_path: str | Path,
        slope_map_path: str | Path,
        error_map_path: str | Path,
        field_calibration_mat_path: str | Path,
        Nnum: int = 9,
        viewidxs: list[int] | None = None,
        crop_h: int = 768,
        crop_w: int = 1024,
        flip_h: bool = False,
        flip_w: bool = False,
        nan_fill_iterations: int = 5,
    ):
        """
        Args:
            centers_npy_path: path to ``mla_centers_ideal.npy`` (n_rows, n_cols, 2).
            slope_map_path: path to ``slope_map.tif`` (used for white balance).
            error_map_path: path to ``full_img_mask.tif`` (bad-pixel mask).
            field_calibration_mat_path: path to ``field_calibration.mat`` containing
                ``fieldoffset`` array for field offset warping.
            Nnum: micro-lens array pitch in pixels.
            viewidxs: which angular views to extract.
            crop_h, crop_w: spatial crop after extraction.
            flip_h, flip_w: flip flags matching NoScanPreprocessorV2.
            nan_fill_iterations: iterations for weighted NaN infill.
        """
        super().__init__()
        if viewidxs is None:
            viewidxs = [22, 31, 38, 39, 40, 41, 42, 49, 58]

        self.crop_h = crop_h
        self.crop_w = crop_w
        self.nan_fill_iterations = nan_fill_iterations
        self.n_views = len(viewidxs)

        # --- load auxiliary files ---
        centers = np.load(centers_npy_path)
        slope_map = tiff.imread(str(slope_map_path)).astype(np.float32)
        error_map = (tiff.imread(str(error_map_path)) > 0).astype(np.float32)
        valid_mask = (1.0 - error_map).astype(np.float32)
        raw_height, raw_width = slope_map.shape[:2]

        # --- white balance image (registered as buffer so it moves with .to(device)) ---
        white = slope_map * valid_mask
        white_max = white.max()
        if white_max > 0:
            white = white / white_max
        self.register_buffer('white', torch.from_numpy(white))
        self._warp_grid_cache: dict = {}

        # --- sub-aperture offsets (dvs / dus) ---
        v_indices, u_indices = np.unravel_index(viewidxs, (Nnum, Nnum))
        half_n = Nnum // 2
        dvs = (v_indices - half_n).astype(np.float32)
        dus = (u_indices - half_n).astype(np.float32)

        # --- build sampling grid for F.grid_sample (all views) ---
        maps_x, maps_y, extract_grid = build_normalized_torch_grid(
            centers,
            dvs,
            dus,
            raw_height,
            raw_width,
            flip_h=flip_h,
            flip_w=flip_w,
        )
        sub_masks = [
            cv2.remap(valid_mask, maps_x[idx], maps_y[idx], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for idx in range(self.n_views)
        ]

        # (N_views, n_rows, n_cols, 2)
        self.register_buffer('extract_grid', torch.from_numpy(extract_grid))
        # (N_views, n_rows, n_cols)
        self.register_buffer('sub_mask', torch.from_numpy(np.stack(sub_masks)))

        # --- NaN fill kernel ---
        s = float(np.sqrt(0.5))
        kernel = torch.tensor([[s, 1, s], [1, 0, 1], [s, 1, s]], dtype=torch.float32)
        self.register_buffer('fill_kernel', kernel.reshape(1, 1, 3, 3))

        # --- field offset shifts (load from .mat and interpolate to output resolution) ---
        mat = loadmat(str(field_calibration_mat_path), variable_names=['fieldoffset'])
        fieldoffset = mat['fieldoffset']  # (H_block, W_block, N_views, 2) in MATLAB order
        shifts = torch.from_numpy(fieldoffset).permute(1, 0, 2, 3).float()
        shifts = F.interpolate(
            shifts.permute(2, 3, 0, 1),       # → (C, 2, H_block, W_block)
            size=(crop_h, crop_w),
            mode='bilinear',
            align_corners=False,
        ).permute(2, 3, 0, 1).contiguous()    # → (crop_h, crop_w, C, 2)
        self.register_buffer('shifts', shifts)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, raw_img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_img: (H_raw, W_raw) GPU tensor, raw grayscale image (float32).
        Returns:
            (N_views, crop_h, crop_w) warped sub-aperture stack, float32.
        """
        # 1. white balance → bad pixels become inf/nan, then sanitize to 0
        balanced = raw_img / self.white
        clean = torch.where(torch.isfinite(balanced), balanced, torch.zeros_like(balanced))
        # (N_views, 1, H_raw, W_raw) — expand shares memory
        inp = clean.unsqueeze(0).unsqueeze(0).expand(self.n_views, -1, -1, -1)

        # 2. extract sub-apertures via grid_sample
        views = F.grid_sample(
            inp, self.extract_grid,
            mode='bilinear', padding_mode='border', align_corners=True,
        ).squeeze(1)  # (N_views, n_rows, n_cols)

        # 3. crop
        views = views[:, :self.crop_h, :self.crop_w]

        # 4. mark bad pixels as NaN
        mask_crop = self.sub_mask[:, :self.crop_h, :self.crop_w]
        views = torch.where(mask_crop > 0.5, views, torch.full_like(views, float('nan')))

        # 5. fill NaN
        if not torch.isfinite(views).all():
            for _ in range(self.nan_fill_iterations):
                views, changed = self._fill_nan(views)
                if not changed:
                    break

        # 6. normalize: /255, clamp [0, 1]
        views = torch.clamp(views, 0, 255.0) / 255.0

        # 7. field offset warp
        return self._warp(views)

    # ------------------------------------------------------------------
    # NaN fill (weighted neighbor convolution)
    # ------------------------------------------------------------------
    def _fill_nan(self, arr: torch.Tensor) -> tuple[torch.Tensor, bool]:
        invalid = ~torch.isfinite(arr)
        if not invalid.any():
            return arr, False
        valid = ~invalid
        arr0 = torch.where(valid, arr, torch.zeros_like(arr)).unsqueeze(1)
        valid_f = valid.float().unsqueeze(1)
        w_sum = F.conv2d(arr0, self.fill_kernel, padding=1).squeeze(1)
        v_sum = F.conv2d(valid_f, self.fill_kernel, padding=1).squeeze(1)
        fill_mask = invalid & (v_sum > 0)
        if not fill_mask.any():
            return arr, False
        filled = w_sum / torch.clamp(v_sum, min=1e-12)
        return torch.where(fill_mask, filled, arr), True

    # ------------------------------------------------------------------
    # field offset warp (cached grid)
    # ------------------------------------------------------------------
    def _warp(self, img: torch.Tensor) -> torch.Tensor:
        c, h, w = img.shape
        cache_key = (img.device, img.dtype, h, w)
        if cache_key not in self._warp_grid_cache:
            yy, xx = torch.meshgrid(
                torch.arange(h, device=img.device, dtype=img.dtype),
                torch.arange(w, device=img.device, dtype=img.dtype),
                indexing='ij',
            )
            sx = self.shifts[:h, :w, :, 0].permute(2, 0, 1).to(dtype=img.dtype)
            sy = self.shifts[:h, :w, :, 1].permute(2, 0, 1).to(dtype=img.dtype)
            wx = (xx.unsqueeze(0) - sx).clamp(0, w - 1)
            wy = (yy.unsqueeze(0) - sy).clamp(0, h - 1)
            gx = 2.0 * wx / (w - 1) - 1.0
            gy = 2.0 * wy / (h - 1) - 1.0
            self._warp_grid_cache[cache_key] = torch.stack((gx, gy), dim=-1).contiguous()

        warped = F.grid_sample(
            img.unsqueeze(1),
            self._warp_grid_cache[cache_key],
            mode='bicubic', padding_mode='border', align_corners=True,
        )
        return warped[:, 0]
