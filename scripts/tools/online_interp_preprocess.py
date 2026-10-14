from __future__ import annotations

"""Standalone CPU reference interface for online *_interp.tif preprocessing.

Purpose:
    Convert one raw camera frame into the same stack domain as the offline
    post-fieldoffset ``*_interp.tif`` assets, without scanning dataset folders
    or importing the calibration pipeline.

Canonical sources:
    - pipelines/run_extract_prefield.py
    - algorithms/preprocess/no_scan_preprocess.py
    - pipelines/run_apply_fieldoffset.py

If this reference ever disagrees with those files, the pipeline files above are
authoritative. This script intentionally carries only the runtime state needed
for online preprocessing: raw-calibration maps, MLA centers, view/crop/flip
settings, output encoding settings, and fieldoffset calibration.

Boundary:
    The optional highlight-consistency branch is intentionally not included in
    this compact reference. If a deployment enables that option, port and
    verify it against the canonical pipeline before use.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, Union

import cv2
import numpy as np
from scipy.io import loadmat
import tifffile as tiff
import torch
import torch.nn.functional as F


ViewSpec = Union[str, int, Sequence[int], np.ndarray]


@dataclass(frozen=True)
class OnlineInterpConfig:
    nnum: int = 9
    view_spec: ViewSpec = "all"
    white_view_spec: ViewSpec = "circle3.5"
    crop_h: int = 768
    crop_w: int = 1024
    flip_h: bool = False
    flip_w: bool = False
    output_scale: float = 320.0
    output_dtype: str = "uint8"
    apply_white_balance: bool = True
    apply_bad_pixel_mask: bool = True
    white_percentile: float = 99.95
    white_relative_floor: float = 0.8
    nan_fill_iterations: int = 20


@dataclass(frozen=True)
class FieldOffsetState:
    fieldoffset: np.ndarray
    viewidxs: np.ndarray
    uv_order: str = "vu"
    offset_component_order: str = "xy"
    block_axis_order: str = "xy"

    @classmethod
    def from_mat(cls, path: Union[str, Path], nnum: int) -> "FieldOffsetState":
        mat = loadmat(path)
        if "fieldoffset" not in mat:
            raise KeyError(f"field calibration mat missing key 'fieldoffset': {path}")

        uv_order = _string_from_mat(mat.get("uv_order", "vu"))
        offset_component_order = _string_from_mat(mat.get("offset_component_order", "xy"))
        block_axis_order = _string_from_mat(mat.get("block_axis_order", "xy"))
        uv_index_base = _scalar_from_mat(mat.get("uv_index_base", 0))

        if "viewidxs" in mat:
            viewidxs = np.asarray(mat["viewidxs"]).reshape(-1).astype(np.int64)
            if uv_index_base == 1:
                viewidxs = viewidxs - 1
            elif uv_index_base != 0:
                raise ValueError(f"Unsupported uv_index_base: {uv_index_base}")
        elif "uvs" in mat:
            uvs = np.asarray(mat["uvs"]).astype(np.int64)
            if uv_index_base == 1:
                uvs = uvs - 1
            elif uv_index_base != 0:
                raise ValueError(f"Unsupported uv_index_base: {uv_index_base}")
            if uv_order != "vu":
                raise ValueError(f"Cannot derive viewidxs from uvs with uv_order={uv_order!r}")
            viewidxs = np.asarray([int(uv[0]) * nnum + int(uv[1]) for uv in uvs.reshape(-1, 2)], dtype=np.int64)
        else:
            raise KeyError(f"field calibration mat missing both 'viewidxs' and 'uvs': {path}")

        fieldoffset = np.asarray(mat["fieldoffset"], dtype=np.float32)
        if fieldoffset.ndim != 4 or fieldoffset.shape[-1] != 2:
            raise ValueError(f"fieldoffset must have shape (blocks_x, blocks_y, views, 2), got {fieldoffset.shape}")
        if fieldoffset.shape[2] != len(viewidxs):
            raise ValueError(
                f"fieldoffset view count {fieldoffset.shape[2]} does not match viewidxs count {len(viewidxs)}"
            )

        return cls(
            fieldoffset=fieldoffset,
            viewidxs=viewidxs,
            uv_order=uv_order,
            offset_component_order=offset_component_order,
            block_axis_order=block_axis_order,
        )


class OnlineInterpPreprocessor:
    """Reusable online preprocessor for one-frame raw input."""

    def __init__(
        self,
        *,
        slope_map: np.ndarray,
        full_img_mask: np.ndarray,
        centers: np.ndarray,
        field: FieldOffsetState,
        config: OnlineInterpConfig,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("This reference interface is intentionally CPU-only.")

        self.viewidxs = resolve_viewidxs(config.view_spec, config.nnum)
        self.white_viewidxs = resolve_viewidxs(config.white_view_spec, config.nnum)
        self.field = field
        self._validate_field_state()

        self.centers = np.asarray(centers, dtype=np.float32)
        self.height = min(int(config.crop_h), int(self.centers.shape[0]))
        self.width = min(int(config.crop_w), int(self.centers.shape[1]))
        if self.height <= 1 or self.width <= 1:
            raise ValueError(f"Invalid output size: height={self.height}, width={self.width}")

        v_indices, u_indices = np.unravel_index(self.viewidxs, (config.nnum, config.nnum))
        half_n = config.nnum // 2
        dvs = (v_indices - half_n).astype(np.float32)
        dus = (u_indices - half_n).astype(np.float32)
        self.maps_x, self.maps_y = build_lattice_sampling_maps(
            self.centers,
            dvs,
            dus,
            flip_h=config.flip_h,
            flip_w=config.flip_w,
        )
        self.center_stack_idx = center_view_stack_index(self.viewidxs, config.nnum)
        self.white_view_mask = np.asarray([idx in set(self.white_viewidxs) for idx in self.viewidxs], dtype=bool)

        slope_views = remap_views(np.asarray(slope_map, dtype=np.float32), self.maps_x, self.maps_y, self.height, self.width)
        slope_norm = normalize_slope_views(slope_views, config.white_percentile)
        self.white_views = build_white_views(
            slope_norm,
            self.center_stack_idx,
            self.white_view_mask,
            config.white_relative_floor,
            config.apply_white_balance,
        )

        if config.apply_bad_pixel_mask:
            self.bad_mask_views = load_bad_mask_views(
                full_img_mask,
                self.centers,
                self.viewidxs,
                config.nnum,
                config.flip_h,
                config.flip_w,
                self.height,
                self.width,
            )
        else:
            self.bad_mask_views = np.zeros_like(self.white_views, dtype=bool)

        self._field_shifts = build_field_shifts(field.fieldoffset, self.height, self.width, self.device)
        yy, xx = torch_meshgrid_ij(
            torch.arange(self.height, device=self.device),
            torch.arange(self.width, device=self.device),
        )
        self._xx = xx
        self._yy = yy
        self._view_index_to_stack = {int(viewidx): stack_idx for stack_idx, viewidx in enumerate(self.viewidxs)}

    @classmethod
    def from_files(
        cls,
        *,
        slope_map_path: Union[str, Path],
        full_img_mask_path: Union[str, Path],
        centers_npy_path: Union[str, Path],
        field_calibration_mat: Union[str, Path],
        config: OnlineInterpConfig,
        device: Union[str, torch.device] = "cpu",
    ) -> "OnlineInterpPreprocessor":
        field = FieldOffsetState.from_mat(field_calibration_mat, nnum=config.nnum)
        return cls(
            slope_map=tiff.imread(slope_map_path),
            full_img_mask=tiff.imread(full_img_mask_path),
            centers=np.load(centers_npy_path),
            field=field,
            config=config,
            device=device,
        )

    def extract_prefield_float(self, raw_frame: np.ndarray) -> np.ndarray:
        raw_views = remap_views(
            np.asarray(raw_frame, dtype=np.float32),
            self.maps_x,
            self.maps_y,
            self.height,
            self.width,
        )
        sub_views = raw_views / self.white_views
        if self.config.apply_bad_pixel_mask:
            sub_views[self.bad_mask_views] = np.nan
        sub_views = fill_nan_stack(sub_views, self.config.nan_fill_iterations)
        return np.clip(sub_views / float(self.config.output_scale), 0.0, 1.0).astype(np.float32)

    def process_raw(self, raw_frame: np.ndarray) -> np.ndarray:
        prefield = encode_stack(self.extract_prefield_float(raw_frame), self.config.output_dtype)
        corrected = self.apply_field_offsets(prefield)
        return restore_dtype(corrected, prefield.dtype)

    def apply_field_offsets(self, stack: np.ndarray) -> np.ndarray:
        img = torch.from_numpy(normalize_stack(stack)).float().to(self.device)
        for local_view, view_idx in enumerate(np.asarray(self.field.viewidxs).reshape(-1)):
            stack_idx = self._view_index_to_stack.get(int(view_idx))
            if stack_idx is None:
                continue
            shift_x = self._field_shifts[:, :, local_view, 0]
            shift_y = self._field_shifts[:, :, local_view, 1]
            wx = (self._xx - shift_x).clamp(0, self.width - 1)
            wy = (self._yy - shift_y).clamp(0, self.height - 1)
            grid = torch.stack(
                (
                    2.0 * wx / (self.width - 1) - 1.0,
                    2.0 * wy / (self.height - 1) - 1.0,
                ),
                dim=-1,
            ).unsqueeze(0)
            warped = F.grid_sample(
                img[stack_idx : stack_idx + 1][None],
                grid,
                mode="bicubic",
                padding_mode="border",
                align_corners=True,
            )
            img[stack_idx : stack_idx + 1] = warped[0, 0].clamp(0, 1)
        return img.cpu().numpy().clip(0.0, 1.0)

    def _validate_field_state(self) -> None:
        if self.field.uv_order != "vu":
            raise ValueError(f"Unsupported uv_order: {self.field.uv_order}")
        if self.field.offset_component_order != "xy":
            raise ValueError(f"Unsupported offset_component_order: {self.field.offset_component_order}")
        if self.field.block_axis_order != "xy":
            raise ValueError(f"Unsupported block_axis_order: {self.field.block_axis_order}")


def resolve_viewidxs(spec: ViewSpec, nnum: int) -> np.ndarray:
    if spec is None:
        spec = "all"
    if isinstance(spec, str):
        normalized = spec.strip().lower()
        if normalized == "all":
            return np.arange(nnum * nnum, dtype=np.int64)
        if normalized.startswith("center"):
            parts = normalized[len("center") :].split("x")
            if len(parts) != 2 or parts[0] != parts[1]:
                raise ValueError(f"Unsupported center view spec: {spec}")
            return np.asarray(build_center_grid_viewidxs(nnum, int(parts[0])), dtype=np.int64)
        if normalized.startswith("circle"):
            return np.asarray(build_center_circle_viewidxs(nnum, float(normalized[len("circle") :])), dtype=np.int64)
        raise ValueError(f"Unsupported view spec: {spec}")
    if isinstance(spec, (int, np.integer)):
        return np.asarray(build_center_grid_viewidxs(nnum, int(spec)), dtype=np.int64)
    values = np.asarray(list(spec), dtype=np.int64)
    if np.any(values < 0) or np.any(values >= nnum * nnum):
        raise ValueError(f"View indices out of range for nnum={nnum}: {values.tolist()}")
    return values


def build_center_grid_viewidxs(nnum: int, grid_size: int) -> list[int]:
    if grid_size <= 0 or grid_size > nnum:
        raise ValueError(f"grid_size out of range: {grid_size}")
    start = (nnum - grid_size) // 2
    end = start + grid_size
    return [v * nnum + u for v in range(start, end) for u in range(start, end)]


def build_center_circle_viewidxs(nnum: int, radius: float) -> list[int]:
    if radius < 0:
        raise ValueError(f"radius must be non-negative: {radius}")
    center = nnum // 2
    radius_sq = radius * radius
    return [
        v * nnum + u
        for v in range(nnum)
        for u in range(nnum)
        if (v - center) ** 2 + (u - center) ** 2 <= radius_sq
    ]


def estimate_lattice_unit_vectors(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_mask = np.isfinite(centers[:, :, 0]) & np.isfinite(centers[:, :, 1])
    row_idx, col_idx = np.where(valid_mask)
    if len(row_idx) < 3:
        raise ValueError("At least three finite MLA centers are required.")
    design = np.column_stack(
        [
            np.ones_like(row_idx, dtype=np.float64),
            col_idx.astype(np.float64),
            row_idx.astype(np.float64),
        ]
    )
    x_values = centers[valid_mask, 1].astype(np.float64)
    y_values = centers[valid_mask, 0].astype(np.float64)
    x_beta = np.linalg.lstsq(design, x_values, rcond=None)[0]
    y_beta = np.linalg.lstsq(design, y_values, rcond=None)[0]
    col_vec = np.asarray([x_beta[1], y_beta[1]], dtype=np.float64)
    row_vec = np.asarray([x_beta[2], y_beta[2]], dtype=np.float64)
    col_norm = float(np.linalg.norm(col_vec))
    row_norm = float(np.linalg.norm(row_vec))
    if col_norm <= 0 or row_norm <= 0:
        raise ValueError("Degenerate MLA lattice basis.")
    return (col_vec / col_norm).astype(np.float32), (row_vec / row_norm).astype(np.float32)


def build_lattice_sampling_maps(
    centers: np.ndarray,
    dvs: np.ndarray,
    dus: np.ndarray,
    *,
    flip_h: bool = False,
    flip_w: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    centers_arr = np.asarray(centers, dtype=np.float32)
    dvs_arr = np.asarray(dvs, dtype=np.float32)
    dus_arr = np.asarray(dus, dtype=np.float32)
    if dvs_arr.shape != dus_arr.shape:
        raise ValueError(f"dvs and dus must have matching shapes, got {dvs_arr.shape} and {dus_arr.shape}")

    center_y = centers_arr[:, :, 0]
    center_x = centers_arr[:, :, 1]
    col_unit, row_unit = estimate_lattice_unit_vectors(centers_arr)
    maps_x = np.empty((len(dvs_arr), centers_arr.shape[0], centers_arr.shape[1]), dtype=np.float32)
    maps_y = np.empty_like(maps_x)
    for idx, (dv, du) in enumerate(zip(dvs_arr, dus_arr)):
        du_eff = -du if flip_w else du
        dv_eff = -dv if flip_h else dv
        sample_x = center_x + du_eff * col_unit[0] + dv_eff * row_unit[0]
        sample_y = center_y + du_eff * col_unit[1] + dv_eff * row_unit[1]
        if flip_h:
            sample_x = np.flip(sample_x, axis=0)
            sample_y = np.flip(sample_y, axis=0)
        if flip_w:
            sample_x = np.flip(sample_x, axis=1)
            sample_y = np.flip(sample_y, axis=1)
        maps_x[idx] = sample_x
        maps_y[idx] = sample_y
    return maps_x, maps_y


def remap_views(image: np.ndarray, maps_x: np.ndarray, maps_y: np.ndarray, height: int, width: int) -> np.ndarray:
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
    return views[:, :height, :width]


def normalize_slope_views(slope_views: np.ndarray, percentile: float) -> np.ndarray:
    valid = slope_views[np.isfinite(slope_views) & (slope_views > 0)]
    if valid.size == 0:
        raise ValueError("slope_map has no positive finite samples for white gain normalization")
    scale = float(np.percentile(valid, percentile))
    if scale <= 0:
        raise ValueError(f"Invalid white gain scale: {scale}")
    return np.clip(slope_views / (scale + 1e-6), 0.0, 1.0).astype(np.float32)


def center_view_stack_index(viewidxs: Sequence[int], nnum: int) -> int:
    center_viewidx = (nnum // 2) * nnum + (nnum // 2)
    for idx, viewidx in enumerate(viewidxs):
        if int(viewidx) == center_viewidx:
            return idx
    return len(viewidxs) // 2


def build_white_views(
    slope_norm: np.ndarray,
    center_stack_idx: int,
    white_view_mask: np.ndarray,
    white_relative_floor: float,
    apply_white_balance: bool,
) -> np.ndarray:
    if not apply_white_balance:
        return np.ones_like(slope_norm, dtype=np.float32)
    center_slope = slope_norm[center_stack_idx : center_stack_idx + 1]
    white_views = np.ones_like(slope_norm, dtype=np.float32)
    white_views[white_view_mask] = np.maximum(
        slope_norm[white_view_mask],
        white_relative_floor * center_slope,
    ).astype(np.float32)
    white_views = np.nan_to_num(white_views, nan=1.0, posinf=1.0, neginf=1.0)
    return np.maximum(white_views, 1e-6).astype(np.float32)


def load_bad_mask_views(
    mask: np.ndarray,
    centers: np.ndarray,
    viewidxs: Sequence[int],
    nnum: int,
    flip_h: bool,
    flip_w: bool,
    height: int,
    width: int,
) -> np.ndarray:
    mask_bool = np.asarray(mask).astype(bool)
    n_rows, n_cols = centers.shape[:2]
    expected_shape = (n_rows * nnum, n_cols * nnum)
    if mask_bool.shape != expected_shape:
        raise ValueError(f"full_img_mask must have shape {expected_shape}, got {mask_bool.shape}")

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
    return views[:, :height, :width]


def fill_nan_weighted(arr: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [
            [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
            [1.0, 0.0, 1.0],
            [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
        ],
        dtype=np.float32,
    )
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
        for idx in range(arr.shape[0]):
            out[idx] = fill_nan_weighted(arr[idx])
        return out
    raise ValueError(f"Unsupported ndarray rank: {arr.ndim}")


def fill_nan_stack(stack: np.ndarray, iterations: int) -> np.ndarray:
    out = stack.copy()
    for _ in range(int(iterations)):
        if np.isfinite(out).all():
            return out.astype(np.float32)
        out = fill_nan_weighted(out)
    if not np.isfinite(out).all():
        fallback = float(np.nanmedian(out)) if np.isfinite(out).any() else 0.0
        out = np.nan_to_num(out, nan=fallback, posinf=fallback, neginf=0.0)
    return out.astype(np.float32)


def encode_stack(stack: np.ndarray, output_dtype: str) -> np.ndarray:
    normalized = np.clip(stack, 0.0, 1.0)
    output_dtype = str(output_dtype).lower()
    if output_dtype == "float32":
        return normalized.astype(np.float32)
    if output_dtype == "uint8":
        return np.rint(normalized * 255.0).astype(np.uint8)
    raise ValueError(f"Unsupported output_dtype: {output_dtype}")


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    out = stack.astype(np.float32)
    if np.nanmax(out) > 2.0:
        if np.issubdtype(stack.dtype, np.integer):
            out /= float(np.iinfo(stack.dtype).max)
        else:
            out /= 255.0
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def restore_dtype(stack: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        max_value = float(np.iinfo(dtype).max)
        return np.rint(stack.clip(0.0, 1.0) * max_value).astype(dtype)
    return stack.astype(dtype)


def build_field_shifts(fieldoffset: np.ndarray, height: int, width: int, device: torch.device) -> torch.Tensor:
    shifts = torch.from_numpy(np.asarray(fieldoffset, dtype=np.float32)).permute(1, 0, 2, 3).float()
    shifts = F.interpolate(
        shifts.permute(2, 3, 0, 1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(2, 3, 0, 1)
    return shifts.to(device)


def torch_meshgrid_ij(y: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        return torch.meshgrid(y, x, indexing="ij")
    except TypeError:
        return torch.meshgrid(y, x)


def read_grayscale_image(path: Union[str, Path]) -> np.ndarray:
    path = Path(path)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        return img
    if path.suffix.lower() in {".tif", ".tiff"}:
        img = tiff.imread(path)
        if img.ndim == 2:
            return img
        if img.ndim == 3:
            return img[:, :, 0]
    raise ValueError(f"Failed to read grayscale image: {path}")


def _scalar_from_mat(value: Any) -> int:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            raise ValueError("MAT value is empty.")
        return int(np.asarray(value).reshape(-1)[0])
    return int(value)


def _string_from_mat(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"U", "S"}:
            return "".join(np.asarray(value).reshape(-1).tolist()).strip()
        if value.dtype == object:
            return "".join(_string_from_mat(item) for item in np.asarray(value).reshape(-1)).strip()
        flattened = np.asarray(value).reshape(-1)
        return "".join(str(item) for item in flattened).strip()
    return str(value).strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process one raw frame into the online *_interp.tif stack domain.")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--slope-map", required=True, type=Path)
    parser.add_argument("--full-img-mask", required=True, type=Path)
    parser.add_argument("--centers", required=True, type=Path)
    parser.add_argument("--field-calibration", required=True, type=Path)
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument("--view-spec", default="all")
    parser.add_argument("--white-view-spec", default="circle3.5")
    parser.add_argument("--crop-h", type=int, default=768)
    parser.add_argument("--crop-w", type=int, default=1024)
    parser.add_argument("--flip-h", action="store_true")
    parser.add_argument("--flip-w", action="store_true")
    parser.add_argument("--output-scale", type=float, default=320.0)
    parser.add_argument("--output-dtype", choices=["uint8", "float32"], default="uint8")
    parser.add_argument("--disable-white-balance", action="store_true")
    parser.add_argument("--disable-bad-pixel-mask", action="store_true")
    parser.add_argument("--white-percentile", type=float, default=99.95)
    parser.add_argument("--white-relative-floor", type=float, default=0.8)
    parser.add_argument("--nan-fill-iterations", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = OnlineInterpConfig(
        nnum=args.nnum,
        view_spec=args.view_spec,
        white_view_spec=args.white_view_spec,
        crop_h=args.crop_h,
        crop_w=args.crop_w,
        flip_h=args.flip_h,
        flip_w=args.flip_w,
        output_scale=args.output_scale,
        output_dtype=args.output_dtype,
        apply_white_balance=not args.disable_white_balance,
        apply_bad_pixel_mask=not args.disable_bad_pixel_mask,
        white_percentile=args.white_percentile,
        white_relative_floor=args.white_relative_floor,
        nan_fill_iterations=args.nan_fill_iterations,
    )
    processor = OnlineInterpPreprocessor.from_files(
        slope_map_path=args.slope_map,
        full_img_mask_path=args.full_img_mask,
        centers_npy_path=args.centers,
        field_calibration_mat=args.field_calibration,
        config=config,
    )
    out = processor.process_raw(read_grayscale_image(args.raw))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tiff.imwrite(args.out, out)


if __name__ == "__main__":
    main()
