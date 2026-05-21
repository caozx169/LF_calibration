from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import build_center_grid_viewidxs, fill_nan_weighted
from algorithms.preprocess.view_sampling import extract_selected_subapertures
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps
from algorithms.preprocess.white_gain import _estimate_core_refs
from algorithms.preprocess.white_gain import build_constrained_white_gain


RAW_1031 = Path(r"E:\rawdata\20251031\real\00009\Pic_20251031201615202-790.bmp")
CALIB_DIR = Path(r"D:\BBNC\Dataset\20251222\raw_calib_assets")

OUT_DIR = Path(r"debug\v1031")
OUT_81 = OUT_DIR / "raw81.tif"
OUT_25_UNFILLED = OUT_DIR / "bad25nan.tif"
OUT_25_FILLED = OUT_DIR / "bad25fill.tif"
OUT_25_UINT8 = OUT_DIR / "bad25u8.tif"
OUT_WB25_UNFILLED = OUT_DIR / "wb25nan.tif"
OUT_WB25_FILLED = OUT_DIR / "wb25fill.tif"
OUT_WB25_UINT8 = OUT_DIR / "wb25u8.tif"

N_NUM = 9
CROP_H = 768
CROP_W = 1024
FLIP_H = True
FLIP_W = True
MIN_VALID_WEIGHT = 0.5
DEBUG_PIXEL = True
DEBUG_FRAME_1BASED = 21
DEBUG_X = 941
DEBUG_Y = 33
CHECK_TIF = OUT_DIR / "check.tif"


def view_offsets(grid_size: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return lattice-direction angular offsets for a centered view grid."""
    viewidxs = build_center_grid_viewidxs(N_NUM, grid_size=grid_size)
    v_indices, u_indices = np.unravel_index(viewidxs, (N_NUM, N_NUM))
    half = N_NUM // 2
    dvs = (v_indices - half).astype(np.float32)
    dus = (u_indices - half).astype(np.float32)
    return dvs, dus, viewidxs


def extract_views(raw: np.ndarray, centers: np.ndarray, grid_size: int) -> np.ndarray:
    """Extract raw sub-aperture views without white balance or bad-pixel handling."""
    dvs, dus, _ = view_offsets(grid_size)
    views = extract_selected_subapertures(raw, centers, dvs, dus, flip_h=FLIP_H, flip_w=FLIP_W)
    return views[:, :CROP_H, :CROP_W]


def fill_nan_stack(stack: np.ndarray, iterations: int = 20) -> np.ndarray:
    """Fill NaN pixels by repeated 8-neighbor weighted averaging."""
    out = stack.copy()
    for _ in range(iterations):
        if np.isfinite(out).all():
            return out
        next_out = fill_nan_weighted(out)
        if np.array_equal(np.isfinite(next_out), np.isfinite(out)):
            out = next_out
            break
        out = next_out

    if not np.isfinite(out).all():
        fallback = float(np.nanmedian(out)) if np.isfinite(out).any() else 0.0
        out = np.nan_to_num(out, nan=fallback, posinf=fallback, neginf=0.0)
    return out


def extract_25_with_badpixel_fill(raw: np.ndarray, centers: np.ndarray, valid_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 25 views with bad pixels removed by valid-weight remap, then NaN-filled."""
    dvs, dus, _ = view_offsets(grid_size=5)
    views = extract_selected_subapertures(
        raw,
        centers,
        dvs,
        dus,
        flip_h=FLIP_H,
        flip_w=FLIP_W,
    )[:, :CROP_H, :CROP_W]
    weight = extract_selected_subapertures(
        valid_raw,
        centers,
        dvs,
        dus,
        flip_h=FLIP_H,
        flip_w=FLIP_W,
    )[:, :CROP_H, :CROP_W]

    unfilled = views.copy()
    unfilled[weight < MIN_VALID_WEIGHT] = np.nan
    return unfilled, fill_nan_stack(unfilled)


def extract_25_with_white_and_badpixel_fill(
    raw: np.ndarray,
    centers: np.ndarray,
    full_bad: np.ndarray,
    valid_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply constrained white gain in raw space, then remap and mask by confidence."""
    slope = tif.imread(CALIB_DIR / "slope_map.tif").astype(np.float32)
    gain = build_gain_v2(slope, full_bad, centers)

    corrected = np.divide(raw, gain, out=np.zeros_like(raw, dtype=np.float32), where=gain > 0)
    views = extract_views(corrected, centers, grid_size=5)

    dvs, dus, _ = view_offsets(grid_size=5)
    weight = extract_selected_subapertures(
        valid_raw,
        centers,
        dvs,
        dus,
        flip_h=FLIP_H,
        flip_w=FLIP_W,
    )[:, :CROP_H, :CROP_W]

    unfilled = views.copy()
    unfilled[weight < MIN_VALID_WEIGHT] = np.nan
    return unfilled, fill_nan_stack(unfilled)


def fit_center_affine(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit x/y = origin + col * col_vec + row * row_vec from ideal centers."""
    valid = np.isfinite(centers[..., 0]) & np.isfinite(centers[..., 1])
    rows, cols = np.where(valid)
    design = np.column_stack(
        [
            np.ones_like(rows, dtype=np.float64),
            cols.astype(np.float64),
            rows.astype(np.float64),
        ]
    )
    x_beta = np.linalg.lstsq(design, centers[valid, 1].astype(np.float64), rcond=None)[0]
    y_beta = np.linalg.lstsq(design, centers[valid, 0].astype(np.float64), rcond=None)[0]
    origin_xy = np.array([x_beta[0], y_beta[0]], dtype=np.float64)
    basis = np.array(
        [
            [x_beta[1], x_beta[2]],
            [y_beta[1], y_beta[2]],
        ],
        dtype=np.float64,
    )
    return origin_xy, basis


def build_gain_v2(slope: np.ndarray, full_bad: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Build gain with nearest-MLA core refs instead of square floor stamping."""
    valid_raw = ~full_bad
    core_ref_grid, fallback = _estimate_core_refs(slope, valid_raw, centers, core_radius=2.0)
    origin_xy, basis = fit_center_affine(centers)
    inv_basis = np.linalg.inv(basis)
    n_rows, n_cols = centers.shape[:2]

    gain = np.empty_like(slope, dtype=np.float32)
    x_values = np.arange(slope.shape[1], dtype=np.float64)
    for y0 in range(0, slope.shape[0], 256):
        y1 = min(slope.shape[0], y0 + 256)
        y_values = np.arange(y0, y1, dtype=np.float64)
        xx, yy = np.meshgrid(x_values, y_values, indexing="xy")
        dx = xx - origin_xy[0]
        dy = yy - origin_xy[1]
        col_f = inv_basis[0, 0] * dx + inv_basis[0, 1] * dy
        row_f = inv_basis[1, 0] * dx + inv_basis[1, 1] * dy
        col_idx = np.clip(np.rint(col_f).astype(np.int32), 0, n_cols - 1)
        row_idx = np.clip(np.rint(row_f).astype(np.int32), 0, n_rows - 1)

        core_ref_raw = core_ref_grid[row_idx, col_idx]
        block = slope[y0:y1].astype(np.float32, copy=True)
        invalid = full_bad[y0:y1] | ~np.isfinite(block) | (block <= 0)
        block[invalid] = core_ref_raw[invalid]
        block = np.maximum(block, 0.8 * core_ref_raw)
        gain[y0:y1] = block

    scale_values = gain[valid_raw & np.isfinite(gain) & (gain > 0)]
    white_scale = float(np.percentile(scale_values, 99.95))
    gain = gain / white_scale
    gain = np.nan_to_num(gain, nan=1.0, posinf=1.0, neginf=1.0).astype(np.float32)
    return gain


def bilinear_at(image: np.ndarray, x: float, y: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Sample one image like cv2.remap bilinear interpolation at an interior point."""
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    wx = float(x - x0)
    wy = float(y - y0)
    patch = image[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    weights = np.array(
        [
            [(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy)],
            [(1.0 - wx) * wy, wx * wy],
        ],
        dtype=np.float32,
    )
    return float(np.sum(patch * weights)), patch, weights


def debug_one_pixel(raw: np.ndarray, centers: np.ndarray, full_bad: np.ndarray, valid_raw: np.ndarray) -> None:
    """Drop into pdb for one remap pixel in the 25-view stack."""
    dvs, dus, viewidxs = view_offsets(grid_size=5)
    frame_idx = DEBUG_FRAME_1BASED - 1
    viewidx = viewidxs[frame_idx]
    view_v, view_u = np.unravel_index(viewidx, (N_NUM, N_NUM))
    maps_x, maps_y = build_lattice_sampling_maps(centers, dvs, dus, flip_h=FLIP_H, flip_w=FLIP_W)
    sample_x = float(maps_x[frame_idx, DEBUG_Y, DEBUG_X])
    sample_y = float(maps_y[frame_idx, DEBUG_Y, DEBUG_X])

    slope = tif.imread(CALIB_DIR / "slope_map.tif").astype(np.float32)
    gain = build_gain_v2(slope, full_bad, centers)
    corrected = np.divide(raw, gain, out=np.zeros_like(raw, dtype=np.float32), where=gain > 0)

    raw_value, raw_patch, weights = bilinear_at(raw, sample_x, sample_y)
    gain_value, gain_patch, _ = bilinear_at(gain, sample_x, sample_y)
    corrected_value, corrected_patch, _ = bilinear_at(corrected, sample_x, sample_y)
    valid_value, valid_patch, _ = bilinear_at(valid_raw, sample_x, sample_y)
    bad_patch = full_bad[
        int(np.floor(sample_y)) : int(np.floor(sample_y)) + 2,
        int(np.floor(sample_x)) : int(np.floor(sample_x)) + 2,
    ]

    print("debug frame:", DEBUG_FRAME_1BASED, "viewidx:", viewidx, "vu:", (int(view_v), int(view_u)))
    print("output xy:", (DEBUG_X, DEBUG_Y), "raw sample xy:", (sample_x, sample_y))
    print("bilinear weights:\n", weights)
    print("raw patch:\n", raw_patch, "raw remap:", raw_value)
    print("gain patch:\n", gain_patch, "gain remap:", gain_value)
    print("corrected patch:\n", corrected_patch, "corrected remap:", corrected_value)
    print("valid patch:\n", valid_patch, "valid remap:", valid_value)
    print("full_bad patch:\n", bad_patch.astype(np.uint8))
    CHECK_TIF.parent.mkdir(parents=True, exist_ok=True)
    tif.imwrite(CHECK_TIF, gain)
    breakpoint()


def main() -> None:
    raw = cv2.imread(str(RAW_1031), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(RAW_1031)
    raw = raw.astype(np.float32)

    centers = np.load(CALIB_DIR / "mla_centers_ideal.npy").astype(np.float32)
    full_bad = tif.imread(CALIB_DIR / "full_img_mask.tif") > 0
    valid_raw = (~full_bad).astype(np.float32)

    if DEBUG_PIXEL:
        debug_one_pixel(raw, centers, full_bad, valid_raw)
        return

    raw81 = extract_views(raw, centers, grid_size=9)
    raw25_unfilled, raw25_filled = extract_25_with_badpixel_fill(raw, centers, valid_raw)
    raw25_uint8 = (np.clip(raw25_filled / 255.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    wb25_unfilled, wb25_filled = extract_25_with_white_and_badpixel_fill(raw, centers, full_bad, valid_raw)
    wb25_uint8 = (np.clip(wb25_filled / 400.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    for path in (
        OUT_81,
        OUT_25_UNFILLED,
        OUT_25_FILLED,
        OUT_25_UINT8,
        OUT_WB25_UNFILLED,
        OUT_WB25_FILLED,
        OUT_WB25_UINT8,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    tif.imwrite(OUT_81, raw81.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_25_UNFILLED, raw25_unfilled.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_25_FILLED, raw25_filled.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_25_UINT8, raw25_uint8, imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_WB25_UNFILLED, wb25_unfilled.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_WB25_FILLED, wb25_filled.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_WB25_UINT8, wb25_uint8, imagej=True, metadata={"axes": "ZYX"})

    print(f"81-view no WB/no mask: {OUT_81}")
    print(f"25-view bad-pixel unfilled: {OUT_25_UNFILLED}")
    print(f"25-view bad-pixel filled: {OUT_25_FILLED}")
    print(f"25-view bad-pixel uint8: {OUT_25_UINT8}")
    print(f"25-view white+bad-pixel unfilled: {OUT_WB25_UNFILLED}")
    print(f"25-view white+bad-pixel filled: {OUT_WB25_FILLED}")
    print(f"25-view white+bad-pixel uint8: {OUT_WB25_UINT8}")


if __name__ == "__main__":
    main()
