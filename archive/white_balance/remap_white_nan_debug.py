from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import tifffile as tif
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import build_center_grid_viewidxs, fill_nan_weighted
from algorithms.preprocess.view_sampling import build_lattice_sampling_maps


ASSET_DIR = Path(r"D:\BBNC\Dataset\20251222\raw_calib_assets")
OUT_DIR = Path(r"debug\v1031")
MASK_MOSAIC_PATH = OUT_DIR / "full img mask.tif"
RAW_1031 = Path(r"E:\rawdata\20251031\real\00009\Pic_20251031201615202-790.bmp")
RAW_1222 = Path(r"E:\rawdata\20251222\real1\00002\Pic_127.bmp")

N_NUM = 9
VIEW_GRID_SIZE = 5
CROP_H = 768
CROP_W = 1024
FLIP_H = True
FLIP_W = True
WHITE_PERCENTILE = 99.95
CENTER_GAIN_FLOOR = 0.8
NAN_FILL_ITERATIONS = 20
SATURATION_THRESHOLD = 250.0
MIN_HIGHLIGHT_AREA = 100
MIN_SAT_PIXELS_PER_VIEW = 5
HIGHLIGHT_PAD = 6
HIGHLIGHT_INNER_FEATHER_PX = 3.0


def view_offsets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return selected view offsets and their original angular indices."""
    viewidxs = build_center_grid_viewidxs(N_NUM, grid_size=VIEW_GRID_SIZE)
    view_v, view_u = np.unravel_index(viewidxs, (N_NUM, N_NUM))
    half = N_NUM // 2
    dvs = (view_v - half).astype(np.float32)
    dus = (view_u - half).astype(np.float32)
    return dvs, dus, view_v.astype(np.int32), view_u.astype(np.int32)


def remap_views(image: np.ndarray, maps_x: np.ndarray, maps_y: np.ndarray) -> np.ndarray:
    """Remap one raw-space image into the selected view stack."""
    image_f32 = image.astype(np.float32, copy=False)
    views = np.empty_like(maps_x, dtype=np.float32)
    for idx in tqdm(range(maps_x.shape[0]), desc="remap views"):
        views[idx] = cv2.remap(
            image_f32,
            maps_x[idx],
            maps_y[idx],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return views[:, :CROP_H, :CROP_W]


def normalize_slope_views(slope_views: np.ndarray) -> np.ndarray:
    """Normalize remapped slope by p99.95 and clip to [0, 1]."""
    valid = slope_views[np.isfinite(slope_views) & (slope_views > 0)]
    scale = float(np.percentile(valid, WHITE_PERCENTILE))
    return np.clip(slope_views / (scale + 1e-6), 0.0, 1.0).astype(np.float32)


def build_gain_from_center(slope_norm: np.ndarray) -> np.ndarray:
    """Use absolute normalized slope as gain with a floor relative to the center view."""
    center_idx = slope_norm.shape[0] // 2
    center = slope_norm[center_idx : center_idx + 1]
    gain = np.maximum(slope_norm, CENTER_GAIN_FLOOR * center)
    gain = np.nan_to_num(gain, nan=1.0, posinf=1.0, neginf=1.0)
    return np.maximum(gain, 1e-6).astype(np.float32)


def load_local_mask_views(mask_path: Path, view_v: np.ndarray, view_u: np.ndarray) -> np.ndarray:
    """Load MLA-local mosaic mask and extract the same view order as remap output."""
    mask_mosaic = tif.imread(mask_path).astype(bool)
    if mask_mosaic.shape[0] % N_NUM != 0 or mask_mosaic.shape[1] % N_NUM != 0:
        raise ValueError(f"Mask mosaic shape must be divisible by {N_NUM}, got {mask_mosaic.shape}")
    n_rows = mask_mosaic.shape[0] // N_NUM
    n_cols = mask_mosaic.shape[1] // N_NUM
    local = mask_mosaic.reshape(n_rows, N_NUM, n_cols, N_NUM).transpose(0, 2, 1, 3)

    views = np.empty((len(view_v), n_rows, n_cols), dtype=bool)
    for idx, (v, u) in enumerate(zip(view_v, view_u)):
        vv = N_NUM - 1 - v if FLIP_H else v
        uu = N_NUM - 1 - u if FLIP_W else u
        view = local[:, :, vv, uu]
        if FLIP_H:
            view = np.flip(view, axis=0)
        if FLIP_W:
            view = np.flip(view, axis=1)
        views[idx] = view
    return views[:, :CROP_H, :CROP_W]


def fill_nan_stack(stack: np.ndarray) -> np.ndarray:
    """Fill NaNs by repeated local neighbor averaging."""
    out = stack.copy()
    for _ in tqdm(range(NAN_FILL_ITERATIONS), desc="fill NaN"):
        if np.isfinite(out).all():
            return out
        out = fill_nan_weighted(out)
    if not np.isfinite(out).all():
        fallback = float(np.nanmedian(out)) if np.isfinite(out).any() else 0.0
        out = np.nan_to_num(out, nan=fallback, posinf=fallback, neginf=0.0)
    return out.astype(np.float32)


def match_center_highlights(raw_views: np.ndarray, corrected: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Match saturated highlight intensity across the center 5x5 views."""
    out = corrected.copy()
    sat = raw_views > SATURATION_THRESHOLD
    kernel = np.ones((3, 3), np.uint8)
    for idx in range(sat.shape[0]):
        sat[idx] = cv2.morphologyEx(sat[idx].astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)

    sat_projection = np.max(sat, axis=0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(sat_projection, connectivity=8)
    stats = {
        "candidate_blobs": max(0, int(num_labels) - 1),
        "area_kept_blobs": 0,
        "processed_blobs": 0,
        "adjusted_view_regions": 0,
    }

    for label_idx in range(1, num_labels):
        blob = labels == label_idx
        if int(blob.sum()) < MIN_HIGHLIGHT_AREA:
            continue
        stats["area_kept_blobs"] += 1

        x, y, w, h = cv2.boundingRect(blob.astype(np.uint8))
        y0 = max(0, y - HIGHLIGHT_PAD)
        y1 = min(blob.shape[0], y + h + HIGHLIGHT_PAD)
        x0 = max(0, x - HIGHLIGHT_PAD)
        x1 = min(blob.shape[1], x + w + HIGHLIGHT_PAD)

        per_view_values = []
        per_view_indices = []
        for idx in range(sat.shape[0]):
            view_sat = sat[idx] & blob
            if int(view_sat.sum()) < MIN_SAT_PIXELS_PER_VIEW:
                continue
            pixels = out[idx][view_sat]
            pixels = pixels[np.isfinite(pixels)]
            if pixels.size == 0:
                continue
            per_view_indices.append(idx)
            per_view_values.append(float(np.median(pixels)))
        if len(per_view_values) < 2:
            continue

        stats["processed_blobs"] += 1
        target = float(np.percentile(per_view_values, 90.0))
        for idx, value in zip(per_view_indices, per_view_values):
            roi_sat = (sat[idx] & blob)[y0:y1, x0:x1].astype(np.float32)
            distance = cv2.distanceTransform(roi_sat.astype(np.uint8), cv2.DIST_L2, 3)
            soft_weight = np.clip(distance / HIGHLIGHT_INNER_FEATHER_PX, 0.0, 1.0).astype(np.float32)
            blend = soft_weight > 0.0
            roi = out[idx, y0:y1, x0:x1]
            roi[blend] += (target - value) * soft_weight[blend]
            stats["adjusted_view_regions"] += 1

    return out, stats


def process_one(raw_path: Path, tag: str, maps_x: np.ndarray, maps_y: np.ndarray, slope_norm: np.ndarray, mask_views: np.ndarray) -> None:
    """Apply remap, white correction, local mask NaN, and NaN fill to one sample."""
    raw = cv2.imread(str(raw_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(raw_path)
    raw_views = remap_views(raw.astype(np.float32), maps_x, maps_y)
    gain = build_gain_from_center(slope_norm)
    corrected = raw_views / gain
    unfilled = corrected.astype(np.float32, copy=True)
    unfilled[mask_views] = np.nan
    filled = fill_nan_stack(unfilled)
    filled, highlight_stats = match_center_highlights(raw_views, filled)

    tif.imwrite(OUT_DIR / f"{tag}_nan.tif", unfilled, imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(OUT_DIR / f"{tag}_fill.tif", filled, imagej=True, metadata={"axes": "ZYX"})
    print(f"{tag}: nan_count={int(np.isnan(unfilled).sum())}, highlight_stats={highlight_stats}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    centers = np.load(ASSET_DIR / "mla_centers_ideal.npy").astype(np.float32)
    slope = tif.imread(ASSET_DIR / "slope_map.tif").astype(np.float32)
    dvs, dus, view_v, view_u = view_offsets()
    maps_x, maps_y = build_lattice_sampling_maps(centers, dvs, dus, flip_h=FLIP_H, flip_w=FLIP_W)
    slope_views = remap_views(slope, maps_x, maps_y)
    slope_norm = normalize_slope_views(slope_views)
    mask_views = load_local_mask_views(MASK_MOSAIC_PATH, view_v, view_u)

    process_one(RAW_1031, "1031", maps_x, maps_y, slope_norm, mask_views)
    process_one(RAW_1222, "1222", maps_x, maps_y, slope_norm, mask_views)


if __name__ == "__main__":
    main()
