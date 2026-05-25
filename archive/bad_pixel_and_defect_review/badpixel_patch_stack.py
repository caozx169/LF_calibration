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

from algorithms.preprocess.view_sampling import estimate_lattice_unit_vectors


ASSET_DIR = Path(r"D:\BBNC\Dataset\20251222\raw_calib_assets")
OUT_DIR = Path(r"debug\v1031")
CHECK_TIF_PATH = OUT_DIR / "check.tif"
CHECK_PNG_PATH = OUT_DIR / "check.png"
FULL_MASK_PATH = OUT_DIR / "full img mask.tif"
PATCH_RADIUS = 4
CONTEXT_SIZE = 51
OUTPUT_SIZE = 25
SUPER_N = 6.0
ABS_RESIDUAL_THRESHOLD = 3
ROBUST_Z_THRESHOLD = 4.0
MAD_FLOOR = 0.1
CORE_MODEL_MIN = 0.55
CORE_GRAD_MAX = 0.18
EDGE_MODEL_MIN = 0.20
IRLS_DELTA = 2.0
IRLS_ITERATIONS = 6
PEAK_DARK_RATIO = 0.8
PEAK_BRIGHT_RATIO = 1.45


def sample_mla_patches(image: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Sample every MLA as a lattice-aligned 9x9 patch."""
    col_unit, row_unit = estimate_lattice_unit_vectors(centers)
    offsets = np.arange(-PATCH_RADIUS, PATCH_RADIUS + 1, dtype=np.float32)
    dv, du = np.meshgrid(offsets, offsets, indexing="ij")
    center_y = centers[:, :, 0].astype(np.float32)
    center_x = centers[:, :, 1].astype(np.float32)

    patches = np.empty((*centers.shape[:2], offsets.size, offsets.size), dtype=np.float32)
    for row in tqdm(range(centers.shape[0]), desc="sample MLA rows"):
        map_x = center_x[row, :, None, None] + du[None] * col_unit[0] + dv[None] * row_unit[0]
        map_y = center_y[row, :, None, None] + du[None] * col_unit[1] + dv[None] * row_unit[1]
        sampled = cv2.remap(
            image,
            map_x.reshape(-1, offsets.size).astype(np.float32),
            map_y.reshape(-1, offsets.size).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        patches[row] = sampled.reshape(centers.shape[1], offsets.size, offsets.size)
    return patches


def super_gaussian_templates() -> np.ndarray:
    """Build a dense enough template bank for this debug pass."""
    offsets = np.arange(-PATCH_RADIUS, PATCH_RADIUS + 1, dtype=np.float32)
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    templates = []
    for radius in np.linspace(2.8, 4.8, 21):
        for shift in np.linspace(0.0, 1.8, 19):
            for theta in np.linspace(0.0, np.pi, 13, endpoint=False):
                xr = xx * np.cos(theta) + yy * np.sin(theta)
                yr = -xx * np.sin(theta) + yy * np.cos(theta)
                q1 = ((xr - shift) ** 2 + yr**2) / (radius**2)
                q2 = ((xr + shift) ** 2 + yr**2) / (radius**2)
                template = np.exp(-(q1**SUPER_N) - (q2**SUPER_N)).astype(np.float32)
                template -= float(template.min())
                template /= float(template.max() + 1e-6)
                templates.append(template.reshape(-1))
    return np.stack(templates).astype(np.float32)


def fit_template_to_patch(patch: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Choose the template that best fits one median patch after linear scaling."""
    p = patch.reshape(-1).astype(np.float32)
    p_sum = float(np.sum(p))
    p2_sum = float(np.sum(p * p))
    n_pix = p.size
    best_idx = 0
    best_sse = np.inf
    for idx, template in enumerate(templates):
        t_sum = float(np.sum(template))
        t2_sum = float(np.sum(template * template))
        pt_sum = float(p @ template)
        denom = n_pix * t2_sum - t_sum * t_sum + 1e-6
        amp = (n_pix * pt_sum - t_sum * p_sum) / denom
        bias = (p_sum - amp * t_sum) / n_pix
        sse = p2_sum - 2 * amp * pt_sum - 2 * bias * p_sum + amp * amp * t2_sum + 2 * amp * bias * t_sum + n_pix * bias * bias
        if sse < best_sse:
            best_sse = sse
            best_idx = idx
    return templates[best_idx].reshape(9, 9)


def residual_patches(roi_patches: np.ndarray, model: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a*model+b with Huber IRLS for each MLA patch and return residual plus amplitude."""
    patches = roi_patches.reshape(-1, 81).astype(np.float32)
    template = model.reshape(81).astype(np.float32)
    support = model.reshape(81) > EDGE_MODEL_MIN
    x = template[support]
    y = patches[:, support]
    weights = np.ones_like(y, dtype=np.float32)
    amp = np.ones((patches.shape[0], 1), dtype=np.float32)
    bias = np.zeros((patches.shape[0], 1), dtype=np.float32)

    for _ in range(IRLS_ITERATIONS):
        sw = np.sum(weights, axis=1, keepdims=True) + 1e-6
        sx = np.sum(weights * x[None, :], axis=1, keepdims=True)
        sy = np.sum(weights * y, axis=1, keepdims=True)
        sxx = np.sum(weights * x[None, :] * x[None, :], axis=1, keepdims=True)
        sxy = np.sum(weights * x[None, :] * y, axis=1, keepdims=True)
        denom = sw * sxx - sx * sx + 1e-6
        amp = (sw * sxy - sx * sy) / denom
        bias = (sy - amp * sx) / sw
        residual_support = y - (amp * x[None, :] + bias)
        abs_res = np.abs(residual_support)
        weights = np.where(abs_res <= IRLS_DELTA, 1.0, IRLS_DELTA / (abs_res + 1e-6)).astype(np.float32)

    residual = patches - (amp * template[None, :] + bias)
    n_rows, n_cols = roi_patches.shape[:2]
    return residual.reshape(n_rows, n_cols, 9, 9), amp.reshape(n_rows, n_cols)


def tile_patches(patches: np.ndarray) -> np.ndarray:
    """Tile local 9x9 MLA patches into one mosaic image."""
    n_rows, n_cols = patches.shape[:2]
    return patches.transpose(0, 2, 1, 3).reshape(n_rows * 9, n_cols * 9)


def threshold_maps(model: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build signed residual and robust-z thresholds for core/edge/outer."""
    gy, gx = np.gradient(model.astype(np.float32))
    grad = np.hypot(gx, gy)
    core = (model > CORE_MODEL_MIN) & (grad < CORE_GRAD_MAX)
    edge = (model > EDGE_MODEL_MIN) & ~core

    dark_thr = np.full(model.shape, ABS_RESIDUAL_THRESHOLD, dtype=np.float32)
    bright_thr = np.full(model.shape, ABS_RESIDUAL_THRESHOLD, dtype=np.float32)
    z_thr = np.full(model.shape, ROBUST_Z_THRESHOLD, dtype=np.float32)
    dark_thr[edge] = ABS_RESIDUAL_THRESHOLD * 1.5
    bright_thr[edge] = ABS_RESIDUAL_THRESHOLD * 1.5
    z_thr[edge] = ROBUST_Z_THRESHOLD * 1.25
    dark_thr[core] = ABS_RESIDUAL_THRESHOLD * 0.75
    bright_thr[core] = ABS_RESIDUAL_THRESHOLD * 1.35
    z_thr[core] = ROBUST_Z_THRESHOLD * 0.9
    return dark_thr, bright_thr, z_thr


def region_masks(model: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return core, edge, outer masks used by threshold_maps."""
    gy, gx = np.gradient(model.astype(np.float32))
    grad = np.hypot(gx, gy)
    core = (model > CORE_MODEL_MIN) & (grad < CORE_GRAD_MAX)
    edge = (model > EDGE_MODEL_MIN) & ~core
    outer = ~(core | edge)
    return core, edge, outer


def bad_mask_from_residual(residual: np.ndarray, model: np.ndarray) -> np.ndarray:
    """Detect bad local pixels by absolute residual and per-offset robust z-score."""
    median = np.median(residual, axis=(0, 1), keepdims=True)
    mad = np.median(np.abs(residual - median), axis=(0, 1), keepdims=True)
    sigma = np.maximum(1.4826 * mad, MAD_FLOOR)
    robust_z = np.abs(residual - median) / sigma
    dark_thr, bright_thr, z_thr = threshold_maps(model)
    dark_bad = residual < -dark_thr[None, None]
    bright_bad = residual > bright_thr[None, None]
    return (dark_bad | bright_bad) & (robust_z > z_thr[None, None])


def whole_bad_from_peak(roi: np.ndarray, partial_bad: np.ndarray) -> np.ndarray:
    """Detect whole-MLA peak outliers after excluding partial bad pixels."""
    cleaned = roi.copy()
    cleaned[partial_bad] = np.nan
    peak = np.nanmax(cleaned, axis=(2, 3))
    fallback_peak = float(np.nanmedian(peak))
    peak = np.nan_to_num(peak, nan=fallback_peak, posinf=fallback_peak, neginf=fallback_peak)
    peak_med = float(np.median(peak))
    dark = peak < PEAK_DARK_RATIO * peak_med
    bright = peak > PEAK_BRIGHT_RATIO * peak_med
    return dark | bright


def write_outputs(patches: np.ndarray, bad_mask: np.ndarray) -> None:
    """Write full-image two-layer TIFF and red overlay PNG."""
    base = tile_patches(patches).astype(np.float32)
    mask = tile_patches(bad_mask).astype(bool)
    finite = base[np.isfinite(base)]
    lo, hi = np.percentile(finite, [1.0, 99.0])
    gray = np.clip((base - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    tif.imwrite(CHECK_TIF_PATH, np.stack([gray.astype(np.float32), mask.astype(np.float32)], axis=0), imagej=True, metadata={"axes": "ZYX"})
    tif.imwrite(FULL_MASK_PATH, mask.astype(np.uint8))

    gray_u8 = (gray * 255.0 + 0.5).astype(np.uint8)
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    alpha = 0.45
    rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * red
    cv2.imwrite(str(CHECK_PNG_PATH), np.clip(rgb, 0, 255).astype(np.uint8))


def process_context(roi: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Compute local-domain bad mask for one 51x51 MLA context."""
    median_patch = np.median(roi.reshape(-1, 9, 9), axis=0).astype(np.float32)
    model = fit_template_to_patch(median_patch, templates)
    residual, _amp = residual_patches(roi, model)
    partial_bad = bad_mask_from_residual(residual, model)
    whole_bad = whole_bad_from_peak(roi, partial_bad)
    return partial_bad | whole_bad[:, :, None, None]


def output_tiles(n_rows: int, n_cols: int) -> list[tuple[slice, slice, slice, slice]]:
    """Build non-overlapping output tiles and their 51x51 context slices."""
    margin = (CONTEXT_SIZE - OUTPUT_SIZE) // 2
    tiles = []
    for out_r0 in range(0, n_rows, OUTPUT_SIZE):
        out_r1 = min(n_rows, out_r0 + OUTPUT_SIZE)
        ctx_r0 = min(max(out_r0 - margin, 0), n_rows - CONTEXT_SIZE)
        ctx_r1 = ctx_r0 + CONTEXT_SIZE
        rel_r0 = out_r0 - ctx_r0
        rel_r1 = out_r1 - ctx_r0
        for out_c0 in range(0, n_cols, OUTPUT_SIZE):
            out_c1 = min(n_cols, out_c0 + OUTPUT_SIZE)
            ctx_c0 = min(max(out_c0 - margin, 0), n_cols - CONTEXT_SIZE)
            ctx_c1 = ctx_c0 + CONTEXT_SIZE
            rel_c0 = out_c0 - ctx_c0
            rel_c1 = out_c1 - ctx_c0
            tiles.append(
                (
                    slice(ctx_r0, ctx_r1),
                    slice(ctx_c0, ctx_c1),
                    slice(rel_r0, rel_r1),
                    slice(rel_c0, rel_c1),
                )
            )
    return tiles


def main() -> None:
    slope = tif.imread(ASSET_DIR / "slope_map.tif").astype(np.float32)
    centers = np.load(ASSET_DIR / "mla_centers_ideal.npy").astype(np.float32)
    patches = sample_mla_patches(slope, centers)
    templates = super_gaussian_templates()
    full_bad = np.zeros(patches.shape, dtype=bool)
    tiles = output_tiles(*patches.shape[:2])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ctx_rows, ctx_cols, rel_rows, rel_cols in tqdm(tiles, desc="process 51x51 contexts"):
        ctx_bad = process_context(patches[ctx_rows, ctx_cols], templates)
        out_rows = slice(ctx_rows.start + rel_rows.start, ctx_rows.start + rel_rows.stop)
        out_cols = slice(ctx_cols.start + rel_cols.start, ctx_cols.start + rel_cols.stop)
        full_bad[out_rows, out_cols] = ctx_bad[rel_rows, rel_cols]

    write_outputs(patches, full_bad)
    print(f"full_bad_pixel_count: {int(full_bad.sum())}")
    print(f"full_bad_mla_count: {int((full_bad.sum(axis=(2, 3)) > 0).sum())}")
    print(f"wrote: {CHECK_TIF_PATH}")
    print(f"wrote: {CHECK_PNG_PATH}")
    print(f"wrote: {FULL_MASK_PATH}")


if __name__ == "__main__":
    main()
