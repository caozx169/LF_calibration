from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger
from scipy import ndimage
from tqdm import tqdm

from algorithms.preprocess.view_sampling import estimate_lattice_unit_vectors


@dataclass(frozen=True)
class PatchStackBadPixelConfig:
    """Configuration for local-domain MLA bad-pixel detection."""

    patch_radius: int = 4
    context_size: int = 51
    output_size: int = 25
    super_n: float = 6.0
    abs_residual_threshold: float = 3.0
    robust_z_threshold: float = 4.0
    mad_floor: float = 0.1
    core_model_min: float = 0.55
    core_grad_max: float = 0.18
    edge_model_min: float = 0.20
    irls_delta: float = 2.0
    irls_iterations: int = 6
    peak_dark_ratio: float = 0.8
    peak_bright_ratio: float = 1.45
    template_radius_min: float = 2.8
    template_radius_max: float = 4.8
    template_radius_count: int = 21
    template_shift_min: float = 0.0
    template_shift_max: float = 1.8
    template_shift_count: int = 19
    template_theta_count: int = 13
    show_progress: bool = True


@dataclass(frozen=True)
class PatchStackBadPixelResult:
    """Local-domain bad-pixel result and diagnostics."""

    full_bad_local: np.ndarray
    patches: np.ndarray
    full_img_mask: np.ndarray
    check_stack: np.ndarray


def sample_mla_patches(image: np.ndarray, centers: np.ndarray, cfg: PatchStackBadPixelConfig) -> np.ndarray:
    """Sample every MLA as a lattice-aligned local patch."""
    col_unit, row_unit = estimate_lattice_unit_vectors(centers)
    offsets = np.arange(-cfg.patch_radius, cfg.patch_radius + 1, dtype=np.float32)
    dv, du = np.meshgrid(offsets, offsets, indexing="ij")
    center_y = centers[:, :, 0].astype(np.float32)
    center_x = centers[:, :, 1].astype(np.float32)

    patches = np.empty((*centers.shape[:2], offsets.size, offsets.size), dtype=np.float32)
    iterator = range(centers.shape[0])
    if cfg.show_progress:
        iterator = tqdm(iterator, desc="sample MLA rows")
    for row in iterator:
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


def super_gaussian_templates(cfg: PatchStackBadPixelConfig) -> np.ndarray:
    """Build the same super-Gaussian template bank used by the debug workflow."""
    offsets = np.arange(-cfg.patch_radius, cfg.patch_radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    templates = []
    radii = np.linspace(cfg.template_radius_min, cfg.template_radius_max, cfg.template_radius_count)
    shifts = np.linspace(cfg.template_shift_min, cfg.template_shift_max, cfg.template_shift_count)
    thetas = np.linspace(0.0, np.pi, cfg.template_theta_count, endpoint=False)
    for radius in radii:
        for shift in shifts:
            for theta in thetas:
                xr = xx * np.cos(theta) + yy * np.sin(theta)
                yr = -xx * np.sin(theta) + yy * np.cos(theta)
                q1 = ((xr - shift) ** 2 + yr**2) / (radius**2)
                q2 = ((xr + shift) ** 2 + yr**2) / (radius**2)
                template = np.exp(-(q1**cfg.super_n) - (q2**cfg.super_n)).astype(np.float32)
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
        sse = p2_sum - 2 * amp * pt_sum - 2 * bias * p_sum
        sse += amp * amp * t2_sum + 2 * amp * bias * t_sum + n_pix * bias * bias
        if sse < best_sse:
            best_sse = sse
            best_idx = idx
    side = int(round(np.sqrt(templates.shape[1])))
    return templates[best_idx].reshape(side, side)


def residual_patches(
    roi_patches: np.ndarray,
    model: np.ndarray,
    cfg: PatchStackBadPixelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``a * model + b`` with Huber IRLS for each MLA patch."""
    patches = roi_patches.reshape(-1, model.size).astype(np.float32)
    template = model.reshape(model.size).astype(np.float32)
    support = model.reshape(model.size) > cfg.edge_model_min
    x = template[support]
    y = patches[:, support]
    weights = np.ones_like(y, dtype=np.float32)
    amp = np.ones((patches.shape[0], 1), dtype=np.float32)
    bias = np.zeros((patches.shape[0], 1), dtype=np.float32)

    for _ in range(cfg.irls_iterations):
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
        weights = np.where(abs_res <= cfg.irls_delta, 1.0, cfg.irls_delta / (abs_res + 1e-6)).astype(np.float32)

    residual = patches - (amp * template[None, :] + bias)
    n_rows, n_cols = roi_patches.shape[:2]
    return residual.reshape(n_rows, n_cols, *model.shape), amp.reshape(n_rows, n_cols)


def tile_patches(patches: np.ndarray) -> np.ndarray:
    """Tile local MLA patches into one local-domain mosaic image."""
    n_rows, n_cols = patches.shape[:2]
    side_y, side_x = patches.shape[2:]
    return patches.transpose(0, 2, 1, 3).reshape(n_rows * side_y, n_cols * side_x)


def threshold_maps(model: np.ndarray, cfg: PatchStackBadPixelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build signed residual and robust-z thresholds for core/edge/outer regions."""
    gy, gx = np.gradient(model.astype(np.float32))
    grad = np.hypot(gx, gy)
    core = (model > cfg.core_model_min) & (grad < cfg.core_grad_max)
    edge = (model > cfg.edge_model_min) & ~core

    dark_thr = np.full(model.shape, cfg.abs_residual_threshold, dtype=np.float32)
    bright_thr = np.full(model.shape, cfg.abs_residual_threshold, dtype=np.float32)
    z_thr = np.full(model.shape, cfg.robust_z_threshold, dtype=np.float32)
    dark_thr[edge] = cfg.abs_residual_threshold * 1.5
    bright_thr[edge] = cfg.abs_residual_threshold * 1.5
    z_thr[edge] = cfg.robust_z_threshold * 1.25
    dark_thr[core] = cfg.abs_residual_threshold * 0.75
    bright_thr[core] = cfg.abs_residual_threshold * 1.35
    z_thr[core] = cfg.robust_z_threshold * 0.9
    return dark_thr, bright_thr, z_thr


def bad_mask_from_residual(residual: np.ndarray, model: np.ndarray, cfg: PatchStackBadPixelConfig) -> np.ndarray:
    """Detect local pixels by absolute residual and per-offset robust z-score."""
    median = np.median(residual, axis=(0, 1), keepdims=True)
    mad = np.median(np.abs(residual - median), axis=(0, 1), keepdims=True)
    sigma = np.maximum(1.4826 * mad, cfg.mad_floor)
    robust_z = np.abs(residual - median) / sigma
    dark_thr, bright_thr, z_thr = threshold_maps(model, cfg)
    dark_bad = residual < -dark_thr[None, None]
    bright_bad = residual > bright_thr[None, None]
    return (dark_bad | bright_bad) & (robust_z > z_thr[None, None])


def whole_bad_from_peak(roi: np.ndarray, partial_bad: np.ndarray, cfg: PatchStackBadPixelConfig) -> np.ndarray:
    """Detect whole-MLA peak outliers after excluding partial bad pixels."""
    cleaned = roi.copy()
    cleaned[partial_bad] = np.nan
    peak = np.nanmax(cleaned, axis=(2, 3))
    fallback_peak = float(np.nanmedian(peak))
    peak = np.nan_to_num(peak, nan=fallback_peak, posinf=fallback_peak, neginf=fallback_peak)
    peak_med = float(np.median(peak))
    dark = peak < cfg.peak_dark_ratio * peak_med
    bright = peak > cfg.peak_bright_ratio * peak_med
    return dark | bright


def process_context(
    roi: np.ndarray,
    templates: np.ndarray,
    cfg: PatchStackBadPixelConfig,
    thin_scratch_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute local-domain bad mask for one context using a dual-path detector.
    
    Path A extracts pixel-accurate baseline hardware defects.
    Path B uses local spatial Pearson correlation and neighbor connectivity to
    delicately recover faint physical scratches and dry glue spatters without
    blocky vignetting false positives.
    """
    median_patch = np.median(roi.reshape(-1, roi.shape[-2], roi.shape[-1]), axis=0).astype(np.float32)
    model = fit_template_to_patch(median_patch, templates)
    residual, _amp = residual_patches(roi, model, cfg)
    
    # --- PATH A: Baseline Local-Median Mask ---
    partial_bad = bad_mask_from_residual(residual, model, cfg)
    
    # --- PATH B: Robust Dual-Path Local Spatial Correlation Filter ---
    if thin_scratch_mask is None:
        # Fallback: Compute locally (useful for debugging single isolated contexts)
        # 1. Extract local spatial median spots in 31x31 neighborhood for each sub-plane
        local_median_patches = np.zeros_like(roi)
        for dy in range(roi.shape[2]):
            for dx in range(roi.shape[3]):
                local_median_patches[:, :, dy, dx] = ndimage.median_filter(roi[:, :, dy, dx], size=31, mode="reflect")
                
        # 2. Vectorized local spatial correlation
        nr, nc = roi.shape[:2]
        flat = roi.reshape(nr, nc, -1)
        flat_zero = flat - flat.mean(axis=2, keepdims=True)
        flat_norm = np.linalg.norm(flat_zero, axis=2, keepdims=True) + 1e-8
        
        ref_flat = local_median_patches.reshape(nr, nc, -1)
        ref_zero = ref_flat - ref_flat.mean(axis=2, keepdims=True)
        ref_norm = np.linalg.norm(ref_zero, axis=2, keepdims=True) + 1e-8
        
        corr_map = np.sum(flat_zero * ref_zero, axis=2) / (flat_norm[:, :, 0] * ref_norm[:, :, 0] + 1e-8)
        
        # 3. 3x3 Spatial connectivity constraint (physically continuous scratches)
        distorted_grid = corr_map < 0.992
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
        distorted_neighbor_count = ndimage.convolve(distorted_grid.astype(np.uint8), kernel, mode="constant", cval=0)
        scratch_candidates = distorted_grid & (distorted_neighbor_count >= 1)
        
        # 4. Loosened thresholds (Z >= 4.6 and residual >= 1.4) to target only sharp scratch lines
        nonlocal_residuals = residual
        nonlocal_zscores = np.zeros_like(residual)
        for dy in range(roi.shape[2]):
            for dx in range(roi.shape[3]):
                res_plane = residual[:, :, dy, dx]
                global_mad = np.median(np.abs(res_plane))
                sigma_nl = np.maximum(1.4826 * global_mad, 0.05)
                nonlocal_zscores[:, :, dy, dx] = res_plane / sigma_nl
                
        spot_z = np.abs(nonlocal_zscores)
        spot_res = np.abs(nonlocal_residuals)
        thin_scratch_mask = scratch_candidates[:, :, None, None] & (spot_z >= 4.6) & (spot_res >= 1.4)
    
    # --- UNION MERGE PATH A + PATH B ---
    partial_bad = partial_bad | thin_scratch_mask
    
    whole_bad = whole_bad_from_peak(roi, partial_bad, cfg)
    return partial_bad | whole_bad[:, :, None, None]


def output_tiles(n_rows: int, n_cols: int, cfg: PatchStackBadPixelConfig) -> list[tuple[slice, slice, slice, slice]]:
    """Build non-overlapping output tiles and their context slices."""
    if cfg.context_size > n_rows or cfg.context_size > n_cols:
        raise ValueError(
            f"context_size={cfg.context_size} must fit inside MLA grid {(n_rows, n_cols)}"
        )
    margin = (cfg.context_size - cfg.output_size) // 2
    tiles = []
    for out_r0 in range(0, n_rows, cfg.output_size):
        out_r1 = min(n_rows, out_r0 + cfg.output_size)
        ctx_r0 = min(max(out_r0 - margin, 0), n_rows - cfg.context_size)
        ctx_r1 = ctx_r0 + cfg.context_size
        rel_r0 = out_r0 - ctx_r0
        rel_r1 = out_r1 - ctx_r0
        for out_c0 in range(0, n_cols, cfg.output_size):
            out_c1 = min(n_cols, out_c0 + cfg.output_size)
            ctx_c0 = min(max(out_c0 - margin, 0), n_cols - cfg.context_size)
            ctx_c1 = ctx_c0 + cfg.context_size
            rel_c0 = out_c0 - ctx_c0
            rel_c1 = out_c1 - ctx_c0
            tiles.append((slice(ctx_r0, ctx_r1), slice(ctx_c0, ctx_c1), slice(rel_r0, rel_r1), slice(rel_c0, rel_c1)))
    return tiles


def build_check_stack(patches: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
    """Build the same two-layer local-domain check stack used in debug."""
    base = tile_patches(patches).astype(np.float32)
    mask = tile_patches(bad_mask).astype(bool)
    finite = base[np.isfinite(base)]
    if finite.size == 0:
        gray = np.zeros_like(base, dtype=np.float32)
    else:
        lo, hi = np.percentile(finite, [1.0, 99.0])
        gray = np.clip((base - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    return np.stack([gray, mask.astype(np.float32)], axis=0)


def compute_patch_stack_bad_pixel_mask(
    slope_map: np.ndarray,
    centers_ideal: np.ndarray,
    cfg: PatchStackBadPixelConfig | None = None,
) -> PatchStackBadPixelResult:
    """Compute the debug-tuned local-domain full image mask.

    Args:
        slope_map: Raw slope/white-response map in sensor coordinates.
        centers_ideal: Ideal MLA center grid in ``(y, x)`` order.
        cfg: Patch-stack detector configuration.

    Returns:
        Local-domain bad mask and diagnostics. ``full_img_mask`` is a mosaic of
        shape ``(n_mla_rows * 9, n_mla_cols * 9)`` for the default radius.
    """
    cfg = cfg or PatchStackBadPixelConfig()
    logger.info("Sampling lattice-aligned MLA patches for patch-stack bad-pixel mask")
    patches = sample_mla_patches(slope_map.astype(np.float32, copy=False), centers_ideal.astype(np.float32), cfg)
    
    # --- PRE-COMPUTE GLOBAL PATH B THIN SCRATCHES (Massive 20x Speedup!) ---
    logger.info("Pre-computing global Path B thin scratch candidates stack...")
    ny, nx, patch_side, _ = patches.shape
    local_median_patches = np.zeros(patches.shape, dtype=np.float32)
    nonlocal_residuals = np.zeros(patches.shape, dtype=np.float32)
    nonlocal_zscores = np.zeros(patches.shape, dtype=np.float32)
    
    for dy in range(patch_side):
        for dx in range(patch_side):
            plane = patches[:, :, dy, dx]
            median = ndimage.median_filter(plane, size=31, mode="reflect")
            res = plane - median
            local_median_patches[:, :, dy, dx] = median
            
            # Non-local Z
            global_mad = np.median(np.abs(res))
            sigma_nl = np.maximum(1.4826 * global_mad, 0.05)
            nonlocal_residuals[:, :, dy, dx] = res
            nonlocal_zscores[:, :, dy, dx] = res / sigma_nl
            
    flat = patches.reshape(ny, nx, -1)
    flat_zero = flat - flat.mean(axis=2, keepdims=True)
    flat_norm = np.linalg.norm(flat_zero, axis=2, keepdims=True) + 1e-8
    
    ref_flat = local_median_patches.reshape(ny, nx, -1)
    ref_zero = ref_flat - ref_flat.mean(axis=2, keepdims=True)
    ref_norm = np.linalg.norm(ref_zero, axis=2, keepdims=True) + 1e-8
    
    corr_map = np.sum(flat_zero * ref_zero, axis=2) / (flat_norm[:, :, 0] * ref_norm[:, :, 0] + 1e-8)
    
    distorted_grid = corr_map < 0.992
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    distorted_neighbor_count = ndimage.convolve(distorted_grid.astype(np.uint8), kernel, mode="constant", cval=0)
    scratch_candidates = distorted_grid & (distorted_neighbor_count >= 1)
    
    spot_z = np.abs(nonlocal_zscores)
    spot_res = np.abs(nonlocal_residuals)
    global_thin_scratch_mask = scratch_candidates[:, :, None, None] & (spot_z >= 4.6) & (spot_res >= 1.4)
    # -----------------------------------------------------------------------

    logger.info("Building patch-stack super-Gaussian template bank")
    templates = super_gaussian_templates(cfg)
    full_bad = np.zeros(patches.shape, dtype=bool)
    tiles = output_tiles(*patches.shape[:2], cfg)

    iterator = tiles
    if cfg.show_progress:
        iterator = tqdm(iterator, desc="process 51x51 contexts")
    for ctx_rows, ctx_cols, rel_rows, rel_cols in iterator:
        ctx_thin_scratch = global_thin_scratch_mask[ctx_rows, ctx_cols]
        ctx_bad = process_context(patches[ctx_rows, ctx_cols], templates, cfg, thin_scratch_mask=ctx_thin_scratch)
        out_rows = slice(ctx_rows.start + rel_rows.start, ctx_rows.start + rel_rows.stop)
        out_cols = slice(ctx_cols.start + rel_cols.start, ctx_cols.start + rel_cols.stop)
        full_bad[out_rows, out_cols] = ctx_bad[rel_rows, rel_cols]

    return PatchStackBadPixelResult(
        full_bad_local=full_bad,
        patches=patches,
        full_img_mask=tile_patches(full_bad).astype(np.uint8),
        check_stack=build_check_stack(patches, full_bad),
    )
