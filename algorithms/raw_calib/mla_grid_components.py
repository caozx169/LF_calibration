"""Optional indexed MLA components; no asset writes or default-path changes.

Keep lenslet identity explicit while combining a global initializer with the
existing NCC/circle detector. Coordinates are XY0 for observations and YX0 for
the saved full grid. A Fourier basis is supplied by the caller in raw pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from .mla_calibration import calc_circ_mask, fit_circle_algebraic


def ncc_map(image: np.ndarray, template_size: int = 9, radius: float = 4.) -> np.ndarray:
    template = calc_circ_mask(template_size, radius)
    return cv2.matchTemplate(np.asarray(image, np.float32), template, cv2.TM_CCOEFF_NORMED)


def refine_indexed_circles(image, seeds_xy, *, correlation=None, corr_threshold=.5,
                           template_size=9, refine_size=11, search_radius=4, qualify_dn=False,
                           nms_size=9):
    """Select an NCC peak near each declared cell and use the production circle.

    A search radius below half the9px lenslet period preserves declared index
    identity. Failed detections remain invalid; nothing falls back to seeds.
    Only scalar NCC/circle controls are used, not scene or depth errors.
    """
    image = np.asarray(image)
    seeds = np.asarray(seeds_xy, float)
    if correlation is None:
        correlation = ncc_map(image, template_size, template_size / 2 - .5)
    half_t = template_size // 2; half_r = refine_size // 2
    xy = np.full_like(seeds, np.nan); valid = np.zeros(len(seeds), bool)
    coarse = np.full_like(seeds, np.nan); scores = np.full(len(seeds), np.nan)
    radii = np.full(len(seeds), np.nan); reasons = []
    h, w = image.shape
    for i, seed in enumerate(seeds):
        x0, y0 = np.floor(seed - half_t - search_radius).astype(int)
        x1, y1 = np.ceil(seed - half_t + search_radius).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, correlation.shape[1]-1), min(y1, correlation.shape[0]-1)
        if x1 < x0 or y1 < y0:
            reasons.append("search_outside_image"); continue
        patch_corr = correlation[y0:y1+1, x0:x1+1]
        # Include the full NMS halo so local extraction equals the production
        # whole-image9x9 NMS, rather than inventing peaks at crop boundaries.
        nms_half = nms_size // 2
        ex0, ey0 = max(x0-nms_half, 0), max(y0-nms_half, 0)
        ex1 = min(x1+nms_half+1, correlation.shape[1])
        ey1 = min(y1+nms_half+1, correlation.shape[0])
        maximum = cv2.dilate(correlation[ey0:ey1, ex0:ex1], np.ones((nms_size, nms_size), np.uint8))
        local_max = patch_corr == maximum[y0-ey0:y1-ey0+1, x0-ex0:x1-ex0+1]
        py, px = np.where(local_max & (patch_corr > corr_threshold))
        if not len(px):
            reasons.append("no_NCC_peak"); continue
        positions = np.c_[px+x0+half_t, py+y0+half_t]
        distance = np.linalg.norm(positions-seed, axis=1)
        allowed = np.flatnonzero(distance <= search_radius)
        if not len(allowed):
            reasons.append("no_peak_in_declared_cell"); continue
        selected = allowed[np.argmin(distance[allowed])]
        x, y = positions[selected].astype(int)
        coarse[i] = [x, y]; scores[i] = correlation[y-half_t, x-half_t]
        if x-half_r < 0 or y-half_r < 0 or x+half_r >= w or y+half_r >= h:
            reasons.append("circle_window_boundary"); continue
        patch = np.asarray(image[y-half_r:y+half_r+1, x-half_r:x+half_r+1], np.float32)
        if not np.isfinite(patch).all():
            reasons.append("nonfinite_patch"); continue
        if qualify_dn and (np.ptp(patch) <= 2 or patch.max() <= 10 or patch.max() >= 250):
            reasons.append("DN_or_saturation_qualification"); continue
        cx, cy, radius, ok = fit_circle_algebraic(patch)
        if not ok:
            reasons.append("algebraic_circle_failure"); continue
        center = np.array([x-half_r+cx, y-half_r+cy])
        if not np.isfinite(center).all() or np.linalg.norm(center-seed) >= search_radius:
            reasons.append("refined_center_outside_declared_cell"); continue
        xy[i] = center; valid[i] = True; radii[i] = radius; reasons.append("valid")
    return dict(xy=xy, valid=valid, coarse_xy=coarse, ncc_score=scores, radius=radii,
                reason=np.asarray(reasons))


def fit_indexed_affine(rc, xy, valid, weights=None, *, robust=False):
    """Fit XY = intercept + col*column_vector + row*row_vector."""
    rc, xy, valid = np.asarray(rc), np.asarray(xy, float), np.asarray(valid, bool)
    design = np.c_[np.ones(len(rc)), rc[:, 1], rc[:, 0]]
    active = valid & np.isfinite(xy).all(1)
    base = np.ones(len(rc)) if weights is None else np.asarray(weights, float)
    active &= np.isfinite(base) & (base > 0)
    if active.sum() < 6:
        raise ValueError("Fewer than6 valid indexed centers")
    root = np.sqrt(base[active]); target = xy[active]
    coeff = np.linalg.lstsq(design[active]*root[:, None], target*root[:, None], rcond=None)[0]
    if robust:
        for _ in range(6):
            residual = np.linalg.norm(design[active]@coeff-target, axis=1)
            root = np.sqrt(base[active] / np.sqrt(1+(residual/.1)**2))
            coeff = np.linalg.lstsq(design[active]*root[:, None], target*root[:, None], rcond=None)[0]
    return coeff


def fit_indexed_fixed_basis(rc, xy, valid, basis_xy, weights=None, *, robust=False):
    """Keep supplied period/orientation; estimate only translation from centers."""
    rc, xy = np.asarray(rc), np.asarray(xy, float)
    valid = np.asarray(valid, bool) & np.isfinite(xy).all(1)
    basis = np.asarray(basis_xy, float)
    base = np.ones(len(rc)) if weights is None else np.asarray(weights, float)
    valid &= np.isfinite(base) & (base > 0)
    if valid.sum() < 6 or basis.shape != (2, 2) or not np.isfinite(basis).all():
        raise ValueError("Fixed lattice requires valid basis and6 observed centers")
    translations = xy[valid] - rc[valid, ::-1]@basis.T
    weight = base[valid]; origin = np.average(translations, axis=0, weights=weight)
    if robust:
        for _ in range(6):
            residual = np.linalg.norm(translations-origin, axis=1)
            weight = base[valid]/np.sqrt(1+(residual/.1)**2)
            origin = np.average(translations, axis=0, weights=weight)
    return np.vstack([origin, basis.T])


def affine_grid_yx0(coeff, shape):
    rows, cols = np.indices(shape[:2], dtype=float)
    xy = coeff[0] + cols[..., None]*coeff[1] + rows[..., None]*coeff[2]
    return xy[..., ::-1].astype(np.float32)
