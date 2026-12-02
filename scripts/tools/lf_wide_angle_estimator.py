"""Wide-angle non-neural main-lobe disparity estimators for 13x13 un-chromed MLA light-field cameras.

v2 (Post-Audit Remediation):
  - Replaces OpenCV INTER_CUBIC derivative argmax (which suffered integer-grid pixel-locking at
    small 100 m disparities D ~ 0.03-0.06 px/step) with order-5 quintic B-spline interpolation
    (C^4 continuous) + 2-pass coarse-peak & 1D Edge-Core Derivative Gauss-Newton refinement.
  - Enforces true normalized epipolar cosine filtering (|uv . n| / |uv| >= min_epipolar_cos),
    symmetric optional broad-ghost high-pass filtering, peak-sharpness weighting, and explicit
    failure reporting (ok=False) on degenerate ROIs / dead flat-fields / non-convergence.
  - Enforces strict post-fallback conditioning checks in fit_scalar_poly2_model so ill-conditioned
    spatial fits automatically fall back to plain (A, C).

Coordinate & Sign Conventions (matching LF_calibration_v2 / 2026-11-25 200mm pipeline):
  - Upright sub-aperture image has shape (nr, nc) = (537, 716) for 13x13 MARS-6500.
  - Angular offset (dv, du): uv = [du, dv] in angular steps from center (0, 0).
  - Positive disparity D = -d > 0 for objects closer than zero-disparity plane Z0:
      Feature at (x0, y0) in center view (0, 0) appears at:
          x_v = x0 - du * D + Fx_v(x0, y0)
          y_v = y0 - dv * D + Fy_v(x0, y0)
      Along unit edge normal n = (nx, ny), the signed 1D shift in view v is:
          s_v = (x_v - x0) . n = -(uv . n) * D + (F_v . n).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize_scalar


# =============================================================================
# 1. Angular Set Presets & Sub-Aperture Decoding
# =============================================================================
def make_angular_offsets(preset: str) -> list[tuple[int, int]]:
    """Return list of (dv, du) integer angular offsets with (0, 0) included."""
    if preset == "cross2_9v":
        return [(-2, 0), (-1, 0), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]
    if preset == "cross3_13v":
        offs = [(0, 0)]
        for s in (1, 2, 3):
            offs.extend([(-s, 0), (s, 0), (0, -s), (0, s)])
        return offs
    if preset == "cross4_17v":
        offs = [(0, 0)]
        for s in (1, 2, 3, 4):
            offs.extend([(-s, 0), (s, 0), (0, -s), (0, s)])
        return offs
    if preset == "grid5_25v":
        return [(dv, du) for dv in range(-2, 3) for du in range(-2, 3)]
    if preset == "disk3_29v":
        return [(dv, du) for dv in range(-3, 4) for du in range(-3, 4) if dv * dv + du * du <= 9]
    if preset == "grid7_49v":
        return [(dv, du) for dv in range(-3, 4) for du in range(-3, 4)]
    if preset == "disk4_49v":
        return [(dv, du) for dv in range(-4, 5) for du in range(-4, 5) if dv * dv + du * du <= 16]
    if preset == "disk45_69v":
        return [(dv, du) for dv in range(-4, 5) for du in range(-4, 5) if dv * dv + du * du <= 20]
    if preset == "disk5_81v":
        return [(dv, du) for dv in range(-5, 6) for du in range(-5, 6) if dv * dv + du * du <= 25]
    raise ValueError(f"Unknown angular preset: {preset}")


def get_lattice_unit_vectors(centers_yx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit raw-pixel basis vectors (cu, ru) along MLA column (+u) and row (+v) axes."""
    rows, cols = np.indices(centers_yx.shape[:2])
    des = np.column_stack([np.ones(rows.size), cols.ravel(), rows.ravel()])
    bx = np.linalg.lstsq(des, centers_yx[..., 1].ravel(), rcond=None)[0]
    by = np.linalg.lstsq(des, centers_yx[..., 0].ravel(), rcond=None)[0]
    cu = np.array([bx[1], by[1]], dtype=np.float64)
    ru = np.array([bx[2], by[2]], dtype=np.float64)
    ncu, nru = float(np.linalg.norm(cu)), float(np.linalg.norm(ru))
    if ncu <= 1e-9 or nru <= 1e-9:
        raise ValueError("Degenerate MLA centers_yx lattice (zero basis vector norm)")
    cu /= ncu
    ru /= nru
    return cu, ru


class WideAngleDecoder:
    """Fast upright sub-aperture decoder + validated flat-field gain table for arbitrary (dv, du) sets."""

    def __init__(
        self,
        centers_yx: np.ndarray,
        white_flat: np.ndarray,
        offsets: list[tuple[int, int]],
        min_gain_ratio: float = 0.45,
        min_abs_gain: float = 0.08,
    ):
        self.offsets = list(offsets)
        self.center_idx = self.offsets.index((0, 0))
        self.uv = np.array([[du, dv] for (dv, du) in self.offsets], dtype=np.float64)
        self.nr, self.nc = int(centers_yx.shape[0]), int(centers_yx.shape[1])

        cu, ru = get_lattice_unit_vectors(centers_yx)
        cy = centers_yx[..., 0].astype(np.float32)
        cx = centers_yx[..., 1].astype(np.float32)

        n_v = len(self.offsets)
        self.mx = np.empty((n_v, self.nr, self.nc), dtype=np.float32)
        self.my = np.empty((n_v, self.nr, self.nc), dtype=np.float32)
        for i, (dv, du) in enumerate(self.offsets):
            du_e, dv_e = -du, -dv
            sx = cx + du_e * cu[0] + dv_e * ru[0]
            sy = cy + du_e * cu[1] + dv_e * ru[1]
            self.mx[i] = sx[::-1, ::-1]
            self.my[i] = sy[::-1, ::-1]

        wv = np.stack(
            [cv2.remap(white_flat.astype(np.float32), self.mx[k], self.my[k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(n_v)]
        )
        pos = wv[wv > 0]
        if pos.size == 0:
            raise ValueError("white_flat contains no positive pixels after sub-aperture decoding")
        w_scale = float(np.percentile(pos, 99.95))
        if not math.isfinite(w_scale) or w_scale <= 1e-6:
            raise ValueError(f"Degenerate white_flat scale: {w_scale}")

        raw_gain = np.clip(wv / w_scale, 0.0, 1.5)
        self.valid_gain_mask = (raw_gain >= min_abs_gain) & (raw_gain >= min_gain_ratio * raw_gain[self.center_idx : self.center_idx + 1])
        gain_floor = np.maximum(min_gain_ratio * raw_gain[self.center_idx : self.center_idx + 1], min_abs_gain)
        self.gain = np.maximum(raw_gain, gain_floor).astype(np.float32)

    def decode_full(self, raw_sub_dark: np.ndarray) -> np.ndarray:
        """Decode all views over full (nr, nc) image -> float32 (V, nr, nc)."""
        n_v = len(self.offsets)
        raw_f = raw_sub_dark.astype(np.float32, copy=False)
        out = np.empty((n_v, self.nr, self.nc), dtype=np.float32)
        for k in range(n_v):
            v = cv2.remap(raw_f, self.mx[k], self.my[k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[k] = v / self.gain[k]
        return out

    def decode_crop(self, raw_sub_dark: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Fast ROI-only decode over [y0:y1, x0:x1] -> float32 (V, y1-y0, x1-x0)."""
        n_v = len(self.offsets)
        raw_f = raw_sub_dark.astype(np.float32, copy=False)
        out = np.empty((n_v, y1 - y0, x1 - x0), dtype=np.float32)
        for k in range(n_v):
            v = cv2.remap(
                raw_f,
                self.mx[k, y0:y1, x0:x1],
                self.my[k, y0:y1, x0:x1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            out[k] = v / self.gain[k, y0:y1, x0:x1]
        return out

    def valid_mask_crop(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Return boolean valid flat-field gain mask (V, y1-y0, x1-x0) for [y0:y1, x0:x1]."""
        return self.valid_gain_mask[:, y0:y1, x0:x1]


# =============================================================================
# 2. Estimator A: B-Spline 1D Edge-Core Derivative Gauss-Newton (MV-EdgePeak v2)
# =============================================================================
def _normalize_roi_views(views: np.ndarray, roi_mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Robustly normalize each view's ROI brightness/contrast to [0, 1] scale."""
    if roi_mask.ndim != 2 or int(np.count_nonzero(roi_mask)) < 16:
        return np.empty(0, dtype=np.float64), False
    out = np.empty(views.shape, dtype=np.float64)
    for k in range(views.shape[0]):
        vals = views[k][roi_mask]
        if not np.all(np.isfinite(vals)):
            return np.empty(0, dtype=np.float64), False
        lo = float(np.percentile(vals, 5))
        hi = float(np.percentile(vals, 95))
        span = hi - lo
        if span <= 1e-6:
            return np.empty(0, dtype=np.float64), False
        out[k] = (views[k].astype(np.float64) - lo) / span
    return out, True


def _select_strong_edges_bspline(
    img_c: np.ndarray,
    cf_c: np.ndarray,
    spline_order: int,
    roi_mask: np.ndarray,
    max_pts: int = 500,
    blur_sigma: float = 0.75,
    grad_quantile: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Detect strong sub-pixel refined edge points & unit normals inside roi_mask using B-spline sampling.

    Returns:
      pts_xy: (M, 2) sub-pixel edge positions in img_c
      normals: (M, 2) unit gradient vectors (pointing dark -> bright)
      g_peak: (M,) center-view directional derivative peak amplitude
      n_orient_bins: number of 8 orientation octants covered
    """
    im_s = cv2.GaussianBlur(img_c.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    gx = cv2.Sobel(im_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(im_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.hypot(gx, gy)

    eroded = cv2.erode(roi_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(eroded.sum()) < 25:
        eroded = roi_mask

    g_roi = gmag[eroded]
    if len(g_roi) < 16:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0
    thr = max(float(np.quantile(g_roi, grad_quantile)), 0.18 * float(np.percentile(g_roi, 99.0)), 0.03)

    cand_y, cand_x = np.nonzero(eroded & (gmag >= thr))
    if len(cand_x) == 0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0

    nx = (gx[cand_y, cand_x] / np.maximum(gmag[cand_y, cand_x], 1e-6)).astype(np.float64)
    ny = (gy[cand_y, cand_x] / np.maximum(gmag[cand_y, cand_x], 1e-6)).astype(np.float64)
    g0 = gmag[cand_y, cand_x].astype(np.float64)
    cand_x = cand_x.astype(np.float64)
    cand_y = cand_y.astype(np.float64)

    gp = map_coordinates(gmag, [cand_y + ny, cand_x + nx], order=1, mode="nearest")
    gm = map_coordinates(gmag, [cand_y - ny, cand_x - nx], order=1, mode="nearest")
    is_max = (g0 >= gp - 1e-5) & (g0 >= gm - 1e-5)
    cand_x, cand_y = cand_x[is_max], cand_y[is_max]
    nx, ny, g0 = nx[is_max], ny[is_max], g0[is_max]

    if len(cand_x) == 0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0

    ang = np.arctan2(ny, nx)
    bins = np.floor((ang + np.pi) / (2.0 * np.pi) * 8).astype(np.int32) % 8
    n_orient_bins = int(len(np.unique(bins)))

    if len(cand_x) > max_pts:
        keep_idx = []
        per_bin = max(1, max_pts // 8)
        for b in range(8):
            idx_b = np.flatnonzero(bins == b)
            if len(idx_b) <= per_bin:
                keep_idx.append(idx_b)
            else:
                order = idx_b[np.argsort(-g0[idx_b])]
                step = max(1, len(order) // per_bin)
                keep_idx.append(order[: per_bin * step : step][:per_bin])
        sel = np.concatenate(keep_idx)
        cand_x, cand_y = cand_x[sel], cand_y[sel]
        nx, ny = nx[sel], ny[sel]

    # Refine center-view sub-pixel edge position using C^4 quintic B-spline on 0.10 px grid
    s_grid = np.arange(-1.5, 1.501, 0.10, dtype=np.float64)
    xc_g = cand_x[:, None] + nx[:, None] * s_grid[None, :]
    yc_g = cand_y[:, None] + ny[:, None] * s_grid[None, :]
    prof_c = map_coordinates(cf_c, [yc_g, xc_g], order=spline_order, mode="nearest", prefilter=False)
    d_c = np.gradient(prof_c, 0.10, axis=1)

    L = len(s_grid)
    km = np.argmax(d_c, axis=1)
    idx_a = np.arange(len(cand_x))
    pk = d_c[idx_a, km]
    ok = (km >= 1) & (km <= L - 2) & (pk > 0.04)
    if not np.any(ok):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0

    oi = np.flatnonzero(ok)
    km_ok = km[oi]
    y0 = d_c[oi, km_ok - 1]
    y1 = d_c[oi, km_ok]
    y2 = d_c[oi, km_ok + 1]
    den = y0 - 2.0 * y1 + y2
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    s_pk = s_grid[km_ok] + delta * 0.10
    valid_s = np.abs(s_pk) <= 1.0
    if not np.any(valid_s):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0

    oi = oi[valid_s]
    s_pk = s_pk[valid_s]
    pts_out = np.column_stack([cand_x[oi] + s_pk * nx[oi], cand_y[oi] + s_pk * ny[oi]])
    nrm_out = np.column_stack([nx[oi], ny[oi]])
    pk_out = y1[valid_s]
    return pts_out, nrm_out, pk_out, n_orient_bins


def estimate_mv_edge_peak(
    views: np.ndarray,
    uv: np.ndarray,
    center_idx: int,
    roi_mask: np.ndarray,
    D_init: float | None = None,
    field_offsets_xy: np.ndarray | None = None,
    max_pts: int = 500,
    search_half_px: float = 2.0,
    min_epipolar_cos: float = 0.35,
    huber_delta: float = 0.08,
    ring_power: float = 0.0,
    ghost_bg_sigma: float = 0.0,
    aa_sigma: float = 0.80,
    spline_order: int = 5,
    gn_iters: int = 3,
    view_valid_mask: np.ndarray | None = None,
) -> dict:
    """General-purpose Multi-View B-Spline 1D Edge-Core Derivative Gauss-Newton disparity estimator.

    Eliminates integer-grid pixel-locking at small disparities (D ~ 0.02-0.06 px/step at 100 m)
    by using C^4 quintic B-spline prefiltering and 1D derivative-core Gauss-Newton matching
    dP_v(t + s) ~ a * dP_0(t) over t in [-1.0, +1.0] px after coarse main-lobe peak locking.
    """
    if views.ndim != 3 or views.shape[0] < 3 or roi_mask.shape != views.shape[1:]:
        return {"ok": False, "reason": "invalid_input_shape", "D": float("nan")}

    norm_v, norm_ok = _normalize_roi_views(views, roi_mask)
    if not norm_ok:
        return {"ok": False, "reason": "degenerate_or_empty_roi", "D": float("nan")}

    n_v = len(uv)
    side_idxs = [k for k in range(n_v) if k != center_idx]

    # Symmetric anti-aliasing + optional broad-ghost suppression (applied identically to center AND side views!)
    proc_v = np.empty_like(norm_v, dtype=np.float64)
    for k in range(n_v):
        v_k = norm_v[k]
        if aa_sigma > 0.0:
            v_k = cv2.GaussianBlur(v_k.astype(np.float32), (0, 0), sigmaX=aa_sigma, sigmaY=aa_sigma).astype(np.float64)
        if ghost_bg_sigma > 0.0:
            bg = cv2.GaussianBlur(v_k.astype(np.float32), (0, 0), sigmaX=ghost_bg_sigma, sigmaY=ghost_bg_sigma).astype(np.float64)
            proc_v[k] = v_k - 0.65 * bg
        else:
            proc_v[k] = v_k

    # Prefilter all views once with exact B-spline coefficients (C^4 continuous for order=5)
    cf_all = {k: spline_filter(proc_v[k], order=spline_order, mode="nearest") for k in range(n_v)}

    pts_xy, normals, pk_c, n_orient_bins = _select_strong_edges_bspline(
        proc_v[center_idx], cf_all[center_idx], spline_order, roi_mask, max_pts=max_pts
    )
    M = len(pts_xy)
    if M < 12:
        return {"ok": False, "reason": "too_few_edges", "D": float("nan"), "n_edges": M}

    # Build center-view 1D sharp derivative core template dP0(t) for t in [-1.0, +1.0] step 0.20 px
    t_core = np.arange(-1.0, 1.001, 0.20, dtype=np.float64)
    h_fd = 0.05
    xc_t = pts_xy[:, 0:1] + normals[:, 0:1] * t_core[None, :]
    yc_t = pts_xy[:, 1:2] + normals[:, 1:2] * t_core[None, :]
    p0_p = map_coordinates(cf_all[center_idx], [yc_t + normals[:, 1:2] * h_fd, xc_t + normals[:, 0:1] * h_fd], order=spline_order, mode="nearest", prefilter=False)
    p0_m = map_coordinates(cf_all[center_idx], [yc_t - normals[:, 1:2] * h_fd, xc_t - normals[:, 0:1] * h_fd], order=spline_order, mode="nearest", prefilter=False)
    T0_all = (p0_p - p0_m) / (2.0 * h_fd)
    T0_norm2 = np.sum(T0_all * T0_all, axis=1)
    # Normalize sharpness weight cleanly to [0.5, 2.0]
    pk_med = max(float(np.median(pk_c)), 1e-4)
    sharp_w_all = np.clip(pk_c / pk_med, 0.5, 2.0)

    # Fast coarse initial D_init if not provided
    if D_init is None:
        inner = [k for k in range(n_v) if k == center_idx or (uv[k, 0] ** 2 + uv[k, 1] ** 2) <= 4.5]
        c_in = inner.index(center_idx)
        coarse = estimate_mv_grad_sweep(
            views[inner], uv[inner], c_in, roi_mask, mode="dog_cauchy", d_range=(-0.6, 2.0), coarse_step=0.08, max_pix=600
        )
        D_cur = coarse["D"] if coarse.get("ok") else 0.3
    else:
        D_cur = float(D_init)

    D_est = D_cur
    D_prev = float("nan")
    per_view_D = {}
    all_res = np.empty(0)
    n_obs_total = 0

    for it, hw in enumerate((search_half_px, min(1.0, search_half_px * 0.5))):
        s_coarse = np.arange(-hw, hw + 1e-6, 0.20, dtype=np.float64)
        L_c = len(s_coarse)
        c_list, y_list, w_list, vid_list = [], [], [], []

        for k in side_idxs:
            uv_k = uv[k]
            r_u = math.hypot(uv_k[0], uv_k[1])
            if r_u <= 1e-9:
                continue
            c_vec = normals @ uv_k  # (M,)
            # True normalized cosine filter (|uv . n| / |uv| >= min_epipolar_cos)
            valid_dir = (np.abs(c_vec) / r_u) >= min_epipolar_cos
            if view_valid_mask is not None:
                H_m, W_m = view_valid_mask.shape[1], view_valid_mask.shape[2]
                ix_m = np.clip(np.rint(pts_xy[:, 0]).astype(np.int32), 0, W_m - 1)
                iy_m = np.clip(np.rint(pts_xy[:, 1]).astype(np.int32), 0, H_m - 1)
                valid_dir = valid_dir & view_valid_mask[k, iy_m, ix_m]
            if not np.any(valid_dir):
                continue
            ie = np.flatnonzero(valid_dir)
            c_sub = c_vec[ie]
            n_sub = normals[ie]
            p_sub = pts_xy[ie]
            pk_sub = pk_c[ie]
            T0_sub = T0_all[ie]
            T0_n2 = T0_norm2[ie]
            sw_sub = sharp_w_all[ie]

            f_proj_vec = (n_sub @ field_offsets_xy[k]) if field_offsets_xy is not None else np.zeros(len(ie), dtype=np.float64)
            s_pred = -c_sub * D_est + f_proj_vec
            cf_v = cf_all[k]

            # Step 1: Coarse main-lobe peak lock on B-spline profile (pass 0 wide, pass 1 tight around pass 0)
            if it == 0:
                ss = s_pred[:, None] + s_coarse[None, :]
                pv = map_coordinates(cf_v, [p_sub[:, 1:2] + n_sub[:, 1:2] * ss, p_sub[:, 0:1] + n_sub[:, 0:1] * ss], order=spline_order, mode="nearest", prefilter=False)
                dv = np.gradient(pv, 0.20, axis=1)
                km = np.argmax(dv, axis=1)
                pk_v = dv[np.arange(len(ie)), km]
                ok_init = (km >= 1) & (km <= L_c - 2) & (pk_v >= 0.20 * pk_sub) & (pk_v > 0.025)
                if not np.any(ok_init):
                    continue
                ok_i = np.flatnonzero(ok_init)
                s_cur = s_pred[ok_i] + s_coarse[km[ok_i]]
                c_sub, n_sub, p_sub = c_sub[ok_i], n_sub[ok_i], p_sub[ok_i]
                T0_sub, T0_n2, sw_sub = T0_sub[ok_i], T0_n2[ok_i], sw_sub[ok_i]
                f_proj_vec, s_pred = f_proj_vec[ok_i], s_pred[ok_i]
            else:
                s_cur = s_pred.copy()

            # Step 2: Vectorized 1D Derivative-Core Gauss-Newton refinement: dP_v(t + s) ~ a * dP_0(t)
            a_scale = np.ones(len(s_cur), dtype=np.float64)
            dh_t = np.array([h_fd, 0.0, -h_fd], dtype=np.float64)[:, None, None]
            for _ in range(gn_iters):
                sc = s_cur[:, None] + t_core[None, :]
                xp = p_sub[:, 0:1] + n_sub[:, 0:1] * sc
                yp = p_sub[:, 1:2] + n_sub[:, 1:2] * sc
                y_stk = yp[None, :, :] + dh_t * n_sub[None, :, 1:2]
                x_stk = xp[None, :, :] + dh_t * n_sub[None, :, 0:1]
                p_stk = map_coordinates(cf_v, [y_stk, x_stk], order=spline_order, mode="nearest", prefilter=False)
                p_p, p_0, p_m = p_stk[0], p_stk[1], p_stk[2]
                d1 = (p_p - p_m) / (2.0 * h_fd)
                d2 = (p_p - 2.0 * p_0 + p_m) / (h_fd * h_fd)
                a_scale = np.sum(d1 * T0_sub, axis=1) / np.maximum(T0_n2, 1e-8)
                res = d1 - a_scale[:, None] * T0_sub
                step = -np.sum(res * d2, axis=1) / np.maximum(np.sum(d2 * d2, axis=1), 1e-8)
                s_cur = s_cur + np.clip(step, -0.35, 0.35)

            # Quality filter: positive contrast match (a_scale >= 0.22), finite, inside search window
            ok_gn = np.isfinite(s_cur) & np.isfinite(a_scale) & (a_scale >= 0.22) & (a_scale <= 3.0) & (np.abs(s_cur - s_pred) <= hw + 0.35)
            if not np.any(ok_gn):
                continue
            s_corr = s_cur[ok_gn] - f_proj_vec[ok_gn]
            c_ok = -c_sub[ok_gn]
            rw = (r_u ** (-ring_power)) if ring_power != 0.0 else 1.0
            c_list.append(c_ok)
            y_list.append(s_corr)
            w_list.append(sw_sub[ok_gn] * rw)
            vid_list.append(np.full(int(ok_gn.sum()), k, dtype=np.int32))

        if not c_list:
            return {"ok": False, "reason": "no_valid_edge_matches", "D": float("nan"), "n_edges": M, "n_obs": 0}

        C_all = np.concatenate(c_list)
        Y_all = np.concatenate(y_list)
        W_base = np.concatenate(w_list)
        V_ids = np.concatenate(vid_list)
        n_obs_total = len(C_all)
        if n_obs_total < 20:
            return {"ok": False, "reason": "insufficient_observations", "D": float("nan"), "n_edges": M, "n_obs": n_obs_total}

        # Robust Huber + Tukey biweight IRLS (12 iterations)
        d_val = float(np.median(Y_all / np.where(np.abs(C_all) > 1e-6, C_all, 1.0)))
        for irls_it in range(12):
            res = Y_all - C_all * d_val
            mad = 1.4826 * float(np.median(np.abs(res)))
            scale = max(huber_delta, 1.5 * mad) if irls_it < 6 else max(0.05, 2.5 * mad)
            u_r = np.abs(res) / max(scale, 1e-6)
            if irls_it < 6:
                w_rob = np.where(u_r <= 1.0, 1.0, 1.0 / np.maximum(u_r, 1e-6))
            else:
                t = u_r / 4.685
                w_rob = np.where(t < 1.0, (1.0 - t * t) ** 2, 0.0)
            w = W_base * w_rob
            den = float(np.sum(w * C_all * C_all))
            if den <= 1e-12:
                break
            d_val = float(np.sum(w * C_all * Y_all) / den)

        D_prev = D_est
        D_est = d_val
        all_res = Y_all - C_all * D_est
        if it == 1:
            for k in side_idxs:
                mk = V_ids == k
                if mk.sum() >= 5:
                    ck, yk = C_all[mk], Y_all[mk]
                    rk = np.abs(yk - ck * D_est)
                    in_k = rk <= max(0.15, 3.0 * 1.4826 * float(np.median(rk)))
                    if in_k.sum() >= 3:
                        dk = float(np.sum(ck[in_k] * yk[in_k]) / np.sum(ck[in_k] ** 2))
                        per_view_D[k] = round(dk, 5)

    converged = bool(math.isfinite(D_est) and math.isfinite(D_prev) and abs(D_est - D_prev) < 0.05)
    res_mad = 1.4826 * float(np.median(np.abs(all_res))) if len(all_res) else float("nan")
    pv_vals = np.array(list(per_view_D.values()), dtype=np.float64)
    pv_iqr = float(np.percentile(pv_vals, 75) - np.percentile(pv_vals, 25)) if len(pv_vals) >= 4 else float("nan")
    # Opposing-view pair consistency check: |D(du, dv) - D(-du, -dv)|
    uv_to_k = {(int(round(uv[k, 0])), int(round(uv[k, 1]))): k for k in side_idxs}
    pair_diffs = []
    for k in side_idxs:
        du_i, dv_i = int(round(uv[k, 0])), int(round(uv[k, 1]))
        if (du_i > 0) or (du_i == 0 and dv_i > 0):
            k_opp = uv_to_k.get((-du_i, -dv_i))
            if k_opp is not None and k in per_view_D and k_opp in per_view_D:
                pair_diffs.append(abs(per_view_D[k] - per_view_D[k_opp]))
    paired_sym_diff = float(np.median(pair_diffs)) if pair_diffs else float("nan")
    ok_final = bool(math.isfinite(D_est) and len(per_view_D) >= max(4, len(side_idxs) // 4))
    return {
        "ok": ok_final,
        "D": float(D_est),
        "n_edges": M,
        "n_orient_bins": n_orient_bins,
        "n_obs": int(n_obs_total),
        "res_mad_px": round(res_mad, 5) if math.isfinite(res_mad) else None,
        "per_view_iqr": round(pv_iqr, 5) if math.isfinite(pv_iqr) else None,
        "paired_sym_diff": round(paired_sym_diff, 5) if math.isfinite(paired_sym_diff) else None,
        "n_views_valid": int(len(per_view_D)),
        "converged": converged,
        "pass_delta": round(abs(D_est - D_prev), 5) if math.isfinite(D_prev) else None,
        "per_view_D": per_view_D,
    }


# =============================================================================
# 3. Estimator B: Multi-View High-Pass / DoG Plane-Sweep Stereo (Coarse Init + Baseline)
# =============================================================================
def estimate_mv_grad_sweep(
    views: np.ndarray,
    uv: np.ndarray,
    center_idx: int,
    roi_mask: np.ndarray,
    mode: str = "dog_cauchy",
    d_range: tuple[float, float] = (-0.5, 1.8),
    coarse_step: float = 0.06,
    field_offsets_xy: np.ndarray | None = None,
    cauchy_delta: float = 0.15,
    grad_keep_quantile: float = 0.55,
    max_pix: int = 800,
) -> dict:
    """Fast Multi-View DoG/Gradient 1D Epipolar Plane-Sweep Stereo (used for coarse init & diagnostic)."""
    norm_v, norm_ok = _normalize_roi_views(views, roi_mask)
    if not norm_ok:
        return {"ok": False, "reason": "degenerate_or_empty_roi", "D": float("nan")}
    norm_f = norm_v.astype(np.float32)
    n_v, H, W = norm_f.shape
    side_idxs = [k for k in range(n_v) if k != center_idx]

    if mode == "dog_cauchy":
        feats = np.empty((n_v, H, W), dtype=np.float32)
        for k in range(n_v):
            g1 = cv2.GaussianBlur(norm_f[k], (0, 0), sigmaX=0.65, sigmaY=0.65)
            g2 = cv2.GaussianBlur(norm_f[k], (0, 0), sigmaX=2.20, sigmaY=2.20)
            feats[k] = g1 - g2
        activity = np.abs(feats[center_idx])
    elif mode == "grad_cauchy":
        fx = np.empty((n_v, H, W), dtype=np.float32)
        fy = np.empty((n_v, H, W), dtype=np.float32)
        for k in range(n_v):
            sm = cv2.GaussianBlur(norm_f[k], (0, 0), sigmaX=0.65, sigmaY=0.65)
            fx[k] = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            fy[k] = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        activity = np.hypot(fx[center_idx], fy[center_idx])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    eroded = cv2.erode(roi_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(eroded.sum()) < 25:
        eroded = roi_mask
    act_roi = activity[eroded]
    thr = float(np.quantile(act_roi, grad_keep_quantile))
    py, px = np.nonzero(eroded & (activity >= max(thr, 1e-4)))
    if len(px) < 20:
        return {"ok": False, "reason": "too_few_active_pixels", "D": float("nan"), "n_pix": int(len(px))}

    if len(px) > max_pix:
        step = max(1, len(px) // max_pix)
        px, py = px[::step][:max_pix], py[::step][:max_pix]
    px_f = px.astype(np.float32).reshape(-1, 1)
    py_f = py.astype(np.float32).reshape(-1, 1)

    if mode == "dog_cauchy":
        f0 = feats[center_idx, py, px].astype(np.float64)
        rms0 = max(float(np.sqrt(np.mean(f0 * f0))), 1e-4)
        f0 /= rms0
        side_maps = [feats[k] / max(float(np.sqrt(np.mean(feats[k][eroded] ** 2))), 1e-4) for k in side_idxs]
    else:
        fx0 = fx[center_idx, py, px].astype(np.float64)
        fy0 = fy[center_idx, py, px].astype(np.float64)
        rms0 = max(float(np.sqrt(np.mean(fx0 * fx0 + fy0 * fy0))), 1e-4)
        fx0 /= rms0
        fy0 /= rms0
        side_maps = [
            (
                fx[k] / max(float(np.sqrt(np.mean(fx[k][eroded] ** 2 + fy[k][eroded] ** 2))), 1e-4),
                fy[k] / max(float(np.sqrt(np.mean(fx[k][eroded] ** 2 + fy[k][eroded] ** 2))), 1e-4),
            )
            for k in side_idxs
        ]

    uv_s = uv[side_idxs]
    f_off = field_offsets_xy[side_idxs] if field_offsets_xy is not None else np.zeros((len(side_idxs), 2), dtype=np.float64)
    inv_d2 = 1.0 / (cauchy_delta * cauchy_delta)

    def _cost(D: float) -> float:
        total = 0.0
        for idx_s in range(len(side_idxs)):
            dx = -uv_s[idx_s, 0] * D + f_off[idx_s, 0]
            dy = -uv_s[idx_s, 1] * D + f_off[idx_s, 1]
            mx = px_f + np.float32(dx)
            my = py_f + np.float32(dy)
            if mode == "dog_cauchy":
                fv = cv2.remap(side_maps[idx_s], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                r2 = (fv - f0) ** 2
            else:
                fxv = cv2.remap(side_maps[idx_s][0], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                fyv = cv2.remap(side_maps[idx_s][1], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                r2 = (fxv - fx0) ** 2 + (fyv - fy0) ** 2
            total += float(np.mean(np.log1p(r2 * inv_d2)))
        return total / max(1, len(side_idxs))

    grid = np.arange(d_range[0], d_range[1] + 1e-6, coarse_step)
    costs = np.array([_cost(float(d)) for d in grid], dtype=np.float64)
    d_best_c = float(grid[int(np.argmin(costs))])
    lo = max(d_range[0], d_best_c - 1.5 * coarse_step)
    hi = min(d_range[1], d_best_c + 1.5 * coarse_step)
    sol = minimize_scalar(_cost, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5, "maxiter": 30})
    d_opt = float(sol.x)
    c_opt = float(sol.fun)
    h = 0.02
    curv = (_cost(d_opt + h) + _cost(d_opt - h) - 2.0 * c_opt) / (h * h)
    return {"ok": bool(math.isfinite(d_opt)), "D": d_opt, "cost": round(c_opt, 6), "curvature": round(float(curv), 3), "n_pix": int(len(px))}


# =============================================================================
# 4. Spatial Field Calibration (Strict Post-Fallback Conditioning Guard)
# =============================================================================
def fit_scalar_poly2_model(
    D_obs: np.ndarray,
    Z_m: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    nc: int = 716,
    nr: int = 537,
    max_cond: float = 150.0,
) -> dict:
    """Fit smooth depth + 2D spatial field model with strict post-fallback conditioning check.

    Tries full poly2 -> reduced quad(x, y, x^2) -> linear(x, y) -> plain(A, C).
    Any model whose design matrix is rank-deficient or exceeds max_cond is rejected.
    """
    invZ = 1.0 / Z_m
    ones = np.ones_like(Z_m)
    xn = (u_px - nc * 0.5) / (nc * 0.5)
    yn = (v_px - nr * 0.5) / (nr * 0.5)

    # Normalize column 0 (1/Z) for scale-fair condition number check
    invZ_scale = max(float(np.std(invZ)), 1e-4)
    candidates = [
        ("poly2_full", [invZ, ones, xn, yn, xn * xn, xn * yn, yn * yn], [0, 1, 2, 3, 4, 5, 6]),
        ("quad_reduced", [invZ, ones, xn, yn, xn * xn], [0, 1, 2, 3, 4]),
        ("linear_xy", [invZ, ones, xn, yn], [0, 1, 2, 3]),
        ("plain", [invZ, ones], [0, 1]),
    ]

    chosen_mode = "plain"
    chosen_cond = float("inf")
    chosen_rank = 0
    b_full = np.zeros(7, dtype=np.float64)

    for mname, cols, map_idx in candidates:
        X = np.column_stack(cols)
        if len(D_obs) < X.shape[1] + 2 and mname != "plain":
            continue
        Xs = X.copy()
        Xs[:, 0] = (Xs[:, 0] - Xs[:, 0].mean()) / invZ_scale
        rank = int(np.linalg.matrix_rank(Xs))
        cond = float(np.linalg.cond(Xs))
        if rank == X.shape[1] and (cond <= max_cond or mname == "plain"):
            beta, *_ = np.linalg.lstsq(X, D_obs, rcond=None)
            b_full[:] = 0.0
            for j, target_i in enumerate(map_idx):
                b_full[target_i] = float(beta[j])
            chosen_mode = mname
            chosen_cond = cond
            chosen_rank = rank
            break

    X_full = np.column_stack([invZ, ones, xn, yn, xn * xn, xn * yn, yn * yn])
    pred = X_full @ b_full
    rms = float(np.sqrt(np.mean((D_obs - pred) ** 2)))
    return {
        "mode": chosen_mode,
        "field_rejected_ill_conditioned": bool(chosen_mode == "plain"),
        "rank": chosen_rank,
        "cond": round(chosen_cond, 2) if math.isfinite(chosen_cond) else None,
        "A": float(b_full[0]),
        "C0": float(b_full[1]),
        "field_poly2": [round(float(v), 6) for v in b_full[2:]],
        "nc": nc,
        "nr": nr,
        "train_bounds": {
            "z_m": [round(float(Z_m.min()), 3), round(float(Z_m.max()), 3)],
            "u_px": [round(float(u_px.min()), 1), round(float(u_px.max()), 1)],
            "v_px": [round(float(v_px.min()), 1), round(float(v_px.max()), 1)],
        },
        "train_rms_px": round(rms, 5),
    }


def eval_scalar_poly2_depth(model: dict, D_obs: np.ndarray, u_px: np.ndarray, v_px: np.ndarray, min_denom: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Invert calibrated model to metric depth Z (m), returning (Z_pred, valid_mask)."""
    D_a = np.asarray(D_obs, dtype=np.float64)
    u_a = np.asarray(u_px, dtype=np.float64)
    v_a = np.asarray(v_px, dtype=np.float64)
    nc, nr = model["nc"], model["nr"]
    xn = (u_a - nc * 0.5) / (nc * 0.5)
    yn = (v_a - nr * 0.5) / (nr * 0.5)
    bx, by, bxx, bxy, byy = model["field_poly2"]
    f_val = bx * xn + by * yn + bxx * xn * xn + bxy * xn * yn + byy * yn * yn
    denom = D_a - f_val - model["C0"]
    valid = np.isfinite(D_a) & np.isfinite(denom) & (denom > min_denom) & (model["A"] > 0.0)
    z_out = np.full_like(D_a, np.nan, dtype=np.float64)
    z_out[valid] = model["A"] / denom[valid]
    return z_out, valid
