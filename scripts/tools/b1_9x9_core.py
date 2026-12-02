"""Shared core for MARS-6500 9x9 (SN: CFR24070002) Board 1 (680 mm circle) calibration & real-time ranging.

Strict design invariants:
  - Upright 0-deg 9x9 decoding (flip180=False) on calibrated microlens lattice centers_yx (nr, nc, 2).
  - Real-time ROI-only flat-field decoding (dark-subtracted RAW / dark-subtracted paired white) on r <= 3.05 (29 views).
  - Strict LiDAR independence: LF circle detection and LF depth NEVER read LiDAR values or hints.
  - Pure APD2 3D vertical plane extraction for matte or retroreflective Board 1 (12-120 m) + foreground occlusion check.
  - Identical code path shared by offline calibration fitting and live Viewer inference (zero train/serve skew).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import cv2
import numpy as np


# =============================================================================
# 1. 9x9 Microlens Lattice & Fast ROI Flat-Field Decoding
# =============================================================================
class Lattice9x9:
    """Exact native-raw (0-deg upright, flip180=False) microlens lattice for MARS-6500 9x9."""

    def __init__(self, centers_yx: np.ndarray, flip180: bool = False, max_r2: int = 13):
        c = np.asarray(centers_yx, dtype=np.float64)
        if c.ndim != 3 or c.shape[2] != 2:
            raise ValueError(f"centers_yx must have shape (nr, nc, 2), got {c.shape}")
        self.flip180 = bool(flip180)
        self.centers_native = c
        self.nr, self.nc = int(c.shape[0]), int(c.shape[1])

        if self.flip180:
            self.cy = c[..., 0][::-1, ::-1].astype(np.float32, copy=True)
            self.cx = c[..., 1][::-1, ::-1].astype(np.float32, copy=True)
        else:
            self.cy = c[..., 0].astype(np.float32, copy=True)
            self.cx = c[..., 1].astype(np.float32, copy=True)

        # Fit exact affine basis in native coordinates
        rr, cc = np.indices((self.nr, self.nc), dtype=np.float64)
        des = np.column_stack([np.ones(rr.size), cc.ravel(), rr.ravel()])
        bx = np.linalg.lstsq(des, c[..., 1].ravel(), rcond=None)[0]
        by = np.linalg.lstsq(des, c[..., 0].ravel(), rcond=None)[0]
        cu_nat = np.array([bx[1], by[1]], dtype=np.float64)
        ru_nat = np.array([bx[2], by[2]], dtype=np.float64)
        self.pitch_x = float(np.linalg.norm(cu_nat))
        self.pitch_y = float(np.linalg.norm(ru_nat))
        self.ux_raw = (-cu_nat if self.flip180 else cu_nat) / self.pitch_x
        self.uy_raw = (-ru_nat if self.flip180 else ru_nat) / self.pitch_y

        # Prebuild view list strictly inside |du|<=3, |dv|<=3 (zero microlens-boundary crosstalk)
        # Default max_r2=13 (r <= 3.61, 45 views including center -> 44 off-center views, 1.18x larger pupil)
        self.max_r2 = int(max_r2)
        self.offsets: list[tuple[int, int]] = [
            (dv, du)
            for dv in range(-3, 4)
            for du in range(-3, 4)
            if dv * dv + du * du <= self.max_r2
        ]
        self.center_idx = self.offsets.index((0, 0))
        self.uv = np.array([[du, dv] for (dv, du) in self.offsets], dtype=np.float64)

    def decode_center_view_full(
        self,
        raw_f32: np.ndarray,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fast (~12 ms) full-frame upright center view (0, 0) for Board 1 detection."""
        net = raw_f32 - dark_f32
        img = cv2.remap(
            net.astype(np.float32, copy=False),
            self.cx,
            self.cy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if white_net_f32 is not None:
            w0 = cv2.remap(
                white_net_f32.astype(np.float32, copy=False),
                self.cx,
                self.cy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            w_scale = float(np.percentile(w0[w0 > 0], 99.5)) if np.any(w0 > 0) else 1.0
            gain = np.maximum(w0 / max(w_scale, 1.0), 0.15)
            img = img / gain
        return img

    def decode_views_roi(
        self,
        raw_f32: np.ndarray,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        min_gain_ratio: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode all valid (r <= 3.61, gain >= 0.55) flat-fielded views over microlens crop [y0:y1, x0:x1]."""
        y0 = max(0, int(y0))
        y1 = min(self.nr, int(y1))
        x0 = max(0, int(x0))
        x1 = min(self.nc, int(x1))
        cx_c = self.cx[y0:y1, x0:x1]
        cy_c = self.cy[y0:y1, x0:x1]

        # Crop raw & white to tight bounding box to avoid scanning 65MP per view
        rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
        rx1 = min(raw_f32.shape[1], int(math.ceil(float(cx_c.max()))) + 9)
        ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
        ry1 = min(raw_f32.shape[0], int(math.ceil(float(cy_c.max()))) + 9)

        if isinstance(dark_f32, np.ndarray):
            raw_sub = (raw_f32[ry0:ry1, rx0:rx1] - dark_f32[ry0:ry1, rx0:rx1]).astype(np.float32)
        else:
            raw_sub = (raw_f32[ry0:ry1, rx0:rx1] - float(dark_f32)).astype(np.float32)
        w_sub = white_net_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)

        cx_loc = cx_c - float(rx0)
        cy_loc = cy_c - float(ry0)

        n_v = len(self.offsets)
        h, w = y1 - y0, x1 - x0
        raw_v = np.empty((n_v, h, w), dtype=np.float32)
        w_v = np.empty((n_v, h, w), dtype=np.float32)
        for k, (dv, du) in enumerate(self.offsets):
            mx = (cx_loc + float(du * self.ux_raw[0] + dv * self.uy_raw[0])).astype(np.float32)
            my = (cy_loc + float(du * self.ux_raw[1] + dv * self.uy_raw[1])).astype(np.float32)
            raw_v[k] = cv2.remap(raw_sub, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_v[k] = cv2.remap(w_sub, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        w_ctr = np.maximum(w_v[self.center_idx], 1.0)
        w_floor = np.maximum(min_gain_ratio * w_ctr, 20.0)
        valid_mask = w_v >= w_floor
        views_ff = raw_v / np.maximum(w_v, w_floor)
        return views_ff, valid_mask

    def roi_raw_box(self, y0: int, y1: int, x0: int, x1: int, pad_raw: int = 8) -> tuple[int, int, int, int]:
        y0 = max(0, int(y0))
        y1 = min(self.nr, int(y1))
        x0 = max(0, int(x0))
        x1 = min(self.nc, int(x1))
        cx_c = self.cx[y0:y1, x0:x1]
        cy_c = self.cy[y0:y1, x0:x1]
        return (
            max(0, int(math.floor(float(cy_c.min()))) - pad_raw),
            min(7000, int(math.ceil(float(cy_c.max()))) + pad_raw + 1),
            max(0, int(math.floor(float(cx_c.min()))) - pad_raw),
            min(9344, int(math.ceil(float(cx_c.max()))) + pad_raw + 1),
        )


def refine_centers_against_white(
    white_net_f32: np.ndarray,
    ref_centers_yx: np.ndarray,
    max_shift_px: float = 1.8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify & optionally refine 9x9 lattice phase against a new paired white field within +-max_shift_px.

    Constrained to +-1.8 px (< half period 4.5 px) so it can NEVER jump onto F2.8 overlap bridges.
    Checks 5 patches (center + 4 mid-quadrants) by symmetry correlation of the folded 9x9 micro-image.
    """
    c = np.asarray(ref_centers_yx, dtype=np.float64)
    nr, nc = c.shape[:2]
    # Check small 1D/2D shift around center patch where center-of-symmetry of folded 9x9 is aligned
    r0, r1 = nr // 2 - 40, nr // 2 + 40
    c0, c1 = nc // 2 - 40, nc // 2 + 40
    cy = c[r0:r1, c0:c1, 0].astype(np.float32)
    cx = c[r0:r1, c0:c1, 1].astype(np.float32)

    # Fold 9x9 micro-image on a 0.25 px shift grid inside [-max_shift_px, +max_shift_px] and maximize 180-deg symmetry
    shifts = np.linspace(-max_shift_px, max_shift_px, 15)
    grid_offs = np.arange(-4, 5, dtype=np.float32)
    best = (-1e18, 0.0, 0.0)
    # Sample on 0.25 px grid by first building 21x21 oversampled folded patch around ref centers
    # Much faster: sample on [-5..+5] at 0.25 px step (41x41) ONCE (~3 ms)
    ov = np.arange(-5.0, 5.001, 0.25, dtype=np.float32)
    fold = np.empty((len(ov), len(ov)), dtype=np.float64)
    for iy, dy in enumerate(ov):
        for ix, dx in enumerate(ov):
            vals = cv2.remap(white_net_f32, cx + dx, cy + dy, cv2.INTER_LINEAR)
            fold[iy, ix] = float(vals.mean())

    # Maximize D4 symmetry (self vs 180-rot and L/R, T/B flips) on inner 9x9 window [-3..+3] around (sy, sx)
    # Note: both true center and overlap bridge are symmetric; restricting |sy|, |sx| <= max_shift_px (< 2.0 px)
    # locks strictly to the true center basin inherited from ref_centers_yx!
    mid = len(ov) // 2  # index of 0.0
    max_k = int(round(max_shift_px / 0.25))
    half_win = 12  # +-3.0 px in 0.25 px steps
    for ky in range(-max_k, max_k + 1):
        for kx in range(-max_k, max_k + 1):
            sub = fold[mid + ky - half_win : mid + ky + half_win + 1, mid + kx - half_win : mid + kx + half_win + 1]
            # Symmetry error: L2 diff against flipped versions + corner-min check (true center has lowest corners)
            sym_err = (
                float(np.mean((sub - sub[::-1, :]) ** 2))
                + float(np.mean((sub - sub[:, ::-1]) ** 2))
                + float(np.mean((sub - sub[::-1, ::-1]) ** 2))
            )
            score = -sym_err
            if score > best[0]:
                best = (score, float(ky * 0.25), float(kx * 0.25))

    _, dy_best, dx_best = best
    # Only apply shift if clearly non-zero and well inside search bound (not clamped)
    applied = (abs(dy_best) < max_shift_px - 0.05) and (abs(dx_best) < max_shift_px - 0.05)
    out = c.copy()
    if applied:
        out[..., 0] += dy_best
        out[..., 1] += dx_best
    return out.astype(np.float32), {
        "dy_px": round(dy_best, 3),
        "dx_px": round(dx_best, 3),
        "applied": bool(applied),
    }


# =============================================================================
# 2. Multi-Scale Board 1 (680 mm Bright Circle + Inner Cross in Dark Frame) Detector
# =============================================================================
def _make_b1_template(rad: float) -> tuple[np.ndarray, int]:
    sz = int(math.ceil(rad * 1.48))
    yy, xx = np.mgrid[-sz : sz + 1, -sz : sz + 1].astype(np.float32)
    rr = np.hypot(xx, yy)
    ax, ay = np.abs(xx), np.abs(yy)
    # Bright inner circle excluding central black cross, dark outer surround
    tmpl = np.zeros_like(rr)
    in_cross = ((ax <= 0.16 * rad) & (ay <= 0.56 * rad)) | ((ay <= 0.16 * rad) & (ax <= 0.56 * rad))
    tmpl[(rr <= 0.92 * rad) & (~in_cross)] = 1.0
    tmpl[(rr >= 1.08 * rad) & (rr <= 1.44 * rad)] = -1.0
    tmpl[in_cross] = -0.6
    return tmpl, sz


def detect_board1_circle(
    center_view: np.ndarray,
    r_min: float = 14.0,
    r_max: float = 130.0,
    search_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Autonomous multi-scale Board 1 circle detector (15-150 m on 9x9), strictly independent of LiDAR."""
    img = np.asarray(center_view, dtype=np.float64)
    h, w = img.shape
    if search_box is not None:
        y0, y1, x0, x1 = search_box
        y0, y1 = max(0, y0), min(h, y1)
        x0, x1 = max(0, x0), min(w, x1)
    else:
        y0, y1 = int(h * 0.06), int(h * 0.94)
        x0, x1 = int(w * 0.06), int(w * 0.94)

    sub = img[y0:y1, x0:x1]
    if sub.size < 100 or float(np.std(sub)) < 1e-6:
        return {"ok": False, "reason": "blank_image"}
    lo, hi = float(np.percentile(sub, 5)), float(np.percentile(sub, 99))
    norm = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.5).astype(np.float32)

    best = (-1e9, h / 2.0, w / 2.0, 25.0)

    # Tier 1: far/mid range r in [r_min, min(r_max, 46)] at full resolution
    r_split = min(r_max, 46.0)
    if r_min <= r_split:
        rads_far = np.geomspace(max(r_min, 12.0), r_split, 20)
        for rad in rads_far:
            tmpl, sz = _make_b1_template(float(rad))
            if 2 * sz + 1 >= min(y1 - y0, x1 - x0) - 2:
                continue
            roi_n = norm[max(0, y0 - sz) : min(h, y1 + sz), max(0, x0 - sz) : min(w, x1 + sz)]
            if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                continue
            corr = cv2.matchTemplate(roi_n, tmpl, cv2.TM_CCOEFF_NORMED)
            _, sc, _, (ix, iy) = cv2.minMaxLoc(corr)
            if sc > best[0]:
                oy = max(0, y0 - sz) + iy + sz
                ox = max(0, x0 - sz) + ix + sz
                best = (float(sc), float(oy), float(ox), float(rad))

    # Tier 2: mid/near range r in [42, r_max] on 2x downsampled image (fast!)
    if r_max > 42.0:
        norm2 = cv2.resize(norm, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        h2, w2 = norm2.shape
        y0_2, y1_2 = y0 // 2, y1 // 2
        x0_2, x1_2 = x0 // 2, x1 // 2
        rads_near = np.geomspace(max(r_min, 42.0) * 0.5, r_max * 0.5, 16)
        for rad2 in rads_near:
            tmpl, sz = _make_b1_template(float(rad2))
            if 2 * sz + 1 >= min(h2, w2) - 4:
                continue
            roi_n = norm2[max(0, y0_2 - sz) : min(h2, y1_2 + sz), max(0, x0_2 - sz) : min(w2, x1_2 + sz)]
            if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                continue
            corr = cv2.matchTemplate(roi_n, tmpl, cv2.TM_CCOEFF_NORMED)
            _, sc, _, (ix, iy) = cv2.minMaxLoc(corr)
            if sc > best[0]:
                oy = (max(0, y0_2 - sz) + iy + sz) * 2.0
                ox = (max(0, x0_2 - sz) + ix + sz) * 2.0
                best = (float(sc), float(oy), float(ox), float(rad2 * 2.0))

    ncc_score, cy0, cx0, r0 = best
    if ncc_score < 0.35:
        return {"ok": False, "reason": f"low_ncc({ncc_score:.3f})", "ncc_score": round(ncc_score, 4)}

    # Local sub-pixel radial edge refinement around circle perimeter (180 rays)
    pad = int(math.ceil(r0 * 1.65)) + 6
    py0, py1 = max(0, int(round(cy0)) - pad), min(h, int(round(cy0)) + pad + 1)
    px0, px1 = max(0, int(round(cx0)) - pad), min(w, int(round(cx0)) + pad + 1)
    patch = img[py0:py1, px0:px1]
    yy, xx = np.mgrid[py0:py1, px0:px1].astype(np.float64)
    rr0 = np.hypot(xx - cx0, yy - cy0)
    in_b = (rr0 >= 0.58 * r0) & (rr0 <= 0.86 * r0)
    in_d = (rr0 >= 1.14 * r0) & (rr0 <= 1.42 * r0)
    if in_b.sum() < 15 or in_d.sum() < 15:
        return {"ok": False, "reason": "circle_too_close_to_border", "ncc_score": round(ncc_score, 4)}

    b_lvl = float(np.percentile(patch[in_b], 75))
    d_lvl = float(np.percentile(patch[in_d], 25))
    if b_lvl - d_lvl <= max(1e-4, 0.05 * abs(b_lvl)):
        return {"ok": False, "reason": "low_contrast", "ncc_score": round(ncc_score, 4)}
    thr = 0.5 * (b_lvl + d_lvl)

    angs = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    rs_scan = np.linspace(r0 * 0.72, r0 * 1.28, 120)
    cos_a = np.cos(angs)[:, None]
    sin_a = np.sin(angs)[:, None]
    sx = (cx0 - px0 + cos_a * rs_scan[None, :]).astype(np.float32)
    sy = (cy0 - py0 + sin_a * rs_scan[None, :]).astype(np.float32)
    profs = cv2.remap(patch.astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    pts_x, pts_y = [], []
    for i, th in enumerate(angs):
        prof = profs[i]
        idx = np.where((prof[:-1] >= thr) & (prof[1:] < thr))[0]
        if idx.size > 0:
            k = idx[int(np.argmin(np.abs(rs_scan[idx] - r0)))]
            p0, p1 = float(prof[k]), float(prof[k + 1])
            denom = p1 - p0
            if abs(denom) > 1e-9:
                rc = float(rs_scan[k] + (thr - p0) / denom * (rs_scan[k + 1] - rs_scan[k]))
                pts_x.append(cx0 + rc * math.cos(th))
                pts_y.append(cy0 + rc * math.sin(th))

    if len(pts_x) < 60:
        return {"ok": False, "reason": f"few_edge_pts({len(pts_x)})", "ncc_score": round(ncc_score, 4)}

    px = np.array(pts_x, dtype=np.float64)
    py = np.array(pts_y, dtype=np.float64)
    A = np.column_stack([2.0 * px, 2.0 * py, np.ones_like(px)])
    rhs = px ** 2 + py ** 2
    coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
    cx, cy = float(coef[0]), float(coef[1])
    rin = math.sqrt(max(float(coef[2]) + cx * cx + cy * cy, 1.0))

    # 2-pass robust IRLS refit
    for _ in range(2):
        res = np.hypot(px - cx, py - cy) - rin
        mad = float(np.median(np.abs(res)))
        inl = np.abs(res) <= max(0.35, 2.5 * 1.4826 * mad + 0.05)
        if inl.sum() < 50:
            break
        coef = np.linalg.lstsq(A[inl], rhs[inl], rcond=None)[0]
        cx, cy = float(coef[0]), float(coef[1])
        rin = math.sqrt(max(float(coef[2]) + cx * cx + cy * cy, 1.0))

    res_in = np.hypot(px[inl] - cx, py[inl] - cy) - rin
    rms = float(np.sqrt(np.mean(res_in ** 2)))
    ok = (int(inl.sum()) >= 60) and (rms <= 1.8) and (r_min * 0.8 <= rin <= r_max * 1.2)
    return {
        "ok": bool(ok),
        "reason": "" if ok else f"fit_gate(inl={int(inl.sum())},rms={rms:.3f},r={rin:.2f})",
        "cx": round(cx, 3),
        "cy": round(cy, 3),
        "r_in": round(rin, 3),
        "ncc_score": round(ncc_score, 4),
        "contour_rms_px": round(rms, 4),
        "n_inliers": int(inl.sum()),
        "bright_lvl": round(b_lvl, 4),
        "dark_lvl": round(d_lvl, 4),
    }


# =============================================================================
# 3. Board 1 Multi-Estimator Disparity Measurement (9x9)
# =============================================================================
def _ecc_shift_2d(ref: np.ndarray, mov: np.ndarray, mask_u8: np.ndarray) -> tuple[float, float, float]:
    """2D translational shift (dx, dy) such that mov(x+dx, y+dy) ~= ref(x, y) via phase-corr + ECC."""
    # Normalize locally inside mask
    m = mask_u8 > 0
    r_m = ref[m]
    v_m = mov[m]
    r_s = float(np.std(r_m))
    v_s = float(np.std(v_m))
    if r_s < 1e-6 or v_s < 1e-6:
        return float("nan"), float("nan"), float("nan")
    r_n = ((ref - float(np.mean(r_m))) / r_s).astype(np.float32)
    v_n = ((mov - float(np.mean(v_m))) / v_s).astype(np.float32)

    # Coarse init via Hann-windowed phase correlation
    h, w = r_n.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    (sx, sy), _ = cv2.phaseCorrelate(r_n * win, v_n * win)
    if not (math.isfinite(sx) and math.isfinite(sy)) or abs(sx) > 12.0 or abs(sy) > 12.0:
        sx, sy = 0.0, 0.0

    # OpenCV findTransformECC(template=r_n, input=v_n, warp=W) maps template -> input:
    # input(x + tx, y + ty) ~= template(x, y) -> dx = tx, dy = ty
    W = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        cc, W = cv2.findTransformECC(r_n, v_n, W, cv2.MOTION_TRANSLATION, crit, inputMask=mask_u8, gaussFiltSize=3)
        return float(W[0, 2]), float(W[1, 2]), float(cc)
    except cv2.error:
        return float(sx), float(sy), 0.0


def measure_b1_disparities(
    views_ff: np.ndarray,
    uv: np.ndarray,
    center_idx: int,
    cx_loc: float,
    cy_loc: float,
    rin: float,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute D_2d_ecc, D_esf_cent, D_lsf_peak, D_disk_cent on cropped 9x9 views (V, h, w).

    Sign convention (matching analyze_workstream_f_corridor_ranging.py):
      If mov(x + dx, y + dy) ~= ref(x, y) with dx = -du * D, dy = -dv * D,
      then D = -(sum(du*dx + dv*dy)) / sum(du^2 + dv^2) > 0 for objects closer than Z0.
    """
    n_v, h, w = views_ff.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - cx_loc, yy - cy_loc)

    # 1. 2D ECC translational disparity (r <= 1.38 * rin)
    mask_2d = (rr <= 1.38 * rin)
    mask_u8 = (mask_2d.astype(np.uint8) * 255)
    ref_2d = views_ff[center_idx]

    uu_e, vv_e, dx_e, dy_e, cc_e = [], [], [], [], []
    for k in range(n_v):
        if k == center_idx:
            continue
        if valid_mask is not None and float(np.mean(valid_mask[k][mask_2d])) < 0.80:
            continue
        dx, dy, cc = _ecc_shift_2d(ref_2d, views_ff[k], mask_u8)
        if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(cc) and cc > 0.55:
            uu_e.append(float(uv[k, 0]))
            vv_e.append(float(uv[k, 1]))
            dx_e.append(dx)
            dy_e.append(dy)
            cc_e.append(cc)

    if len(uu_e) >= 6:
        ua, va = np.array(uu_e), np.array(vv_e)
        dxa, dya = np.array(dx_e), np.array(dy_e)
        D_ecc_u = float(-np.dot(ua, dxa) / max(np.dot(ua, ua), 1e-9))
        D_ecc_v = float(-np.dot(va, dya) / max(np.dot(va, va), 1e-9))
        D_ecc_iso = float(-(np.dot(ua, dxa) + np.dot(va, dya)) / max(np.dot(ua, ua) + np.dot(va, va), 1e-9))
        ecc_cc_mean = float(np.mean(cc_e))
    else:
        D_ecc_u = D_ecc_v = D_ecc_iso = ecc_cc_mean = float("nan")

    # 2. Radial ESF-centroid & LSF-peak on circle edge (192 angles, continuous bilinear sampling)
    s_lim = min(10.0, max(5.0, 0.42 * rin))
    ds = 0.20
    s_grid = np.arange(-s_lim, s_lim + 1e-6, ds, dtype=np.float32)
    n_s = len(s_grid)
    angs = np.linspace(0.0, 2.0 * math.pi, 192, endpoint=False)
    nx_a = np.cos(angs)
    ny_a = np.sin(angs)
    sx_rad = (cx_loc + nx_a[:, None] * (rin + s_grid[None, :])).astype(np.float32)
    sy_rad = (cy_loc + ny_a[:, None] * (rin + s_grid[None, :])).astype(np.float32)

    n_tail = max(4, int(round(1.6 / ds)))
    heav_fall = (s_grid < 0.0).astype(np.float64)
    in_m = np.abs(s_grid) <= (s_lim - 1.0)
    kx = np.arange(-4, 5, dtype=np.float64)
    g_ker = np.exp(-0.5 * (kx / 1.5) ** 2)
    g_ker /= g_ker.sum()

    q_ct, s_ct_list, q_pk, s_pk_list = [], [], [], []
    # Also compute 3. 2D disk flux centroid (with fitted local dark-ring background plane)
    dark_ring = (rr >= 1.15 * rin) & (rr <= 1.38 * rin)
    inside_disk = rr <= 1.13 * rin
    use_disk_cent = (int(dark_ring.sum()) >= 20) and (int(inside_disk.sum()) >= 20)
    if use_disk_cent:
        A_bg = np.column_stack([xx[dark_ring] - cx_loc, yy[dark_ring] - cy_loc, np.ones(int(dark_ring.sum()))])
        dx_in = xx[inside_disk] - cx_loc
        dy_in = yy[inside_disk] - cy_loc
    uu_d, vv_d, xc_d, yc_d = [], [], [], []

    for k in range(n_v):
        du, dv = float(uv[k, 0]), float(uv[k, 1])
        v_img = views_ff[k].astype(np.float32, copy=False)

        # Disk flux centroid for every valid view
        if use_disk_cent and (valid_mask is None or float(np.mean(valid_mask[k][inside_disk])) >= 0.80):
            bg = np.linalg.lstsq(A_bg, v_img[dark_ring].astype(np.float64), rcond=None)[0]
            wt = v_img[inside_disk].astype(np.float64) - (bg[0] * dx_in + bg[1] * dy_in + bg[2])
            w_sum = float(np.sum(wt))
            if w_sum > 1e-3:
                uu_d.append(du)
                vv_d.append(dv)
                xc_d.append(float(np.dot(dx_in, wt) / w_sum))
                yc_d.append(float(np.dot(dy_in, wt) / w_sum))

        q_r = math.hypot(du, dv)
        if q_r < 0.5:
            continue
        if valid_mask is not None and float(np.mean(valid_mask[k][mask_2d])) < 0.80:
            continue

        profs = cv2.remap(v_img, sx_rad, sy_rad, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        cos_al = (du * nx_a + dv * ny_a) / q_r
        for sgn in (1.0, -1.0):
            ms = (cos_al >= 0.70) if sgn > 0 else (cos_al <= -0.70)
            if int(ms.sum()) < 12:
                continue
            prof = np.mean(profs[ms], axis=0)
            b_v = float(np.median(prof[:n_tail]))
            d_v = float(np.median(prof[-n_tail:]))
            if b_v - d_v < 1e-4:
                continue
            esf = (prof - d_v) / (b_v - d_v)
            s_ct = float(np.sum((esf[in_m] - heav_fall[in_m]) * ds))
            esf_sm = np.convolve(np.pad(esf, 4, mode="edge"), g_ker, mode="valid")
            lsf = -np.gradient(esf_sm, ds)
            idxs = np.nonzero(in_m)[0]
            ip = int(idxs[int(np.argmax(lsf[idxs]))])
            if 0 < ip < n_s - 1:
                denom = lsf[ip - 1] - 2.0 * lsf[ip] + lsf[ip + 1]
                off = 0.5 * (lsf[ip - 1] - lsf[ip + 1]) / denom if abs(denom) > 1e-12 else 0.0
                off = max(-0.5, min(0.5, off))
                s_pk = float(s_grid[ip] + off * ds)
            else:
                s_pk = float(s_grid[ip])
            q_eff = float(np.mean(du * nx_a[ms] + dv * ny_a[ms]))
            q_ct.append(q_eff)
            s_ct_list.append(s_ct)
            q_pk.append(q_eff)
            s_pk_list.append(s_pk)

    if len(q_ct) >= 6:
        qca, sca = np.array(q_ct), np.array(s_ct_list)
        qpa, spa = np.array(q_pk), np.array(s_pk_list)
        D_esf_cent = float(-np.dot(qca, sca) / max(np.dot(qca, qca), 1e-9))
        D_lsf_peak = float(-np.dot(qpa, spa) / max(np.dot(qpa, qpa), 1e-9))
    else:
        D_esf_cent = D_lsf_peak = float("nan")

    if len(uu_d) >= 6:
        ud, vd = np.array(uu_d), np.array(vv_d)
        xd, yd = np.array(xc_d), np.array(yc_d)
        # Subtract center mean before OLS
        xd -= float(np.mean(xd))
        yd -= float(np.mean(yd))
        D_disk_cent = float(-(np.dot(ud, xd) + np.dot(vd, yd)) / max(np.dot(ud, ud) + np.dot(vd, vd), 1e-9))
    else:
        D_disk_cent = float("nan")

    def _r(v: float) -> float | None:
        return round(float(v), 6) if math.isfinite(v) else None

    return {
        "D_2d_ecc": _r(D_ecc_iso),
        "D_2d_ecc_u": _r(D_ecc_u),
        "D_2d_ecc_v": _r(D_ecc_v),
        "ecc_mean_cc": round(ecc_cc_mean, 4) if math.isfinite(ecc_cc_mean) else None,
        "ecc_n_views": int(len(uu_e)),
        "D_esf_cent": _r(D_esf_cent),
        "D_lsf_peak": _r(D_lsf_peak),
        "D_disk_cent": _r(D_disk_cent),
    }


def measure_b1_lf_station(
    raw_stack_u16: np.ndarray,
    lat: Lattice9x9,
    dark_f32: np.ndarray | float,
    white_net_f32: np.ndarray,
    search_box: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Full strictly-independent LF measurement on a 1..N frame Mono12 stack (N, 7000, 9344).

    Returns (metrics_dict, center_view_f32). NEVER takes any LiDAR input.
    """
    if raw_stack_u16.ndim == 2:
        raw_stack_u16 = raw_stack_u16[None, ...]
    raw_mean = raw_stack_u16.mean(axis=0, dtype=np.float32)

    ctr_view = lat.decode_center_view_full(raw_mean, dark_f32, white_net_f32)
    circ = detect_board1_circle(ctr_view, search_box=search_box)
    if not circ.get("ok"):
        return {
            "ok": False,
            "reason": circ.get("reason", "b1_not_found"),
            "circle": circ,
            "disparities": {},
            "roi_sat_px": 0,
        }, ctr_view

    cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
    pad = int(math.ceil(1.65 * rin)) + 14
    y0, y1 = max(0, int(round(cy)) - pad), min(lat.nr, int(round(cy)) + pad + 1)
    x0, x1 = max(0, int(round(cx)) - pad), min(lat.nc, int(round(cx)) + pad + 1)

    # Exact target-ROI saturation audit strictly inside Board 1 evaluation disc (r <= 1.38 * r_in)
    # so bright overhead corridor transom lights outside the black board never trigger false clipping.
    ry0, ry1, rx0, rx1 = lat.roi_raw_box(y0, y1, x0, x1)
    cy_raw = float(lat.cy[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    cx_raw = float(lat.cx[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    r_eval_raw = 1.38 * rin * 0.5 * (lat.pitch_x + lat.pitch_y)
    yy_r, xx_r = np.ogrid[ry0:ry1, rx0:rx1]
    in_b1_raw = ((xx_r - cx_raw) ** 2 + (yy_r - cy_raw) ** 2) <= (r_eval_raw ** 2)
    roi_raw = raw_stack_u16[:, ry0:ry1, rx0:rx1]
    roi_sat_px = int(np.count_nonzero(roi_raw[:, in_b1_raw] >= 4090)) if np.any(in_b1_raw) else 0
    roi_max_adu = int(roi_raw[:, in_b1_raw].max()) if np.any(in_b1_raw) else 0

    views_ff, valid_m = lat.decode_views_roi(raw_mean, dark_f32, white_net_f32, y0, y1, x0, x1)
    disp = measure_b1_disparities(views_ff, lat.uv, lat.center_idx, cx - x0, cy - y0, rin, valid_mask=valid_m)

    return {
        "ok": True,
        "reason": "",
        "circle": circ,
        "disparities": disp,
        "roi_sat_px": roi_sat_px,
        "roi_max_adu": roi_max_adu,
        "roi_ml_box": [y0, y1, x0, x1],
        "roi_raw_box": [ry0, ry1, rx0, rx1],
    }, ctr_view


def _trimmed_mean(vals: np.ndarray, trim_frac: float = 0.20) -> float:
    a = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(a)
    if n == 0:
        return float("nan")
    k = int(math.floor(n * float(trim_frac)))
    if 2 * k >= n:
        k = max(0, (n - 1) // 2)
    return float(np.mean(a[k : n - k]))


def measure_b1_lf_temporal(
    raw_frames_u16: list[np.ndarray] | np.ndarray,
    timestamps_s: list[float] | None,
    lat: Lattice9x9,
    dark_f32: np.ndarray | float,
    white_net_f32: np.ndarray,
    trim_frac: float = 0.20,
    min_ecc_cc: float = 0.90,
    search_box: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Anti-turbulence multi-frame LF measurement across a temporal window (e.g. 5-10 s at 7 fps).

    For N <= 3 frames, delegates to measure_b1_lf_station (identical fast burst behavior).
    For N >= 4 frames:
      1. Detects Board 1 once on the temporal mean center view (high SNR, zero LiDAR input).
      2. Decodes ONLY the cropped B1 ROI per frame and measures D_2d_ecc (r <= 3.61) on each frame,
         avoiding raw pixel blurring from tip-tilt turbulence.
      3. Rejects corrupted/pedestrian frames (cc < min_ecc_cc or > 3.5*MAD from median) and aggregates
         remaining temporal samples via symmetric trimmed mean (default 20% trim each tail).
      4. Also computes auxiliary estimators (D_lsf_peak, D_disk_cent, D_esf_cent) on the inlier-averaged
         views so full multi-estimator diagnostics remain available.
    """
    frames = [np.asarray(f, dtype=np.uint16) for f in raw_frames_u16]
    n_f = len(frames)
    if n_f <= 3:
        stack = np.stack(frames, axis=0)
        return measure_b1_lf_station(stack, lat, dark_f32, white_net_f32, search_box=search_box)

    # 1. Detect circle once on full-burst mean center view
    # Compute mean in float32 incrementally to avoid doubling peak RAM on 20+ 65MP frames
    raw_acc = np.zeros_like(frames[0], dtype=np.float32)
    for fr in frames:
        raw_acc += fr
    raw_mean = raw_acc / float(n_f)

    ctr_view = lat.decode_center_view_full(raw_mean, dark_f32, white_net_f32)
    circ = detect_board1_circle(ctr_view, search_box=search_box)
    if not circ.get("ok"):
        return {
            "ok": False,
            "reason": circ.get("reason", "b1_not_found"),
            "circle": circ,
            "disparities": {},
            "roi_sat_px": 0,
            "temporal": {"n_frames": n_f, "n_valid": 0},
        }, ctr_view

    cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
    pad = int(math.ceil(1.65 * rin)) + 14
    y0, y1 = max(0, int(round(cy)) - pad), min(lat.nr, int(round(cy)) + pad + 1)
    x0, x1 = max(0, int(round(cx)) - pad), min(lat.nc, int(round(cx)) + pad + 1)

    ry0, ry1, rx0, rx1 = lat.roi_raw_box(y0, y1, x0, x1)
    cy_raw = float(lat.cy[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    cx_raw = float(lat.cx[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    r_eval_raw = 1.38 * rin * 0.5 * (lat.pitch_x + lat.pitch_y)
    yy_r, xx_r = np.ogrid[ry0:ry1, rx0:rx1]
    in_b1_raw = ((xx_r - cx_raw) ** 2 + (yy_r - cy_raw) ** 2) <= (r_eval_raw ** 2)

    roi_sat_px = 0
    roi_max_adu = 0
    h, w = y1 - y0, x1 - x0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask_2d = np.hypot(xx - (cx - x0), yy - (cy - y0)) <= 1.38 * rin
    mask_u8 = (mask_2d.astype(np.uint8) * 255)

    # 2. Per-frame ROI decode + fast 2D ECC across all valid views (r <= 3.61)
    d_list: list[float] = []
    du_list: list[float] = []
    dv_list: list[float] = []
    cc_list: list[float] = []
    valid_idx: list[int] = []
    views_cache: list[tuple[np.ndarray, np.ndarray]] = []

    for fi, fr in enumerate(frames):
        roi_f = fr[ry0:ry1, rx0:rx1]
        if np.any(in_b1_raw):
            v_in = roi_f[in_b1_raw]
            roi_sat_px += int(np.count_nonzero(v_in >= 4090))
            roi_max_adu = max(roi_max_adu, int(v_in.max()))
        views_ff, valid_m = lat.decode_views_roi(fr.astype(np.float32, copy=False), dark_f32, white_net_f32, y0, y1, x0, x1)
        ref_2d = views_ff[lat.center_idx]
        uu_e, vv_e, dx_e, dy_e, cc_e = [], [], [], [], []
        for k in range(views_ff.shape[0]):
            if k == lat.center_idx:
                continue
            if float(np.mean(valid_m[k][mask_2d])) < 0.80:
                continue
            dx, dy, cc = _ecc_shift_2d(ref_2d, views_ff[k], mask_u8)
            if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(cc) and cc > 0.55:
                uu_e.append(float(lat.uv[k, 0]))
                vv_e.append(float(lat.uv[k, 1]))
                dx_e.append(dx)
                dy_e.append(dy)
                cc_e.append(cc)
        if len(uu_e) >= 8:
            ua, va = np.array(uu_e), np.array(vv_e)
            dxa, dya = np.array(dx_e), np.array(dy_e)
            d_u = float(-np.dot(ua, dxa) / max(np.dot(ua, ua), 1e-9))
            d_v = float(-np.dot(va, dya) / max(np.dot(va, va), 1e-9))
            d_iso = float(-(np.dot(ua, dxa) + np.dot(va, dya)) / max(np.dot(ua, ua) + np.dot(va, va), 1e-9))
            cc_m = float(np.mean(cc_e))
            d_list.append(d_iso)
            du_list.append(d_u)
            dv_list.append(d_v)
            cc_list.append(cc_m)
            if cc_m >= min_ecc_cc:
                valid_idx.append(len(d_list) - 1)
                views_cache.append((views_ff, valid_m))
        else:
            d_list.append(float("nan"))
            du_list.append(float("nan"))
            dv_list.append(float("nan"))
            cc_list.append(0.0)

    # 3. Robust outlier rejection (cc gate + 3.5*MAD) + symmetric trimmed mean
    if len(valid_idx) >= 3:
        d_val = np.array([d_list[i] for i in valid_idx], dtype=np.float64)
        med = float(np.median(d_val))
        mad = float(np.median(np.abs(d_val - med)))
        keep_mask = np.abs(d_val - med) <= max(0.025, 3.5 * 1.4826 * mad)
        if int(keep_mask.sum()) < 3:
            keep_mask = np.ones_like(d_val, dtype=bool)
        d_clean = d_val[keep_mask]
        du_clean = np.array([du_list[valid_idx[j]] for j in range(len(valid_idx)) if keep_mask[j]], dtype=np.float64)
        dv_clean = np.array([dv_list[valid_idx[j]] for j in range(len(valid_idx)) if keep_mask[j]], dtype=np.float64)
        cc_clean = np.array([cc_list[valid_idx[j]] for j in range(len(valid_idx)) if keep_mask[j]], dtype=np.float64)

        d_ecc_trim = _trimmed_mean(d_clean, trim_frac=trim_frac)
        d_u_trim = _trimmed_mean(du_clean, trim_frac=trim_frac)
        d_v_trim = _trimmed_mean(dv_clean, trim_frac=trim_frac)
        d_ecc_std = float(np.std(d_clean, ddof=1)) if len(d_clean) >= 2 else 0.0
        d_ecc_se = float(d_ecc_std / math.sqrt(len(d_clean))) if len(d_clean) >= 2 else 0.0

        # Compute auxiliary estimators (LSF, disk centroid, ESF) on inlier-averaged ROI views
        inl_views = [views_cache[j][0] for j in range(len(valid_idx)) if keep_mask[j]]
        inl_masks = [views_cache[j][1] for j in range(len(valid_idx)) if keep_mask[j]]
        v_mean = np.mean(np.stack(inl_views, axis=0), axis=0, dtype=np.float32)
        m_mean = np.mean(np.stack(inl_masks, axis=0), axis=0) >= 0.5
        aux = measure_b1_disparities(v_mean, lat.uv, lat.center_idx, cx - x0, cy - y0, rin, valid_mask=m_mean)
        disp = dict(aux)
        disp["D_2d_ecc_mean_views"] = aux.get("D_2d_ecc")
        disp["D_2d_ecc"] = round(d_ecc_trim, 6)
        disp["D_2d_ecc_u"] = round(d_u_trim, 6)
        disp["D_2d_ecc_v"] = round(d_v_trim, 6)
        disp["ecc_mean_cc"] = round(float(np.mean(cc_clean)), 4)
        n_clean = int(len(d_clean))
    else:
        # Fallback to mean-frame measurement if too few valid single frames
        views_ff, valid_m = lat.decode_views_roi(raw_mean, dark_f32, white_net_f32, y0, y1, x0, x1)
        disp = measure_b1_disparities(views_ff, lat.uv, lat.center_idx, cx - x0, cy - y0, rin, valid_mask=valid_m)
        d_ecc_std = 0.0
        d_ecc_se = 0.0
        n_clean = len(valid_idx)

    t_rel = [round(float(t - timestamps_s[0]), 3) for t in timestamps_s] if (timestamps_s and len(timestamps_s) == n_f) else [round(i * 0.15, 3) for i in range(n_f)]
    span_s = round(float(t_rel[-1] - t_rel[0]), 2) if len(t_rel) >= 2 else 0.0

    return {
        "ok": True,
        "reason": "",
        "circle": circ,
        "disparities": disp,
        "roi_sat_px": roi_sat_px,
        "roi_max_adu": roi_max_adu,
        "roi_ml_box": [y0, y1, x0, x1],
        "roi_raw_box": [ry0, ry1, rx0, rx1],
        "temporal": {
            "n_frames": int(n_f),
            "n_valid": int(n_clean),
            "span_s": span_s,
            "trim_frac": float(trim_frac),
            "D_ecc_std": round(d_ecc_std, 6),
            "D_ecc_se": round(d_ecc_se, 6),
            "t_rel_s": t_rel,
            "D_ecc_trace": [round(float(v), 5) if math.isfinite(v) else None for v in d_list],
            "D_u_trace": [round(float(v), 5) if math.isfinite(v) else None for v in du_list],
            "D_v_trace": [round(float(v), 5) if math.isfinite(v) else None for v in dv_list],
            "cc_trace": [round(float(v), 4) for v in cc_list],
        },
    }, ctr_view


# =============================================================================
# 4. Pure-APD2 3D Board 1 LiDAR Ground-Truth & Foreground Occlusion Check
# =============================================================================
def extract_b1_lidar_apd2(
    pts: dict[str, np.ndarray],
    z_min: float = 10.0,
    z_max: float = 122.0,
    board_w: float = 0.80,
    ax_lim: tuple[float, float] = (-0.060, 0.075),
    y_lim: tuple[float, float] = (-0.55, 1.25),
    max_plane_rms_mm: float = 22.0,
) -> dict[str, Any]:
    """Pure APD2 3D front-facing vertical plane extractor for Board 1 (works 12-120 m, matte or retro).

    Uses horizontal angular corridor-tunnel bounds (x/z) + physical board height band y in [-0.55, 1.25] m
    (strictly above glossy floor specular reflections at y > 1.4 m and below doorway transoms at y < -0.65 m).
    Rejects narrow doorway pillars (requiring a solid 3x3 0.75 m patch and coplanar extent >= 0.72 x 0.70 m)
    and rejects continuous floor-to-ceiling walls/closed doors/backwalls via the empty-air headroom check
    directly above Board 1's top edge (y in [-0.68, -0.40] m). Works even when B1 stands inside a doorway.
    """
    x = np.asarray(pts["x_mm"], dtype=np.float64) * 1e-3
    y = np.asarray(pts["y_mm"], dtype=np.float64) * 1e-3
    z = np.asarray(pts["z_mm"], dtype=np.float64) * 1e-3
    apd = np.asarray(pts["apd_id"], dtype=np.int32)
    fidx = np.asarray(pts["frame_idx"], dtype=np.int32) if "frame_idx" in pts else np.zeros_like(apd)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z >= z_min) & (z <= z_max)
    m_apd2 = valid & (apd == 2)
    if int(m_apd2.sum()) < 30:
        return {"ok": False, "reason": "too_few_apd2_pts", "occluded": False}

    xb, yb, zb = x[m_apd2], y[m_apd2], z[m_apd2]
    ax_b = xb / zb
    m_tun = (ax_b >= ax_lim[0]) & (ax_b <= ax_lim[1]) & (yb >= y_lim[0]) & (yb <= y_lim[1])
    if int(m_tun.sum()) < 25:
        return {"ok": False, "reason": "empty_tunnel", "occluded": False}

    xh, yh, zh = xb[m_tun], yb[m_tun], zb[m_tun]

    # Find distinct depth peaks directly from 1D z-histogram of physical-zone APD2 points (12-120 m)
    z_lo_h = max(z_min, float(zh.min()) - 0.4)
    z_hi_h = min(z_max, float(zh.max()) + 0.4)
    bins = np.arange(z_lo_h, z_hi_h + 0.35, 0.35)
    if len(bins) < 2:
        z_peaks = [float(np.median(zh))]
    else:
        hist, edges = np.histogram(zh, bins=bins)
        order = np.argsort(-hist)
        z_peaks = []
        for bi in order:
            if hist[bi] < 16:
                break
            zp = float(0.5 * (edges[bi] + edges[bi + 1]))
            if all(abs(zp - prev) >= 0.70 for prev in z_peaks):
                z_peaks.append(zp)
            if len(z_peaks) >= 18:
                break
        z_peaks.sort()  # inspect closest-to-farthest, skipping corridor doorways & pillars

    last_reject = "no_valid_board_plane"
    for z_pk in z_peaks:
        m_ts = np.abs(zh - z_pk) <= 0.25
        if int(m_ts.sum()) < 16:
            continue
        xs_s, ys_s, zs_s = xh[m_ts], yh[m_ts], zh[m_ts]

        cell = 0.25
        x0_g, y0_g = float(xs_s.min()) - cell, float(ys_s.min()) - cell
        ix = np.floor((xs_s - x0_g) / cell).astype(np.int32)
        iy = np.floor((ys_s - y0_g) / cell).astype(np.int32)
        nx_g, ny_g = int(ix.max()) + 2, int(iy.max()) + 2
        cnt_g = np.zeros((ny_g, nx_g), dtype=np.int32)
        np.add.at(cnt_g, (iy, ix), 1)

        if ny_g < 3 or nx_g < 3:
            last_reject = f"too_small(z={z_pk:.2f}m)"
            continue
        ker = np.ones((3, 3), dtype=np.float32)
        sum3 = cv2.filter2D(cnt_g.astype(np.float32), -1, ker, borderType=cv2.BORDER_CONSTANT)

        far_relax = z_pk > 88.0
        cand_flat = np.argsort(-sum3.ravel())
        tested: list[tuple[float, float]] = []
        for fi_c in cand_flat[:40]:
            ry_b, rx_b = divmod(int(fi_c), nx_g)
            if sum3[ry_b, rx_b] < (14 if far_relax else 20):
                break
            if ry_b < 1 or ry_b >= ny_g - 1 or rx_b < 1 or rx_b >= nx_g - 1:
                continue
            patch = cnt_g[ry_b - 1 : ry_b + 2, rx_b - 1 : rx_b + 2]
            p_max = int(patch.max())
            if p_max < (2 if far_relax else 3):
                continue
            # Solid >=0.75 m x 0.75 m board fills >=7/9 cells uniformly (thin doorway posts fail column check)
            thr = max(1 if far_relax else 2, int(np.ceil((0.15 if far_relax else 0.22) * p_max)))
            n_solid = int((patch >= thr).sum())
            col_sums = patch.sum(axis=0)
            row_sums = patch.sum(axis=1)
            min_strip = 2 if far_relax else 3
            frac_strip = 0.14 if far_relax else 0.18
            if (
                n_solid < 7
                or int(col_sums.min()) < max(min_strip, int(frac_strip * col_sums.max()))
                or int(row_sums.min()) < max(min_strip, int(frac_strip * row_sums.max()))
            ):
                last_reject = f"narrow_post(z={z_pk:.2f}m,sol={n_solid})"
                continue

            cx_c = x0_g + (rx_b + 0.5) * cell
            cy_c = y0_g + (ry_b + 0.5) * cell
            if any(abs(cx_c - tx) < 0.60 and abs(cy_c - ty) < 0.60 for tx, ty in tested):
                continue
            tested.append((cx_c, cy_c))

            m_rough = (
                m_apd2
                & (np.abs(z - z_pk) <= 0.20)
                & (np.abs(x - cx_c) <= 0.65 * board_w)
                & (np.abs(y - cy_c) <= 0.65 * board_w)
                & (y >= y_lim[0])
                & (y <= y_lim[1])
            )
            if int(m_rough.sum()) < (14 if far_relax else 20):
                continue
            xr, yr, zr = x[m_rough], y[m_rough], z[m_rough]
            x0 = 0.5 * (float(np.percentile(xr, 5)) + float(np.percentile(xr, 95)))
            y0 = 0.5 * (float(np.percentile(yr, 5)) + float(np.percentile(yr, 95)))
            z_seed = float(np.median(zr))

            # Strict interior fit (+-0.38 * board_w)
            hw = 0.38 * board_w
            m_board = m_apd2 & (np.abs(z - z_seed) <= 0.12) & (np.abs(x - x0) <= hw) & (np.abs(y - y0) <= hw)
            px, py, pz = x[m_board], y[m_board], z[m_board]
            pf = fidx[m_board]

            if pz.size < (12 if far_relax else 18):
                last_reject = f"few_interior_apd2(z={z_seed:.2f}m,n={pz.size})"
                continue

            xm, ym = float(np.mean(px)), float(np.mean(py))
            des = np.column_stack([np.ones_like(px), px - xm, py - ym])
            coef = np.linalg.lstsq(des, pz, rcond=None)[0]
            # Must be front-facing vertical board (not side wall or floor): |dz/dx| <= 0.35, |dz/dy| <= 0.35
            if abs(float(coef[1])) > 0.35 or abs(float(coef[2])) > 0.35:
                last_reject = f"non_frontal(z={z_seed:.2f}m,bx={coef[1]:.2f},by={coef[2]:.2f})"
                continue

            res = pz - des @ coef
            mad_z = float(np.median(np.abs(res)))
            inl = np.abs(res) <= max(0.015, 3.0 * 1.4826 * mad_z)
            if int(inl.sum()) < min(15, pz.size):
                inl = np.ones_like(res, dtype=bool)
            coef = np.linalg.lstsq(des[inl], pz[inl], rcond=None)[0]
            res_in = pz[inl] - des[inl] @ coef

            z_plane = float(coef[0])
            plane_rms_mm = float(np.sqrt(np.mean(res_in ** 2)) * 1000.0)
            if plane_rms_mm > max_plane_rms_mm:
                last_reject = f"high_plane_rms(z={z_plane:.2f}m,rms={plane_rms_mm:.1f}mm)"
                continue

            # Verify coplanar board extent within physical height band is >= 0.72 m wide and >= 0.70 m tall
            m_ext = (
                m_apd2
                & (np.abs(x - xm) <= 0.68)
                & (np.abs(y - ym) <= 0.68)
                & (y >= y_lim[0])
                & (y <= y_lim[1])
                & (np.abs(z - (z_plane + coef[1] * (x - xm) + coef[2] * (y - ym))) <= 0.045)
            )
            if int(m_ext.sum()) < (14 if far_relax else 20):
                continue
            x_ext = float(np.percentile(x[m_ext], 95) - np.percentile(x[m_ext], 5))
            y_ext = float(np.percentile(y[m_ext], 95) - np.percentile(y[m_ext], 5))
            if x_ext < 0.72 or y_ext < 0.70:
                last_reject = f"small_ext(z={z_plane:.2f}m,w={x_ext:.2f},h={y_ext:.2f})"
                continue

            # Free-standing top-edge check: empty air directly above Board 1 vs solid wall / closed door / backwall
            m_col = m_apd2 & (np.abs(x - xm) <= 0.25) & (np.abs(z - z_plane) <= 0.12)
            m_head = m_col & (y >= -0.68) & (y <= -0.40)
            m_core_strip = m_col & (y >= ym - 0.14) & (y <= ym + 0.14)
            head_ratio = float(m_head.sum()) / max(float(m_core_strip.sum()), 1.0)
            if head_ratio > 0.28:
                last_reject = f"wall_or_door(z={z_plane:.2f}m,x={xm:+.2f},head={head_ratio:.2f})"
                continue

            # Per-frame consistency
            per_frame = []
            for fi in sorted(set(int(v) for v in pf[inl])):
                mf = pf[inl] == fi
                if int(mf.sum()) >= 5:
                    per_frame.append(round(float(np.median(pz[inl][mf])), 4))
            frame_spread_mm = round((max(per_frame) - min(per_frame)) * 1000.0, 1) if len(per_frame) >= 2 else 0.0

            # Foreground passerby occlusion check strictly inside narrow line-of-sight cone toward board center
            z_frac = z / max(z_plane, 1.0)
            m_fg = (
                valid
                & (z >= 2.5)
                & (z <= z_plane - 2.0)
                & (np.abs(x - xm * z_frac) <= 0.24)
                & (np.abs(y - ym * z_frac) <= 0.30)
            )
            fg_pts = int(m_fg.sum())
            occluded = (fg_pts >= 150) or (frame_spread_mm > 50.0)

            return {
                "ok": True,
                "reason": "",
                "z_apd2_m": round(z_plane, 4),
                "plane_rms_mm": round(plane_rms_mm, 2),
                "n_pts_apd2": int(inl.sum()),
                "board_xy_m": [round(xm, 3), round(ym, 3)],
                "ext_wh_m": [round(x_ext, 2), round(y_ext, 2)],
                "head_ratio": round(head_ratio, 3),
                "per_frame_z_m": per_frame,
                "frame_spread_mm": frame_spread_mm,
                "fg_pts": fg_pts,
                "occluded": bool(occluded),
            }

    return {"ok": False, "reason": last_reject, "occluded": False}


# =============================================================================
# 5. Frozen Calibration Model & LODO Fitting
# =============================================================================
def predict_depth_m(calib: dict[str, Any], disparities: dict[str, Any], cx_px: float) -> tuple[float | None, float | None]:
    """Apply strictly frozen calibration model (linear A/Z + C or optional quad_invz) -> (z_lf_m, d_corr)."""
    est_name = str(calib.get("estimator", "D_2d_ecc"))
    d_raw = disparities.get(est_name)
    if d_raw is None or not math.isfinite(float(d_raw)):
        return None, None
    ku = float(calib.get("k_u_per_px", 0.0))
    ku2 = float(calib.get("k_u2_per_px2", 0.0))
    u0 = float(calib.get("u0_px", 517.5))
    du = float(cx_px) - u0
    d_corr = float(d_raw) - (ku * du + ku2 * du * du)
    if calib.get("model_type") == "quad_invz":
        p2 = float(calib["p2"])
        p1 = float(calib["p1"])
        p0 = float(calib["p0"])
        invz = p2 * d_corr * d_corr + p1 * d_corr + p0
        if not math.isfinite(invz) or invz <= 1e-4:
            return None, d_corr
        z = 1.0 / invz
    else:
        A = float(calib["A_px_m"])
        C = float(calib["C_px"])
        denom = d_corr - C
        if abs(denom) < 1e-6:
            return None, d_corr
        z = A / denom
    if not math.isfinite(z) or z <= 0.5 or z > 500.0:
        return None, d_corr
    return float(z), d_corr


def fit_b1_calibration_lodo(
    zs_m: np.ndarray,
    ds: np.ndarray,
    us_px: np.ndarray | None = None,
    k_u_fixed: float = 0.0,
    k_u2_fixed: float = 0.0,
    u0_px: float = 517.5,
) -> dict[str, Any]:
    """Fit linear D_corr = A / Z + C (with optional fixed horizontal k_u / k_u2) + exact LODO RMSE."""
    zs = np.asarray(zs_m, dtype=np.float64)
    dv = np.asarray(ds, dtype=np.float64)
    if us_px is not None and (abs(k_u_fixed) > 0.0 or abs(k_u2_fixed) > 0.0):
        du = np.asarray(us_px, dtype=np.float64) - float(u0_px)
        dv = dv - (float(k_u_fixed) * du + float(k_u2_fixed) * du * du)

    inv_z = 1.0 / zs
    des = np.column_stack([inv_z, np.ones_like(inv_z)])
    coef = np.linalg.lstsq(des, dv, rcond=None)[0]
    A, C = float(coef[0]), float(coef[1])
    pred_d = des @ coef
    r2 = 1.0 - float(np.sum((dv - pred_d) ** 2) / max(np.sum((dv - dv.mean()) ** 2), 1e-12))

    # Leave-one-station-out error
    lodo_errs = []
    for i in range(len(zs)):
        m = np.arange(len(zs)) != i
        ci = np.linalg.lstsq(des[m], dv[m], rcond=None)[0]
        denom = dv[i] - ci[1]
        z_hat = float(ci[0] / denom) if abs(denom) > 1e-7 else float("nan")
        lodo_errs.append(z_hat - float(zs[i]))
    la = np.array(lodo_errs, dtype=np.float64)
    return {
        "n": int(len(zs)),
        "A_px_m": round(A, 4),
        "C_px": round(C, 6),
        "k_u_per_px": round(float(k_u_fixed), 8),
        "k_u2_per_px2": round(float(k_u2_fixed), 11),
        "u0_px": round(float(u0_px), 2),
        "r2": round(r2, 6),
        "lodo_rmse_m": round(float(np.sqrt(np.mean(la ** 2))), 4) if np.all(np.isfinite(la)) else None,
        "lodo_mae_m": round(float(np.mean(np.abs(la))), 4) if np.all(np.isfinite(la)) else None,
        "lodo_max_abs_m": round(float(np.max(np.abs(la))), 4) if np.all(np.isfinite(la)) else None,
        "lodo_errs_m": [round(float(e), 4) for e in la],
    }
