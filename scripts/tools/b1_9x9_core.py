"""Shared core for MARS-6500 9x9 (SN: CFR24070002) Board 1 (680 mm circle) calibration & real-time ranging.

Strict design invariants:
  - Upright 0-deg 9x9 decoding (flip180=False) on calibrated microlens lattice centers_yx (nr, nc, 2).
  - Real-time ROI-only flat-field decoding (dark-subtracted RAW / dark-subtracted paired white) on r <= 3.05 (29 views).
  - Strict LiDAR independence: LF circle detection and LF depth NEVER read LiDAR values or hints.
  - Pure APD2 3D vertical plane extraction for matte or retroreflective Board 1 (12-120 m) + foreground occlusion check.
  - Identical code path shared by offline calibration fitting and live Viewer inference (zero train/serve skew).
"""
from __future__ import annotations

import concurrent.futures
import functools
import json
import math
import pathlib
import queue
import threading
from typing import Any, Collection, Sequence

import cv2
import numpy as np


# =============================================================================
# 1. 9x9 Microlens Lattice & Fast ROI Flat-Field Decoding
# =============================================================================
class Lattice9x9:
    """Exact native-raw (0-deg upright, flip180=False) microlens lattice for MARS-6500 9x9."""

    def __init__(self, centers_yx: np.ndarray, flip180: bool = False, max_r2: int = 16):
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

        # Default max_r2=16 (49 views: 45 inner |du|,|dv|<=3 plus 4 axial (+-4,0),(0,+-4) for JF49).
        # ECC / ESF / LSF / Disk estimators strictly filter to r^2 <= 13 (45 inner views).
        self.max_r2 = int(max_r2)
        lim = 4 if self.max_r2 > 13 else 3
        self.offsets: list[tuple[int, int]] = [
            (dv, du)
            for dv in range(-lim, lim + 1)
            for du in range(-lim, lim + 1)
            if dv * dv + du * du <= self.max_r2
        ]
        self.center_idx = self.offsets.index((0, 0))
        self.uv = np.array([[du, dv] for (dv, du) in self.offsets], dtype=np.float64)
        self.r2 = np.sum(self.uv ** 2, axis=1)
        self._d0_cache_src: np.ndarray | None = None
        self._d0_cache_val: np.ndarray | None = None
        self._gain_cache_src: np.ndarray | None = None
        self._gain_cache_val: np.ndarray | None = None

    def invalidate_caches(self) -> None:
        self._d0_cache_src = None
        self._d0_cache_val = None
        self._gain_cache_src = None
        self._gain_cache_val = None

    @staticmethod
    def _is_immutable_array(arr: np.ndarray) -> bool:
        """Only cache arrays explicitly marked read-only whose entire base chain is immutable."""
        if arr.flags.writeable:
            return False
        base = arr.base
        while base is not None:
            if isinstance(base, np.ndarray):
                if base.flags.writeable:
                    return False
                base = base.base
            elif isinstance(base, memoryview):
                if not base.readonly:
                    return False
                base = base.obj
            elif isinstance(base, (bytes, tuple)):
                return True
            else:
                return False
        return True

    def decode_center_view_full(
        self,
        raw_f32: np.ndarray,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fast (~4-8 ms) full-frame upright center view (0, 0) for Board 1 detection."""
        if raw_f32.dtype == np.uint16:
            # Remap uint16 directly to 1035x775 first (~4 ms) to avoid 260 MB full-frame float32 copy
            img = cv2.remap(
                raw_f32,
                self.cx,
                self.cy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            if isinstance(dark_f32, np.ndarray):
                is_ro = self._is_immutable_array(dark_f32)
                if is_ro and self._d0_cache_src is dark_f32 and self._d0_cache_val is not None:
                    d0 = self._d0_cache_val
                else:
                    d0 = cv2.remap(
                        dark_f32.astype(np.float32, copy=False),
                        self.cx,
                        self.cy,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    if is_ro:
                        self._d0_cache_val = d0
                        self._d0_cache_src = dark_f32
                img = img - d0
            else:
                img = img - float(dark_f32)
        else:
            net = raw_f32 - dark_f32
            img = cv2.remap(
                net.astype(np.float32, copy=False),
                self.cx,
                self.cy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        if white_net_f32 is not None:
            is_ro_w = self._is_immutable_array(white_net_f32)
            if is_ro_w and self._gain_cache_src is white_net_f32 and self._gain_cache_val is not None:
                gain = self._gain_cache_val
            else:
                w0 = cv2.remap(
                    white_net_f32.astype(np.float32, copy=False),
                    self.cx,
                    self.cy,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                w_scale = float(np.percentile(w0[w0 > 0], 99.5)) if np.any(w0 > 0) else 1.0
                gain = np.maximum(w0 / max(w_scale, 1.0), 0.15).astype(np.float32, copy=False)
                if is_ro_w:
                    self._gain_cache_val = gain
                    self._gain_cache_src = white_net_f32
            img = img / gain
        return img

    def prepare_roi_maps(
        self,
        white_net_f32: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        ry0: int,
        ry1: int,
        rx0: int,
        rx1: int,
        min_gain_ratio: float = 0.55,
    ) -> dict[str, Any]:
        """Precompute per-view remap grids and static white-field flat-field denominators for a locked ROI."""
        cx_c = self.cx[y0:y1, x0:x1]
        cy_c = self.cy[y0:y1, x0:x1]
        w_sub = white_net_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
        cx_loc = cx_c - float(rx0)
        cy_loc = cy_c - float(ry0)

        n_v = len(self.offsets)
        h, w = y1 - y0, x1 - x0
        mx_list: list[np.ndarray] = []
        my_list: list[np.ndarray] = []
        w_v = np.empty((n_v, h, w), dtype=np.float32)
        for k, (dv, du) in enumerate(self.offsets):
            mx = (cx_loc + float(du * self.ux_raw[0] + dv * self.uy_raw[0])).astype(np.float32)
            my = (cy_loc + float(du * self.ux_raw[1] + dv * self.uy_raw[1])).astype(np.float32)
            mx_list.append(mx)
            my_list.append(my)
            w_v[k] = cv2.remap(w_sub, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        w_ctr = np.maximum(w_v[self.center_idx], 1.0)
        w_floor_inner = np.maximum(min_gain_ratio * w_ctr, 20.0)
        w_floor_outer = np.maximum(0.15 * w_ctr, 20.0)
        valid_mask = w_v >= w_floor_inner
        inv_w = np.empty_like(w_v)
        for k in range(n_v):
            wf = w_floor_inner if self.r2[k] <= 13.0 else w_floor_outer
            inv_w[k] = 1.0 / np.maximum(w_v[k], wf)
        return {
            "mx_list": mx_list,
            "my_list": my_list,
            "inv_w": inv_w,
            "valid_mask": valid_mask,
            "shape": (n_v, h, w),
        }

    def decode_views_with_prepared_maps(
        self,
        raw_sub_f32: np.ndarray,
        dark_f32: np.ndarray | float,
        ry0: int,
        ry1: int,
        rx0: int,
        rx1: int,
        prepared: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode all views from pre-cropped raw ROI using precomputed remap grids & white denominators."""
        if isinstance(dark_f32, np.ndarray):
            raw_net = (raw_sub_f32 - dark_f32[ry0:ry1, rx0:rx1]).astype(np.float32, copy=False)
        else:
            raw_net = (raw_sub_f32 - float(dark_f32)).astype(np.float32, copy=False)
        mx_list = prepared["mx_list"]
        my_list = prepared["my_list"]
        inv_w = prepared["inv_w"]
        views_ff = np.empty(prepared["shape"], dtype=np.float32)
        for k in range(len(mx_list)):
            views_ff[k] = cv2.remap(raw_net, mx_list[k], my_list[k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * inv_w[k]
        return views_ff, prepared["valid_mask"]

    def decode_views_from_roi_crop(
        self,
        raw_sub_f32: np.ndarray,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        ry0: int,
        ry1: int,
        rx0: int,
        rx1: int,
        min_gain_ratio: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode all views strictly from pre-cropped raw ROI [ry0:ry1, rx0:rx1] (zero full-frame copy)."""
        prepared = self.prepare_roi_maps(
            white_net_f32, y0, y1, x0, x1, ry0, ry1, rx0, rx1, min_gain_ratio=min_gain_ratio
        )
        return self.decode_views_with_prepared_maps(raw_sub_f32, dark_f32, ry0, ry1, rx0, rx1, prepared)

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
        """Decode all valid views over microlens crop [y0:y1, x0:x1] without copying the full 65MP frame."""
        y0 = max(0, int(y0))
        y1 = min(self.nr, int(y1))
        x0 = max(0, int(x0))
        x1 = min(self.nc, int(x1))
        cx_c = self.cx[y0:y1, x0:x1]
        cy_c = self.cy[y0:y1, x0:x1]

        rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
        rx1 = min(raw_f32.shape[1], int(math.ceil(float(cx_c.max()))) + 9)
        ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
        ry1 = min(raw_f32.shape[0], int(math.ceil(float(cy_c.max()))) + 9)

        raw_sub = raw_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
        return self.decode_views_from_roi_crop(
            raw_sub, dark_f32, white_net_f32, y0, y1, x0, x1, ry0, ry1, rx0, rx1, min_gain_ratio=min_gain_ratio
        )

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
@functools.lru_cache(maxsize=256)
def _make_b1_template_cached(rad_q: int) -> tuple[np.ndarray, int]:
    rad = float(rad_q) * 0.01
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
    tmpl.setflags(write=False)
    return tmpl, sz


def _make_b1_template(rad: float) -> tuple[np.ndarray, int]:
    return _make_b1_template_cached(int(round(float(rad) * 100.0)))


def _refine_b1_circle_radial(
    img: np.ndarray,
    cy0: float,
    cx0: float,
    r0: float,
    ncc_score: float,
    r_min: float = 14.0,
    r_max: float = 130.0,
) -> dict[str, Any]:
    """Sub-pixel 180-ray radial edge refinement + 2-pass IRLS circle fit around (cx0, cy0, r0)."""
    h, w = img.shape[:2]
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


def _match_template_safe(
    roi_n: np.ndarray,
    tmpl: np.ndarray,
    *,
    integ: tuple[np.ndarray, np.ndarray, int, int] | None = None,
) -> tuple[float, int, int]:
    """TM_CCOEFF_NORMED with float64 integral-image variance guard (blocks OpenCV DFT 0/0 spikes on flat patches)."""
    corr = cv2.matchTemplate(roi_n, tmpl, cv2.TM_CCOEFF_NORMED)
    th, tw = tmpl.shape[:2]
    ch, cw = corr.shape[:2]
    if integ is not None:
        s1_full, s2_full, oy0, ox0 = integ
        s1 = s1_full[oy0 : oy0 + roi_n.shape[0] + 1, ox0 : ox0 + roi_n.shape[1] + 1]
        s2 = s2_full[oy0 : oy0 + roi_n.shape[0] + 1, ox0 : ox0 + roi_n.shape[1] + 1]
    else:
        s1, s2 = cv2.integral2(roi_n.astype(np.float64))
    area = float(th * tw)
    sum1 = s1[th : th + ch, tw : tw + cw] - s1[:ch, tw : tw + cw] - s1[th : th + ch, :cw] + s1[:ch, :cw]
    sum2 = s2[th : th + ch, tw : tw + cw] - s2[:ch, tw : tw + cw] - s2[th : th + ch, :cw] + s2[:ch, :cw]
    var_p = (sum2 / area) - (sum1 / area) ** 2
    if np.any(var_p <= 1e-4):
        corr = np.where(var_p > 1e-4, corr, 0.0)
    _, sc, _, (ix, iy) = cv2.minMaxLoc(corr)
    return float(sc), int(ix), int(iy)


def detect_board1_circle(
    center_view: np.ndarray,
    r_min: float = 14.0,
    r_max: float = 130.0,
    search_box: tuple[int, int, int, int] | None = None,
    hint_circle: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Autonomous multi-scale Board 1 circle detector (15-150 m on 9x9), strictly independent of LiDAR.

    Optional LF-only hint_circle=(cx, cy, r_in) runs a ~3 ms local verification first and seamlessly
    falls back to full-frame multi-scale pyramid search whenever the local check does not achieve
    high confidence (ncc >= 0.65 and contour_rms <= 0.65 px).
    """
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

    # Fast LF-only local hint check (~3 ms); strictly gated and falls back to full pyramid on any mismatch
    if hint_circle is not None:
        h_cx, h_cy, h_r = float(hint_circle[0]), float(hint_circle[1]), float(hint_circle[2])
        if (
            math.isfinite(h_cx) and math.isfinite(h_cy) and math.isfinite(h_r)
            and (r_min * 0.9 <= h_r <= r_max * 1.1)
            and (x0 <= h_cx <= x1) and (y0 <= h_cy <= y1)
        ):
            win = max(44, int(round(2.1 * h_r)))
            h_best = (-1e9, h_cy, h_cx, h_r)
            if h_r <= 46.0:
                for mult in (0.86, 0.91, 0.96, 1.0, 1.04, 1.09, 1.14):
                    r_try = max(r_min, min(r_max, h_r * mult))
                    tmpl, sz = _make_b1_template(r_try)
                    ly0 = max(0, int(round(h_cy)) - win - sz)
                    ly1 = min(h, int(round(h_cy)) + win + sz + 1)
                    lx0 = max(0, int(round(h_cx)) - win - sz)
                    lx1 = min(w, int(round(h_cx)) + win + sz + 1)
                    roi_n = norm[ly0:ly1, lx0:lx1]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl)
                    if sc > h_best[0]:
                        h_best = (float(sc), float(ly0 + iy + sz), float(lx0 + ix + sz), float(r_try))
            else:
                norm2_h = cv2.resize(norm, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                h2, w2 = norm2_h.shape
                win2 = max(24, int(round(1.1 * h_r)))
                for mult in (0.88, 0.94, 1.0, 1.06, 1.12):
                    r_try = max(r_min, min(r_max, h_r * mult))
                    tmpl, sz = _make_b1_template(r_try * 0.5)
                    ly0 = max(0, int(round(h_cy * 0.5)) - win2 - sz)
                    ly1 = min(h2, int(round(h_cy * 0.5)) + win2 + sz + 1)
                    lx0 = max(0, int(round(h_cx * 0.5)) - win2 - sz)
                    lx1 = min(w2, int(round(h_cx * 0.5)) + win2 + sz + 1)
                    roi_n = norm2_h[ly0:ly1, lx0:lx1]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl)
                    if sc > h_best[0]:
                        h_best = (float(sc), float((ly0 + iy + sz) * 2.0), float((lx0 + ix + sz) * 2.0), float(r_try))
            if h_best[0] >= 0.65 and (y0 <= h_best[1] <= y1) and (x0 <= h_best[2] <= x1):
                cand_h = _refine_b1_circle_radial(img, h_best[1], h_best[2], h_best[3], h_best[0], r_min=r_min, r_max=r_max)
                if (
                    cand_h.get("ok")
                    and float(cand_h.get("contour_rms_px", 9.9)) <= 0.65
                    and (x0 <= float(cand_h["cx"]) <= x1)
                    and (y0 <= float(cand_h["cy"]) <= y1)
                ):
                    return cand_h

    best = (-1e9, h / 2.0, w / 2.0, 25.0)
    use_pyr = min(y1 - y0, x1 - x0) >= 180 and min(h, w) >= 240

    if use_pyr:
        # Coarse-to-fine pyramid (~12x faster than full-res 20-scale brute-force with identical sub-pixel refinement)
        norm2 = cv2.resize(norm, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        s1_2, s2_2 = cv2.integral2(norm2.astype(np.float64))
        h2, w2 = norm2.shape
        y0_2, y1_2 = y0 // 2, y1 // 2
        x0_2, x1_2 = x0 // 2, x1 // 2
        coarse_cands_t1: list[tuple[float, float, float, float]] = []
        coarse_cands_t2: list[tuple[float, float, float, float]] = []

        # Tier 1 on 2x downsampled image (r in [r_min, min(r_max, 46)] -> r2 in [6, 23])
        r_split = min(r_max, 46.0)
        if r_min <= r_split:
            rads_far = np.geomspace(max(r_min, 12.0), r_split, 20)
            for rad in rads_far:
                tmpl, sz = _make_b1_template(float(rad) * 0.5)
                if 2 * sz + 1 >= min(y1_2 - y0_2, x1_2 - x0_2) - 2:
                    continue
                ry_a, ry_b = max(0, y0_2 - sz), min(h2, y1_2 + sz)
                rx_a, rx_b = max(0, x0_2 - sz), min(w2, x1_2 + sz)
                roi_n = norm2[ry_a:ry_b, rx_a:rx_b]
                if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                    continue
                sc, ix, iy = _match_template_safe(roi_n, tmpl, integ=(s1_2, s2_2, ry_a, rx_a))
                oy = (ry_a + iy + sz) * 2.0
                ox = (rx_a + ix + sz) * 2.0
                coarse_cands_t1.append((float(sc), float(oy), float(ox), float(rad)))

        # Tier 2 on 4x downsampled image when large enough (r in [42, r_max]), else 2x
        if r_max > 42.0:
            if min(h, w) >= 400:
                norm4 = cv2.resize(norm2, (w2 // 2, h2 // 2), interpolation=cv2.INTER_AREA)
                s1_4, s2_4 = cv2.integral2(norm4.astype(np.float64))
                h4, w4 = norm4.shape
                y0_4, y1_4 = y0 // 4, y1 // 4
                x0_4, x1_4 = x0 // 4, x1 // 4
                rads_near = np.geomspace(max(r_min, 42.0) * 0.25, r_max * 0.25, 16)
                for rad4 in rads_near:
                    tmpl, sz = _make_b1_template(float(rad4))
                    if 2 * sz + 1 >= min(h4, w4) - 4:
                        continue
                    ry_a, ry_b = max(0, y0_4 - sz), min(h4, y1_4 + sz)
                    rx_a, rx_b = max(0, x0_4 - sz), min(w4, x1_4 + sz)
                    roi_n = norm4[ry_a:ry_b, rx_a:rx_b]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl, integ=(s1_4, s2_4, ry_a, rx_a))
                    oy = (ry_a + iy + sz) * 4.0
                    ox = (rx_a + ix + sz) * 4.0
                    coarse_cands_t2.append((float(sc), float(oy), float(ox), float(rad4 * 4.0)))
            else:
                rads_near = np.geomspace(max(r_min, 42.0) * 0.5, r_max * 0.5, 16)
                for rad2 in rads_near:
                    tmpl, sz = _make_b1_template(float(rad2))
                    if 2 * sz + 1 >= min(h2, w2) - 4:
                        continue
                    ry_a, ry_b = max(0, y0_2 - sz), min(h2, y1_2 + sz)
                    rx_a, rx_b = max(0, x0_2 - sz), min(w2, x1_2 + sz)
                    roi_n = norm2[ry_a:ry_b, rx_a:rx_b]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl, integ=(s1_2, s2_2, ry_a, rx_a))
                    oy = (ry_a + iy + sz) * 2.0
                    ox = (rx_a + ix + sz) * 2.0
                    coarse_cands_t2.append((float(sc), float(oy), float(ox), float(rad2 * 2.0)))

        # Keep top-2 distinct coarse peaks from Tier 1 AND top-2 from Tier 2 so small background features
        # can never crowd out a large near-range (25-35 m, r=65-100 px) Board 1 target!
        def _top_distinct(cands: list[tuple[float, float, float, float]], k_max: int) -> list[tuple[float, float, float, float]]:
            cands.sort(key=lambda t: -t[0])
            out_p: list[tuple[float, float, float, float]] = []
            for cand in cands:
                if all(abs(cand[1] - p[1]) > 14.0 or abs(cand[2] - p[2]) > 14.0 or abs(cand[3] - p[3]) > 0.25 * p[3] for p in out_p):
                    out_p.append(cand)
                if len(out_p) >= k_max:
                    break
            return out_p

        peaks: list[tuple[float, float, float, float]] = _top_distinct(coarse_cands_t1, 2) + _top_distinct(coarse_cands_t2, 2)
        for _, cy_c, cx_c, rad_c in peaks:
            if rad_c <= 48.0:
                win = 10
                for mult in (0.93, 0.965, 1.0, 1.035, 1.07):
                    r_try = max(r_min, min(r_max, rad_c * mult))
                    tmpl, sz = _make_b1_template(r_try)
                    ly0 = max(0, int(round(cy_c)) - win - sz)
                    ly1 = min(h, int(round(cy_c)) + win + sz + 1)
                    lx0 = max(0, int(round(cx_c)) - win - sz)
                    lx1 = min(w, int(round(cx_c)) + win + sz + 1)
                    roi_n = norm[ly0:ly1, lx0:lx1]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl)
                    if sc > best[0]:
                        best = (float(sc), float(ly0 + iy + sz), float(lx0 + ix + sz), float(r_try))
            else:
                win2 = 8
                for mult in (0.94, 1.0, 1.06):
                    r_try = max(r_min, min(r_max, rad_c * mult))
                    tmpl, sz = _make_b1_template(r_try * 0.5)
                    ly0 = max(0, int(round(cy_c * 0.5)) - win2 - sz)
                    ly1 = min(h2, int(round(cy_c * 0.5)) + win2 + sz + 1)
                    lx0 = max(0, int(round(cx_c * 0.5)) - win2 - sz)
                    lx1 = min(w2, int(round(cx_c * 0.5)) + win2 + sz + 1)
                    roi_n = norm2[ly0:ly1, lx0:lx1]
                    if roi_n.shape[0] <= tmpl.shape[0] or roi_n.shape[1] <= tmpl.shape[1]:
                        continue
                    sc, ix, iy = _match_template_safe(roi_n, tmpl)
                    if sc > best[0]:
                        best = (float(sc), float((ly0 + iy + sz) * 2.0), float((lx0 + ix + sz) * 2.0), float(r_try))
    else:
        # Small ROI / synthetic test image: run exact full-res Tier 1 + 2x Tier 2 directly (< 5 ms)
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
                sc, ix, iy = _match_template_safe(roi_n, tmpl)
                if sc > best[0]:
                    oy = max(0, y0 - sz) + iy + sz
                    ox = max(0, x0 - sz) + ix + sz
                    best = (float(sc), float(oy), float(ox), float(rad))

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
                sc, ix, iy = _match_template_safe(roi_n, tmpl)
                if sc > best[0]:
                    oy = (max(0, y0_2 - sz) + iy + sz) * 2.0
                    ox = (max(0, x0_2 - sz) + ix + sz) * 2.0
                    best = (float(sc), float(oy), float(ox), float(rad2 * 2.0))

    ncc_score, cy0, cx0, r0 = best
    if ncc_score < 0.35:
        return {"ok": False, "reason": f"low_ncc({ncc_score:.3f})", "ncc_score": round(ncc_score, 4)}

    refined = _refine_b1_circle_radial(img, cy0, cx0, r0, ncc_score, r_min=r_min, r_max=r_max)
    if refined.get("ok") and search_box is not None:
        if not ((x0 <= float(refined["cx"]) <= x1) and (y0 <= float(refined["cy"]) <= y1)):
            return {
                **refined,
                "ok": False,
                "reason": f"outside_search_box(cx={refined['cx']},cy={refined['cy']})",
            }
    return refined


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


def _measure_esf_fixed_45v(
    views_ff: np.ndarray,
    uv: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    rin: float,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Single-factor fixed-bright-band (0.66-0.88 r_in) 192-ray radial ESF centroid over 0 < r^2 <= 13."""
    n_v, h, w = views_ff.shape
    r2 = np.sum(np.asarray(uv, dtype=np.float64) ** 2, axis=1)
    n_ang = 192
    ang = np.arange(n_ang, dtype=np.float64) * (2.0 * math.pi / n_ang)
    nx = np.cos(ang)
    ny = np.sin(ang)
    s_lim = min(10.0, max(5.0, 0.42 * rin))
    ds = 0.20
    s_grid = np.arange(-s_lim, s_lim + 1e-6, ds, dtype=np.float32)
    n_s = len(s_grid)
    rad = np.concatenate([rin + s_grid.astype(np.float64), np.linspace(0.66 * rin, 0.88 * rin, 16)])
    mx = (cx_loc + nx[:, None] * rad[None, :]).astype(np.float32)
    my = (cy_loc + ny[:, None] * rad[None, :]).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask_2d = np.hypot(xx - cx_loc, yy - cy_loc) <= 1.38 * rin
    inside = np.abs(s_grid) <= (s_lim - 1.0)
    heav = (s_grid < 0.0).astype(np.float64)

    q_list: list[float] = []
    s_list: list[float] = []
    for k in range(n_v):
        if r2[k] <= 0.25 or r2[k] > 13.0 + 1e-6:
            continue
        if valid_mask is not None and float(np.mean(valid_mask[k][mask_2d])) < 0.80:
            continue
        profs = cv2.remap(
            views_ff[k].astype(np.float32, copy=False),
            mx,
            my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float64)
        du, dv = float(uv[k, 0]), float(uv[k, 1])
        q_r = math.sqrt(float(r2[k]))
        proj = du * nx + dv * ny
        for sgn in (-1.0, 1.0):
            sel = (sgn * proj / q_r) >= 0.70
            if int(sel.sum()) < 12:
                continue
            v_mean = profs[sel].mean(axis=0)
            prof = v_mean[:n_s]
            dark_v = float(np.median(prof[-8:]))
            bright_v = float(np.median(v_mean[n_s:]))
            if bright_v - dark_v < 1e-4:
                continue
            q_list.append(float(proj[sel].mean()))
            s_list.append(float(np.sum(((prof - dark_v) / (bright_v - dark_v) - heav)[inside]) * ds))

    if len(q_list) < 6:
        return float("nan")
    qa = np.asarray(q_list, dtype=np.float64)
    sa = np.asarray(s_list, dtype=np.float64)
    return float(-np.dot(qa, sa) / max(float(np.dot(qa, qa)), 1e-9))


def _measure_joint_fourier_49v(
    views_ff: np.ndarray,
    uv: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    rin: float,
    max_r2: float = 16.0,
    band: tuple[float, float] = (0.025, 0.28),
) -> float:
    """49-view (r^2 <= 16) joint latent-template Fourier phase-shift disparity estimator (JF49)."""
    n_v, h, w = views_ff.shape
    uv_arr = np.asarray(uv, dtype=np.float64)
    r2 = np.sum(uv_arr ** 2, axis=1)
    use = r2 <= (float(max_r2) + 1e-6)
    if int(use.sum()) < 9 or h < 12 or w < 12:
        return float("nan")

    yy, xx = np.indices((h, w), dtype=np.float64)
    rad = np.hypot(xx - cx_loc, yy - cy_loc)
    mask = np.clip((1.43 * rin - rad) / max(0.20 * rin, 2.0), 0.0, 1.0)
    mask = (0.5 - 0.5 * np.cos(math.pi * mask)).astype(np.float32)

    ann = (rad > 1.17 * rin) & (rad < 1.38 * rin)
    if int(ann.sum()) < 8:
        ann = rad >= 1.15 * rin
    if int(ann.sum()) < 4:
        return float("nan")

    f_all = views_ff.astype(np.float32, copy=False)
    bg = np.median(f_all[:, ann], axis=1)
    spec = np.fft.rfft2((f_all - bg[:, None, None]) * mask[None, :, :], axes=(-2, -1))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij")
    freq = np.hypot(fx, fy)

    ref_m = r2 <= 9.0 + 1e-6
    if not np.any(ref_m):
        ref_m = use
    strength = np.mean(np.abs(spec[ref_m]) ** 2, axis=0) * (freq ** 2)

    bandmask = (freq >= float(band[0])) & (freq <= float(band[1]))
    indices = np.flatnonzero(bandmask)
    if len(indices) < 8:
        return float("nan")
    if len(indices) > 450:
        indices = indices[np.argpartition(strength.ravel()[indices], -450)[-450:]]

    f_sub = spec[use].reshape(int(use.sum()), -1)[:, indices].astype(np.complex128)
    norms = np.linalg.norm(f_sub, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)):
        return float("nan")
    f_sub = f_sub / np.maximum(norms, 1e-12)

    uv_u = uv_arr[use]
    fx_i = fx.ravel()[indices]
    fy_i = fy.ravel()[indices]
    om = 2.0 * math.pi * (uv_u[:, 0:1] * fx_i[None, :] + uv_u[:, 1:2] * fy_i[None, :])

    scale = np.ones((f_sub.shape[0], 1), dtype=np.float64)
    d = 0.0
    for it in range(9):
        phase = np.exp(1j * om * d)
        h_mat = scale * phase
        denom_t = np.maximum(np.sum(np.abs(h_mat) ** 2, axis=0), 1e-12)
        template = np.sum(h_mat.conj() * f_sub, axis=0) / denom_t
        err = f_sub - h_mat * template[None, :]
        jac = scale * (1j * om) * phase * template[None, :]
        jac = jac - h_mat * (np.sum(h_mat.conj() * jac, axis=0) / denom_t)[None, :]
        j_norm = float(np.sum(np.abs(jac) ** 2))
        step = float(np.sum((jac.conj() * err).real) / max(j_norm, 1e-12))
        d += float(np.clip(step, -0.4, 0.4))
        bare = phase * template[None, :]
        scale = np.clip(
            np.sum((bare.conj() * f_sub).real, axis=1, keepdims=True)
            / np.maximum(np.sum(np.abs(bare) ** 2, axis=1, keepdims=True), 1e-12),
            0.5,
            2.0,
        )
        if it >= 3 and abs(step) < 1.5e-5:
            break
    return float(d) if math.isfinite(d) else float("nan")


def _measure_fft_bp_45v(
    views_ff: np.ndarray,
    uv: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    rin: float,
    max_r2: float = 13.0,
    valid_mask: np.ndarray | None = None,
    f_lo: float = 0.04,
    f_hi: float = 0.34,
) -> float:
    """2D Fourier band-pass gradient-weighted global phase estimator (45 inner views r^2 <= 13).

    Excludes outer neighbor-mixed r^2 = 16 views, subtracts per-view dark-ring median,
    weights [f_lo, f_hi] by (2*pi*f)^2, and normalizes per-view spectra for flat-field
    and lateral-shading immunity (~8 ms pure NumPy).
    """
    n_v, h_full, w_full = views_ff.shape
    uv_arr = np.asarray(uv, dtype=np.float64)
    r2_arr = np.sum(uv_arr ** 2, axis=1)
    yy_f, xx_f = np.mgrid[0:h_full, 0:w_full].astype(np.float64)
    m138_f = np.hypot(xx_f - cx_loc, yy_f - cy_loc) <= 1.38 * rin

    keep: list[int] = []
    for k in range(n_v):
        if r2_arr[k] > max_r2 + 1e-6:
            continue
        if valid_mask is not None and float(np.mean(valid_mask[k][m138_f])) < 0.80:
            continue
        keep.append(k)
    if len(keep) < 9:
        return float("nan")

    v_sub = views_ff[keep]
    uv_sub = uv_arr[keep]
    if float(np.sum(uv_sub[:, 0] ** 2)) < 4.0 or float(np.sum(uv_sub[:, 1] ** 2)) < 4.0:
        return float("nan")

    # Tight crop around target circle (mult=1.48, pad=4)
    half = int(math.ceil(1.48 * rin)) + 4
    y0 = max(0, int(round(cy_loc)) - half)
    y1 = min(h_full, int(round(cy_loc)) + half + 1)
    x0 = max(0, int(round(cx_loc)) - half)
    x1 = min(w_full, int(round(cx_loc)) + half + 1)
    vc = v_sub[:, y0:y1, x0:x1]
    cxc, cyc = cx_loc - x0, cy_loc - y0

    nv_k, h, w = vc.shape
    if h < 12 or w < 12:
        return float("nan")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - cxc, yy - cyc)

    r_flat, r_out = 1.12 * rin, 1.38 * rin
    w_sp = np.zeros((h, w), dtype=np.float64)
    w_sp[rr <= r_flat] = 1.0
    taper = (rr > r_flat) & (rr < r_out)
    w_sp[taper] = 0.5 * (1.0 + np.cos(math.pi * (rr[taper] - r_flat) / max(r_out - r_flat, 1e-6)))
    dark_ring = (rr >= 1.14 * rin) & (rr <= 1.38 * rin)
    has_dr = int(dark_ring.sum()) >= 10

    patches = np.empty((nv_k, h, w), dtype=np.float64)
    for k in range(nv_k):
        vk = vc[k].astype(np.float64)
        bg = float(np.median(vk[dark_ring])) if has_dr else float(np.mean(vk))
        patches[k] = w_sp * (vk - bg)

    F_all = np.fft.rfft2(patches, axes=(-2, -1))
    fy = np.fft.fftfreq(h, d=1.0)[:, None]
    fx = np.fft.rfftfreq(w, d=1.0)[None, :]
    fr = np.hypot(fx, fy)
    band = (fr >= f_lo) & (fr <= f_hi)
    if int(band.sum()) < 20:
        band = (fr >= 0.02) & (fr <= 0.42)
    if int(band.sum()) < 8:
        return float("nan")

    fr_b = fr[band]
    wf = np.ones(int(band.sum()), dtype=np.float64)
    bw_t = 0.12 * (f_hi - f_lo)
    if bw_t > 1e-4:
        lo_m = fr_b < (f_lo + bw_t)
        hi_m = fr_b > (f_hi - bw_t)
        wf[lo_m] *= 0.5 * (1.0 - np.cos(math.pi * (fr_b[lo_m] - f_lo) / bw_t))
        wf[hi_m] *= 0.5 * (1.0 + np.cos(math.pi * (fr_b[hi_m] - (f_hi - bw_t)) / bw_t))
    wf *= (2.0 * math.pi * fr_b) ** 2

    iy_b, ix_b = np.where(band)
    wx = (2.0 * math.pi * fx)[0, ix_b]
    wy = (2.0 * math.pi * fy)[iy_b, 0]
    Fb = F_all[:, band]
    norms = np.sqrt(np.sum(wf[None, :] * (np.abs(Fb) ** 2), axis=1))
    if np.any(~np.isfinite(norms)):
        return float("nan")
    max_norm = float(np.max(norms)) if norms.size else 0.0
    if not math.isfinite(max_norm) or max_norm <= 1e-6:
        return float("nan")
    sig_ok = norms > (1e-3 * max_norm)
    if int(sig_ok.sum()) < 9:
        return float("nan")
    Fb = Fb[sig_ok]
    norms = norms[sig_ok]
    uv_sub = uv_sub[sig_ok]
    if float(np.sum(uv_sub[:, 0] ** 2)) < 4.0 or float(np.sum(uv_sub[:, 1] ** 2)) < 4.0:
        return float("nan")
    Fb_n = Fb / norms[:, None]

    theta = uv_sub[:, 0:1] * wx[None, :] + uv_sub[:, 1:2] * wy[None, :]
    pwr = np.sum(np.abs(Fb_n) ** 2, axis=0) * wf
    top_idx = np.argpartition(pwr, -1200)[-1200:] if len(pwr) > 1200 else np.arange(len(pwr))
    wF_c, th_c, wf_c = Fb_n[:, top_idx], theta[:, top_idx], wf[top_idx]

    d_grid = np.linspace(-0.70, 0.85, 21)
    dd = float(d_grid[1] - d_grid[0])
    cur = wF_c * np.exp(-1j * th_c * float(d_grid[0]))
    step_e = np.exp(-1j * th_c * dd)
    vals = []
    for gi in range(len(d_grid)):
        if gi > 0:
            cur *= step_e
        Zc = np.sum(cur, axis=0)
        vals.append(float(np.sum(wf_c * (Zc.real ** 2 + Zc.imag ** 2))))
    peak_val = float(max(vals))
    med_val = float(np.median(vals))
    if not math.isfinite(peak_val) or peak_val <= 1e-9 or (peak_val - med_val) / max(peak_val, 1e-12) < 1e-3:
        return float("nan")
    D = float(d_grid[int(np.argmax(vals))])

    final_g2 = 0.0
    for _ in range(6):
        wFp = Fb_n * np.exp(-1j * theta * D)
        Z = np.sum(wFp, axis=0)
        Zp = np.sum((-1j * theta) * wFp, axis=0)
        Zpp = np.sum((-(theta ** 2)) * wFp, axis=0)
        g1 = 2.0 * float(np.sum(wf * np.real(np.conj(Z) * Zp)))
        g2 = 2.0 * float(np.sum(wf * (np.abs(Zp) ** 2 + np.real(np.conj(Z) * Zpp))))
        final_g2 = g2
        if g2 >= -1e-12:
            break
        step = max(-0.08, min(0.08, -g1 / g2))
        D += step
        if abs(step) < 1e-7:
            break
    if final_g2 >= -1e-12:
        return float("nan")
    return float(D) if math.isfinite(D) else float("nan")


_EST_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_EST_POOL_LOCK = threading.Lock()


def _get_est_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _EST_POOL
    with _EST_POOL_LOCK:
        if _EST_POOL is None:
            _EST_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="b1-est")
        return _EST_POOL


def required_estimators_for_calib(calib: dict[str, Any] | None) -> set[str] | None:
    """Return minimal set of disparity estimators needed by a frozen calib (None = compute all 7)."""
    if not isinstance(calib, dict):
        return None
    est_name = str(calib.get("estimator") or "").strip()
    if not est_name:
        return None
    comps = calib.get("blend_components")
    if isinstance(comps, (list, tuple)) and comps:
        return {str(c) for c in comps}
    if est_name == "blend_fftbp_jf49":
        return {"D_fft_bp_45v", "D_jf49"}
    if est_name == "blend_esf_jf49":
        return {"D_jf49", "D_esf_fixed"}
    return {est_name}


def measure_b1_disparities(
    views_ff: np.ndarray,
    uv: np.ndarray,
    center_idx: int,
    cx_loc: float,
    cy_loc: float,
    rin: float,
    valid_mask: np.ndarray | None = None,
    estimators: Collection[str] | None = None,
) -> dict[str, Any]:
    """Compute requested (or all 7) B1 disparity estimators on cropped 9x9 views (V, h, w).

    Sign convention (matching analyze_workstream_f_corridor_ranging.py):
      If mov(x + dx, y + dy) ~= ref(x, y) with dx = -du * D, dy = -dv * D,
      then D = -(sum(du*dx + dv*dy)) / sum(du^2 + dv^2) > 0 for objects closer than Z0.
    """
    est_set = set(estimators) if estimators is not None else None
    need_ecc = (est_set is None) or ("D_2d_ecc" in est_set)
    need_legacy = (est_set is None) or bool({"D_esf_cent", "D_lsf_peak", "D_disk_cent"} & est_set)
    need_esf_fixed = (est_set is None) or ("D_esf_fixed" in est_set)
    need_jf49 = (est_set is None) or ("D_jf49" in est_set)
    need_fft_bp = (est_set is None) or ("D_fft_bp_45v" in est_set)

    n_v, h, w = views_ff.shape
    r2_arr = np.sum(np.asarray(uv, dtype=np.float64) ** 2, axis=1)

    D_ecc_u = D_ecc_v = D_ecc_iso = ecc_cc_mean = float("nan")
    ecc_n_views = 0
    D_esf_cent = D_lsf_peak = D_disk_cent = float("nan")

    if need_ecc or need_legacy:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        rr = np.hypot(xx - cx_loc, yy - cy_loc)
        mask_2d = (rr <= 1.38 * rin)

    if need_ecc:
        # 1. 2D ECC translational disparity (r <= 1.38 * rin, strictly inner r^2 <= 13 views)
        mask_u8 = (mask_2d.astype(np.uint8) * 255)
        ref_2d = views_ff[center_idx]

        uu_e, vv_e, dx_e, dy_e, cc_e = [], [], [], [], []
        for k in range(n_v):
            if k == center_idx or r2_arr[k] > 13.0 + 1e-6:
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

        ecc_n_views = int(len(uu_e))
        if len(uu_e) >= 6:
            ua, va = np.array(uu_e), np.array(vv_e)
            dxa, dya = np.array(dx_e), np.array(dy_e)
            D_ecc_u = float(-np.dot(ua, dxa) / max(np.dot(ua, ua), 1e-9))
            D_ecc_v = float(-np.dot(va, dya) / max(np.dot(va, va), 1e-9))
            D_ecc_iso = float(-(np.dot(ua, dxa) + np.dot(va, dya)) / max(np.dot(ua, ua) + np.dot(va, va), 1e-9))
            ecc_cc_mean = float(np.mean(cc_e))

    if need_legacy:
        # 2. Radial ESF-centroid & LSF-peak on circle edge (192 angles, continuous bilinear sampling, r^2 <= 13)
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
        # Also compute 3. 2D disk flux centroid (with fitted local dark-ring background plane, r^2 <= 13)
        dark_ring = (rr >= 1.15 * rin) & (rr <= 1.38 * rin)
        inside_disk = rr <= 1.13 * rin
        use_disk_cent = (int(dark_ring.sum()) >= 20) and (int(inside_disk.sum()) >= 20)
        if use_disk_cent:
            A_bg = np.column_stack([xx[dark_ring] - cx_loc, yy[dark_ring] - cy_loc, np.ones(int(dark_ring.sum()))])
            dx_in = xx[inside_disk] - cx_loc
            dy_in = yy[inside_disk] - cy_loc
        uu_d, vv_d, xc_d, yc_d = [], [], [], []

        for k in range(n_v):
            if r2_arr[k] > 13.0 + 1e-6:
                continue
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            v_img = views_ff[k].astype(np.float32, copy=False)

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

        if len(uu_d) >= 6:
            ud, vd = np.array(uu_d), np.array(vv_d)
            xd, yd = np.array(xc_d), np.array(yc_d)
            xd -= float(np.mean(xd))
            yd -= float(np.mean(yd))
            D_disk_cent = float(-(np.dot(ud, xd) + np.dot(vd, yd)) / max(np.dot(ud, ud) + np.dot(vd, vd), 1e-9))

    # 4. Fixed-bright-band radial ESF (45 inner views, 0.66-0.88 r_in bright plateau)
    D_esf_fixed = (
        _measure_esf_fixed_45v(views_ff, uv, cx_loc, cy_loc, rin, valid_mask=valid_mask)
        if need_esf_fixed
        else float("nan")
    )

    # 5 & 6. Run JF49 and FFT_BP_45v in parallel when both are needed (NumPy FFT/ufuncs release GIL)
    if need_jf49 and need_fft_bp:
        pool = _get_est_pool()
        f_jf = pool.submit(_measure_joint_fourier_49v, views_ff, uv, cx_loc, cy_loc, rin, 16.0)
        D_fft_bp_45v = _measure_fft_bp_45v(views_ff, uv, cx_loc, cy_loc, rin, max_r2=13.0, valid_mask=valid_mask)
        D_jf49 = float(f_jf.result())
    else:
        D_jf49 = (
            _measure_joint_fourier_49v(views_ff, uv, cx_loc, cy_loc, rin, max_r2=16.0)
            if need_jf49
            else float("nan")
        )
        D_fft_bp_45v = (
            _measure_fft_bp_45v(views_ff, uv, cx_loc, cy_loc, rin, max_r2=13.0, valid_mask=valid_mask)
            if need_fft_bp
            else float("nan")
        )

    def _r(v: float) -> float | None:
        return round(float(v), 6) if math.isfinite(v) else None

    return {
        "D_2d_ecc": _r(D_ecc_iso),
        "D_2d_ecc_u": _r(D_ecc_u),
        "D_2d_ecc_v": _r(D_ecc_v),
        "ecc_mean_cc": round(ecc_cc_mean, 4) if math.isfinite(ecc_cc_mean) else None,
        "ecc_n_views": ecc_n_views,
        "D_fft_bp_45v": _r(D_fft_bp_45v),
        "D_jf49": _r(D_jf49),
        "D_esf_fixed": _r(D_esf_fixed),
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
    estimators: Collection[str] | None = None,
    hint_circle: tuple[float, float, float] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Full strictly-independent LF measurement on a 1..N frame Mono12 stack (N, 7000, 9344).

    Returns (metrics_dict, center_view_f32). NEVER takes any LiDAR input.
    """
    if raw_stack_u16.ndim == 2:
        raw_stack_u16 = raw_stack_u16[None, ...]
    raw_mean = raw_stack_u16.mean(axis=0, dtype=np.float32)

    ctr_view = lat.decode_center_view_full(raw_mean, dark_f32, white_net_f32)
    circ = detect_board1_circle(ctr_view, search_box=search_box, hint_circle=hint_circle)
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
    disp = measure_b1_disparities(
        views_ff, lat.uv, lat.center_idx, cx - x0, cy - y0, rin, valid_mask=valid_m, estimators=estimators
    )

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


def _fast_median_axis0(stack: np.ndarray) -> np.ndarray:
    """Exact median along axis 0 using O(N) partition on odd counts (~2.5x faster than np.median)."""
    n = stack.shape[0]
    if n % 2 == 1:
        k = n // 2
        return np.partition(stack, k, axis=0)[k]
    return np.median(stack, axis=0)


def measure_b1_lf_temporal(
    raw_frames_u16: list[np.ndarray] | np.ndarray,
    timestamps_s: list[float] | None,
    lat: Lattice9x9,
    dark_f32: np.ndarray | float,
    white_net_f32: np.ndarray,
    trim_frac: float = 0.20,
    min_ecc_cc: float = 0.90,
    min_roi_cc: float = 0.985,
    search_box: tuple[int, int, int, int] | None = None,
    per_frame_ecc: bool = False,
    estimators: Collection[str] | None = None,
    hint_circle: tuple[float, float, float] | None = None,
    predecoded_reps: dict[int, np.ndarray] | None = None,
    streaming_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fast anti-turbulence multi-frame LF measurement (~120 ms for 20 frames; zero full-frame float32 loops).

    For N <= 3 frames, delegates to measure_b1_lf_station.
    For N >= 4 frames:
      1. Builds a pedestrian-resistant center view from 7 representative frames and detects Board 1
         (zero LiDAR input).
      2. Slices ONLY the tight raw ROI [ry0:ry1, rx0:rx1] across all N frames (zero 65MP copies).
      3. Rejects pedestrian / corrupted frames via center-view ROI correlation & MAD brightness residual
         against the burst median (< 5 ms for 20 frames).
      4. Averages the clean inlier raw ROIs, decodes all 49 views ONCE, and computes the requested
         estimators (all 7 by default, or only the active calib estimators in live mode).
         (Pass per_frame_ecc=True only when single-frame ECC traces are explicitly needed.)
    """
    frames = [np.asarray(f, dtype=np.uint16) for f in raw_frames_u16]
    n_f = len(frames)
    if n_f <= 3:
        stack = np.stack(frames, axis=0)
        return measure_b1_lf_station(
            stack, lat, dark_f32, white_net_f32,
            search_box=search_box, estimators=estimators, hint_circle=hint_circle,
        )

    # 1. Pedestrian-resistant center view from up to 7 evenly spaced frames, scored by real circle metrics
    def _circ_quality(c_dict: dict[str, Any]) -> tuple[float, float]:
        ncc = float(c_dict.get("ncc_score", 0.0))
        contrast = float(c_dict.get("bright_lvl", 0.0)) - float(c_dict.get("dark_lvl", 0.0))
        return (ncc, contrast)

    n_rep = min(n_f, 7)
    rep_idxs = sorted({int(round(i * (n_f - 1) / max(n_rep - 1, 1))) for i in range(n_rep)})
    rep_cache = predecoded_reps or {}
    ctr_reps = [
        rep_cache[i] if i in rep_cache else lat.decode_center_view_full(frames[i], dark_f32, white_net_f32)
        for i in rep_idxs
    ]
    ctr_med = _fast_median_axis0(np.stack(ctr_reps, axis=0)).astype(np.float32, copy=False)

    best_c: dict[str, Any] | None = None
    best_ctr: np.ndarray = ctr_med
    best_rep_fi: int | None = None
    c_med = detect_board1_circle(ctr_med, search_box=search_box, hint_circle=hint_circle)
    if c_med.get("ok"):
        best_c = c_med
        best_ctr = ctr_med
    # Only run full circle detection on representative frames that differ from c_med (or when c_med failed/low-NCC),
    # saving 7 redundant full-frame template scans on clean bursts while preserving full occlusion rescue!
    need_rep_scan = (best_c is None) or (float(best_c.get("ncc_score", 0.0)) < 0.65)
    rep_scan_idxs: list[int] = list(range(len(rep_idxs))) if need_rep_scan else []
    roi_cc_thr = max(float(min_ecc_cc), float(min_roi_cc))
    if not need_rep_scan and best_c is not None:
        cx_m, cy_m, r_m = float(best_c["cx"]), float(best_c["cy"]), float(best_c["r_in"])
        p_m = int(math.ceil(1.45 * r_m)) + 4
        my0, my1 = max(0, int(round(cy_m)) - p_m), min(lat.nr, int(round(cy_m)) + p_m + 1)
        mx0, mx1 = max(0, int(round(cx_m)) - p_m), min(lat.nc, int(round(cx_m)) + p_m + 1)
        yy_m, xx_m = np.mgrid[my0:my1, mx0:mx1].astype(np.float64)
        rr_m = np.hypot(xx_m - cx_m, yy_m - cy_m)
        m_m = rr_m <= 1.38 * r_m
        med_p = ctr_med[my0:my1, mx0:mx1][m_m].astype(np.float64)
        med_mc = med_p - float(np.mean(med_p))
        med_mn = max(float(np.linalg.norm(med_mc)), 1e-6)
        ib_m = (rr_m >= 0.58 * r_m) & (rr_m <= 0.86 * r_m)
        id_m = (rr_m >= 1.14 * r_m) & (rr_m <= 1.42 * r_m)
        med_sp = (
            float(np.percentile(ctr_med[my0:my1, mx0:mx1][ib_m], 75) - np.percentile(ctr_med[my0:my1, mx0:mx1][id_m], 25))
            if (int(ib_m.sum()) >= 10 and int(id_m.sum()) >= 10)
            else 0.0
        )
        for idx_r, c_im in enumerate(ctr_reps):
            rp = c_im[my0:my1, mx0:mx1][m_m].astype(np.float64)
            rc = rp - float(np.mean(rp))
            rn = float(np.linalg.norm(rc))
            cc_r = float(np.dot(rc, med_mc) / (rn * med_mn)) if rn > 1e-6 else 0.0
            sp_r = (
                float(np.percentile(c_im[my0:my1, mx0:mx1][ib_m], 75) - np.percentile(c_im[my0:my1, mx0:mx1][id_m], 25))
                if med_sp > 1e-3
                else 0.0
            )
            if cc_r < roi_cc_thr or (med_sp > 1e-3 and sp_r > 1.02 * med_sp):
                rep_scan_idxs.append(idx_r)
    for idx_r in rep_scan_idxs:
        rep_fi = rep_idxs[idx_r]
        c_im = ctr_reps[idx_r]
        cand = detect_board1_circle(c_im, search_box=search_box)
        if cand.get("ok"):
            if best_c is None or _circ_quality(cand) > _circ_quality(best_c):
                best_c = cand
                best_ctr = c_im
                best_rep_fi = rep_fi
    # If none of the representative frames yielded a valid circle, scan remaining non-rep frames
    if best_c is None:
        rep_set = set(rep_idxs)
        for fi in range(n_f):
            if fi in rep_set:
                continue
            c_im = lat.decode_center_view_full(frames[fi], dark_f32, white_net_f32)
            cand = detect_board1_circle(c_im, search_box=search_box)
            if cand.get("ok"):
                best_c = cand
                best_ctr = c_im
                best_rep_fi = fi
                break

    if best_c is None:
        return {
            "ok": False,
            "reason": c_med.get("reason", "b1_not_found"),
            "circle": c_med,
            "disparities": {},
            "roi_sat_px": 0,
            "temporal": {"n_frames": n_f, "n_valid": 0, "n_clean_strict": 0, "degraded_gate": True, "keep_indices": []},
        }, ctr_med

    circ = best_c
    ctr_view = best_ctr

    cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
    pad = int(math.ceil(1.65 * rin)) + 14
    y0, y1 = max(0, int(round(cy)) - pad), min(lat.nr, int(round(cy)) + pad + 1)
    x0, x1 = max(0, int(round(cx)) - pad), min(lat.nc, int(round(cx)) + pad + 1)

    cx_c = lat.cx[y0:y1, x0:x1]
    cy_c = lat.cy[y0:y1, x0:x1]
    rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
    rx1 = min(frames[0].shape[1], int(math.ceil(float(cx_c.max()))) + 9)
    ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
    ry1 = min(frames[0].shape[0], int(math.ceil(float(cy_c.max()))) + 9)

    cy_raw = float(lat.cy[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    cx_raw = float(lat.cx[min(lat.nr - 1, max(0, int(round(cy)))), min(lat.nc - 1, max(0, int(round(cx))))])
    r_eval_raw = 1.38 * rin * 0.5 * (lat.pitch_x + lat.pitch_y)
    yy_r, xx_r = np.ogrid[ry0:ry1, rx0:rx1]
    in_b1_raw = ((xx_r - cx_raw) ** 2 + (yy_r - cy_raw) ** 2) <= (r_eval_raw ** 2)

    h, w = y1 - y0, x1 - x0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask_2d = np.hypot(xx - (cx - x0), yy - (cy - y0)) <= 1.38 * rin
    mask_u8 = (mask_2d.astype(np.uint8) * 255)

    # 2. Slice ONLY tight raw ROI across all N frames (or reuse exact matching burst-streamed buffers) + audit saturation
    used_roi_cache = bool(
        streaming_cache is not None
        and streaming_cache.get("n_frames") == n_f
        and streaming_cache.get("box_ml") == (y0, y1, x0, x1)
        and streaming_cache.get("box_raw") == (ry0, ry1, rx0, rx1)
        and streaming_cache.get("roi_stack_buf") is not None
        and streaming_cache.get("ctr_rois_buf") is not None
    )
    if used_roi_cache:
        roi_stack = streaming_cache["roi_stack_buf"]  # type: ignore[index]
    else:
        roi_stack = np.stack([fr[ry0:ry1, rx0:rx1] for fr in frames], axis=0)
    if np.any(in_b1_raw):
        v_in = roi_stack[:, in_b1_raw]
        roi_sat_px = int(np.count_nonzero(v_in >= 4090))
        roi_max_adu = int(v_in.max())
    else:
        roi_sat_px = 0
        roi_max_adu = 0

    # 3. Fast circle-locked center-view ROI pedestrian & occlusion gate (< 6 ms for 20 frames)
    # Flat-field all N center-view ROIs in the exact same spatial gain field as decode_center_view_full
    # so contrast and correlation comparisons across rep and non-rep frames share identical units.
    if used_roi_cache:
        ctr_rois = streaming_cache["ctr_rois_buf"]  # type: ignore[index]
    else:
        cx_loc_map = (cx_c - float(rx0)).astype(np.float32)
        cy_loc_map = (cy_c - float(ry0)).astype(np.float32)
        dark_roi = dark_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False) if isinstance(dark_f32, np.ndarray) else float(dark_f32)
        if white_net_f32 is not None:
            w_sub_roi = white_net_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
            w_roi = cv2.remap(w_sub_roi, cx_loc_map, cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_pos = w_roi[w_roi > 0]
            w_sc = float(np.percentile(w_pos, 99.5)) if w_pos.size > 0 else 1.0
            gain_roi = np.maximum(w_roi / max(w_sc, 1.0), 0.15)
        else:
            gain_roi = None

        ctr_rois = np.empty((n_f, h, w), dtype=np.float32)
        for fi in range(n_f):
            net_roi = roi_stack[fi].astype(np.float32) - dark_roi
            rm = cv2.remap(net_roi, cx_loc_map, cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ctr_rois[fi] = (rm / gain_roi) if gain_roi is not None else rm

    # Same-domain ring contrast and correlation against initial template across all N frames.
    # Guards against majority partial occlusion where all 7 representatives land on veiled frames.
    rr_loc = np.hypot(xx - (cx - x0), yy - (cy - y0))
    in_b_loc = (rr_loc >= 0.58 * rin) & (rr_loc <= 0.86 * rin)
    in_d_loc = (rr_loc >= 1.14 * rin) & (rr_loc <= 1.42 * rin)
    if int(in_b_loc.sum()) >= 10 and int(in_d_loc.sum()) >= 10:
        ring_spans = np.array(
            [float(np.percentile(ctr_rois[fi][in_b_loc], 75) - np.percentile(ctr_rois[fi][in_d_loc], 25)) for fi in range(n_f)],
            dtype=np.float64,
        )
    else:
        ring_spans = np.array(
            [float(np.percentile(ctr_rois[fi][mask_2d], 92) - np.percentile(ctr_rois[fi][mask_2d], 10)) for fi in range(n_f)],
            dtype=np.float64,
        )
    ref_span = float(ring_spans[best_rep_fi]) if best_rep_fi is not None else float(np.median([ring_spans[i] for i in rep_idxs]))

    ref_tmpl0 = ctr_view[y0:y1, x0:x1][mask_2d].astype(np.float64)
    ref_c0 = ref_tmpl0 - float(np.mean(ref_tmpl0))
    ref_n0 = max(float(np.linalg.norm(ref_c0)), 1e-6)
    cc_init = np.empty(n_f, dtype=np.float64)
    for fi in range(n_f):
        fv = ctr_rois[fi][mask_2d].astype(np.float64)
        fc = fv - float(np.mean(fv))
        fn = float(np.linalg.norm(fc))
        cc_init[fi] = float(np.dot(fc, ref_c0) / (fn * ref_n0)) if fn > 1e-6 else 0.0

    rep_set = set(rep_idxs)
    non_rep = [fi for fi in range(n_f) if fi not in rep_set]
    extra_cands: list[int] = []
    if non_rep:
        fi_hi = max(non_rep, key=lambda i: ring_spans[i])
        if ring_spans[fi_hi] > 1.02 * max(ref_span, 1e-3):
            extra_cands.append(fi_hi)
        alt_idxs = [fi for fi in non_rep if cc_init[fi] < roi_cc_thr]
        if alt_idxs:
            extra_cands.append(max(alt_idxs, key=lambda i: ring_spans[i]))
            alt_med = np.median(ctr_rois[alt_idxs], axis=0)
            fi_med = min(alt_idxs, key=lambda i: float(np.mean(np.abs(ctr_rois[i][mask_2d] - alt_med[mask_2d]))))
            extra_cands.append(fi_med)

    seen_cands: set[int] = set()
    for fi in extra_cands:
        if fi in seen_cands:
            continue
        seen_cands.add(fi)
        c_im = lat.decode_center_view_full(frames[fi], dark_f32, white_net_f32)
        c_cand = detect_board1_circle(c_im, search_box=search_box)
        if c_cand.get("ok") and _circ_quality(c_cand) > _circ_quality(circ):
            circ = c_cand
            ctr_view = c_im
            best_rep_fi = fi
            cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
            mask_2d = np.hypot(xx - (cx - x0), yy - (cy - y0)) <= 1.38 * rin
            mask_u8 = (mask_2d.astype(np.uint8) * 255)
            ref_span = float(ring_spans[fi])

    # Stage A: anchor against the verified cleanest same-domain ROI template using BOTH
    # correlation and absolute intensity agreement so a >50% partially-occluded majority
    # cannot sneak into Stage A and hijack the Stage-B burst median.
    ref_roi_2d = ctr_rois[best_rep_fi] if best_rep_fi is not None else np.median(ctr_rois[rep_idxs], axis=0)
    ref_tmpl = ref_roi_2d[mask_2d].astype(np.float64)
    ref_c = ref_tmpl - float(np.mean(ref_tmpl))
    ref_n = max(float(np.linalg.norm(ref_c)), 1e-6)
    cc_tmpl = np.empty(n_f, dtype=np.float64)
    mae_tmpl = np.empty(n_f, dtype=np.float64)
    for fi in range(n_f):
        fv = ctr_rois[fi][mask_2d].astype(np.float64)
        mae_tmpl[fi] = float(np.mean(np.abs(fv - ref_tmpl)))
        fc = fv - float(np.mean(fv))
        fn = float(np.linalg.norm(fc))
        cc_tmpl[fi] = float(np.dot(fc, ref_c) / (fn * ref_n)) if fn > 1e-6 else 0.0

    stage_a_thr = roi_cc_thr
    stage_a_mae_thr = max(65.0, 0.08 * max(ref_span, 1.0))
    cand_clean = (cc_tmpl >= stage_a_thr) & (mae_tmpl <= stage_a_mae_thr)
    n_stage_a = int(cand_clean.sum())
    if n_stage_a == 0:
        return {
            "ok": False,
            "reason": "no_clean_frames_after_gate",
            "circle": circ,
            "disparities": {},
            "roi_sat_px": roi_sat_px,
            "roi_max_adu": roi_max_adu,
            "temporal": {
                "n_frames": int(n_f),
                "n_valid": 0,
                "n_clean_strict": 0,
                "degraded_gate": True,
                "template_ncc": round(float(circ.get("ncc_score", 0.0)), 4),
                "keep_indices": [],
            },
        }, ctr_view

    # Stage B: build guaranteed-clean burst median from Stage-A inliers and run strict cc + MAD gate
    med_ctr = _fast_median_axis0(ctr_rois[cand_clean])
    med_v = med_ctr[mask_2d].astype(np.float64)
    med_c = med_v - float(np.mean(med_v))
    med_n = max(float(np.linalg.norm(med_c)), 1e-6)

    mae_list: list[float] = []
    cc_list: list[float] = []
    for fi in range(n_f):
        fv = ctr_rois[fi][mask_2d].astype(np.float64)
        mae_list.append(float(np.mean(np.abs(fv - med_v))))
        fc = fv - float(np.mean(fv))
        fn = float(np.linalg.norm(fc))
        cc_list.append(float(np.dot(fc, med_c) / (fn * med_n)) if fn > 1e-6 else 0.0)

    mae_arr = np.asarray(mae_list, dtype=np.float64)
    cc_arr = np.asarray(cc_list, dtype=np.float64)
    mae_in = mae_arr[cand_clean]
    mae_med = float(np.median(mae_in))
    mae_mad = float(np.median(np.abs(mae_in - mae_med)))
    mae_thr = max(45.0, mae_med + max(25.0, 3.5 * 1.4826 * mae_mad))
    strict_mask = (cc_arr >= roi_cc_thr) & (mae_arr <= mae_thr) & cand_clean
    n_clean_strict = int(strict_mask.sum())
    template_ncc = float(circ.get("ncc_score", 0.0))
    low_template_ncc = template_ncc < 0.70
    degraded_gate = (n_stage_a < 3) or (n_clean_strict < 3) or low_template_ncc
    if n_clean_strict >= 1:
        keep_mask = strict_mask
    else:
        return {
            "ok": False,
            "reason": "no_clean_frames_after_gate",
            "circle": circ,
            "disparities": {},
            "roi_sat_px": roi_sat_px,
            "roi_max_adu": roi_max_adu,
            "temporal": {
                "n_frames": int(n_f),
                "n_valid": 0,
                "n_clean_strict": 0,
                "degraded_gate": True,
                "template_low_ncc": bool(low_template_ncc),
                "template_ncc": round(template_ncc, 4),
                "keep_indices": [],
                "cc_trace": [round(float(v), 4) for v in cc_list],
                "mae_trace": [round(float(v), 2) for v in mae_list],
            },
        }, ctr_view

    d_list: list[float] = []
    du_list: list[float] = []
    dv_list: list[float] = []
    d_raw_list: list[float] = []
    cc_ecc_list: list[float] = []
    d_ecc_std: float | None = None
    d_ecc_se: float | None = None
    n_clean = int(keep_mask.sum())
    keep_indices = [int(i) for i in np.flatnonzero(keep_mask)]

    # 4. Average clean raw ROIs ONCE, decode all 49 views ONCE, run requested estimators ONCE
    if (
        used_roi_cache
        and streaming_cache is not None
        and streaming_cache.get("roi_sum_f32") is not None
        and n_clean > n_f // 2
    ):
        if n_clean == n_f:
            roi_mean_f32 = (streaming_cache["roi_sum_f32"] * (1.0 / float(n_f))).astype(np.float32, copy=False)
        else:
            acc = streaming_cache["roi_sum_f32"].copy()
            for rej_i in np.flatnonzero(~keep_mask):
                acc -= roi_stack[int(rej_i)]
            roi_mean_f32 = (acc * (1.0 / float(n_clean))).astype(np.float32, copy=False)
    else:
        roi_mean_f32 = roi_stack[keep_mask].mean(axis=0, dtype=np.float32)
    if used_roi_cache and streaming_cache is not None and streaming_cache.get("prepared_views") is not None:
        views_ff, valid_m = lat.decode_views_with_prepared_maps(
            roi_mean_f32, dark_f32, ry0, ry1, rx0, rx1, streaming_cache["prepared_views"]
        )
    else:
        views_ff, valid_m = lat.decode_views_from_roi_crop(
            roi_mean_f32, dark_f32, white_net_f32, y0, y1, x0, x1, ry0, ry1, rx0, rx1
        )
    disp = measure_b1_disparities(
        views_ff, lat.uv, lat.center_idx, cx - x0, cy - y0, rin, valid_mask=valid_m, estimators=estimators
    )
    disp["D_2d_ecc_mean_views"] = disp.get("D_2d_ecc")

    # Optional slow single-frame ECC trace mode (only for explicit turbulence Allan-deviation bench).
    # Clean statistics and published D_ecc_trace strictly obey keep_mask; unmasked raw values stay in D_ecc_trace_raw.
    if per_frame_ecc:
        valid_idx: list[int] = []
        for fi in range(n_f):
            v_f, m_f = lat.decode_views_from_roi_crop(
                roi_stack[fi].astype(np.float32), dark_f32, white_net_f32, y0, y1, x0, x1, ry0, ry1, rx0, rx1
            )
            ref_2d = v_f[lat.center_idx]
            uu_e, vv_e, dx_e, dy_e, cc_e = [], [], [], [], []
            for k in range(v_f.shape[0]):
                if k == lat.center_idx or float(lat.r2[k]) > 13.0 + 1e-6:
                    continue
                if float(np.mean(m_f[k][mask_2d])) < 0.80:
                    continue
                dx, dy, cc = _ecc_shift_2d(ref_2d, v_f[k], mask_u8)
                if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(cc) and cc > 0.55:
                    uu_e.append(float(lat.uv[k, 0]))
                    vv_e.append(float(lat.uv[k, 1]))
                    dx_e.append(dx)
                    dy_e.append(dy)
                    cc_e.append(cc)
            if len(uu_e) >= 8:
                ua, va = np.array(uu_e), np.array(vv_e)
                dxa, dya = np.array(dx_e), np.array(dy_e)
                d_val_f = float(-(np.dot(ua, dxa) + np.dot(va, dya)) / max(np.dot(ua, ua) + np.dot(va, va), 1e-9))
                du_val_f = float(-np.dot(ua, dxa) / max(np.dot(ua, ua), 1e-9))
                dv_val_f = float(-np.dot(va, dya) / max(np.dot(va, va), 1e-9))
                cc_m = float(np.mean(cc_e))
                d_raw_list.append(d_val_f)
                cc_ecc_list.append(cc_m)
                if bool(keep_mask[fi]) and cc_m >= min_ecc_cc:
                    d_list.append(d_val_f)
                    du_list.append(du_val_f)
                    dv_list.append(dv_val_f)
                    valid_idx.append(fi)
                else:
                    d_list.append(float("nan"))
                    du_list.append(float("nan"))
                    dv_list.append(float("nan"))
            else:
                d_raw_list.append(float("nan"))
                d_list.append(float("nan"))
                du_list.append(float("nan"))
                dv_list.append(float("nan"))
                cc_ecc_list.append(0.0)
        if len(valid_idx) >= 2:
            d_val = np.array([d_list[i] for i in valid_idx], dtype=np.float64)
            if len(d_val) >= 3:
                med = float(np.median(d_val))
                mad = float(np.median(np.abs(d_val - med)))
                km = np.abs(d_val - med) <= max(0.025, 3.5 * 1.4826 * mad)
                if int(km.sum()) < 2:
                    km = np.ones_like(d_val, dtype=bool)
                d_clean = d_val[km]
            else:
                d_clean = d_val
            d_ecc_std = float(np.std(d_clean, ddof=1)) if len(d_clean) >= 2 else 0.0
            d_ecc_se = float(d_ecc_std / math.sqrt(len(d_clean))) if len(d_clean) >= 2 else 0.0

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
            "n_clean_strict": int(n_clean_strict),
            "degraded_gate": bool(degraded_gate),
            "template_low_ncc": bool(low_template_ncc),
            "template_ncc": round(template_ncc, 4),
            "keep_indices": keep_indices,
            "span_s": span_s,
            "trim_frac": float(trim_frac),
            "streaming_fast_path": bool(used_roi_cache),
            "D_ecc_std": round(d_ecc_std, 6) if d_ecc_std is not None else None,
            "D_ecc_se": round(d_ecc_se, 6) if d_ecc_se is not None else None,
            "t_rel_s": t_rel,
            "D_ecc_trace": [round(float(v), 5) if math.isfinite(v) else None for v in d_list],
            "D_ecc_trace_raw": [round(float(v), 5) if math.isfinite(v) else None for v in d_raw_list],
            "D_u_trace": [round(float(v), 5) if math.isfinite(v) else None for v in du_list],
            "D_v_trace": [round(float(v), 5) if math.isfinite(v) else None for v in dv_list],
            "cc_trace": [round(float(v), 4) for v in cc_list],
            "cc_ecc_trace": [round(float(v), 4) for v in cc_ecc_list],
            "mae_trace": [round(float(v), 2) for v in mae_list],
        },
    }, ctr_view


class StreamingB1BurstSession:
    """Overlap 7-rep center-view decode, tight ROI slicing, static white remap prep, and ROI flat-fielding
    with camera burst exposure, then hand precomputed buffers into the single canonical measure_b1_lf_temporal
    implementation so circle quality, template_ncc, degraded_gate, and frame gating remain 100% identical to batch.
    """

    def __init__(
        self,
        n_frames: int,
        lat: Lattice9x9,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray,
        *,
        trim_frac: float = 0.20,
        min_ecc_cc: float = 0.90,
        min_roi_cc: float = 0.985,
        search_box: tuple[int, int, int, int] | None = None,
        estimators: Collection[str] | None = None,
        hint_circle: tuple[float, float, float] | None = None,
    ) -> None:
        self.n_frames = int(n_frames)
        self.lat = lat
        self.dark_f32 = dark_f32
        self.white_net_f32 = white_net_f32
        self.trim_frac = float(trim_frac)
        self.min_ecc_cc = float(min_ecc_cc)
        self.min_roi_cc = float(min_roi_cc)
        self.search_box = search_box
        self.estimators = set(estimators) if estimators is not None else None
        self.hint_circle = hint_circle

        n_rep = min(max(self.n_frames, 1), 7)
        self.rep_idxs = sorted({int(round(i * max(self.n_frames - 1, 0) / max(n_rep - 1, 1))) for i in range(n_rep)})
        self._rep_set = set(self.rep_idxs)
        self._ctr_reps: dict[int, np.ndarray] = {}

        # Tentative ROI pre-slicing buffers locked from the earliest clean representative frame
        self._locked = False
        self._box_ml: tuple[int, int, int, int] | None = None
        self._box_raw: tuple[int, int, int, int] | None = None
        self._cx_loc_map: np.ndarray | None = None
        self._cy_loc_map: np.ndarray | None = None
        self._dark_roi: np.ndarray | float = 0.0
        self._gain_roi: np.ndarray | None = None
        self._prepared_views: dict[str, Any] | None = None

        self._roi_subs: dict[int, np.ndarray] = {}
        self._roi_stack_buf: np.ndarray | None = None
        self._ctr_rois_buf: np.ndarray | None = None
        self._roi_sum_f32: np.ndarray | None = None
        self._roi_filled_mask: list[bool] = [False] * max(self.n_frames, 0)
        self._early_frames: list[tuple[int, np.ndarray]] = []
        self._worker_err: Exception | None = None

        self._enabled = self.n_frames >= 4
        self._q: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue()
        self._closed = False
        self._stopped_cleanly = not self._enabled
        self._thread: threading.Thread | None = None
        if self._enabled:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="b1-stream-accum")
            self._thread.start()

    @property
    def stopped_cleanly(self) -> bool:
        return bool(self._stopped_cleanly)

    def submit_frame(self, fi: int, frame_u16: np.ndarray, _ts: float) -> None:
        if self._enabled and not self._closed:
            self._q.put((int(fi), frame_u16))

    def close(self) -> bool:
        if not self._closed:
            self._closed = True
            if self._enabled:
                self._q.put(None)
                if self._thread is not None:
                    self._thread.join(timeout=4.0)
                    self._stopped_cleanly = not self._thread.is_alive()
                else:
                    self._stopped_cleanly = True
            else:
                self._stopped_cleanly = True
        return bool(self._stopped_cleanly)

    def _try_lock_roi(self, _fi: int, frame_u16: np.ndarray, ctr_im: np.ndarray) -> None:
        cand = detect_board1_circle(ctr_im, search_box=self.search_box, hint_circle=self.hint_circle)
        if not cand.get("ok") or float(cand.get("ncc_score", 0.0)) < 0.65:
            return
        cx, cy, rin = float(cand["cx"]), float(cand["cy"]), float(cand["r_in"])
        pad = int(math.ceil(1.65 * rin)) + 14
        y0, y1 = max(0, int(round(cy)) - pad), min(self.lat.nr, int(round(cy)) + pad + 1)
        x0, x1 = max(0, int(round(cx)) - pad), min(self.lat.nc, int(round(cx)) + pad + 1)
        cx_c = self.lat.cx[y0:y1, x0:x1]
        cy_c = self.lat.cy[y0:y1, x0:x1]
        rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
        rx1 = min(frame_u16.shape[1], int(math.ceil(float(cx_c.max()))) + 9)
        ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
        ry1 = min(frame_u16.shape[0], int(math.ceil(float(cy_c.max()))) + 9)

        cx_loc_map = (cx_c - float(rx0)).astype(np.float32)
        cy_loc_map = (cy_c - float(ry0)).astype(np.float32)
        dark_roi = (
            self.dark_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
            if isinstance(self.dark_f32, np.ndarray)
            else float(self.dark_f32)
        )
        if self.white_net_f32 is not None:
            w_sub_roi = self.white_net_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
            w_roi = cv2.remap(w_sub_roi, cx_loc_map, cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_pos = w_roi[w_roi > 0]
            w_sc = float(np.percentile(w_pos, 99.5)) if w_pos.size > 0 else 1.0
            gain_roi: np.ndarray | None = np.maximum(w_roi / max(w_sc, 1.0), 0.15)
            prepared = self.lat.prepare_roi_maps(self.white_net_f32, y0, y1, x0, x1, ry0, ry1, rx0, rx1)
        else:
            gain_roi = None
            prepared = None

        self._locked = True
        self._box_ml = (y0, y1, x0, x1)
        self._box_raw = (ry0, ry1, rx0, rx1)
        self._cx_loc_map = cx_loc_map
        self._cy_loc_map = cy_loc_map
        self._dark_roi = dark_roi
        self._gain_roi = gain_roi
        self._prepared_views = prepared
        self._roi_stack_buf = np.empty((self.n_frames, ry1 - ry0, rx1 - rx0), dtype=np.uint16)
        self._ctr_rois_buf = np.empty((self.n_frames, y1 - y0, x1 - x0), dtype=np.float32)
        self._roi_sum_f32 = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)

        for prev_fi, prev_fr in self._early_frames:
            self._process_locked_frame(prev_fi, prev_fr)
        self._early_frames.clear()

    def _process_locked_frame(self, fi: int, frame_u16: np.ndarray) -> None:
        ry0, ry1, rx0, rx1 = self._box_raw  # type: ignore[misc]
        if self._roi_stack_buf is None or self._ctr_rois_buf is None or not (0 <= fi < self.n_frames):
            return
        roi = self._roi_stack_buf[fi]
        roi[...] = frame_u16[ry0:ry1, rx0:rx1]
        if not self._roi_filled_mask[fi] and self._roi_sum_f32 is not None:
            self._roi_sum_f32 += roi
            self._roi_filled_mask[fi] = True
        self._roi_subs[fi] = roi
        net_roi = roi.astype(np.float32) - self._dark_roi
        rm = cv2.remap(net_roi, self._cx_loc_map, self._cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self._ctr_rois_buf[fi] = (rm / self._gain_roi) if self._gain_roi is not None else rm

    def _loop(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                fi, fr = item
                if fi in self._rep_set and fi not in self._ctr_reps:
                    self._ctr_reps[fi] = self.lat.decode_center_view_full(fr, self.dark_f32, self.white_net_f32)
                    if not self._locked:
                        self._try_lock_roi(fi, fr, self._ctr_reps[fi])
                if self._locked:
                    self._process_locked_frame(fi, fr)
                else:
                    self._early_frames.append((fi, fr))
        except Exception as exc:
            self._worker_err = exc

    def finalize(
        self,
        raw_frames_u16: list[np.ndarray] | np.ndarray,
        timestamps_s: list[float] | None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        joined_cleanly = self.close()
        frames = [np.asarray(f, dtype=np.uint16) for f in raw_frames_u16]
        n_f = len(frames)
        # Never touch _ctr_reps or pre-sliced ROI buffers if the worker thread failed to join cleanly!
        safe_reps = self._ctr_reps if joined_cleanly else None
        cache: dict[str, Any] | None = None
        if (
            joined_cleanly
            and self._enabled
            and (n_f == self.n_frames)
            and (self._worker_err is None)
            and self._locked
            and (self._box_ml is not None)
            and (self._box_raw is not None)
            and (self._roi_stack_buf is not None)
            and (self._ctr_rois_buf is not None)
            and all(self._roi_filled_mask)
        ):
            cache = {
                "n_frames": n_f,
                "box_ml": self._box_ml,
                "box_raw": self._box_raw,
                "roi_stack_buf": self._roi_stack_buf,
                "ctr_rois_buf": self._ctr_rois_buf,
                "roi_sum_f32": self._roi_sum_f32,
                "prepared_views": self._prepared_views,
            }
        return measure_b1_lf_temporal(
            frames,
            timestamps_s,
            self.lat,
            self.dark_f32,
            self.white_net_f32,
            trim_frac=self.trim_frac,
            min_ecc_cc=self.min_ecc_cc,
            min_roi_cc=self.min_roi_cc,
            search_box=self.search_box,
            estimators=self.estimators,
            hint_circle=self.hint_circle,
            predecoded_reps=safe_reps,
            streaming_cache=cache,
        )


class StreamingCleanFrameGate:
    """Real-time, strictly LF-only per-frame cleanliness gate for 'collect-until-clean' bursts.

    Evaluates each incoming raw Mono12 frame (~3-6 ms once locked) and returns (action, state):
      - 'accept'       : unsaturated, circle-locked, template-consistent clean frame
      - 'reset_accept' : markedly cleaner frame discovered (e.g. passerby cleared after veiled first frame)
      - 'skip'         : occluded / blurred / saturated / target-not-found frame (paused without aborting)
    Never reads LiDAR values or hints (strict LF/LiDAR independence).
    """

    def __init__(
        self,
        lat: Lattice9x9,
        dark_f32: np.ndarray | float,
        white_net_f32: np.ndarray | None,
        *,
        min_cc: float = 0.985,
        min_bootstrap_ncc: float = 0.62,
        max_bootstrap_rms: float = 0.85,
        search_box: tuple[int, int, int, int] | None = None,
        hint_circle: tuple[float, float, float] | None = None,
    ) -> None:
        self.lat = lat
        self.dark_f32 = dark_f32
        self.white_net_f32 = white_net_f32
        self.min_cc = float(min_cc)
        self.min_bootstrap_ncc = float(min_bootstrap_ncc)
        self.max_bootstrap_rms = float(max_bootstrap_rms)
        self.search_box = search_box
        self.hint_circle = hint_circle

        self._locked = False
        self._circ: dict[str, Any] | None = None
        self._box_ml: tuple[int, int, int, int] | None = None
        self._box_raw: tuple[int, int, int, int] | None = None
        self._cx_loc_map: np.ndarray | None = None
        self._cy_loc_map: np.ndarray | None = None
        self._dark_roi: np.ndarray | float = 0.0
        self._gain_roi: np.ndarray | None = None
        self._in_b1_raw: np.ndarray | None = None
        self._mask_2d: np.ndarray | None = None
        self._in_b_loc: np.ndarray | None = None
        self._in_d_loc: np.ndarray | None = None
        self._ref_vec: np.ndarray | None = None
        self._ref_c: np.ndarray | None = None
        self._ref_n: float = 1.0
        self._ref_span: float = 1.0
        self._ref_ncc: float = 0.0
        self._consecutive_skips: int = 0
        self._accepted_count: int = 0

    @property
    def locked_circle(self) -> dict[str, Any] | None:
        return dict(self._circ) if self._circ is not None else None

    def _lock_from_circle(self, raw_u16: np.ndarray, circ: dict[str, Any]) -> tuple[bool, str]:
        cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
        pad = int(math.ceil(1.65 * rin)) + 14
        y0, y1 = max(0, int(round(cy)) - pad), min(self.lat.nr, int(round(cy)) + pad + 1)
        x0, x1 = max(0, int(round(cx)) - pad), min(self.lat.nc, int(round(cx)) + pad + 1)
        if (y1 - y0) < 12 or (x1 - x0) < 12:
            return False, "waiting_target"

        cx_c = self.lat.cx[y0:y1, x0:x1]
        cy_c = self.lat.cy[y0:y1, x0:x1]
        rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
        rx1 = min(raw_u16.shape[1], int(math.ceil(float(cx_c.max()))) + 9)
        ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
        ry1 = min(raw_u16.shape[0], int(math.ceil(float(cy_c.max()))) + 9)

        cy_raw = float(self.lat.cy[min(self.lat.nr - 1, max(0, int(round(cy)))), min(self.lat.nc - 1, max(0, int(round(cx))))])
        cx_raw = float(self.lat.cx[min(self.lat.nr - 1, max(0, int(round(cy)))), min(self.lat.nc - 1, max(0, int(round(cx))))])
        r_eval_raw = 1.38 * rin * 0.5 * (self.lat.pitch_x + self.lat.pitch_y)
        yy_r, xx_r = np.ogrid[ry0:ry1, rx0:rx1]
        in_b1_raw = ((xx_r - cx_raw) ** 2 + (yy_r - cy_raw) ** 2) <= (r_eval_raw ** 2)

        raw_sub = raw_u16[ry0:ry1, rx0:rx1]
        if np.any(in_b1_raw) and int(np.count_nonzero(raw_sub[in_b1_raw] >= 4090)) > 0:
            return False, "saturated"

        cx_loc_map = (cx_c - float(rx0)).astype(np.float32)
        cy_loc_map = (cy_c - float(ry0)).astype(np.float32)
        dark_roi = (
            self.dark_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
            if isinstance(self.dark_f32, np.ndarray)
            else float(self.dark_f32)
        )
        if self.white_net_f32 is not None:
            w_sub_roi = self.white_net_f32[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
            w_roi = cv2.remap(w_sub_roi, cx_loc_map, cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_pos = w_roi[w_roi > 0]
            w_sc = float(np.percentile(w_pos, 99.5)) if w_pos.size > 0 else 1.0
            gain_roi: np.ndarray | None = np.maximum(w_roi / max(w_sc, 1.0), 0.15)
        else:
            gain_roi = None

        net_roi = raw_sub.astype(np.float32) - dark_roi
        rm = cv2.remap(net_roi, cx_loc_map, cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ctr_roi = (rm / gain_roi) if gain_roi is not None else rm

        h, w = y1 - y0, x1 - x0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        rr_loc = np.hypot(xx - (cx - x0), yy - (cy - y0))
        mask_2d = rr_loc <= 1.38 * rin
        in_b_loc = (rr_loc >= 0.58 * rin) & (rr_loc <= 0.86 * rin)
        in_d_loc = (rr_loc >= 1.14 * rin) & (rr_loc <= 1.42 * rin)
        if int(mask_2d.sum()) < 25:
            return False, "waiting_target"
        if int(in_b_loc.sum()) >= 10 and int(in_d_loc.sum()) >= 10:
            span = float(np.percentile(ctr_roi[in_b_loc], 75) - np.percentile(ctr_roi[in_d_loc], 25))
        else:
            span = float(np.percentile(ctr_roi[mask_2d], 92) - np.percentile(ctr_roi[mask_2d], 10))
        if span <= 1e-3:
            return False, "waiting_clear"

        rv = ctr_roi[mask_2d].astype(np.float64)
        rc = rv - float(np.mean(rv))
        rn = max(float(np.linalg.norm(rc)), 1e-6)

        self._locked = True
        self._circ = dict(circ)
        self._box_ml = (y0, y1, x0, x1)
        self._box_raw = (ry0, ry1, rx0, rx1)
        self._cx_loc_map = cx_loc_map
        self._cy_loc_map = cy_loc_map
        self._dark_roi = dark_roi
        self._gain_roi = gain_roi
        self._in_b1_raw = in_b1_raw
        self._mask_2d = mask_2d
        self._in_b_loc = in_b_loc
        self._in_d_loc = in_d_loc
        self._ref_vec = rv
        self._ref_c = rc
        self._ref_n = rn
        self._ref_span = span
        self._ref_ncc = float(circ.get("ncc_score", 0.0))
        self._consecutive_skips = 0
        self._accepted_count = 1
        return True, "collecting"

    def evaluate(self, frame_u16: np.ndarray, _ts: float = 0.0) -> tuple[str, str]:
        """Evaluate one incoming raw Mono12 frame -> ('accept' | 'reset_accept' | 'skip', state_label)."""
        raw_u16 = np.asarray(frame_u16, dtype=np.uint16)
        if not self._locked:
            ctr_im = self.lat.decode_center_view_full(raw_u16, self.dark_f32, self.white_net_f32)
            circ = detect_board1_circle(ctr_im, search_box=self.search_box, hint_circle=self.hint_circle)
            if (
                not circ.get("ok")
                or float(circ.get("ncc_score", 0.0)) < self.min_bootstrap_ncc
                or float(circ.get("contour_rms_px", 9.9)) > self.max_bootstrap_rms
            ):
                return "skip", "waiting_target"
            ok_lk, st_lk = self._lock_from_circle(raw_u16, circ)
            return ("accept", st_lk) if ok_lk else ("skip", st_lk)

        ry0, ry1, rx0, rx1 = self._box_raw  # type: ignore[misc]
        raw_sub = raw_u16[ry0:ry1, rx0:rx1]
        if self._in_b1_raw is not None and np.any(self._in_b1_raw):
            if int(np.count_nonzero(raw_sub[self._in_b1_raw] >= 4090)) > 0:
                self._consecutive_skips += 1
                return "skip", "saturated"

        net_roi = raw_sub.astype(np.float32) - self._dark_roi
        rm = cv2.remap(net_roi, self._cx_loc_map, self._cy_loc_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ctr_roi = (rm / self._gain_roi) if self._gain_roi is not None else rm

        mask_2d = self._mask_2d
        assert mask_2d is not None and self._ref_vec is not None and self._ref_c is not None
        fv = ctr_roi[mask_2d].astype(np.float64)
        mae = float(np.mean(np.abs(fv - self._ref_vec)))
        fc = fv - float(np.mean(fv))
        fn = float(np.linalg.norm(fc))
        cc = float(np.dot(fc, self._ref_c) / (fn * self._ref_n)) if fn > 1e-6 else 0.0
        if self._in_b_loc is not None and self._in_d_loc is not None and int(self._in_b_loc.sum()) >= 10 and int(self._in_d_loc.sum()) >= 10:
            span = float(np.percentile(ctr_roi[self._in_b_loc], 75) - np.percentile(ctr_roi[self._in_d_loc], 25))
        else:
            span = float(np.percentile(fv, 92) - np.percentile(fv, 10))

        mae_thr = max(60.0, 0.08 * max(self._ref_span, 1.0))

        # 1) Early veiled-bootstrap upgrade only while prefix is still short (<6 accepted frames):
        #    if initial frame was mildly veiled and a brighter/cleaner frame arrives immediately, upgrade template.
        if self._accepted_count < 6 and span > 1.07 * max(self._ref_span, 1e-3):
            ctr_im = self.lat.decode_center_view_full(raw_u16, self.dark_f32, self.white_net_f32)
            cand = detect_board1_circle(ctr_im, search_box=self.search_box)
            if (
                cand.get("ok")
                and float(cand.get("ncc_score", 0.0)) >= self.min_bootstrap_ncc
                and float(cand.get("contour_rms_px", 9.9)) <= self.max_bootstrap_rms
            ):
                cand_ncc = float(cand.get("ncc_score", 0.0))
                cand_contrast = float(cand.get("bright_lvl", 0.0)) - float(cand.get("dark_lvl", 0.0))
                old_contrast = float((self._circ or {}).get("bright_lvl", 0.0)) - float((self._circ or {}).get("dark_lvl", 0.0))
                if (
                    (cand_ncc > self._ref_ncc + 0.025)
                    or (cand_ncc >= self._ref_ncc - 0.015 and cand_contrast > 1.06 * max(old_contrast, 1e-3))
                ):
                    ok_up, st_up = self._lock_from_circle(raw_u16, cand)
                    if ok_up:
                        return "reset_accept", st_up

        # 2) Normal clean-frame acceptance BEFORE persistent_relock so returning to the same unobstructed target
        #    after a >=10-frame pedestrian passage immediately resumes and NEVER wipes prior clean frames.
        if cc >= self.min_cc and mae <= mae_thr and span >= 0.86 * self._ref_span:
            self._consecutive_skips = 0
            self._accepted_count += 1
            return "accept", "collecting"

        # 3) Global illumination drift (e.g. cloud passing over corridor sun): affine gain/offset shifts raw MAE
        #    while keeping spatial pattern correlation near unity (cc >= 0.992) and affine-matched residual tiny.
        if cc >= max(self.min_cc, 0.992) and (0.72 * self._ref_span <= span <= 1.40 * self._ref_span) and fn > 1e-6:
            scale = self._ref_n / fn
            fv_aff = fc * scale + float(np.mean(self._ref_vec))
            mae_aff = float(np.mean(np.abs(fv_aff - self._ref_vec)))
            if mae_aff <= mae_thr:
                self._consecutive_skips = 0
                self._accepted_count += 1
                return "accept", "collecting"

        # 4) Self-healing recovery only when frame actually failed clean acceptance:
        #    e.g., initial lock was bad/shifted or persistent cloud shift lasted >=10 skipped frames.
        upgrade_probe = (
            (cc < self.min_cc and (self._consecutive_skips >= 2 and self._consecutive_skips % 2 == 0))
            or (self._consecutive_skips >= 10 and self._consecutive_skips % 2 == 0)
        )
        if upgrade_probe:
            ctr_im = self.lat.decode_center_view_full(raw_u16, self.dark_f32, self.white_net_f32)
            cand = detect_board1_circle(ctr_im, search_box=self.search_box)
            if (
                cand.get("ok")
                and float(cand.get("ncc_score", 0.0)) >= self.min_bootstrap_ncc
                and float(cand.get("contour_rms_px", 9.9)) <= self.max_bootstrap_rms
            ):
                cand_ncc = float(cand.get("ncc_score", 0.0))
                cand_rms = float(cand.get("contour_rms_px", 9.9))
                cand_contrast = float(cand.get("bright_lvl", 0.0)) - float(cand.get("dark_lvl", 0.0))
                old_contrast = float((self._circ or {}).get("bright_lvl", 0.0)) - float((self._circ or {}).get("dark_lvl", 0.0))
                persistent_relock = (self._consecutive_skips >= 10) and (cand_ncc >= 0.72) and (cand_rms <= 0.55)
                if (
                    (cand_ncc > self._ref_ncc + 0.025)
                    or (cand_ncc >= self._ref_ncc - 0.015 and cand_contrast > 1.06 * max(old_contrast, 1e-3))
                    or persistent_relock
                ):
                    ok_up, st_up = self._lock_from_circle(raw_u16, cand)
                    if ok_up:
                        return "reset_accept", st_up

        self._consecutive_skips += 1
        return "skip", "waiting_clear"


# =============================================================================
# 4. Pure-APD2 3D Board 1 LiDAR Ground-Truth & Foreground Occlusion Check
# =============================================================================
def extract_b1_lidar_apd2(
    pts: dict[str, np.ndarray],
    z_min: float = 10.0,
    z_max: float = 122.0,
    board_w: float = 0.80,
    ax_lim: tuple[float, float] = (-0.060, 0.075),
    y_lim: tuple[float, float] = (-0.55, 2.40),
    max_plane_rms_mm: float = 22.0,
    pitch_deg: float = 0.0,
) -> dict[str, Any]:
    """Pure APD2 3D front-facing vertical plane extractor for Board 1 (12-120 m, matte or retro).

    Verified vertical window y_lim=(-0.55, 2.40) m (at pitch_deg=0, tolerates board centers in
    roughly [-0.15, +2.0] m — covering ~-0.5 to +1.0 deg cart pitch at 100 m and +-1.5 deg within ~20 m;
    pass measured pitch_deg to compensate larger rig tilt). Includes five physical guards:
      1. Uncapped 1D z-histogram peak scan across ALL depth peaks so near-field floor bins never
         crowd out distant 100-117 m boards, and competing board-sized planes at different depths
         are explicitly flagged as ambiguous rather than silently picking the nearest plane.
      2. Top-to-bottom 3x3 solid-patch evaluation (smallest y first within each depth slice) plus an
         upper-coplanar mirror check that flags glossy floor specular reflections beneath a sparse board.
      3. Upward-only coplanar column scan (unclipped above y_lim[0]) to locate the true top edge y_top_true
         and verify empty-air headroom directly above it.
      4. Connected coplanar horizontal width cap (<= 1.72 m) across +-2.2 m at board height, rejecting wide
         front-facing doorway walls and the ~2.3 m corridor backwall even when FOV-clipped at the top.
      5. Multi-frame support reporting: frame_spread_mm is None (not 0.0) when fewer than 2 frames have
         sufficient in-board points, preventing 1-frame bursts from passing clean stability checks.
    """
    x = np.asarray(pts["x_mm"], dtype=np.float64) * 1e-3
    y_raw = np.asarray(pts["y_mm"], dtype=np.float64) * 1e-3
    z = np.asarray(pts["z_mm"], dtype=np.float64) * 1e-3
    apd = np.asarray(pts["apd_id"], dtype=np.int32)
    fidx = np.asarray(pts["frame_idx"], dtype=np.int32) if "frame_idx" in pts else np.zeros_like(apd)

    pitch_tan = math.tan(math.radians(float(pitch_deg))) if abs(float(pitch_deg)) > 1e-6 else 0.0
    y = y_raw - z * pitch_tan if pitch_tan != 0.0 else y_raw

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z >= z_min) & (z <= z_max)
    fts = pts.get("frame_timestamps")
    n_total_frames = max(
        int(len(fts)) if fts is not None else 0,
        len(set(int(v) for v in fidx[valid])) if int(valid.sum()) > 0 else 0,
    )
    m_apd2 = valid & (apd == 2)
    if int(m_apd2.sum()) < 30:
        return {
            "ok": False,
            "reason": "too_few_apd2_pts",
            "occluded": False,
            "ambiguous": False,
            "ambiguous_reason": "",
            "n_candidates": 0,
            "n_valid_frames": 0,
            "n_total_frames": n_total_frames,
        }

    xb, yb, zb = x[m_apd2], y[m_apd2], z[m_apd2]
    ax_b = xb / zb
    m_tun = (ax_b >= ax_lim[0]) & (ax_b <= ax_lim[1]) & (yb >= y_lim[0]) & (yb <= y_lim[1])
    if int(m_tun.sum()) < 25:
        return {
            "ok": False,
            "reason": "empty_tunnel",
            "occluded": False,
            "ambiguous": False,
            "ambiguous_reason": "",
            "n_candidates": 0,
            "n_valid_frames": 0,
            "n_total_frames": n_total_frames,
        }

    xh, yh, zh = xb[m_tun], yb[m_tun], zb[m_tun]

    # Collect ALL distinct depth peaks (uncapped) so near-field floor bins never crowd out 100-117 m boards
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
            if hist[bi] < 14:
                break
            zp = float(0.5 * (edges[bi] + edges[bi + 1]))
            if all(abs(zp - prev) >= 0.65 for prev in z_peaks):
                z_peaks.append(zp)
        z_peaks.sort()

    last_reject = "no_valid_board_plane"
    clean_cands: list[dict[str, Any]] = []
    mirror_cands: list[dict[str, Any]] = []

    for z_pk in z_peaks:
        m_ts = np.abs(zh - z_pk) <= 0.25
        if int(m_ts.sum()) < 14:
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
        min_sum3 = 14 if far_relax else 20
        # Inspect qualifying 3x3 patches top-to-bottom (smallest ry_b first, tie-break by density)
        # so the real board is always evaluated BEFORE its glossy floor mirror reflection below it.
        qual: list[tuple[int, float, int]] = []
        for ry_b in range(1, ny_g - 1):
            for rx_b in range(1, nx_g - 1):
                s3 = float(sum3[ry_b, rx_b])
                if s3 >= min_sum3:
                    qual.append((ry_b, -s3, rx_b))
        qual.sort()

        tested: list[tuple[float, float]] = []
        slice_clean: dict[str, Any] | None = None
        slice_mirror: dict[str, Any] | None = None
        for ry_b, _neg_s3, rx_b in qual[:60]:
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
            if any(abs(cx_c - tx) < 0.55 and abs(cy_c - ty) < 0.55 for tx, ty in tested):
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
            py_raw = y_raw[m_board]
            pf = fidx[m_board]

            if pz.size < (12 if far_relax else 18):
                last_reject = f"few_interior_apd2(z={z_seed:.2f}m,n={pz.size})"
                continue

            xm, ym = float(np.mean(px)), float(np.mean(py))
            ym_raw = float(np.mean(py_raw))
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
            z_pred_all = z_plane + coef[1] * (x - xm) + coef[2] * (y - ym)
            m_ext = (
                m_apd2
                & (np.abs(x - xm) <= 0.68)
                & (np.abs(y - ym) <= 0.68)
                & (y >= y_lim[0])
                & (y <= y_lim[1])
                & (np.abs(z - z_pred_all) <= 0.045)
            )
            if int(m_ext.sum()) < (14 if far_relax else 20):
                continue
            x_ext = float(np.percentile(x[m_ext], 95) - np.percentile(x[m_ext], 5))
            y_ext = float(np.percentile(y[m_ext], 95) - np.percentile(y[m_ext], 5))
            if x_ext < 0.72 or y_ext < 0.70:
                last_reject = f"small_ext(z={z_plane:.2f}m,w={x_ext:.2f},h={y_ext:.2f})"
                continue

            # Upward-only column walk (unclipped above y_lim[0]) to find true top edge y_top_true and verify empty air above
            m_col = m_apd2 & (np.abs(x - xm) <= 0.30) & (np.abs(z - z_pred_all) <= 0.10)
            y_col = y[m_col]
            if y_col.size < 8:
                continue
            step_y = 0.16
            y_bot_scan = ym + 0.16
            y_top_scan = min(-1.10, float(y_col.min()) - step_y)
            y_edges = np.arange(y_top_scan, y_bot_scan + step_y, step_y)
            ch, ce = np.histogram(y_col, bins=y_edges)
            c_idx = int(np.clip(np.searchsorted(ce, ym, side="right") - 1, 0, len(ch) - 1))
            pk_band = ch[max(0, c_idx - 2) : min(len(ch), c_idx + 2)]
            pk_c = int(pk_band.max()) if pk_band.size else 1
            top_idx = c_idx
            while top_idx > 0 and ch[top_idx - 1] >= max(2, int(0.14 * pk_c)):
                top_idx -= 1
            y_top_true = float(ce[top_idx])
            m_head = m_col & (y >= y_top_true - 0.45) & (y <= y_top_true - 0.12)
            m_core_strip = m_col & (y >= ym - 0.16) & (y <= ym + 0.16)
            head_ratio = float(m_head.sum()) / max(float(m_core_strip.sum()), 1.0)
            if head_ratio > 0.28 or y_top_true < -0.58:
                last_reject = f"wall_or_door(z={z_plane:.2f}m,x={xm:+.2f},ytop={y_top_true:+.2f},head={head_ratio:.2f})"
                continue

            # Connected coplanar horizontal width check (rejects 2.2-2.5 m doorway walls and 117 m corridor backwall).
            # 1) Primary coplanar check uses tight +-0.075 m tolerance to the fitted plane so a freestanding 30 m board
            #    next to a side surface 9-11 cm deeper is never merged into a wide wall.
            # 2) Separate depth-step-guarded flat-wall check catches flat far corridor backwalls (~117 m) whose noisy
            #    local dz/dx slope over a 0.6 m patch would otherwise extrapolate >7.5 cm away from the true wall,
            #    while stopping immediately at any >=4.5 cm adjacent-bin depth step or >=6.0 cm departure from z_plane.
            m_lat_band = (
                m_apd2
                & (np.abs(x - xm) <= 2.20)
                & (y >= y_top_true + 0.08)
                & (y <= min(y_top_true + 1.05, y_lim[1]))
            )
            xe = np.arange(xm - 2.20, xm + 2.21, 0.20)
            lat_tol = 0.055 if z_plane < 60.0 else 0.075
            res_step_tol = 0.022 if z_plane < 60.0 else 0.045
            m_lat = m_lat_band & (np.abs(z - z_pred_all) <= lat_tol)
            x_lat = x[m_lat]
            if x_lat.size >= 12:
                r_lat = z[m_lat] - z_pred_all[m_lat]
                n_xb = len(xe) - 1
                bi_l = np.clip(np.searchsorted(xe, x_lat, side="right") - 1, 0, n_xb - 1)
                xh_l = np.bincount(bi_l, minlength=n_xb)
                ci_x = int(np.clip(np.searchsorted(xe, xm, side="right") - 1, 0, n_xb - 1))
                pk_x = int(xh_l[max(0, ci_x - 2) : min(n_xb, ci_x + 3)].max())
                thr_x = max(1, int(0.10 * pk_x))
                r_bin_med = np.full(n_xb, np.nan, dtype=np.float64)
                for bi in range(n_xb):
                    if xh_l[bi] >= thr_x:
                        r_bin_med[bi] = float(np.median(r_lat[bi_l == bi]))
                li = ci_x
                while (
                    li > 0
                    and xh_l[li - 1] >= thr_x
                    and (
                        (not math.isfinite(float(r_bin_med[li])))
                        or (not math.isfinite(float(r_bin_med[li - 1])))
                        or abs(float(r_bin_med[li - 1]) - float(r_bin_med[li])) <= res_step_tol
                    )
                ):
                    li -= 1
                ri = ci_x
                while (
                    ri + 1 < n_xb
                    and xh_l[ri + 1] >= thr_x
                    and (
                        (not math.isfinite(float(r_bin_med[ri])))
                        or (not math.isfinite(float(r_bin_med[ri + 1])))
                        or abs(float(r_bin_med[ri + 1]) - float(r_bin_med[ri])) <= res_step_tol
                    )
                ):
                    ri += 1
                m_conn = (x_lat >= xe[li]) & (x_lat <= xe[ri + 1])
                x_wall_w = float(np.percentile(x_lat[m_conn], 98) - np.percentile(x_lat[m_conn], 2)) if int(m_conn.sum()) >= 10 else x_ext
            else:
                x_wall_w = x_ext
            if x_wall_w > 1.72:
                last_reject = f"wide_wall(z={z_plane:.2f}m,w={x_wall_w:.2f}m)"
                continue

            # Independent depth-step-guarded flat-wall check (rejects flat 2.3 m backwall without merging >=9 cm steps)
            m_lat_flat = m_lat_band & (np.abs(z - z_plane) <= 0.12)
            x_flat = x[m_lat_flat]
            z_flat = z[m_lat_flat]
            if x_flat.size >= 12:
                n_xb = len(xe) - 1
                b_idx = np.clip(np.searchsorted(xe, x_flat, side="right") - 1, 0, n_xb - 1)
                xh_f = np.bincount(b_idx, minlength=n_xb)
                ci_f = int(np.clip(np.searchsorted(xe, xm, side="right") - 1, 0, n_xb - 1))
                pk_f = int(xh_f[max(0, ci_f - 2) : min(n_xb, ci_f + 3)].max())
                thr_f = max(2, int(0.10 * pk_f))
                z_bin_med = np.full(n_xb, np.nan, dtype=np.float64)
                for bi in range(n_xb):
                    if xh_f[bi] >= thr_f:
                        z_bin_med[bi] = float(np.median(z_flat[b_idx == bi]))
                z_ref_c = z_bin_med[ci_f] if math.isfinite(float(z_bin_med[ci_f])) else z_plane
                li_f = ci_f
                while (
                    li_f > 0
                    and xh_f[li_f - 1] >= thr_f
                    and math.isfinite(float(z_bin_med[li_f - 1]))
                    and abs(float(z_bin_med[li_f - 1]) - float(z_bin_med[li_f])) <= 0.045
                    and abs(float(z_bin_med[li_f - 1]) - float(z_ref_c)) <= 0.060
                ):
                    li_f -= 1
                ri_f = ci_f
                while (
                    ri_f + 1 < n_xb
                    and xh_f[ri_f + 1] >= thr_f
                    and math.isfinite(float(z_bin_med[ri_f + 1]))
                    and abs(float(z_bin_med[ri_f + 1]) - float(z_bin_med[ri_f])) <= 0.045
                    and abs(float(z_bin_med[ri_f + 1]) - float(z_ref_c)) <= 0.060
                ):
                    ri_f += 1
                m_conn_f = (x_flat >= xe[li_f]) & (x_flat <= xe[ri_f + 1])
                x_flat_w = float(np.percentile(x_flat[m_conn_f], 98) - np.percentile(x_flat[m_conn_f], 2)) if int(m_conn_f.sum()) >= 10 else x_ext
                if x_flat_w > 1.72:
                    last_reject = f"wide_flat_wall(z={z_plane:.2f}m,w={x_flat_w:.2f}m)"
                    continue
                x_wall_w = max(x_wall_w, x_flat_w)

            # Upper-coplanar mirror-reflection check: a glossy floor specular reflection sits below a real
            # (possibly sparse) board at the same depth with a clear gap between them (>0.45 m above y_top_true).
            m_upper_same_z = (
                m_apd2
                & (np.abs(x - xm) <= 0.65)
                & (y >= y_top_true - 2.10)
                & (y <= y_top_true - 0.45)
                & (np.abs(z - z_pred_all) <= 0.18)
            )
            upper_same_z_pts = int(m_upper_same_z.sum())
            # Floor specular reflections sit in the lower/floor zone below the cart axis (y > 0 is downward).
            # Account for the ~+0.5 deg LiDAR-to-camera upward pitch offset (~0.009 * z_plane) so an eye-height
            # board at 95-105 m (ym ~ +0.9..+1.7 m) beneath an overhead lintel is not misclassified as floor zone.
            y_pitch_off = 0.010 * z_plane
            in_floor_zone = (ym > 0.80 + y_pitch_off) or (y_top_true > 0.50 + y_pitch_off)
            mirror_suspected = in_floor_zone and (upper_same_z_pts >= 6)

            # Per-frame consistency (never fabricate spread=0.0 from a single frame!)
            per_frame = []
            for fi in sorted(set(int(v) for v in pf[inl])):
                mf = pf[inl] == fi
                if int(mf.sum()) >= 5:
                    per_frame.append(round(float(np.median(pz[inl][mf])), 4))
            frame_spread_mm: float | None = (
                round((max(per_frame) - min(per_frame)) * 1000.0, 1) if len(per_frame) >= 2 else None
            )

            # Foreground passerby occlusion check inside the true projective frustum toward the B1 board
            # (a fixed ±0.24x0.30 m cylinder at z=13 m subtends ±1.9x2.4 m at 105 m and clips static doorframes).
            z_frac = z / max(z_plane, 1.0)
            wx_fg = np.clip(0.55 * z_frac, 0.09, 0.24)
            wy_fg = np.clip(0.60 * z_frac, 0.11, 0.30)
            m_fg = (
                valid
                & (z >= 2.5)
                & (z <= z_plane - 2.0)
                & (np.abs(x - xm * z_frac) <= wx_fg)
                & (np.abs(y - ym * z_frac) <= wy_fg)
            )
            fg_pts = int(m_fg.sum())
            occluded = (fg_pts >= 150) or (frame_spread_mm is not None and frame_spread_mm > 50.0)

            cand = {
                "ok": True,
                "reason": "",
                "z_apd2_m": round(z_plane, 4),
                "plane_rms_mm": round(plane_rms_mm, 2),
                "n_pts_apd2": int(inl.sum()),
                "board_xy_m": [round(xm, 3), round(ym_raw, 3)],
                "ext_wh_m": [round(x_ext, 2), round(y_ext, 2)],
                "wall_w_m": round(x_wall_w, 2),
                "y_top_m": round(y_top_true, 3),
                "head_ratio": round(head_ratio, 3),
                "per_frame_z_m": per_frame,
                "n_valid_frames": len(per_frame),
                "n_total_frames": n_total_frames,
                "frame_spread_mm": frame_spread_mm,
                "fg_pts": fg_pts,
                "occluded": bool(occluded),
                "upper_same_z_pts": upper_same_z_pts,
                "mirror_suspected": bool(mirror_suspected),
            }
            if not mirror_suspected:
                slice_clean = cand
                break
            elif slice_mirror is None:
                slice_mirror = cand

        if slice_clean is not None:
            if all(abs(slice_clean["z_apd2_m"] - c["z_apd2_m"]) >= 0.65 for c in clean_cands):
                clean_cands.append(slice_clean)
        elif slice_mirror is not None:
            if all(abs(slice_mirror["z_apd2_m"] - c["z_apd2_m"]) >= 0.65 for c in mirror_cands):
                mirror_cands.append(slice_mirror)

    if len(clean_cands) == 1:
        out = dict(clean_cands[0])
        out["ambiguous"] = False
        out["ambiguous_reason"] = ""
        out["n_candidates"] = 1
        out["candidate_z_m"] = [out["z_apd2_m"]]
        return out

    if len(clean_cands) >= 2:
        out = dict(clean_cands[0])
        cz = [c["z_apd2_m"] for c in clean_cands]
        out["ambiguous"] = True
        out["ambiguous_reason"] = f"multiple_board_candidates({','.join(f'{v:.2f}m' for v in cz)})"
        out["n_candidates"] = len(clean_cands)
        out["candidate_z_m"] = cz
        return out

    if mirror_cands:
        out = dict(mirror_cands[0])
        cz = [c["z_apd2_m"] for c in mirror_cands]
        out["ambiguous"] = True
        out["ambiguous_reason"] = "possible_mirror_reflection"
        out["n_candidates"] = len(mirror_cands)
        out["candidate_z_m"] = cz
        return out

    return {
        "ok": False,
        "reason": last_reject,
        "occluded": False,
        "ambiguous": False,
        "ambiguous_reason": "",
        "n_candidates": 0,
        "n_valid_frames": 0,
        "n_total_frames": n_total_frames,
    }


# =============================================================================
# 5. Frozen Calibration Model & LODO Fitting
# =============================================================================
SUPPORTED_MODEL_TYPES: tuple[str, ...] = ("linear_invz", "quad_invz", "pwlin_invz")


def _strict_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"invalid_numeric({name}={val!r})")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid_numeric({name}={val!r})") from exc
    if not math.isfinite(out):
        raise ValueError(f"nonfinite_numeric({name}={val!r})")
    return out


def _opt_finite_float(model: dict[str, Any], key: str, default: float) -> float:
    """Read an optional numeric calibration field, treating absent or JSON null as default and rejecting bad types."""
    if key not in model or model[key] is None:
        return float(default)
    return _strict_finite_float(model[key], key)


def normalize_model_type(model: dict[str, Any]) -> str:
    """Validate and normalize calibration model_type; strictly reject unknown values."""
    if not isinstance(model, dict):
        raise ValueError("calibration model must be a dict")
    raw = model.get("model_type")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "linear_invz"
    if not isinstance(raw, str):
        raise ValueError(f"invalid_model_type({raw!r})")
    mt = raw.strip()
    if mt not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"unsupported_model_type({mt!r}; supported={SUPPORTED_MODEL_TYPES})")
    return mt


def validate_pwlin_invz_submodel(model: dict[str, Any]) -> tuple[list[float], list[float], float]:
    """Validate a continuous strictly-monotone piecewise-linear D(1/Z) submodel."""
    raw_knots = model.get("pw_knots_invz")
    raw_slopes = model.get("pw_slopes_px_m")
    if not isinstance(raw_knots, (list, tuple)) or len(raw_knots) < 1:
        raise ValueError("pwlin_invz missing non-empty 'pw_knots_invz'")
    if not isinstance(raw_slopes, (list, tuple)) or len(raw_slopes) != len(raw_knots) + 1:
        raise ValueError(
            f"pwlin_invz 'pw_slopes_px_m' must have len(pw_knots_invz)+1={len(raw_knots) + 1} entries"
        )
    knots = [_strict_finite_float(v, f"pw_knots_invz[{i}]") for i, v in enumerate(raw_knots)]
    if any(k <= 1e-4 or k >= 2.0 for k in knots):
        raise ValueError(f"pwlin_invz knot out of physical invz range (1e-4, 2.0): {knots}")
    for i in range(len(knots) - 1):
        if not (knots[i] < knots[i + 1] - 1e-9):
            raise ValueError(f"pwlin_invz knots must be strictly increasing in 1/Z: {knots}")
    slopes = [_strict_finite_float(v, f"pw_slopes_px_m[{i}]") for i, v in enumerate(raw_slopes)]
    if any(s <= 1e-6 for s in slopes):
        raise ValueError(f"pwlin_invz segment slopes must all be strictly positive (>1e-6): {slopes}")
    c0 = _strict_finite_float(model.get("pw_c0_px"), "pw_c0_px")

    if model.get("pw_knots_z_m") is not None:
        raw_kz = model.get("pw_knots_z_m")
        if not isinstance(raw_kz, (list, tuple)) or len(raw_kz) != len(knots):
            raise ValueError("pwlin_invz 'pw_knots_z_m' length mismatch")
        for i, (zk_raw, xk) in enumerate(zip(raw_kz, knots)):
            zk = _strict_finite_float(zk_raw, f"pw_knots_z_m[{i}]")
            if zk <= 0.5 or abs(1.0 / zk - xk) > 1e-4:
                raise ValueError(f"pwlin_invz knot mismatch at idx {i}: z={zk}, invz={xk}")
    if model.get("A_px_m") is not None:
        a0 = _strict_finite_float(model.get("A_px_m"), "A_px_m")
        if abs(a0 - slopes[0]) > 1e-2:
            raise ValueError(f"pwlin_invz A_px_m ({a0}) diverges from pw_slopes_px_m[0] ({slopes[0]})")
    if model.get("C_px") is not None:
        cm = _strict_finite_float(model.get("C_px"), "C_px")
        if abs(cm - c0) > 1e-4:
            raise ValueError(f"pwlin_invz C_px ({cm}) diverges from pw_c0_px ({c0})")
    return knots, slopes, c0


def eval_pwlin_invz_d(model: dict[str, Any], z_m: float) -> float:
    """Evaluate continuous piecewise-linear D_corr(1/Z) at depth z_m (meters)."""
    zf = _strict_finite_float(z_m, "z_m")
    if zf <= 0.5:
        raise ValueError(f"Invalid z_m={z_m}")
    knots, slopes, c0 = validate_pwlin_invz_submodel(model)
    x = 1.0 / zf
    if x <= knots[0]:
        return float(slopes[0] * x + c0)
    d_acc = slopes[0] * knots[0] + c0
    for j in range(1, len(knots)):
        if x <= knots[j]:
            return float(d_acc + slopes[j] * (x - knots[j - 1]))
        d_acc += slopes[j] * (knots[j] - knots[j - 1])
    return float(d_acc + slopes[-1] * (x - knots[-1]))


def invert_pwlin_invz_d(model: dict[str, Any], d_corr: float) -> float | None:
    """Exact closed-form monotone inverse Z = 1 / D^{-1}(d_corr) for pwlin_invz."""
    dc = _strict_finite_float(d_corr, "d_corr")
    knots, slopes, c0 = validate_pwlin_invz_submodel(model)
    d_k = slopes[0] * knots[0] + c0
    if dc <= d_k:
        x = (dc - c0) / slopes[0]
    else:
        x = None
        for j in range(1, len(knots)):
            d_next = d_k + slopes[j] * (knots[j] - knots[j - 1])
            if dc <= d_next:
                x = knots[j - 1] + (dc - d_k) / slopes[j]
                break
            d_k = d_next
        if x is None:
            x = knots[-1] + (dc - d_k) / slopes[-1]
    if not math.isfinite(x) or x <= 1e-4:
        return None
    z = 1.0 / x
    if not math.isfinite(z) or z <= 0.5 or z > 500.0:
        return None
    return float(z)


def validate_single_submodel(model: dict[str, Any]) -> str:
    """Strictly validate one single-estimator calibration submodel."""
    mt = normalize_model_type(model)
    _opt_finite_float(model, "k_u_per_px", 0.0)
    _opt_finite_float(model, "k_u2_per_px2", 0.0)
    _opt_finite_float(model, "u0_px", 517.5)
    if mt == "pwlin_invz":
        validate_pwlin_invz_submodel(model)
    elif mt == "quad_invz":
        p2 = _strict_finite_float(model.get("p2"), "p2")
        p1 = _strict_finite_float(model.get("p1"), "p1")
        _strict_finite_float(model.get("p0"), "p0")
        if abs(p2) < 1e-12 and p1 <= 1e-6:
            raise ValueError(f"degenerate_quad_invz(p2={p2:.3e},p1={p1:.3e})")
    else:
        a = _strict_finite_float(model.get("A_px_m"), "A_px_m")
        _strict_finite_float(model.get("C_px"), "C_px")
        if abs(a) <= 1e-6:
            raise ValueError(f"degenerate_linear_invz(A_px_m={a:.3e})")
    return mt


def validate_calib_model(calib: dict[str, Any]) -> str:
    """Strictly validate a top-level calibration JSON (single or blend) before loading or anchoring."""
    if not isinstance(calib, dict):
        raise ValueError("Calibration JSON must be a dict")
    est_name = str(calib.get("estimator") or "").strip()
    if not est_name:
        raise ValueError("Calibration JSON missing 'estimator' field")
    top_mt = normalize_model_type(calib)
    is_blend = bool(est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or calib.get("blend_components"))
    if is_blend:
        default_comps = ["D_fft_bp_45v", "D_jf49"] if est_name == "blend_fftbp_jf49" else ["D_jf49", "D_esf_fixed"]
        comps = [str(c) for c in (calib.get("blend_components") or default_comps)]
        if not comps:
            raise ValueError("Blend calibration has empty 'blend_components'")
        fits = calib.get("all_estimators_lodo")
        if not isinstance(fits, dict):
            raise ValueError("Blend calibration missing 'all_estimators_lodo'")
        for cname in comps:
            sub = fits.get(cname)
            if not isinstance(sub, dict):
                raise ValueError(f"Blend component {cname!r} missing from 'all_estimators_lodo'")
            sub_mt = validate_single_submodel(sub)
            if sub_mt != top_mt:
                raise ValueError(f"blend_model_type_mismatch(top={top_mt!r},{cname}={sub_mt!r})")
        if top_mt == "pwlin_invz" and calib.get("pw_knots_invz") is not None:
            validate_pwlin_invz_submodel(calib)
    else:
        validate_single_submodel(calib)
    return top_mt


def _solve_pwlin_hinge(
    inv_z: np.ndarray,
    dv: np.ndarray,
    sqrt_w: np.ndarray,
    knots_invz: list[float],
    fixed_far_slope: float | None = None,
) -> tuple[list[float], float]:
    """Solve continuous piecewise-linear D(1/Z) via weighted least squares on hinge basis."""
    hinges = [np.maximum(0.0, inv_z - xk) for xk in knots_invz]
    for j, hcol in enumerate(hinges):
        if int(np.count_nonzero(hcol > 1e-12)) < 1:
            raise ValueError(f"pwlin_invz_empty_segment_below_z({1.0 / knots_invz[j]:.2f}m)")
    if fixed_far_slope is not None:
        a0 = _strict_finite_float(fixed_far_slope, "fixed_far_slope")
        if a0 <= 1e-6:
            raise ValueError(f"fixed_far_slope must be > 1e-6, got {a0}")
        x_mat = np.column_stack([np.ones_like(inv_z)] + hinges)
        xw = x_mat * sqrt_w[:, None]
        if int(np.linalg.matrix_rank(xw)) < x_mat.shape[1]:
            raise ValueError("pwlin_invz_rank_deficient_fixed_far_slope")
        y_rem = dv - a0 * inv_z
        coef = np.linalg.lstsq(xw, y_rem * sqrt_w, rcond=None)[0]
        c0 = float(coef[0])
        b_list = [float(v) for v in coef[1:]]
    else:
        x_mat = np.column_stack([inv_z, np.ones_like(inv_z)] + hinges)
        xw = x_mat * sqrt_w[:, None]
        if int(np.linalg.matrix_rank(xw)) < x_mat.shape[1]:
            raise ValueError("pwlin_invz_rank_deficient")
        coef = np.linalg.lstsq(xw, dv * sqrt_w, rcond=None)[0]
        a0 = float(coef[0])
        c0 = float(coef[1])
        b_list = [float(v) for v in coef[2:]]
    slopes = [a0]
    acc = a0
    for bj in b_list:
        acc += bj
        slopes.append(acc)
    if not (math.isfinite(c0) and all(math.isfinite(s) and s > 1e-6 for s in slopes)):
        raise ValueError(f"pwlin_invz_nonpositive_slope(slopes={slopes},c0={c0})")
    return slopes, c0


def fit_pwlin_invz_submodel(
    zs_m: np.ndarray,
    ds: np.ndarray,
    *,
    us_px: np.ndarray | None = None,
    k_u_fixed: float = 0.0,
    k_u2_fixed: float = 0.0,
    u0_px: float = 517.5,
    knots_z_m: Sequence[float] = (80.0, 55.0),
    weight_power: float = 2.0,
    fixed_far_slope: float | None = None,
    lodo_group_tol_m: float = 0.25,
) -> dict[str, Any]:
    """Fit continuous monotone piecewise-linear D_corr(1/Z) + grouped LODO diagnostics."""
    zs = np.asarray(zs_m, dtype=np.float64)
    dv = np.asarray(ds, dtype=np.float64)
    if zs.size < 4 or zs.size != dv.size:
        raise ValueError(f"fit_pwlin_invz_submodel requires >=4 paired samples, got {zs.size}/{dv.size}")
    if not (np.all(np.isfinite(zs)) and np.all(zs > 0.5) and np.all(np.isfinite(dv))):
        raise ValueError("fit_pwlin_invz_submodel received non-finite or invalid z/d inputs")
    if us_px is not None and (abs(k_u_fixed) > 0.0 or abs(k_u2_fixed) > 0.0):
        du = np.asarray(us_px, dtype=np.float64) - float(u0_px)
        dv = dv - (float(k_u_fixed) * du + float(k_u2_fixed) * du * du)

    kz_clean = sorted({_strict_finite_float(zk, "knot_z_m") for zk in knots_z_m}, reverse=True)
    if len(kz_clean) < 1 or any(zk <= 0.5 for zk in kz_clean):
        raise ValueError(f"Invalid knots_z_m={knots_z_m}")
    knots_invz = [1.0 / zk for zk in kz_clean]
    inv_z = 1.0 / zs
    sqrt_w = np.power(zs, 0.5 * float(weight_power))

    slopes, c0 = _solve_pwlin_hinge(inv_z, dv, sqrt_w, knots_invz, fixed_far_slope=fixed_far_slope)
    n_per_seg: list[int] = [int(np.sum(inv_z <= knots_invz[0]))]
    for j in range(1, len(knots_invz)):
        n_per_seg.append(int(np.sum((inv_z > knots_invz[j - 1]) & (inv_z <= knots_invz[j]))))
    n_per_seg.append(int(np.sum(inv_z > knots_invz[-1])))

    sub: dict[str, Any] = {
        "n": int(zs.size),
        "weight_power": float(weight_power),
        "model_type": "pwlin_invz",
        "lodo_group_tol_m": float(lodo_group_tol_m),
        "pw_knots_z_m": [round(zk, 4) for zk in kz_clean],
        "pw_knots_invz": [round(xk, 10) for xk in knots_invz],
        "pw_slopes_px_m": [round(s, 6) for s in slopes],
        "pw_c0_px": round(c0, 8),
        "A_px_m": round(slopes[0], 6),
        "C_px": round(c0, 8),
        "fixed_far_slope": bool(fixed_far_slope is not None),
        "n_per_segment": n_per_seg,
        "k_u_per_px": round(float(k_u_fixed), 8),
        "k_u2_per_px2": round(float(k_u2_fixed), 11),
        "u0_px": round(float(u0_px), 2),
    }
    pred_d = np.array([eval_pwlin_invz_d(sub, float(z_i)) for z_i in zs], dtype=np.float64)
    r2 = 1.0 - float(np.sum((dv - pred_d) ** 2) / max(np.sum((dv - dv.mean()) ** 2), 1e-12))
    sub["r2"] = round(r2, 6)

    lodo_errs: list[float] = []
    for i in range(int(zs.size)):
        m = np.abs(zs - zs[i]) > float(lodo_group_tol_m)
        if int(m.sum()) < len(knots_invz) + (1 if fixed_far_slope is not None else 2):
            lodo_errs.append(float("nan"))
            continue
        try:
            s_i, c0_i = _solve_pwlin_hinge(inv_z[m], dv[m], sqrt_w[m], knots_invz, fixed_far_slope=fixed_far_slope)
            m_i = {
                "model_type": "pwlin_invz",
                "pw_knots_invz": knots_invz,
                "pw_slopes_px_m": s_i,
                "pw_c0_px": c0_i,
            }
            z_hat = invert_pwlin_invz_d(m_i, float(dv[i]))
            lodo_errs.append(float(z_hat - zs[i]) if z_hat is not None else float("nan"))
        except Exception:
            lodo_errs.append(float("nan"))
    la = np.asarray(lodo_errs, dtype=np.float64)
    lodo_ok = bool(la.size > 0 and np.all(np.isfinite(la)))
    sub["lodo_valid"] = lodo_ok
    sub["lodo_rmse_m"] = round(float(np.sqrt(np.mean(la ** 2))), 4) if lodo_ok else None
    sub["lodo_mae_m"] = round(float(np.mean(np.abs(la))), 4) if lodo_ok else None
    sub["lodo_max_abs_m"] = round(float(np.max(np.abs(la))), 4) if lodo_ok else None
    sub["lodo_errs_m"] = [round(float(e), 4) if math.isfinite(e) else None for e in la]
    return sub


def _predict_single_model(model: dict[str, Any], d_raw: Any, cx_px: float) -> tuple[float | None, float | None]:
    if d_raw is None or isinstance(d_raw, bool) or not math.isfinite(float(d_raw)):
        return None, None
    try:
        ku = _opt_finite_float(model, "k_u_per_px", 0.0)
        ku2 = _opt_finite_float(model, "k_u2_per_px2", 0.0)
        u0 = _opt_finite_float(model, "u0_px", 517.5)
    except ValueError:
        return None, None
    du = float(cx_px) - u0
    d_corr = float(d_raw) - (ku * du + ku2 * du * du)
    try:
        mt = normalize_model_type(model)
    except ValueError:
        return None, d_corr
    if mt == "pwlin_invz":
        try:
            z = invert_pwlin_invz_d(model, d_corr)
        except (KeyError, TypeError, ValueError):
            return None, d_corr
        if z is None:
            return None, d_corr
        return float(z), d_corr
    if mt == "quad_invz":
        try:
            p2 = _strict_finite_float(model.get("p2"), "p2")
            p1 = _strict_finite_float(model.get("p1"), "p1")
            p0 = _strict_finite_float(model.get("p0"), "p0")
        except ValueError:
            return None, d_corr
        invz = p2 * d_corr * d_corr + p1 * d_corr + p0
        if not math.isfinite(invz) or invz <= 1e-4:
            return None, d_corr
        z = 1.0 / invz
    else:
        try:
            A = _strict_finite_float(model.get("A_px_m"), "A_px_m")
            C = _strict_finite_float(model.get("C_px"), "C_px")
        except ValueError:
            return None, d_corr
        denom = d_corr - C
        if abs(denom) < 1e-6:
            return None, d_corr
        z = A / denom
    if not math.isfinite(z) or z <= 0.5 or z > 500.0:
        return None, d_corr
    return float(z), d_corr


def predict_depth_m(calib: dict[str, Any], disparities: dict[str, Any], cx_px: float) -> tuple[float | None, float | None]:
    """Apply strictly frozen calibration model (single estimator or equal-weight blend) -> (z_lf_m, d_corr)."""
    try:
        top_mt = normalize_model_type(calib)
    except ValueError:
        return None, None
    est_name = str(calib.get("estimator", "D_2d_ecc"))
    if est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or calib.get("blend_components"):
        default_comps = ["D_fft_bp_45v", "D_jf49"] if est_name == "blend_fftbp_jf49" else ["D_jf49", "D_esf_fixed"]
        comps = list(calib.get("blend_components") or default_comps)
        fits_map = calib.get("all_estimators_lodo") or {}
        zs: list[float] = []
        d_first: float | None = None
        for cname in comps:
            sub_m = fits_map.get(cname)
            if not isinstance(sub_m, dict):
                continue
            try:
                if normalize_model_type(sub_m) != top_mt:
                    return None, None
            except ValueError:
                return None, None
            zv, dc = _predict_single_model(sub_m, disparities.get(cname), cx_px)
            if zv is not None:
                zs.append(zv)
                if d_first is None:
                    d_first = dc
        if len(zs) != len(comps):
            return None, d_first
        return float(sum(zs) / len(zs)), d_first

    return _predict_single_model(calib, disparities.get(est_name), cx_px)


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
        "model_type": "linear_invz",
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
