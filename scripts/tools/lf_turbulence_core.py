"""Core computation, DIMM seeing metrics, vibration separation, and 6-panel reporting
for standalone light-field turbulence observation (MARS-6500 9x9 & 13x13).

Pure calculation & offline analysis module (zero camera SDK / HTTP dependencies):
  - UnifiedLattice: supports both active cameras (CFR24070002 9x9 upright; CFR24070004 13x13 flip180),
    auto-loading real mla_centers / white_net / master_dark when available and gracefully falling back
    to nominal pitch-locked lattice when shooting at a new zoom/focus without paired white.
  - Fast real-time pathway (<30 ms/frame):
      * 10x enhanced diverging-colormap frame-diff panel (I(t) - I_ref) for Far & Near ROIs
      * Global center-view shift (dx, dy) + non-rigid half-frame differential stretch (diff_LR, diff_TB)
      * Fast 4-view orthogonal outer-ring ECC -> D_fast, DIMM longitudinal/transverse diff
  - Full offline session analysis (from lossless 16-bit RAW ROI crops):
      * Full valid sub-aperture 2D ECC across all pupil rings (9x9: 44 views r<=3.61; 13x13: 80 views r<=5.0)
      * Per-ring disparity jitter, DIMM r0 & Cn^2, autocorrelation time tau_c, temporal convergence sigma(T)
      * Multi-depth common-mode correlation corr(D_far, D_near) (separates lens internal VR/focus shift)
      * 6-panel diagnostic figure (turbulence_report.png) with pure observable titles
  - SyntheticTurbulenceGenerator: deterministic mock light-field frame generator for end-to-end verification
    of pure turbulence, rigid camera shake, and common-mode VR defocus separation.
"""
from __future__ import annotations

import concurrent.futures
import csv
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import struct
from typing import Any

import cv2
import numpy as np


# =============================================================================
# 1. Camera Profiles & Unified Lattice (9x9 & 13x13)
# =============================================================================
@dataclasses.dataclass(frozen=True)
class CameraProfile:
    name: str
    sn: str
    mla_n: int
    flip180: bool
    pitch_um: float
    pixel_um: float
    nominal_pitch_px: float
    default_f_mm: float
    default_dark_adu: float
    fast_ring: int
    full_max_axis: int
    full_max_r2: int
    subap_step_mm: float  # nominal entrance pupil sub-aperture spacing at F2.8

    @property
    def view_px_rad(self) -> float:
        return (self.pitch_um * 1e-6) / (self.default_f_mm * 1e-3)

    @property
    def nominal_A_px_m(self) -> float:
        # Nominal disparity slope A = (f * B_step) / pitch_ml in [view_px * m / ang_idx]
        return (self.default_f_mm * 1e-3) * (self.subap_step_mm * 1e-3) / (self.pitch_um * 1e-6)


PROFILE_9X9 = CameraProfile(
    name="MARS-6500 9x9",
    sn="CFR24070002",
    mla_n=9,
    flip180=False,
    pitch_um=28.8,
    pixel_um=3.2,
    nominal_pitch_px=9.0017,
    default_f_mm=178.0,
    default_dark_adu=94.5,
    fast_ring=3,
    full_max_axis=3,
    full_max_r2=13,  # r <= 3.61 (45 views incl center -> 44 off-center, zero boundary crosstalk)
    subap_step_mm=6.3,
)

PROFILE_13X13 = CameraProfile(
    name="MARS-6500 13x13",
    sn="CFR24070004",
    mla_n=13,
    flip180=True,
    pitch_um=41.6,
    pixel_um=3.2,
    nominal_pitch_px=13.015,
    default_f_mm=190.0,
    default_dark_adu=80.2,
    fast_ring=5,
    full_max_axis=5,
    full_max_r2=25,  # r <= 5.0 (81 views incl center -> 80 off-center)
    subap_step_mm=5.2,
)


def profile_for_sn(sn: str | None, fallback_mla: int = 9) -> CameraProfile:
    s = (sn or "").strip().upper()
    if s == PROFILE_13X13.sn:
        return PROFILE_13X13
    if s == PROFILE_9X9.sn:
        return PROFILE_9X9
    return PROFILE_13X13 if int(fallback_mla) == 13 else PROFILE_9X9


class UnifiedLattice:
    """Upright microlens lattice supporting both 9x9 (flip180=False) and 13x13 (flip180=True)."""

    def __init__(
        self,
        centers_yx: np.ndarray,
        profile: CameraProfile,
        source_label: str = "centers_file",
    ):
        c = np.asarray(centers_yx, dtype=np.float64)
        if c.ndim != 3 or c.shape[2] != 2:
            raise ValueError(f"centers_yx must have shape (nr, nc, 2), got {c.shape}")
        self.profile = profile
        self.flip180 = bool(profile.flip180)
        self.source_label = source_label
        self.nr, self.nc = int(c.shape[0]), int(c.shape[1])

        # Upright-indexed native raw coordinates (cx, cy) so remap yields upright views directly
        if self.flip180:
            self.cy = np.ascontiguousarray(c[..., 0][::-1, ::-1], dtype=np.float32)
            self.cx = np.ascontiguousarray(c[..., 1][::-1, ::-1], dtype=np.float32)
        else:
            self.cy = np.ascontiguousarray(c[..., 0], dtype=np.float32)
            self.cx = np.ascontiguousarray(c[..., 1], dtype=np.float32)

        rr, cc = np.indices((self.nr, self.nc), dtype=np.float64)
        des = np.column_stack([np.ones(rr.size), cc.ravel(), rr.ravel()])
        bx = np.linalg.lstsq(des, c[..., 1].ravel(), rcond=None)[0]
        by = np.linalg.lstsq(des, c[..., 0].ravel(), rcond=None)[0]
        cu_nat = np.array([bx[1], by[1]], dtype=np.float64)
        ru_nat = np.array([bx[2], by[2]], dtype=np.float64)
        self.pitch_x = float(np.linalg.norm(cu_nat))
        self.pitch_y = float(np.linalg.norm(ru_nat))
        # Unit raw vectors along upright +u (right) and +v (down)
        self.ux_raw = (-cu_nat if self.flip180 else cu_nat) / max(self.pitch_x, 1e-6)
        self.uy_raw = (-ru_nat if self.flip180 else ru_nat) / max(self.pitch_y, 1e-6)

        # Full valid sub-aperture list (dv, du)
        ax = int(profile.full_max_axis)
        r2m = int(profile.full_max_r2)
        self.full_offsets: list[tuple[int, int]] = [
            (dv, du)
            for dv in range(-ax, ax + 1)
            for du in range(-ax, ax + 1)
            if dv * dv + du * du <= r2m
        ]
        self.full_center_idx = self.full_offsets.index((0, 0))
        self.full_uv = np.array([[du, dv] for (dv, du) in self.full_offsets], dtype=np.float64)

        # Fast 5-view orthogonal list: center + (-R,0), (+R,0), (0,-R), (0,+R)
        rf = int(profile.fast_ring)
        self.fast_offsets: list[tuple[int, int]] = [
            (0, 0),
            (0, -rf),
            (0, +rf),
            (-rf, 0),
            (+rf, 0),
        ]
        self.fast_ring = rf

    @classmethod
    def nominal(cls, raw_hw: tuple[int, int], profile: CameraProfile) -> "UnifiedLattice":
        h, w = int(raw_hw[0]), int(raw_hw[1])
        p = float(profile.nominal_pitch_px)
        margin = int(math.ceil(profile.mla_n * 0.5)) + 2
        ys = np.arange(margin, h - margin, p, dtype=np.float64)
        xs = np.arange(margin, w - margin, p, dtype=np.float64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        centers = np.stack([yy, xx], axis=-1)
        return cls(centers, profile, source_label="nominal_pitch_fallback")

    def clamp_roi(self, roi_box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        y0, y1, x0, x1 = [int(v) for v in roi_box]
        y0, y1 = min(y0, y1), max(y0, y1)
        x0, x1 = min(x0, x1), max(x0, x1)
        y0 = max(0, min(self.nr - 16, y0))
        x0 = max(0, min(self.nc - 16, x0))
        y1 = max(y0 + 16, min(self.nr, y1))
        x1 = max(x0 + 16, min(self.nc, x1))
        return y0, y1, x0, x1

    def roi_raw_box(self, roi_box: tuple[int, int, int, int], raw_hw: tuple[int, int]) -> tuple[int, int, int, int]:
        y0, y1, x0, x1 = self.clamp_roi(roi_box)
        cx_c = self.cx[y0:y1, x0:x1]
        cy_c = self.cy[y0:y1, x0:x1]
        pad = int(self.profile.full_max_axis) + 5
        rx0 = max(0, int(math.floor(float(cx_c.min()))) - pad)
        rx1 = min(int(raw_hw[1]), int(math.ceil(float(cx_c.max()))) + pad + 1)
        ry0 = max(0, int(math.floor(float(cy_c.min()))) - pad)
        ry1 = min(int(raw_hw[0]), int(math.ceil(float(cy_c.max()))) + pad + 1)
        return ry0, ry1, rx0, rx1

    def decode_center_view_full(
        self,
        raw_u16: np.ndarray,
        dark_f32: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Fast full-frame upright center view (0, 0) as float32."""
        arr = raw_u16.astype(np.float32, copy=False)
        if dark_f32 is not None:
            if np.ndim(dark_f32) == 0:
                arr = arr - float(dark_f32)
            elif dark_f32.shape == arr.shape:
                arr = arr - dark_f32
        return cv2.remap(arr, self.cx, self.cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def decode_views_from_raw_crop(
        self,
        raw_crop_u16: np.ndarray,
        raw_box: tuple[int, int, int, int],
        roi_box: tuple[int, int, int, int],
        offsets: list[tuple[int, int]],
        dark_f32: np.ndarray | float | None = None,
        white_net_f32: np.ndarray | None = None,
        min_gain_ratio: float = 0.50,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode upright sub-aperture views (V, h, w) directly from a native raw crop."""
        ry0, ry1, rx0, rx1 = [int(v) for v in raw_box]
        y0, y1, x0, x1 = self.clamp_roi(roi_box)
        cx_loc = self.cx[y0:y1, x0:x1] - float(rx0)
        cy_loc = self.cy[y0:y1, x0:x1] - float(ry0)

        crop_f = raw_crop_u16.astype(np.float32, copy=True)
        if dark_f32 is not None:
            if np.ndim(dark_f32) == 0:
                crop_f -= float(dark_f32)
            elif dark_f32.shape == crop_f.shape:
                crop_f -= dark_f32
            elif dark_f32.shape[0] >= ry1 and dark_f32.shape[1] >= rx1:
                crop_f -= dark_f32[ry0:ry1, rx0:rx1]

        w_crop = None
        if white_net_f32 is not None:
            if white_net_f32.shape == crop_f.shape:
                w_crop = white_net_f32
            elif white_net_f32.shape[0] >= ry1 and white_net_f32.shape[1] >= rx1:
                w_crop = white_net_f32[ry0:ry1, rx0:rx1]

        h, w = y1 - y0, x1 - x0
        n_v = len(offsets)
        views = np.empty((n_v, h, w), dtype=np.float32)
        valid = np.ones((n_v, h, w), dtype=bool)

        w_ref = None
        if w_crop is not None:
            w0 = cv2.remap(w_crop, cx_loc, cy_loc, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_ref = np.maximum(w0, 1.0)

        for k, (dv, du) in enumerate(offsets):
            dx_r = float(du) * self.ux_raw[0] + float(dv) * self.uy_raw[0]
            dy_r = float(du) * self.ux_raw[1] + float(dv) * self.uy_raw[1]
            mx = (cx_loc + dx_r).astype(np.float32, copy=False)
            my = (cy_loc + dy_r).astype(np.float32, copy=False)
            v_raw = cv2.remap(crop_f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if w_crop is not None and w_ref is not None:
                wv = cv2.remap(w_crop, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ratio = wv / w_ref
                valid[k] = (wv > 5.0) & (ratio >= min_gain_ratio)
                views[k] = np.where(valid[k], v_raw / np.maximum(wv, 1.0), v_raw / w_ref)
            else:
                views[k] = v_raw
        return views, valid


# =============================================================================
# 2. Sub-Pixel 2D ECC, Non-Rigid Half-Frame Check & Real-Time Metrics
# =============================================================================
def _inner_mask(h: int, w: int, margin: int = 3) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    my = min(margin, max(1, h // 8))
    mx = min(margin, max(1, w // 8))
    m[my : h - my, mx : w - mx] = 255
    return m


def ecc_shift_2d(
    ref: np.ndarray,
    mov: np.ndarray,
    mask_u8: np.ndarray | None = None,
    max_iter: int = 35,
    eps: float = 1e-4,
    max_shift: float = 10.0,
) -> tuple[float, float, float]:
    """Sub-pixel translation (dx, dy) such that mov(x + dx, y + dy) ~= ref(x, y).

    Matches b1_9x9_core._ecc_shift_2d sign convention:
      If mov shifted right by +s pixels relative to ref, dx = +s.
    """
    h, w = ref.shape
    if h < 12 or w < 12:
        return float("nan"), float("nan"), float("nan")
    if mask_u8 is None:
        mask_u8 = _inner_mask(h, w, margin=3)
    m = mask_u8 > 0
    r_m = ref[m]
    v_m = mov[m]
    r_s = float(np.std(r_m))
    v_s = float(np.std(v_m))
    if r_s < 1e-5 or v_s < 1e-5:
        return float("nan"), float("nan"), float("nan")

    r_n = ((ref - float(np.mean(r_m))) / r_s).astype(np.float32)
    v_n = ((mov - float(np.mean(v_m))) / v_s).astype(np.float32)

    # Fast coarse check via phase correlation
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    (sx, sy), _ = cv2.phaseCorrelate(r_n * win, v_n * win)
    if not (math.isfinite(sx) and math.isfinite(sy)) or abs(sx) > max_shift or abs(sy) > max_shift:
        sx, sy = 0.0, 0.0

    W = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(max_iter), float(eps))
    try:
        cc, W = cv2.findTransformECC(r_n, v_n, W, cv2.MOTION_TRANSLATION, crit, inputMask=mask_u8, gaussFiltSize=3)
        dx, dy = float(W[0, 2]), float(W[1, 2])
        if not (math.isfinite(dx) and math.isfinite(dy)) or abs(dx) > max_shift or abs(dy) > max_shift:
            return float("nan"), float("nan"), float("nan")
        return dx, dy, float(cc)
    except cv2.error:
        return float(sx), float(sy), 0.0


def measure_nonrigid_halves(ref_ctr: np.ndarray, cur_ctr: np.ndarray) -> dict[str, float]:
    """Measure global shift and Left-vs-Right / Top-vs-Bottom differential stretch.

    De-shifts cur_ctr by (-global_dx, -global_dy) before half-ROI comparison so rigid
    camera/tripod/target translation cannot leak through ROI boundary clipping.
    """
    h, w = ref_ctr.shape
    dx, dy, cc = ecc_shift_2d(ref_ctr, cur_ctr, max_iter=35, eps=1e-5)
    out = {
        "global_dx": dx,
        "global_dy": dy,
        "global_cc": cc,
        "diff_lr_x": float("nan"),
        "diff_lr_y": float("nan"),
        "diff_tb_x": float("nan"),
        "diff_tb_y": float("nan"),
    }
    if not (math.isfinite(dx) and math.isfinite(dy) and cc > 0.45):
        return out

    # Align cur_ctr back onto ref_ctr to remove rigid translation cleanly
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    aligned = cv2.warpAffine(
        cur_ctr.astype(np.float32), M, (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if w >= 36:
        mid = w // 2
        lx, ly, lcc = ecc_shift_2d(ref_ctr[:, :mid], aligned[:, :mid], max_iter=30, eps=1e-5)
        rx, ry, rcc = ecc_shift_2d(ref_ctr[:, mid:], aligned[:, mid:], max_iter=30, eps=1e-5)
        if lcc > 0.5 and rcc > 0.5 and math.isfinite(lx) and math.isfinite(rx):
            out["diff_lr_x"] = rx - lx
            out["diff_lr_y"] = ry - ly
    if h >= 36:
        mid = h // 2
        tx, ty, tcc = ecc_shift_2d(ref_ctr[:mid, :], aligned[:mid, :], max_iter=30, eps=1e-5)
        bx, by, bcc = ecc_shift_2d(ref_ctr[mid:, :], aligned[mid:, :], max_iter=30, eps=1e-5)
        if tcc > 0.5 and bcc > 0.5 and math.isfinite(tx) and math.isfinite(bx):
            out["diff_tb_x"] = bx - tx
            out["diff_tb_y"] = by - ty
    return out


def measure_fast_4view_roi(
    views_5: np.ndarray,
    fast_ring: int,
    ref_ctr: np.ndarray | None = None,
) -> dict[str, float]:
    """Fast 5-view metrics: [center, (-R,0), (+R,0), (0,-R), (0,+R)].

    Computes:
      - D_u, D_v, D_iso (immune to rigid camera/target translation)
      - DIMM differential motions: dimm_lon_x, dimm_trn_x, dimm_lon_y, dimm_trn_y (view px)
      - global_dx, global_dy relative to ref_ctr (if supplied)
    """
    ctr = views_5[0]
    h, w = ctr.shape
    mask = _inner_mask(h, w, margin=3)

    # Shifts of (-R,0), (+R,0), (0,-R), (0,+R) relative to center
    dx_m, dy_m, cc_m = ecc_shift_2d(ctr, views_5[1], mask, max_iter=25)  # (-R, 0)
    dx_p, dy_p, cc_p = ecc_shift_2d(ctr, views_5[2], mask, max_iter=25)  # (+R, 0)
    dx_t, dy_t, cc_t = ecc_shift_2d(ctr, views_5[3], mask, max_iter=25)  # (0, -R)
    dx_b, dy_b, cc_b = ecc_shift_2d(ctr, views_5[4], mask, max_iter=25)  # (0, +R)

    r = float(fast_ring)
    # Sign convention: dx(+R,0) = -R*D, dx(-R,0) = +R*D => D_u = -(dx_p - dx_m) / (2*R)
    ok_u = cc_m > 0.45 and cc_p > 0.45 and math.isfinite(dx_m) and math.isfinite(dx_p)
    ok_v = cc_t > 0.45 and cc_b > 0.45 and math.isfinite(dy_t) and math.isfinite(dy_b)
    D_u = -(dx_p - dx_m) / (2.0 * r) if ok_u else float("nan")
    D_v = -(dy_b - dy_t) / (2.0 * r) if ok_v else float("nan")
    if ok_u and ok_v:
        D_iso = 0.5 * (D_u + D_v)
    elif ok_u:
        D_iso = D_u
    elif ok_v:
        D_iso = D_v
    else:
        D_iso = float("nan")

    dimm_lon_x = (dx_p - dx_m) if ok_u else float("nan")
    dimm_trn_x = (dy_p - dy_m) if ok_u else float("nan")
    dimm_lon_y = (dy_b - dy_t) if ok_v else float("nan")
    dimm_trn_y = (dx_b - dx_t) if ok_v else float("nan")

    gdx = gdy = gcc = float("nan")
    diff_rms_pct = float("nan")
    if ref_ctr is not None and ref_ctr.shape == ctr.shape:
        gdx, gdy, gcc = ecc_shift_2d(ref_ctr, ctr, mask, max_iter=25)
        span = max(float(np.percentile(ref_ctr, 95) - np.percentile(ref_ctr, 5)), 1e-4)
        diff_rms_pct = float(np.sqrt(np.mean(((ctr - ref_ctr) / span) ** 2))) * 100.0

    return {
        "D_iso": D_iso,
        "D_u": D_u,
        "D_v": D_v,
        "dimm_lon_x": dimm_lon_x,
        "dimm_trn_x": dimm_trn_x,
        "dimm_lon_y": dimm_lon_y,
        "dimm_trn_y": dimm_trn_y,
        "global_dx": gdx,
        "global_dy": gdy,
        "global_cc": gcc,
        "diff_rms_pct": diff_rms_pct,
        "min_view_cc": float(np.nanmin([cc_m, cc_p, cc_t, cc_b])),
    }


# =============================================================================
# 3. Diverging Colormap Frame-Diff Rendering (10x Visual Amplification)
# =============================================================================
def _build_rdbu_lut() -> np.ndarray:
    """256x3 uint8 BGR LUT: blue (negative) -> white (0) -> red (positive)."""
    x = np.linspace(-1.0, 1.0, 256)
    r = np.where(x >= 0, 255.0 - 45.0 * x, 255.0 + 220.0 * x)
    g = np.where(x >= 0, 255.0 - 215.0 * x, 255.0 + 185.0 * x)
    b = np.where(x >= 0, 255.0 - 215.0 * x, 255.0 + 35.0 * x)
    bgr = np.stack([b, g, r], axis=-1)
    return np.clip(np.round(bgr), 0, 255).astype(np.uint8)


RDBU_BGR_LUT = _build_rdbu_lut()


def render_diff_tile_bgr(
    cur_ctr: np.ndarray,
    ref_ctr: np.ndarray,
    vmax_pct: float = 10.0,
    out_size: tuple[int, int] = (320, 320),
    title: str = "",
    border_bgr: tuple[int, int, int] = (60, 60, 220),
    sat_px: int = 0,
) -> tuple[np.ndarray, float]:
    """Render diverging blue-white-red enhanced frame diff (I(t) - I_ref) / contrast."""
    span = max(float(np.percentile(ref_ctr, 95) - np.percentile(ref_ctr, 5)), 1e-4)
    diff_pct = (cur_ctr.astype(np.float32) - ref_ctr.astype(np.float32)) / span * 100.0
    rms_pct = float(np.sqrt(np.mean(diff_pct * diff_pct)))
    norm = np.clip(diff_pct / max(float(vmax_pct), 1.0), -1.0, 1.0)
    idx = np.clip(np.round((norm + 1.0) * 127.5), 0, 255).astype(np.uint8)
    bgr = RDBU_BGR_LUT[idx]

    ow, oh = int(out_size[0]), int(out_size[1])
    h, w = bgr.shape[:2]
    scale = min(ow / max(w, 1), oh / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_NEAREST if scale > 1.5 else cv2.INTER_AREA
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)

    canvas = np.full((oh + 30, ow, 3), 245, dtype=np.uint8)
    ox = (ow - nw) // 2
    oy = 30 + (oh - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    cv2.rectangle(canvas, (ox, oy), (ox + nw - 1, oy + nh - 1), border_bgr, 2)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (ow, 28), (248, 250, 252), -1)
    hdr = f"{title}  RMS={rms_pct:.2f}%  (+/-{vmax_pct:.0f}%)"
    if sat_px > 0:
        hdr += f"  SAT={sat_px}"
    cv2.putText(canvas, hdr, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 41, 59), 1, cv2.LINE_AA)
    return canvas, rms_pct


def render_diff_pair_bgr(
    far_cur: np.ndarray | None,
    far_ref: np.ndarray | None,
    near_cur: np.ndarray | None = None,
    near_ref: np.ndarray | None = None,
    vmax_pct: float = 10.0,
    far_sat: int = 0,
    near_sat: int = 0,
) -> np.ndarray:
    """Side-by-side Far & Near enhanced frame-diff canvas (660 x 350 BGR)."""
    if far_cur is not None and far_ref is not None and far_cur.shape == far_ref.shape:
        left, _ = render_diff_tile_bgr(
            far_cur, far_ref, vmax_pct=vmax_pct, out_size=(320, 320),
            title="FAR", border_bgr=(45, 45, 220), sat_px=far_sat,
        )
    else:
        left = np.full((350, 320, 3), 245, dtype=np.uint8)
        cv2.putText(left, "Drag FAR ROI (Red)", (68, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 116, 139), 1, cv2.LINE_AA)

    if near_cur is not None and near_ref is not None and near_cur.shape == near_ref.shape:
        right, _ = render_diff_tile_bgr(
            near_cur, near_ref, vmax_pct=vmax_pct, out_size=(320, 320),
            title="NEAR", border_bgr=(220, 110, 30), sat_px=near_sat,
        )
    else:
        right = np.full((350, 320, 3), 245, dtype=np.uint8)
        cv2.putText(right, "Optional NEAR ROI (Blue)", (42, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 116, 139), 1, cv2.LINE_AA)

    gap = np.full((350, 12, 3), 226, dtype=np.uint8)
    return np.concatenate([left, gap, right], axis=1)


# =============================================================================
# 4. Quantitative DIMM Seeing, Autocorrelation & Temporal Convergence
# =============================================================================
def compute_dimm_metrics(
    lon_x_vpx: np.ndarray,
    trn_x_vpx: np.ndarray,
    lon_y_vpx: np.ndarray,
    trn_y_vpx: np.ndarray,
    profile: CameraProfile,
    ring_step: int,
    z_est_m: float | None = None,
    lam_m: float = 0.55e-6,
) -> dict[str, Any]:
    """Sarazin-Roddier (1990) DIMM r0 and path-averaged Cn^2 from opposite sub-aperture pairs."""
    scale_rad = profile.view_px_rad
    d_m = 2.0 * float(ring_step) * profile.subap_step_mm * 1e-3
    D_sub_m = profile.subap_step_mm * 1e-3

    def _clean_std(arr: np.ndarray) -> float:
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        if a.size < 4:
            return float("nan")
        return float(np.std(a, ddof=1))

    sx_l = _clean_std(lon_x_vpx) * scale_rad
    sx_t = _clean_std(trn_x_vpx) * scale_rad
    sy_l = _clean_std(lon_y_vpx) * scale_rad
    sy_t = _clean_std(trn_y_vpx) * scale_rad

    sig_l = float(np.sqrt(0.5 * (sx_l**2 + sy_l**2))) if (math.isfinite(sx_l) and math.isfinite(sy_l)) else (sx_l if math.isfinite(sx_l) else sy_l)
    sig_t = float(np.sqrt(0.5 * (sx_t**2 + sy_t**2))) if (math.isfinite(sx_t) and math.isfinite(sy_t)) else (sx_t if math.isfinite(sx_t) else sy_t)

    ratio_lt = (sig_l / sig_t) if (math.isfinite(sig_l) and math.isfinite(sig_t) and sig_t > 1e-12) else float("nan")

    # Sarazin & Roddier (1990) differential image motion coefficients
    K_l = 0.358 * (1.0 - 0.541 * (D_sub_m / max(d_m, 1e-6)) ** (1.0 / 3.0))
    K_t = 0.358 * (1.0 - 0.811 * (D_sub_m / max(d_m, 1e-6)) ** (1.0 / 3.0))

    r0_l_m = ((K_l * (lam_m**2) * (D_sub_m ** (-1.0 / 3.0))) / (sig_l**2)) ** (3.0 / 5.0) if (math.isfinite(sig_l) and sig_l > 1e-12) else float("nan")
    r0_t_m = ((K_t * (lam_m**2) * (D_sub_m ** (-1.0 / 3.0))) / (sig_t**2)) ** (3.0 / 5.0) if (math.isfinite(sig_t) and sig_t > 1e-12) else float("nan")
    # Combine longitudinal & transverse in Cn^2 (~ r0^(-5/3)) space so a quiet axis cannot blow up r0
    if math.isfinite(r0_l_m) and math.isfinite(r0_t_m) and r0_l_m > 0 and r0_t_m > 0:
        r0_m = (0.5 * (r0_l_m ** (-5.0 / 3.0) + r0_t_m ** (-5.0 / 3.0))) ** (-3.0 / 5.0)
    else:
        r0_m = r0_l_m if math.isfinite(r0_l_m) else r0_t_m

    cn2 = float("nan")
    if z_est_m is not None and z_est_m > 0 and math.isfinite(r0_m) and r0_m > 0:
        k_w = 2.0 * math.pi / lam_m
        # Spherical wave r0 = (0.159 * k^2 * Cn^2 * L)^(-3/5)
        cn2 = (r0_m ** (-5.0 / 3.0)) / (0.159 * (k_w**2) * float(z_est_m))

    return {
        "baseline_d_mm": round(d_m * 1e3, 2),
        "subap_D_mm": round(D_sub_m * 1e3, 2),
        "sigma_l_urad": _safe_round(sig_l * 1e6, 3),
        "sigma_t_urad": _safe_round(sig_t * 1e6, 3),
        "sigma_lx_urad": _safe_round(sx_l * 1e6, 3),
        "sigma_ly_urad": _safe_round(sy_l * 1e6, 3),
        "ratio_l_over_t": _safe_round(ratio_lt, 3),
        "r0_l_cm": _safe_round(r0_l_m * 100.0, 2),
        "r0_t_cm": _safe_round(r0_t_m * 100.0, 2),
        "r0_cm": _safe_round(r0_m * 100.0, 2),
        "cn2_m_minus_2_3": _safe_float(cn2),
    }


def compute_temporal_convergence(
    t_s: np.ndarray,
    values: np.ndarray,
    windows_s: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0),
) -> dict[str, Any]:
    """Compute autocorrelation decay time tau_c (first ACF <= 1/e) and window-averaged std sigma(T)."""
    t = np.asarray(t_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    good = np.isfinite(t) & np.isfinite(v)
    t = t[good]
    v = v[good]
    if v.size < 6:
        return {"n": int(v.size), "dt_med_s": None, "sigma_1f": None, "tau_c_s": None, "windows": []}

    t = t - t[0]
    dt_med = float(np.median(np.diff(t)))
    v0 = v - float(np.mean(v))
    sig1 = float(np.std(v0, ddof=1))

    # Empirical ACF by lag index (uniform sampling approximation)
    var0 = float(np.mean(v0 * v0))
    tau_c = None
    acf_lags: list[dict[str, float]] = []
    if var0 > 1e-18:
        max_lag = min(v.size // 2, 60)
        for lag in range(max_lag):
            c = float(np.mean(v0[: v.size - lag] * v0[lag:])) / var0
            lag_t = lag * dt_med
            acf_lags.append({"lag_s": round(lag_t, 3), "acf": round(c, 4)})
            if lag > 0 and tau_c is None and c <= math.exp(-1.0):
                # Linear interpolation to 1/e
                prev_c = acf_lags[lag - 1]["acf"]
                prev_t = acf_lags[lag - 1]["lag_s"]
                thr = math.exp(-1.0)
                if prev_c > c:
                    frac = (prev_c - thr) / (prev_c - c)
                    tau_c = prev_t + frac * (lag_t - prev_t)
                else:
                    tau_c = lag_t

    win_out: list[dict[str, Any]] = []
    # Single frame point
    win_out.append({"window_s": round(dt_med, 3), "n_frames_avg": 1.0, "n_blocks": int(v.size), "std": _safe_float(sig1)})
    dur = float(t[-1])
    for w_s in windows_s:
        if w_s <= dt_med * 1.1 or w_s > dur * 0.55:
            continue
        # Non-overlapping + half-step sliding blocks for stable variance estimate
        step = max(dt_med, w_s * 0.5)
        starts = np.arange(0.0, dur - w_s + 1e-6, step)
        means = []
        counts = []
        for s0 in starts:
            m = (t >= s0) & (t < s0 + w_s)
            if int(np.count_nonzero(m)) >= 2:
                means.append(float(np.mean(v0[m])))
                counts.append(int(np.count_nonzero(m)))
        if len(means) >= 3:
            win_out.append({
                "window_s": float(w_s),
                "n_frames_avg": round(float(np.mean(counts)), 2),
                "n_blocks": len(means),
                "std": _safe_float(float(np.std(means, ddof=1))),
            })

    return {
        "n": int(v.size),
        "duration_s": round(dur, 2),
        "dt_med_s": round(dt_med, 4),
        "sigma_1f": _safe_float(sig1),
        "tau_c_s": _safe_round(tau_c, 3) if tau_c is not None else None,
        "acf": acf_lags[:30],
        "windows": win_out,
    }


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _safe_round(v: Any, ndigits: int = 4) -> float | None:
    f = _safe_float(v)
    return round(f, ndigits) if f is not None else None


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(m)) < 4:
        return None
    xm, ym = x[m], y[m]
    if float(np.std(xm)) < 1e-12 or float(np.std(ym)) < 1e-12:
        return None
    r = float(np.corrcoef(xm, ym)[0, 1])
    return round(r, 4) if math.isfinite(r) else None


# =============================================================================
# 5. Full Offline Session Analysis & 6-Panel Diagnostic Figure
# =============================================================================
def _analyze_roi_stack_full(
    roi_stack_u16: np.ndarray,
    raw_box: tuple[int, int, int, int],
    roi_box: tuple[int, int, int, int],
    lat: UnifiedLattice,
    dark_f32: np.ndarray | float | None,
    white_net_f32: np.ndarray | None,
) -> dict[str, Any]:
    """Run full-pupil 2D ECC across all frames in a saved lossless 16-bit ROI stack."""
    n_f = int(roi_stack_u16.shape[0])
    offsets = lat.full_offsets
    uv = lat.full_uv
    cidx = lat.full_center_idx
    n_v = len(offsets)
    rf = lat.fast_ring

    idx_m = offsets.index((0, -rf))
    idx_p = offsets.index((0, +rf))
    idx_t = offsets.index((-rf, 0))
    idx_b = offsets.index((+rf, 0))

    # Ring assignments for per-ring comparison (ring 1: r<=1.5, ring 2: 1.5<r<=2.5, ring 3: >2.5)
    radii = np.hypot(uv[:, 0], uv[:, 1])
    if lat.profile.mla_n == 9:
        ring_defs = [("ring1_r<=1.5", (radii > 0.5) & (radii <= 1.5)),
                     ("ring2_r<=2.5", (radii > 1.5) & (radii <= 2.5)),
                     ("ring3_r>2.5",  radii > 2.5)]
    else:
        ring_defs = [("ring1_r<=2.2", (radii > 0.5) & (radii <= 2.2)),
                     ("ring2_r<=3.6", (radii > 2.2) & (radii <= 3.6)),
                     ("ring3_r>3.6",  radii > 3.6)]

    # First pass: decode center views & measure non-rigid halves, then run per-frame full-pupil ECC in parallel
    ctr_frames: list[np.ndarray] = [None] * n_f  # type: ignore[list-item]
    view_dx = np.full((n_f, n_v), np.nan, dtype=np.float64)
    view_dy = np.full((n_f, n_v), np.nan, dtype=np.float64)
    view_cc = np.full((n_f, n_v), np.nan, dtype=np.float64)

    D_iso = np.full(n_f, np.nan, dtype=np.float64)
    D_u = np.full(n_f, np.nan, dtype=np.float64)
    D_v = np.full(n_f, np.nan, dtype=np.float64)
    D_rings = {rk: np.full(n_f, np.nan, dtype=np.float64) for rk, _ in ring_defs}
    sat_counts = np.zeros(n_f, dtype=np.int64)

    gdx = np.full(n_f, np.nan, dtype=np.float64)
    gdy = np.full(n_f, np.nan, dtype=np.float64)
    dlr_x = np.full(n_f, np.nan, dtype=np.float64)
    dlr_y = np.full(n_f, np.nan, dtype=np.float64)
    dtb_x = np.full(n_f, np.nan, dtype=np.float64)
    dtb_y = np.full(n_f, np.nan, dtype=np.float64)

    # Compute temporal median center view first (immune to frame-0 passerby occlusion)
    ctr_quick = np.stack([
        lat.decode_views_from_raw_crop(
            roi_stack_u16[fi], raw_box, roi_box, [(0, 0)], dark_f32=dark_f32, white_net_f32=white_net_f32,
        )[0][0]
        for fi in range(0, n_f, max(1, n_f // 45))
    ], axis=0)
    ref_ctr = np.median(ctr_quick, axis=0).astype(np.float32)
    ref_span = max(float(np.percentile(ref_ctr, 95) - np.percentile(ref_ctr, 5)), 1e-4)

    diff_rms_pct = np.full(n_f, np.nan, dtype=np.float64)
    gcc_arr = np.full(n_f, np.nan, dtype=np.float64)

    def _proc_one(fi: int) -> tuple[int, np.ndarray, int, float, dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        crop = roi_stack_u16[fi]
        sat_c = int(np.count_nonzero(crop >= 4090))
        views, valid = lat.decode_views_from_raw_crop(
            crop, raw_box, roi_box, offsets, dark_f32=dark_f32, white_net_f32=white_net_f32,
        )
        ctr = views[cidx]
        d_rms = float(np.sqrt(np.mean(((ctr - ref_ctr) / ref_span) ** 2))) * 100.0
        nr = measure_nonrigid_halves(ref_ctr, ctr)
        mask = _inner_mask(ctr.shape[0], ctr.shape[1], margin=3)
        fdx = np.full(n_v, np.nan, dtype=np.float64)
        fdy = np.full(n_v, np.nan, dtype=np.float64)
        fcc = np.full(n_v, np.nan, dtype=np.float64)
        for k in range(n_v):
            if k == cidx:
                fdx[k] = 0.0
                fdy[k] = 0.0
                fcc[k] = 1.0
                continue
            if float(np.mean(valid[k])) < 0.70:
                continue
            dx, dy, cc = ecc_shift_2d(ctr, views[k], mask, max_iter=30, eps=1e-4)
            if math.isfinite(dx) and math.isfinite(dy) and cc > 0.45:
                fdx[k] = dx
                fdy[k] = dy
                fcc[k] = cc
        return fi, ctr, sat_c, d_rms, nr, fdx, fdy, fcc

    max_workers = min(6, max(1, (os.cpu_count() or 4) // 2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fi, ctr, sat_c, d_rms, nr, fdx, fdy, fcc in pool.map(_proc_one, range(n_f)):
            ctr_frames[fi] = ctr
            sat_counts[fi] = sat_c
            diff_rms_pct[fi] = d_rms
            gdx[fi], gdy[fi], gcc_arr[fi] = nr["global_dx"], nr["global_dy"], nr["global_cc"]
            dlr_x[fi], dlr_y[fi] = nr["diff_lr_x"], nr["diff_lr_y"]
            dtb_x[fi], dtb_y[fi] = nr["diff_tb_x"], nr["diff_tb_y"]
            view_dx[fi] = fdx
            view_dy[fi] = fdy
            view_cc[fi] = fcc

            ok = np.isfinite(fdx) & np.isfinite(fdy) & (np.arange(n_v) != cidx)
            if int(np.count_nonzero(ok)) >= 4:
                uu = uv[ok, 0]
                vv = uv[ok, 1]
                dx_v = fdx[ok]
                dy_v = fdy[ok]
                denom = float(np.sum(uu * uu + vv * vv))
                if denom > 0:
                    D_iso[fi] = -float(np.sum(uu * dx_v + vv * dy_v)) / denom
                du_den = float(np.sum(uu * uu))
                dv_den = float(np.sum(vv * vv))
                if du_den > 0:
                    D_u[fi] = -float(np.sum(uu * dx_v)) / du_den
                if dv_den > 0:
                    D_v[fi] = -float(np.sum(vv * dy_v)) / dv_den

                for rk, rmask in ring_defs:
                    ok_r = ok & rmask
                    if int(np.count_nonzero(ok_r)) >= 2:
                        ur, vr = uv[ok_r, 0], uv[ok_r, 1]
                        dr = float(np.sum(ur * ur + vr * vr))
                        if dr > 0:
                            D_rings[rk][fi] = -float(np.sum(ur * fdx[ok_r] + vr * fdy[ok_r])) / dr

    # Automatic passerby / occlusion rejection mask
    clean_mask = (diff_rms_pct < 8.0) & (gcc_arr > 0.80) & np.isfinite(D_iso)
    if int(np.count_nonzero(clean_mask)) >= 5:
        d_c = D_iso[clean_mask]
        d_med = float(np.median(d_c))
        d_mad = float(np.median(np.abs(d_c - d_med))) * 1.4826
        thr = max(8.0 * d_mad, 0.06)
        clean_mask = clean_mask & (np.abs(D_iso - d_med) <= thr)
    elif int(np.count_nonzero(np.isfinite(D_iso))) >= 4:
        clean_mask = np.isfinite(D_iso)

    ctr_stack = np.stack(ctr_frames, axis=0)
    ctr_med = np.median(ctr_stack[clean_mask], axis=0).astype(np.float32) if np.any(clean_mask) else ref_ctr

    # Opposite outer-ring DIMM vectors
    dimm_lon_x = view_dx[:, idx_p] - view_dx[:, idx_m]
    dimm_trn_x = view_dy[:, idx_p] - view_dy[:, idx_m]
    dimm_lon_y = view_dy[:, idx_b] - view_dy[:, idx_t]
    dimm_trn_y = view_dx[:, idx_b] - view_dx[:, idx_t]

    return {
        "n_frames": n_f,
        "clean_mask": clean_mask,
        "diff_rms_pct": diff_rms_pct,
        "global_cc": gcc_arr,
        "ctr_stack": ctr_stack,
        "ctr_med": ctr_med,
        "view_dx": view_dx,
        "view_dy": view_dy,
        "view_cc": view_cc,
        "D_iso": D_iso,
        "D_u": D_u,
        "D_v": D_v,
        "D_rings": D_rings,
        "global_dx": gdx,
        "global_dy": gdy,
        "diff_lr_x": dlr_x,
        "diff_lr_y": dlr_y,
        "diff_tb_x": dtb_x,
        "diff_tb_y": dtb_y,
        "dimm_lon_x": dimm_lon_x,
        "dimm_trn_x": dimm_trn_x,
        "dimm_lon_y": dimm_lon_y,
        "dimm_trn_y": dimm_trn_y,
        "sat_counts": sat_counts,
    }


def analyze_turbulence_session(
    session_dir: pathlib.Path,
    lat: UnifiedLattice,
    dark_f32: np.ndarray | float | None = None,
    white_net_f32: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run complete offline full-pupil turbulence & vibration separation on a recorded session dir."""
    session_dir = pathlib.Path(session_dir)
    meta = json.loads((session_dir / "session_meta.json").read_text(encoding="utf-8"))
    z_est_m = meta.get("z_est_m")
    if z_est_m is not None:
        z_est_m = float(z_est_m) if float(z_est_m) > 0 else None

    far_npz = np.load(session_dir / "roi_far_u16.npz")
    far_stack = far_npz["roi_u16"]
    far_raw_box = tuple(int(v) for v in far_npz["raw_box"])
    far_roi_box = tuple(int(v) for v in far_npz["roi_box"])
    t_unix = far_npz["t_unix"].astype(np.float64)
    t_rel = t_unix - t_unix[0]

    far_res = _analyze_roi_stack_full(far_stack, far_raw_box, far_roi_box, lat, dark_f32, white_net_f32)

    near_res = None
    near_path = session_dir / "roi_near_u16.npz"
    if near_path.is_file():
        near_npz = np.load(near_path)
        near_stack = near_npz["roi_u16"]
        near_raw_box = tuple(int(v) for v in near_npz["raw_box"])
        near_roi_box = tuple(int(v) for v in near_npz["roi_box"])
        near_res = _analyze_roi_stack_full(near_stack, near_raw_box, near_roi_box, lat, dark_f32, white_net_f32)

    cm_f = far_res["clean_mask"]
    cm_n = near_res["clean_mask"] if near_res is not None else None
    cm_both = (cm_f & cm_n) if cm_n is not None else cm_f

    # DIMM & convergence strictly on clean unoccluded frames
    dimm_far = compute_dimm_metrics(
        far_res["dimm_lon_x"][cm_f], far_res["dimm_trn_x"][cm_f],
        far_res["dimm_lon_y"][cm_f], far_res["dimm_trn_y"][cm_f],
        lat.profile, lat.fast_ring, z_est_m=z_est_m,
    )
    # Use longest contiguous clean segment for unbiased ACF/tau_c and window convergence
    clean_idx = np.where(cm_f)[0]
    if clean_idx.size >= 6:
        splits = np.where(np.diff(clean_idx) > 2)[0] + 1
        segs = np.split(clean_idx, splits)
        best_seg = max(segs, key=len)
        conv_far = compute_temporal_convergence(t_rel[best_seg], far_res["D_iso"][best_seg])
        conv_far["clean_segment_s"] = [round(float(t_rel[best_seg[0]]), 2), round(float(t_rel[best_seg[-1]]), 2)]
    else:
        conv_far = compute_temporal_convergence(t_rel[cm_f], far_res["D_iso"][cm_f])

    # Equivalent depth scale (nominal A)
    A_nom = lat.profile.nominal_A_px_m
    z_scale = ((z_est_m**2) / A_nom) if (z_est_m is not None and z_est_m > 0) else None
    if z_scale is not None:
        for w in conv_far["windows"]:
            w["equiv_sigma_z_m"] = _safe_round(w["std"] * z_scale, 3) if w["std"] is not None else None

    def _std(arr: np.ndarray) -> float | None:
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        return _safe_float(float(np.std(a, ddof=1))) if a.size >= 3 else None

    def _p2p(arr: np.ndarray) -> float | None:
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        return _safe_float(float(np.max(a) - np.min(a))) if a.size >= 2 else None

    # Per-ring summary (clean frames)
    ring_stds = {rk: _safe_round(_std(rv[cm_f]), 6) for rk, rv in far_res["D_rings"].items()}

    # Multi-depth VR / focus separation (clean frames in both ROIs)
    corr_far_near_D = _pearson(far_res["D_iso"][cm_both], near_res["D_iso"][cm_both]) if near_res is not None else None
    corr_far_near_gx = _pearson(far_res["global_dx"][cm_both], near_res["global_dx"][cm_both]) if near_res is not None else None
    corr_far_near_gy = _pearson(far_res["global_dy"][cm_both], near_res["global_dy"][cm_both]) if near_res is not None else None
    near_sigma_D = _std(near_res["D_iso"][cm_n]) if (near_res is not None and cm_n is not None) else None
    dimm_near = (
        compute_dimm_metrics(
            near_res["dimm_lon_x"][cm_n], near_res["dimm_trn_x"][cm_n],
            near_res["dimm_lon_y"][cm_n], near_res["dimm_trn_y"][cm_n],
            lat.profile, lat.fast_ring, z_est_m=None,
        )
        if (near_res is not None and cm_n is not None)
        else None
    )

    far_sigma_D = _std(far_res["D_iso"][cm_f])
    far_p2p_D = _p2p(far_res["D_iso"][cm_f])
    n_clean_far = int(np.count_nonzero(cm_f))
    summary = {
        "session_dir": str(session_dir),
        "tag": meta.get("tag", ""),
        "camera_sn": lat.profile.sn,
        "camera_name": lat.profile.name,
        "mla_n": lat.profile.mla_n,
        "lattice_source": lat.source_label,
        "exposure_ms": meta.get("exposure_ms"),
        "z_est_m": z_est_m,
        "nominal_A_px_m": round(A_nom, 2),
        "n_frames": int(far_res["n_frames"]),
        "n_clean_frames": n_clean_far,
        "n_occluded_frames": int(far_res["n_frames"]) - n_clean_far,
        "duration_s": round(float(t_rel[-1] - t_rel[0]), 2) if t_rel.size >= 2 else 0.0,
        "dt_med_s": conv_far.get("dt_med_s"),
        "far_roi_box": list(far_roi_box),
        "near_roi_box": list(near_roi_box) if near_res is not None else None,
        "far_max_sat_px": int(np.max(far_res["sat_counts"][cm_f])) if n_clean_far > 0 else int(np.max(far_res["sat_counts"])),
        "near_max_sat_px": int(np.max(near_res["sat_counts"][cm_n])) if (near_res is not None and cm_n is not None and np.any(cm_n)) else 0,
        "far_disparity": {
            "mean_D_iso": _safe_round(np.nanmean(far_res["D_iso"][cm_f]), 6) if n_clean_far > 0 else None,
            "std_D_iso": _safe_round(far_sigma_D, 6),
            "p2p_D_iso": _safe_round(far_p2p_D, 6),
            "std_D_u": _safe_round(_std(far_res["D_u"][cm_f]), 6),
            "std_D_v": _safe_round(_std(far_res["D_v"][cm_f]), 6),
            "equiv_sigma_z_m": _safe_round(far_sigma_D * z_scale, 3) if (far_sigma_D is not None and z_scale is not None) else None,
            "equiv_p2p_z_m": _safe_round(far_p2p_D * z_scale, 3) if (far_p2p_D is not None and z_scale is not None) else None,
            "per_ring_std_D": ring_stds,
        },
        "far_motion_and_nonrigid": {
            "global_std_dx_vpx": _safe_round(_std(far_res["global_dx"][cm_f]), 5),
            "global_std_dy_vpx": _safe_round(_std(far_res["global_dy"][cm_f]), 5),
            "diff_lr_std_x_vpx": _safe_round(_std(far_res["diff_lr_x"][cm_f]), 5),
            "diff_lr_std_y_vpx": _safe_round(_std(far_res["diff_lr_y"][cm_f]), 5),
            "diff_tb_std_x_vpx": _safe_round(_std(far_res["diff_tb_x"][cm_f]), 5),
            "diff_tb_std_y_vpx": _safe_round(_std(far_res["diff_tb_y"][cm_f]), 5),
        },
        "near_control": {
            "present": near_res is not None,
            "std_D_iso": _safe_round(near_sigma_D, 6),
            "global_std_dx_vpx": _safe_round(_std(near_res["global_dx"][cm_n]), 5) if (near_res is not None and cm_n is not None) else None,
            "global_std_dy_vpx": _safe_round(_std(near_res["global_dy"][cm_n]), 5) if (near_res is not None and cm_n is not None) else None,
            "corr_D_far_vs_near": corr_far_near_D,
            "corr_dx_far_vs_near": corr_far_near_gx,
            "corr_dy_far_vs_near": corr_far_near_gy,
            "dimm": dimm_near,
        },
        "dimm_far": dimm_far,
        "temporal_convergence": conv_far,
    }

    # Write timeseries.csv
    csv_path = session_dir / "timeseries.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "frame_idx", "t_rel_s", "is_clean", "far_diff_rms_pct", "D_far_iso", "D_far_u", "D_far_v",
            "far_dx", "far_dy", "far_diff_lr_x", "far_diff_lr_y", "far_diff_tb_x", "far_diff_tb_y",
            "D_near_iso", "near_dx", "near_dy", "far_sat_px",
        ])
        for i in range(far_res["n_frames"]):
            w.writerow([
                i,
                f"{t_rel[i]:.4f}",
                int(bool(cm_f[i])),
                _fmt_csv(far_res["diff_rms_pct"][i]),
                _fmt_csv(far_res["D_iso"][i]),
                _fmt_csv(far_res["D_u"][i]),
                _fmt_csv(far_res["D_v"][i]),
                _fmt_csv(far_res["global_dx"][i]),
                _fmt_csv(far_res["global_dy"][i]),
                _fmt_csv(far_res["diff_lr_x"][i]),
                _fmt_csv(far_res["diff_lr_y"][i]),
                _fmt_csv(far_res["diff_tb_x"][i]),
                _fmt_csv(far_res["diff_tb_y"][i]),
                _fmt_csv(near_res["D_iso"][i]) if near_res is not None else "",
                _fmt_csv(near_res["global_dx"][i]) if near_res is not None else "",
                _fmt_csv(near_res["global_dy"][i]) if near_res is not None else "",
                int(far_res["sat_counts"][i]),
            ])

    # Write summary.json atomically (strict RFC-8259 allow_nan=False)
    sum_path = session_dir / "summary.json"
    tmp_p = sum_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp_p.replace(sum_path)

    # Render 6-panel diagnostic figure
    fig_path = session_dir / "turbulence_report.png"
    _plot_6panel_report(fig_path, t_rel, far_res, near_res, lat, summary)
    return summary


def _fmt_csv(v: float) -> str:
    return f"{float(v):.6f}" if math.isfinite(float(v)) else ""


def _plot_6panel_report(
    out_path: pathlib.Path,
    t_rel: np.ndarray,
    far_res: dict[str, Any],
    near_res: dict[str, Any] | None,
    lat: UnifiedLattice,
    summary: dict[str, Any],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=135)
    fig.patch.set_facecolor("white")

    tag = summary.get("tag") or "session"
    z_str = f"Z~{summary['z_est_m']:.1f}m" if summary.get("z_est_m") else "Z=unspec"
    n_cl = summary.get("n_clean_frames", summary["n_frames"])
    n_tot = summary["n_frames"]
    occ_str = f" ({n_cl}/{n_tot} clean)" if n_cl < n_tot else f" ({n_tot}f)"
    fig.suptitle(
        f"LF Turbulence & Vibration Diagnostics | {summary['camera_name']} ({summary['camera_sn']}) | "
        f"{tag} | {z_str} | {summary['duration_s']}s{occ_str}",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    cm_f = far_res["clean_mask"]
    D_far = far_res["D_iso"]
    D_med = float(np.nanmedian(D_far[cm_f])) if np.any(cm_f) else 0.0
    dD_far = np.where(cm_f, D_far - D_med, np.nan)
    if np.any(np.isfinite(dD_far)):
        peak_i = int(np.nanargmax(np.abs(dD_far)))
        quiet_i = int(np.nanargmin(np.abs(dD_far)))
    else:
        peak_i, quiet_i = 0, 0

    def _shade_occluded(ax_i) -> None:
        if np.all(cm_f):
            return
        bad = ~cm_f
        in_b = False
        b0 = 0
        labeled = False
        for idx_b, flg in enumerate(bad):
            if flg and not in_b:
                in_b = True
                b0 = idx_b
            elif not flg and in_b:
                in_b = False
                ax_i.axvspan(t_rel[b0], t_rel[idx_b - 1], color="#e2e8f0", alpha=0.85,
                             label=None if labeled else "Occluded (excluded)")
                labeled = True
        if in_b:
            ax_i.axvspan(t_rel[b0], t_rel[-1], color="#e2e8f0", alpha=0.85,
                         label=None if labeled else "Occluded (excluded)")

    # --- Panel A: Peak-jump frame diff (Far vs Near) ---
    ax = axes[0, 0]
    far_ref = far_res["ctr_med"]
    far_span = max(float(np.percentile(far_ref, 95) - np.percentile(far_ref, 5)), 1e-4)
    far_diff = (far_res["ctr_stack"][peak_i] - far_ref) / far_span * 100.0
    far_rms = float(np.sqrt(np.mean(far_diff**2)))

    if near_res is not None:
        near_ref = near_res["ctr_med"]
        near_span = max(float(np.percentile(near_ref, 95) - np.percentile(near_ref, 5)), 1e-4)
        near_diff = (near_res["ctr_stack"][peak_i] - near_ref) / near_span * 100.0
        near_rms = float(np.sqrt(np.mean(near_diff**2)))
        # Resize near_diff height to match far_diff for clean side-by-side display
        hf, wf = far_diff.shape
        hn, wn = near_diff.shape
        wn_r = max(8, int(round(wn * (hf / max(hn, 1)))))
        near_rs = cv2.resize(near_diff.astype(np.float32), (wn_r, hf), interpolation=cv2.INTER_AREA)
        sep = np.zeros((hf, max(2, wf // 30)), dtype=np.float32)
        comb = np.concatenate([far_diff, sep, near_rs], axis=1)
        im = ax.imshow(comb, cmap="RdBu_r", vmin=-10.0, vmax=10.0, aspect="auto")
        ax.axvline(wf + sep.shape[1] * 0.5, color="#1e293b", lw=1.2)
        ax.set_title(f"A. Peak-Jump Frame Diff (t={t_rel[peak_i]:.1f}s)\nFar RMS={far_rms:.2f}% | Near RMS={near_rms:.2f}%", fontsize=10)
    else:
        im = ax.imshow(far_diff, cmap="RdBu_r", vmin=-10.0, vmax=10.0, aspect="equal")
        ax.set_title(f"A. Far Peak-Jump Frame Diff (t={t_rel[peak_i]:.1f}s)\nRMS={far_rms:.2f}% (dD={dD_far[peak_i]:+.4f})", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("% local contrast", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])

    # --- Panel B: Pupil wavefront slope quiver (peak frame vs quiet frame) ---
    ax = axes[0, 1]
    uv = lat.full_uv
    med_dx = np.nanmedian(far_res["view_dx"][cm_f], axis=0) if np.any(cm_f) else np.nanmedian(far_res["view_dx"], axis=0)
    med_dy = np.nanmedian(far_res["view_dy"][cm_f], axis=0) if np.any(cm_f) else np.nanmedian(far_res["view_dy"], axis=0)
    qdx_p = far_res["view_dx"][peak_i] - med_dx
    qdy_p = far_res["view_dy"][peak_i] - med_dy
    qdx_q = far_res["view_dx"][quiet_i] - med_dx
    qdy_q = far_res["view_dy"][quiet_i] - med_dy
    ok_p = np.isfinite(qdx_p) & np.isfinite(qdy_p)
    ok_q = np.isfinite(qdx_q) & np.isfinite(qdy_q)
    max_mag = float(np.nanmax(np.hypot(qdx_p[ok_p], qdy_p[ok_p]))) if np.any(ok_p) else 0.05
    qscale = max(max_mag / 0.85, 0.01)
    if np.any(ok_q):
        ax.quiver(uv[ok_q, 0], uv[ok_q, 1], qdx_q[ok_q], qdy_q[ok_q], color="#3b82f6", alpha=0.65,
                  angles="xy", scale_units="xy", scale=qscale, width=0.010, label=f"Quiet f#{quiet_i}")
    if np.any(ok_p):
        ax.quiver(uv[ok_p, 0], uv[ok_p, 1], qdx_p[ok_p], qdy_p[ok_p], color="#dc2626", alpha=0.92,
                  angles="xy", scale_units="xy", scale=qscale, width=0.012, label=f"Peak f#{peak_i} (dD={dD_far[peak_i]:+.4f})")
    lim = lat.profile.full_max_axis + 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(lim + 0.35, -lim)  # image-y downward (+v down) so radial defocus plots isotropically
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel(f"Pupil u ({lat.profile.subap_step_mm:.1f} mm/step)", fontsize=9)
    ax.set_ylabel("Pupil v", fontsize=9)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)
    ax.set_title(f"B. Pupil Sub-Aperture Shift Residual\nmax vector={max_mag:.3f} vpx ({max_mag*lat.profile.view_px_rad*1e6:.1f} urad)", fontsize=10)

    # --- Panel C: dD_far(t) vs dD_near(t) (VR/focus common-mode check) ---
    ax = axes[0, 2]
    _shade_occluded(ax)
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    ax.plot(t_rel, dD_far * 1e3, color="#dc2626", lw=1.3, label=f"Far dD (std={summary['far_disparity']['std_D_iso']*1e3 if summary['far_disparity']['std_D_iso'] else 0:.2f}e-3)")
    corr_txt = "No Near ROI"
    if near_res is not None and np.any(near_res["clean_mask"]):
        cm_n = near_res["clean_mask"]
        dD_near = np.where(cm_n, near_res["D_iso"] - float(np.nanmedian(near_res["D_iso"][cm_n])), np.nan)
        ns = summary["near_control"]["std_D_iso"]
        ax.plot(t_rel, dD_near * 1e3, color="#2563eb", lw=1.1, alpha=0.85, label=f"Near dD (std={ns*1e3 if ns else 0:.2f}e-3)")
        cr = summary["near_control"]["corr_D_far_vs_near"]
        corr_txt = f"corr(Far,Near)={cr:+.3f}" if cr is not None else "corr=nan"
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Disparity residual dD (10^-3 vpx/step)", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    z_sub = ""
    if summary["far_disparity"]["equiv_sigma_z_m"] is not None:
        z_sub = f" | eq sig_Z={summary['far_disparity']['equiv_sigma_z_m']:.3f}m"
    ax.set_title(f"C. Disparity Trace (VR/Focus Check)\n{corr_txt}{z_sub}", fontsize=10)

    # --- Panel D: Global translation vs non-rigid half-frame stretch ---
    ax = axes[1, 0]
    _shade_occluded(ax)
    g_dx = np.where(cm_f, far_res["global_dx"] - np.nanmedian(far_res["global_dx"][cm_f]), np.nan)
    g_dy = np.where(cm_f, far_res["global_dy"] - np.nanmedian(far_res["global_dy"][cm_f]), np.nan)
    ax.plot(t_rel, g_dx, color="#0f172a", lw=1.1, alpha=0.85, label=f"Global dx (std={summary['far_motion_and_nonrigid']['global_std_dx_vpx'] or 0:.4f})")
    ax.plot(t_rel, g_dy, color="#64748b", lw=1.1, alpha=0.85, label=f"Global dy (std={summary['far_motion_and_nonrigid']['global_std_dy_vpx'] or 0:.4f})")
    if np.any(np.isfinite(far_res["diff_lr_x"][cm_f])):
        lr_x = np.where(cm_f, far_res["diff_lr_x"] - np.nanmedian(far_res["diff_lr_x"][cm_f]), np.nan)
        ax.plot(t_rel, lr_x, color="#ea580c", lw=1.2, label=f"Non-rigid diff_LR x (std={summary['far_motion_and_nonrigid']['diff_lr_std_x_vpx'] or 0:.4f})")
    if np.any(np.isfinite(far_res["diff_tb_y"][cm_f])):
        tb_y = np.where(cm_f, far_res["diff_tb_y"] - np.nanmedian(far_res["diff_tb_y"][cm_f]), np.nan)
        ax.plot(t_rel, tb_y, color="#16a34a", lw=1.1, alpha=0.85, label=f"Non-rigid diff_TB y (std={summary['far_motion_and_nonrigid']['diff_tb_std_y_vpx'] or 0:.4f})")
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=0.9)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Center-view shift (view px)", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5)
    cxy = summary["near_control"]["corr_dx_far_vs_near"]
    cxy_s = f" | corr_dx(F,N)={cxy:+.2f}" if cxy is not None else ""
    ax.set_title(f"D. Rigid Shift vs Non-Rigid Stretch{cxy_s}", fontsize=10)

    # --- Panel E: Per-ring std(D) & DIMM quantitative box ---
    ax = axes[1, 1]
    r_labels = list(summary["far_disparity"]["per_ring_std_D"].keys()) + ["Full"]
    r_vals = [(summary["far_disparity"]["per_ring_std_D"][k] or 0.0) * 1e3 for k in summary["far_disparity"]["per_ring_std_D"]]
    r_vals.append((summary["far_disparity"]["std_D_iso"] or 0.0) * 1e3)
    colors = ["#ef4444", "#f59e0b", "#10b981", "#2563eb"]
    bars = ax.bar(range(len(r_labels)), r_vals, color=colors[: len(r_labels)], width=0.58)
    for b, v in zip(bars, r_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(r_vals) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(r_labels)))
    ax.set_xticklabels([s.replace("_", "\n") for s in r_labels], fontsize=8.5)
    ax.set_ylabel("std(D) (10^-3 vpx/step)", fontsize=9)
    ax.set_ylim(0, max(r_vals + [1.0]) * 1.28)
    ax.grid(True, axis="y", alpha=0.25)

    dm = summary["dimm_far"]
    cn2_s = f"{dm['cn2_m_minus_2_3']:.2e}" if dm.get("cn2_m_minus_2_3") is not None else "n/a"
    du_s = f"{summary['far_disparity']['std_D_u']*1e3:.2f}" if summary["far_disparity"]["std_D_u"] is not None else "n/a"
    dv_s = f"{summary['far_disparity']['std_D_v']*1e3:.2f}" if summary["far_disparity"]["std_D_v"] is not None else "n/a"
    info_txt = (
        f"DIMM (d={dm['baseline_d_mm']}mm): sig_l={dm['sigma_l_urad']} / sig_t={dm['sigma_t_urad']} urad (l/t={dm['ratio_l_over_t']})\n"
        f"r0={dm['r0_cm']} cm | Cn2={cn2_s} m^-2/3 | D_u/D_v std={du_s}/{dv_s} e-3"
    )
    ax.text(0.5, 0.96, info_txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax.set_title("E. Pupil-Ring Scaling & DIMM Seeing", fontsize=10)

    # --- Panel F: Temporal averaging convergence sigma(T) ---
    ax = axes[1, 2]
    wins = summary["temporal_convergence"]["windows"]
    if len(wins) >= 2:
        ws = np.array([w["window_s"] for w in wins], dtype=np.float64)
        stds = np.array([w["std"] * 1e3 for w in wins], dtype=np.float64)
        ns = np.array([w["n_frames_avg"] for w in wins], dtype=np.float64)
        ax.plot(ws, stds, "o-", color="#0f766e", lw=2.0, ms=6, label="Measured std(D)")
        # White-noise 1/sqrt(N) reference anchored at single frame
        ax.plot(ws, stds[0] / np.sqrt(np.maximum(ns, 1.0)), "--", color="#94a3b8", lw=1.3, label="IID white noise (1/sqrt(N))")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(float(np.min(stds / np.sqrt(np.maximum(ns, 1.0)))) * 0.85, float(np.max(stds)) * 1.28)
        for x_w, y_s, w_item in zip(ws, stds, wins):
            lbl = f"{w_item['equiv_sigma_z_m']:.2f}m" if w_item.get("equiv_sigma_z_m") is not None else f"{y_s:.2f}"
            ax.annotate(lbl, (x_w, y_s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
        ax.legend(loc="lower left", fontsize=8)
    ax.set_xlabel("Averaging window T (s)", fontsize=9)
    ax.set_ylabel("Window-mean std(D) (10^-3 vpx/step)", fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    tc = summary["temporal_convergence"].get("tau_c_s")
    tc_s = f"tau_c={tc:.2f}s" if tc is not None else "tau_c=n/a"
    ax.set_title(f"F. Temporal Averaging Convergence ({tc_s})", fontsize=10)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    tmp_fig = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_fig, dpi=135)
    plt.close(fig)
    tmp_fig.replace(out_path)


# =============================================================================
# 6. Atomic Mono12 TIFF Writer (same convention as mars_white_timeseries_viewer)
# =============================================================================
def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
    arr = np.ascontiguousarray(arr, dtype="<u2")
    h, w = arr.shape
    raw_bytes = arr.tobytes()
    nbytes = len(raw_bytes)
    data_offset = 256
    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_offset),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, nbytes),
        (339, 3, 1, 1),
    ]
    buf = bytearray()
    buf += struct.pack("<2sHI", b"II", 42, 8)
    buf += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        if typ == 3:
            buf += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
        else:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
    buf += struct.pack("<I", 0)
    buf += b"\x00" * (data_offset - len(buf))

    hasher = hashlib.sha256()
    hasher.update(buf)
    hasher.update(raw_bytes)
    sha256_hex = hasher.hexdigest()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(buf)
        f.write(raw_bytes)
    tmp_path.replace(path)
    return len(buf) + nbytes, sha256_hex


# =============================================================================
# 7. Synthetic Light-Field Turbulence / Shake / VR Generator (for --mock & tests)
# =============================================================================
class SyntheticTurbulenceGenerator:
    """Fast synthetic 9x9 light-field raw generator with separable turbulence, camera shake, and VR defocus."""

    def __init__(
        self,
        nr: int = 160,
        nc: int = 220,
        profile: CameraProfile = PROFILE_9X9,
        mode: str = "turbulence",  # "turbulence" | "shake" | "vr_defocus"
        seed: int = 42,
    ):
        self.profile = profile
        self.nr = int(nr)
        self.nc = int(nc)
        self.p = profile.mla_n
        self.raw_h = self.nr * self.p
        self.raw_w = self.nc * self.p
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        # Exact integer-pitched centers in raw image
        ys = np.arange(self.nr, dtype=np.float64) * self.p + (self.p - 1) * 0.5
        xs = np.arange(self.nc, dtype=np.float64) * self.p + (self.p - 1) * 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        self.centers_yx = np.stack([yy, xx], axis=-1)
        self.lat = UnifiedLattice(self.centers_yx, profile, source_label="synthetic_mock")

        # Build two high-contrast targets:
        # Far target (right-center): checkerboard + ring at [30:130, 105:205]
        # Near target (left): sharp multi-bar checkerboard at [30:130, 15:85]
        self.base_far = np.full((self.nr, self.nc), 600.0, dtype=np.float32)
        self.far_mask = np.zeros((self.nr, self.nc), dtype=bool)
        self.near_mask = np.zeros((self.nr, self.nc), dtype=bool)

        y_grid, x_grid = np.mgrid[0 : self.nr, 0 : self.nc]
        # Far: checkerboard inside [30:130, 110:200]
        m_far = (y_grid >= 30) & (y_grid < 130) & (x_grid >= 110) & (x_grid < 200)
        cb_far = (((y_grid - 30) // 14 + (x_grid - 110) // 14) % 2 == 0)
        self.far_img = np.where(cb_far, 2400.0, 280.0).astype(np.float32)
        self.far_img = cv2.GaussianBlur(self.far_img, (3, 3), 0.7)
        self.far_mask = m_far

        # Near: checkerboard inside [30:130, 15:85]
        m_near = (y_grid >= 30) & (y_grid < 130) & (x_grid >= 15) & (x_grid < 85)
        cb_near = (((y_grid - 30) // 12 + (x_grid - 15) // 12) % 2 == 0)
        self.near_img = np.where(cb_near, 2300.0, 260.0).astype(np.float32)
        self.near_img = cv2.GaussianBlur(self.near_img, (3, 3), 0.7)
        self.near_mask = m_near

        self.D0_far = -0.20
        self.D0_near = +0.35
        self._state_turb_D = 0.0
        self._state_turb_x = 0.0
        self._state_turb_y = 0.0
        self._state_vr_D = 0.0

    def next_frame(self) -> tuple[np.ndarray, dict[str, float]]:
        """Generate one synthetic Mono12 uint16 raw frame with known ground-truth perturbations."""
        # AR(1) temporal correlation (tau ~ 4 frames)
        rho = 0.78
        s_in = math.sqrt(1.0 - rho * rho)
        self._state_turb_D = rho * self._state_turb_D + s_in * float(self.rng.normal(0.0, 0.014))
        self._state_turb_x = rho * self._state_turb_x + s_in * float(self.rng.normal(0.0, 0.05))
        self._state_turb_y = rho * self._state_turb_y + s_in * float(self.rng.normal(0.0, 0.06))
        self._state_vr_D = rho * self._state_vr_D + s_in * float(self.rng.normal(0.0, 0.015))

        shake_x = float(self.rng.normal(0.0, 0.25)) if self.mode == "shake" else 0.0
        shake_y = float(self.rng.normal(0.0, 0.25)) if self.mode == "shake" else 0.0

        dD_far = self._state_turb_D if self.mode == "turbulence" else (self._state_vr_D if self.mode == "vr_defocus" else 0.0)
        dD_near = self._state_vr_D if self.mode == "vr_defocus" else 0.0
        turb_x = self._state_turb_x if self.mode == "turbulence" else 0.0
        turb_y = self._state_turb_y if self.mode == "turbulence" else 0.0
        stretch_lr = float(self.rng.normal(0.0, 0.035)) if self.mode == "turbulence" else 0.0
        turb_trn = float(self.rng.normal(0.0, 0.008)) if self.mode == "turbulence" else 0.0

        raw = np.full((self.raw_h, self.raw_w), self.profile.default_dark_adu + 600.0, dtype=np.float32)
        half = (self.p - 1) // 2
        yy, xx = np.mgrid[0 : self.nr, 0 : self.nc].astype(np.float32)

        # Render each angular pixel (dv, du) cleanly into its microlens slot
        for dv in range(-half, half + 1):
            for du in range(-half, half + 1):
                # Far target map: mov(x + dx, y + dy) = ref(x, y) with dx = -du*D + global_dx
                x_rel_far = (xx - 155.0) / 45.0
                fx = xx + (-du * (self.D0_far + dD_far) - dv * turb_trn + shake_x + turb_x + stretch_lr * x_rel_far)
                fy = yy + (-dv * (self.D0_far + dD_far) + du * turb_trn + shake_y + turb_y)
                v_far = cv2.remap(self.far_img, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                nx = xx + (-du * (self.D0_near + dD_near) + shake_x)
                ny = yy + (-dv * (self.D0_near + dD_near) + shake_y)
                v_near = cv2.remap(self.near_img, nx, ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                # Shift target region masks together with rigid camera shake
                plane = np.full((self.nr, self.nc), 600.0, dtype=np.float32)
                plane[self.far_mask] = v_far[self.far_mask]
                plane[self.near_mask] = v_near[self.near_mask]
                if self.mode == "shake":
                    # Apply rigid shake to entire composed frame cleanly (no stationary mask edge clip)
                    v_far0 = cv2.remap(self.far_img, xx - du * self.D0_far, yy - dv * self.D0_far, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    v_near0 = cv2.remap(self.near_img, xx - du * self.D0_near, yy - dv * self.D0_near, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    plane0 = np.full((self.nr, self.nc), 600.0, dtype=np.float32)
                    plane0[self.far_mask] = v_far0[self.far_mask]
                    plane0[self.near_mask] = v_near0[self.near_mask]
                    plane = cv2.remap(plane0, xx + shake_x, yy + shake_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                raw[dv + half :: self.p, du + half :: self.p] = plane + self.profile.default_dark_adu

        # Add realistic read + photon shot noise (gain ~ 0.34 DN^2/DN, read ~ 1.8 ADU)
        sig_n = np.sqrt(1.8**2 + 0.34 * np.maximum(raw - self.profile.default_dark_adu, 0.0))
        noisy = raw + self.rng.normal(0.0, sig_n).astype(np.float32)
        u16 = np.clip(np.round(noisy), 0, 4095).astype(np.uint16)
        truth = {
            "dD_far": dD_far,
            "dD_near": dD_near,
            "shake_x": shake_x,
            "shake_y": shake_y,
            "stretch_lr": stretch_lr,
        }
        return u16, truth
