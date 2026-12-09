"""Core algorithms for Indicator 1.3 Far-Field Light-Field Perception Range (USAF-1951 MTF).

Designed for MARS-6500 9x9 (SN: CFR24070002) + Titan M1-R LiDAR + DFvision 1200x1200 mm
honeycomb aluminum USAF-1951 target (-6 to 0, mounted low on wheeled aluminum stand):
  1. Pure-APD2 frontal plane candidates with tests for floor, posts, backwall and foreground.
  2. Physical-scale CAD template NCC + 2D ECC registration
     with optional operator click-hint fallback.
  3. Up to 45 flat-fielded views digitally refocused on a 4x sampling grid,
     plus single-center-view baseline MTF for diagnostic comparison.
  4. Test-Outline §3.4.1.2 / §3.4.3 linear Michelson contrast = (I_max - I_min)/(I_max + I_min)
     on Table-9 selected USAF elements (-6-5, -6-4, -6-3) for both Horizontal & Vertical triplets.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import cv2
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent.parent

DEFAULT_USAF_SPEC_PATH = _REPO / "configs" / "usaf_dafan_1200mm_spec.json"
DEFAULT_USAF_TMPL_PATH = _REPO / "configs" / "usaf_dafan_1200mm_template.png"

# Empirically measured on MARS-6500 9x9 locked at zoom=23900 / focus=32850 (2026-12-03 accept run)
DEFAULT_F_MLA_PX = 6205.0
DEFAULT_BOARD_MM = 1200.0
DEFAULT_PITCH_MM = 0.028827  # 9.0085 * 3.2 um

# Fallback Table-9 rules matching Project Test Outline v7 §3.4.3 Table 9
TABLE9_RULES = [
    {"z_min_m": 0.0,   "z_max_m": 91.0,  "usaf": "-6-5", "lp_mm": 0.0248},
    {"z_min_m": 91.0,  "z_max_m": 102.0, "usaf": "-6-4", "lp_mm": 0.0221},
    {"z_min_m": 102.0, "z_max_m": 150.0, "usaf": "-6-3", "lp_mm": 0.0197},
]


def select_table9_element(z_m: float | None, override: str = "auto") -> tuple[str, float]:
    """Return (usaf_id, obj_lp_mm) according to Test Outline Table 9 or manual override."""
    lp_map = {"-6-5": 0.0248, "-6-4": 0.0221, "-6-3": 0.0197, "-6-6": 0.02784, "-6-2": 0.01754, "-6-1": 0.015625}
    ov = str(override or "auto").strip()
    if ov in lp_map:
        return ov, lp_map[ov]
    z = 100.0 if (z_m is None or not math.isfinite(float(z_m))) else float(z_m)
    for rule in TABLE9_RULES:
        if rule["z_min_m"] <= z < rule["z_max_m"]:
            return str(rule["usaf"]), float(rule["lp_mm"])
    return "-6-3", 0.0197


def load_usaf_spec(
    spec_path: pathlib.Path | None = None,
    tmpl_path: pathlib.Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Load CAD-extracted 1200x1200 mm USAF spec JSON and clean grayscale master template."""
    sp = pathlib.Path(spec_path) if spec_path else DEFAULT_USAF_SPEC_PATH
    tp = pathlib.Path(tmpl_path) if tmpl_path else DEFAULT_USAF_TMPL_PATH
    if spec_path is None and not sp.is_file():
        # Also check sibling directory next to script (when deployed to P16Gen2 lidar_tools/)
        alt_sp = _HERE / "usaf_dafan_1200mm_spec.json"
        if alt_sp.is_file():
            sp = alt_sp
    if tmpl_path is None and not tp.is_file():
        alt_tp = _HERE / "usaf_dafan_1200mm_template.png"
        if alt_tp.is_file():
            tp = alt_tp
    spec = json.loads(sp.read_text(encoding="utf-8"))
    tmpl = cv2.imdecode(np.fromfile(tp, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if tmpl is None:
        raise FileNotFoundError(f"USAF master template not readable: {tp}")
    return spec, tmpl


# =============================================================================
# 1. Floor-Aware Pure-APD2 LiDAR Plane Extractor for Low-Mounted 1200x1200 Board
# =============================================================================
def extract_usaf_lidar_apd2(
    pts: dict[str, np.ndarray],
    z_min: float = 70.0,
    z_max: float = 118.5,
    board_w: float = 1.20,
    ax_lim: tuple[float, float] = (-0.065, 0.080),
    y_lim: tuple[float, float] = (-0.55, 2.50),
    max_plane_rms_mm: float = 40.0,
) -> dict[str, Any]:
    """Fit frontal APD2 planes in SDK coordinates (positive y down).

    The lower search boundary allows for sensor height plus range times the
    upward pitch. Check headroom above the 1.7 m stand using points outside the
    candidate tunnel as well. Both tests need coverage on the live station.
    """
    x = np.asarray(pts["x_mm"], dtype=np.float64) * 1e-3
    y = np.asarray(pts["y_mm"], dtype=np.float64) * 1e-3
    z = np.asarray(pts["z_mm"], dtype=np.float64) * 1e-3
    apd = np.asarray(pts["apd_id"], dtype=np.int32)
    fidx = np.asarray(pts["frame_idx"], dtype=np.int32) if "frame_idx" in pts else np.zeros_like(apd)

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    m_apd2 = finite & (z >= z_min) & (z <= z_max) & (apd == 2)
    if int(m_apd2.sum()) < 24:
        return {"ok": False, "reason": "too_few_apd2_pts", "occluded": False}

    xb, yb, zb = x[m_apd2], y[m_apd2], z[m_apd2]
    ax_b = xb / zb
    m_tun = (ax_b >= ax_lim[0]) & (ax_b <= ax_lim[1]) & (yb >= y_lim[0]) & (yb <= y_lim[1])
    if int(m_tun.sum()) < 20:
        return {"ok": False, "reason": "empty_tunnel", "occluded": False}

    xh, yh, zh = xb[m_tun], yb[m_tun], zb[m_tun]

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
            if len(z_peaks) >= 18:
                break
        z_peaks.sort()

    last_reject = "no_valid_board_plane"
    for z_pk in z_peaks:
        m_ts = np.abs(zh - z_pk) <= 0.25
        if int(m_ts.sum()) < 14:
            continue
        xs_s, ys_s, zs_s = xh[m_ts], yh[m_ts], zh[m_ts]

        cell = 0.28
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
        far_relax = z_pk > 85.0
        cand_flat = np.argsort(-sum3.ravel())
        tested: list[tuple[float, float]] = []

        for fi_c in cand_flat[:40]:
            ry_b, rx_b = divmod(int(fi_c), nx_g)
            if sum3[ry_b, rx_b] < (12 if far_relax else 18):
                break
            if ry_b < 1 or ry_b >= ny_g - 1 or rx_b < 1 or rx_b >= nx_g - 1:
                continue
            patch = cnt_g[ry_b - 1 : ry_b + 2, rx_b - 1 : rx_b + 2]
            p_max = int(patch.max())
            if p_max < (2 if far_relax else 3):
                continue
            thr = max(1 if far_relax else 2, int(np.ceil((0.14 if far_relax else 0.20) * p_max)))
            n_solid = int((patch >= thr).sum())
            col_sums = patch.sum(axis=0)
            row_sums = patch.sum(axis=1)
            min_strip = 2 if far_relax else 3
            if (
                n_solid < 7
                or int(col_sums.min()) < max(min_strip, int(0.14 * col_sums.max()))
                or int(row_sums.min()) < max(min_strip, int(0.14 * row_sums.max()))
            ):
                last_reject = f"narrow_post(z={z_pk:.2f}m,sol={n_solid})"
                continue

            cx_c = x0_g + (rx_b + 0.5) * cell
            cy_c = y0_g + (ry_b + 0.5) * cell
            if any(abs(cx_c - tx) < 0.65 and abs(cy_c - ty) < 0.65 for tx, ty in tested):
                continue
            tested.append((cx_c, cy_c))

            m_rough = (
                m_apd2
                & (np.abs(z - z_pk) <= 0.22)
                & (np.abs(x - cx_c) <= 0.62 * board_w)
                & (np.abs(y - cy_c) <= 0.62 * board_w)
                & (y >= y_lim[0])
                & (y <= y_lim[1])
            )
            if int(m_rough.sum()) < (14 if far_relax else 20):
                continue
            xr, yr, zr = x[m_rough], y[m_rough], z[m_rough]
            x0 = 0.5 * (float(np.percentile(xr, 5)) + float(np.percentile(xr, 95)))
            y0 = 0.5 * (float(np.percentile(yr, 5)) + float(np.percentile(yr, 95)))
            z_seed = float(np.median(zr))

            hw = 0.40 * board_w
            m_board = (m_apd2 & (np.abs(z - z_seed) <= 0.14)
                       & (np.abs(x - x0) <= hw) & (np.abs(y - y0) <= hw)
                       & (y >= y_lim[0]) & (y <= y_lim[1]))
            px, py, pz = x[m_board], y[m_board], z[m_board]
            pf = fidx[m_board]
            if pz.size < (12 if far_relax else 18):
                last_reject = f"few_interior_apd2(z={z_seed:.2f}m,n={pz.size})"
                continue

            xm, ym = float(np.mean(px)), float(np.mean(py))
            des = np.column_stack([np.ones_like(px), px - xm, py - ym])
            coef, _, rank, _ = np.linalg.lstsq(des, pz, rcond=None)
            if rank < 3:
                continue
            if abs(float(coef[1])) > 0.35 or abs(float(coef[2])) > 0.35:
                last_reject = f"non_frontal(z={z_seed:.2f}m,bx={coef[1]:.2f},by={coef[2]:.2f})"
                continue

            res = pz - des @ coef
            mad_z = float(np.median(np.abs(res)))
            inl = np.abs(res) <= max(0.015, 3.0 * 1.4826 * mad_z)
            if int(inl.sum()) < min(14, pz.size):
                inl = np.ones_like(res, dtype=bool)
            coef, _, rank, _ = np.linalg.lstsq(des[inl], pz[inl], rcond=None)
            if rank < 3 or np.max(np.abs(coef[1:])) > 0.35:
                continue
            res_in = pz[inl] - des[inl] @ coef
            z_plane = float(coef[0])
            plane_rms_mm = float(np.sqrt(np.mean(res_in ** 2)) * 1000.0)
            if plane_rms_mm > max_plane_rms_mm:
                last_reject = f"high_plane_rms(z={z_plane:.2f}m,rms={plane_rms_mm:.1f}mm)"
                continue

            # Coplanar extent check (1200x1200 mm board -> >= 0.78 x 0.75 m solid coplanar)
            m_ext = (
                m_apd2
                & (np.abs(x - xm) <= 0.75)
                & (np.abs(y - ym) <= 0.75)
                & (y >= y_lim[0])
                & (y <= y_lim[1])
                & (np.abs(z - (z_plane + coef[1] * (x - xm) + coef[2] * (y - ym))) <= 0.05)
            )
            if int(m_ext.sum()) < (14 if far_relax else 20):
                continue
            x_ext = float(np.percentile(x[m_ext], 95) - np.percentile(x[m_ext], 5))
            y_ext = float(np.percentile(y[m_ext], 95) - np.percentile(y[m_ext], 5))
            if x_ext < 0.75 or y_ext < 0.72:
                last_reject = f"small_ext(z={z_plane:.2f}m,w={x_ext:.2f},h={y_ext:.2f})"
                continue

            # Relative free-standing headroom check strictly above board + 1.7 m aluminum stand rail
            y_top_b = float(np.percentile(y[m_ext], 5))
            head_lo = y_top_b - 1.05
            head_hi = y_top_b - 0.65
            z_fit = z_plane + coef[1] * (x - xm) + coef[2] * (y - ym)
            m_col = m_apd2 & (np.abs(x - xm) <= 0.25) & (np.abs(z - z_fit) <= 0.14)
            m_head = m_col & (y >= head_lo) & (y <= head_hi)
            m_core = m_col & (y >= ym - 0.18) & (y <= ym + 0.18)
            head_ratio = float(m_head.sum()) / max(float(m_core.sum()), 1.0)
            if head_ratio > 0.45:
                last_reject = f"wall_or_door(z={z_plane:.2f}m,x={xm:+.2f},head={head_ratio:.2f})"
                continue
            # Headroom may fall above the LiDAR scan or above a wall's
            # visible extent. Also test coplanar continuation past the board.
            dx = x - xm
            slab = m_apd2 & (np.abs(z - z_fit) <= 0.05) & (np.abs(y - ym) <= 0.33)
            side_start = 0.5 * board_w + 0.12
            lateral = slab & (np.abs(dx) >= side_start) & (np.abs(dx) <= side_start + 0.35)
            lateral_pts = max(int((lateral & (dx < 0)).sum()), int((lateral & (dx > 0)).sum()))
            lateral_ratio = lateral_pts / max(int((slab & (np.abs(dx) <= 0.25)).sum()), 1)
            if lateral_pts >= 8 and lateral_ratio > 0.45:
                last_reject = f"wide_plane(z={z_plane:.2f}m,side={lateral_ratio:.2f})"
                continue

            per_frame = []
            for fi in sorted(set(int(v) for v in pf[inl])):
                mf = pf[inl] == fi
                if int(mf.sum()) >= 4:
                    z_at_center = pz[inl][mf] - des[inl][mf, 1:] @ coef[1:]
                    per_frame.append(round(float(np.median(z_at_center)), 4))
            frame_spread_mm = round((max(per_frame) - min(per_frame)) * 1000.0, 1) if len(per_frame) >= 2 else 0.0

            z_frac = z / max(z_plane, 1.0)
            half_footprint = 0.5 * board_w * z_frac + 0.03
            m_fg = (
                finite
                & (z >= 2.5)
                & (z <= z_plane - 2.0)
                & (np.abs(x - xm * z_frac) <= half_footprint)
                & (np.abs(y - ym * z_frac) <= half_footprint)
            )
            fg_pts = int(m_fg.sum())
            occluded = (fg_pts >= 150) or (frame_spread_mm > 55.0)

            return {
                "ok": True,
                "reason": "",
                "z_apd2_m": round(z_plane, 4),
                "plane_rms_mm": round(plane_rms_mm, 2),
                "n_pts_apd2": int(inl.sum()),
                "board_xy_m": [round(xm, 3), round(ym, 3)],
                "ext_wh_m": [round(x_ext, 2), round(y_ext, 2)],
                "head_ratio": round(head_ratio, 3),
                "head_pts": int(m_head.sum()),
                "lateral_ratio": round(lateral_ratio, 3),
                "per_frame_z_m": per_frame,
                "frame_spread_mm": frame_spread_mm,
                "fg_pts": fg_pts,
                "occluded": bool(occluded),
            }

    return {"ok": False, "reason": last_reject, "occluded": False}


# =============================================================================
# 2. Physical-Scale Master Template NCC + 2D ECC Registration
# =============================================================================
def _norm_f32(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if not finite.size:
        return np.zeros_like(a)
    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        lo, hi = finite.min(), finite.max()
    return np.nan_to_num(np.clip((a - float(lo)) / max(float(hi - lo), 1e-6), 0.0, 1.0)).astype(np.float32, copy=False)


def _refine_board_pose(
    obs: np.ndarray, tmpl: np.ndarray, pose: np.ndarray, up: int,
) -> tuple[np.ndarray, float | None]:
    """Compose the ECC template-to-input residual with the board-edge pose."""
    h, w = obs.shape
    th, tw = tmpl.shape
    m_px = pose.copy()
    m_px[:, :2] /= [tw, th]
    m_px[:, 2] += m_px[:, :2] @ [0.5, 0.5]
    ref = cv2.warpAffine(tmpl.astype(np.float32) / 255.0, m_px, (w, h),
                         flags=cv2.INTER_LINEAR, borderValue=0.85)
    ref = cv2.GaussianBlur(ref, (0, 0), 0.55 * up)
    mask = np.zeros_like(tmpl)
    mask[round(th * 0.05):round(th * 0.95), round(tw * 0.05):round(tw * 0.95)] = 255
    # OpenCV's inputMask is in observed-image coordinates. Use the initial
    # pose and exclude unsupported reconstruction pixels.
    mask = cv2.warpAffine(mask, m_px, (w, h), flags=cv2.INTER_NEAREST)
    mask[~np.isfinite(obs)] = 0
    try:
        cc, warp = cv2.findTransformECC(
            ref, _norm_f32(obs), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), mask, 3 if up == 1 else 5,
        )
    except cv2.error:
        return pose, None
    if not math.isfinite(cc) or cc < 0.45 or not np.isfinite(warp).all():
        return pose, None
    refined = warp @ np.vstack([pose, [0.0, 0.0, 1.0]])
    center = np.array([0.5, 0.5, 1.0])
    sv = np.linalg.svd(warp[:, :2], compute_uv=False)
    if (0.94 <= sv.min() and sv.max() <= 1.06
            and np.linalg.norm((refined - pose) @ center) < 3.0 * up
            and abs(math.atan2(warp[1, 0], warp[0, 0])) < math.radians(6)):
        return refined, float(cc)
    return pose, None


def detect_usaf_board(
    ctr_view: np.ndarray,
    tmpl_u8: np.ndarray,
    z_hint_m: float | None = None,
    f_mla_px: float = DEFAULT_F_MLA_PX,
    board_mm: float = DEFAULT_BOARD_MM,
    click_hint_xy: tuple[float, float] | None = None,
    search_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Locate the 1200x1200 mm DFvision USAF board in upright center view via scale-locked NCC + ECC.

    Returns dict with:
      ok, cx, cy, size_px, angle_deg, ncc, M_board2img (2x3 affine from [0..1]x[0..1] -> ctr_view px)
    """
    H, W = ctr_view.shape[:2]

    # Search ROI: around user click hint if provided, else corridor doorway opening
    if click_hint_xy is not None:
        hx, hy = float(click_hint_xy[0]), float(click_hint_xy[1])
        sx0 = max(0, int(round(hx - 115)))
        sy0 = max(0, int(round(hy - 115)))
        sx1 = min(W, int(round(hx + 115)))
        sy1 = min(H, int(round(hy + 115)))
    elif search_box is not None:
        sx0, sy0, sx1, sy1 = [int(v) for v in search_box]
        sx0, sy0 = max(0, sx0), max(0, sy0)
        sx1, sy1 = min(W, sx1), min(H, sy1)
    else:
        # Default corridor search zone covering 85-115 m doorway (x in 35%..68%, y in 22%..78%)
        sx0, sy0 = int(round(0.35 * W)), int(round(0.22 * H))
        sx1, sy1 = int(round(0.68 * W)), int(round(0.78 * H))

    roi = _norm_f32(ctr_view[sy0:sy1, sx0:sx1])
    rh, rw = roi.shape[:2]

    # Build physical scale candidates (board pixel size = (board_mm/1000) * f_mla_px / z)
    if z_hint_m is not None and math.isfinite(float(z_hint_m)) and 40.0 <= float(z_hint_m) <= 160.0:
        w_nom = (board_mm * 1e-3 * f_mla_px) / float(z_hint_m)
        sizes = [int(round(w_nom * s)) for s in np.linspace(0.92, 1.08, 9)]
    else:
        # Blind sweep across 84..116 m
        sizes = [int(round((board_mm * 1e-3 * f_mla_px) / zv)) for zv in np.linspace(84.0, 116.0, 13)]
    sizes = sorted(set(s for s in sizes if 38 <= s <= min(rh - 4, rw - 4)))
    if not sizes:
        return {"ok": False, "reason": "no_valid_scale_in_roi"}

    # Use inner 90% of board template for NCC so floor/frame contact at outer 5% border never spoils score!
    m_in = 0.05
    tmpl_f = tmpl_u8.astype(np.float32) / 255.0

    best = {"score": -1.0, "size": 74, "x0": 0.0, "y0": 0.0}
    for sz in sizes:
        margin = int(round(m_in * sz))
        sz_in = sz - 2 * margin
        if sz_in >= rh - 2 or sz_in >= rw - 2:
            continue
        t_rs = cv2.resize(tmpl_f, (sz, sz), interpolation=cv2.INTER_AREA)
        t_rs = cv2.GaussianBlur(t_rs, (3, 3), 0.65)
        res = cv2.matchTemplate(roi, t_rs[margin:-margin, margin:-margin], cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        if float(max_v) > best["score"]:
            # Convert inner-crop top-left back to full-board top-left in ctr_view coordinates
            bx0 = sx0 + float(max_loc[0]) - margin - 0.5
            by0 = sy0 + float(max_loc[1]) - margin - 0.5
            best = {"score": float(max_v), "size": float(sz), "x0": bx0, "y0": by0}

    if best["score"] < 0.30:
        return {"ok": False, "reason": f"low_ncc({best['score']:.3f})", "ncc": round(best["score"], 4)}

    sz = best["size"]
    pad = int(round(0.22 * sz)) + 6
    px0 = max(0, int(round(best["x0"])) - pad)
    py0 = max(0, int(round(best["y0"])) - pad)
    px1 = min(W, int(round(best["x0"] + sz)) + pad)
    py1 = min(H, int(round(best["y0"] + sz)) + pad)
    M = np.array([[sz, 0, best["x0"] - px0], [0, sz, best["y0"] - py0]], dtype=np.float64)
    M, ecc = _refine_board_pose(ctr_view[py0:py1, px0:px1], tmpl_u8, M, up=1)
    M[:, 2] += [px0, py0]
    corners = M @ np.array([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    if np.any(corners.min(axis=1) < -0.5) or np.any(corners.max(axis=1) > [W - 0.5, H - 0.5]):
        return {"ok": False, "reason": "board_clipped", "ncc": round(best["score"], 4)}
    cx_init, cy_init = M @ [0.5, 0.5, 1.0]

    return {
        "ok": True,
        "reason": "",
        "cx": round(cx_init, 3),
        "cy": round(cy_init, 3),
        "size_px": round(float(np.linalg.norm(M[:, :2], axis=0).mean()), 3),
        "angle_deg": round(math.degrees(math.atan2(M[1, 0], M[0, 0])), 3),
        "ncc": round(best["score"], 4),
        "ecc": round(ecc, 4) if ecc is not None else None,
        "M_board2img": M.tolist(),
    }


# =============================================================================
# 3. 45-View 4x Physical Light-Field Digital Refocusing Reconstruction
# =============================================================================
def _shift_and_add_4x(
    views_ff: np.ndarray,
    valid_mask: np.ndarray,
    uv_in: np.ndarray,
    slope: float,
    up: int = 4,
    box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Shift-and-add 45 flat-fielded sub-aperture views onto a (up*H, up*W) super-resolved grid.

    For view (u, v), scene at disparity slope `s` shifts by `(du*s, dv*s)` in microlens pixels;
    inverting that shift aligns all 45 sub-aperture samples to the exact target focal plane with
    sub-microlens phase coverage (1/up pixel resolution).
    """
    n_v, h, w = views_ff.shape
    x0, y0, x1, y1 = box if box is not None else (0, 0, w * up, h * up)
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    gx_base = (gx + 0.5) / float(up) - 0.5
    gy_base = (gy + 0.5) / float(up) - 0.5

    acc = np.zeros(gx.shape, dtype=np.float32)
    wsum = np.zeros_like(acc)
    for k in range(n_v):
        du, dv = float(uv_in[k, 0]), float(uv_in[k, 1])
        mx = gx_base + float(du * slope)
        my = gy_base + float(dv * slope)
        mask = valid_mask[k]
        if not mask.any():
            continue
        warped = cv2.remap(views_ff[k], mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if mask.all():
            acc += warped
            wsum += 1.0
        else:
            # A valid interpolation center is insufficient for an 8-tap
            # Lanczos kernel. Fall back to normalized bilinear near bad pixels.
            support = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
            full = cv2.remap(support, mx - 0.5, my - 0.5, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
            wk = cv2.remap(mask.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            good_signal = np.where(mask, views_ff[k], 0.0)
            signal = cv2.remap(good_signal, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += np.where(full, warped, signal)
            wsum += np.where(full, 1.0, wk)
    return np.divide(acc, wsum, out=np.full_like(acc, np.nan), where=wsum > 0)


def reconstruct_usaf_roi_4x(
    lat: Any,
    raw_frames: list[np.ndarray],
    dark_f32: np.ndarray | float,
    white_net_f32: np.ndarray | None,
    det: dict[str, Any],
    tmpl_u8: np.ndarray,
    z_ref_m: float | None = None,
    calib: dict[str, Any] | None = None,
    up: int = 4,
) -> dict[str, Any]:
    """Decode tight raw ROI -> 45-view 4x digital refocusing (auto fine-focus sweep) + center baseline."""
    cx, cy, sz = float(det["cx"]), float(det["cy"]), float(det["size_px"])
    pad = int(math.ceil(0.32 * sz)) + 8
    y0 = max(0, int(round(cy - 0.5 * sz)) - pad)
    y1 = min(lat.nr, int(round(cy + 0.5 * sz)) + pad + 1)
    x0 = max(0, int(round(cx - 0.5 * sz)) - pad)
    x1 = min(lat.nc, int(round(cx + 0.5 * sz)) + pad + 1)

    cx_c = lat.cx[y0:y1, x0:x1]
    cy_c = lat.cy[y0:y1, x0:x1]
    rx0 = max(0, int(math.floor(float(cx_c.min()))) - 8)
    rx1 = min(raw_frames[0].shape[1], int(math.ceil(float(cx_c.max()))) + 9)
    ry0 = max(0, int(math.floor(float(cy_c.min()))) - 8)
    ry1 = min(raw_frames[0].shape[0], int(math.ceil(float(cy_c.max()))) + 9)

    # A temporal mean preserves linear intensity, but can blur moving bars.
    raw_mean = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)
    sat = np.zeros_like(raw_mean, dtype=bool)
    for fr in raw_frames:
        raw_roi = fr[ry0:ry1, rx0:rx1]
        raw_mean += raw_roi
        sat |= raw_roi >= 4090
    raw_mean /= len(raw_frames)
    roi_sat_px = int(sat.sum())

    M_view = np.asarray(det["M_board2img"], dtype=np.float64)
    corners = M_view @ np.array([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    mx, my = [v.astype(np.float32)[None, :] for v in corners]
    raw_corners = np.column_stack([
        cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        for a in (lat.cx, lat.cy)
    ]) - [rx0, ry0]
    board_mask = np.zeros_like(sat, dtype=np.uint8)
    cv2.fillConvexPoly(board_mask, np.rint(raw_corners).astype(np.int32), 1)
    board_sat_px = int(np.count_nonzero(sat & (board_mask != 0)))
    flat = white_net_f32 if white_net_f32 is not None else np.broadcast_to(np.float32(1000), raw_frames[0].shape)
    views_all, valid_all = lat.decode_views_from_roi_crop(
        raw_mean, dark_f32, flat, y0, y1, x0, x1, ry0, ry1, rx0, rx1, min_gain_ratio=0.55
    )
    valid_all &= np.isfinite(views_all)

    keep_45 = lat.r2 <= 13.0
    views_45 = views_all[keep_45]
    valid_45 = valid_all[keep_45]
    uv_45 = lat.uv[keep_45]
    ctr_idx_45 = int(np.where((uv_45[:, 0] == 0) & (uv_45[:, 1] == 0))[0][0])

    # Baseline single-center-view upsampled 4x (exact same grid & linear scale as 4x refocused!)
    oh, ow = (y1 - y0) * up, (x1 - x0) * up
    ctr_slice = slice(ctr_idx_45, ctr_idx_45 + 1)
    ctr_4x = _shift_and_add_4x(views_45[ctr_slice], valid_45[ctr_slice], uv_45[ctr_slice], 0.0, up=up)

    # Initial refocus slope from frozen calibration curve (D(Z) = A/Z + C, negative near 100 m)
    s0 = -0.30
    if calib and z_ref_m is not None and math.isfinite(float(z_ref_m)) and float(z_ref_m) > 5.0:
        A_c = float(calib.get("A_px_m", 33.3145))
        C_c = float(calib.get("C_px", -0.6299))
        # The slope sweep includes both signs. The B1 Fourier estimator's
        # phase convention differs from directly sampling at x + du*s.
        s_est = A_c / float(z_ref_m) + C_c
        s0 = float(s_est)

    # Local board inner window in 4x coords for fast focus sharpness scoring (Tenengrad)
    # Convert M_board2img from full ctr_view coords -> 4x ROI pixel coords
    # Center of pixel k in ctr_view maps to (k - x0 + 0.5)*up - 0.5 in 4x ROI
    M_4x = M_view.copy()
    M_4x[0, 0] *= up; M_4x[0, 1] *= up; M_4x[0, 2] = (M_4x[0, 2] - x0 + 0.5) * up - 0.5
    M_4x[1, 0] *= up; M_4x[1, 1] *= up; M_4x[1, 2] = (M_4x[1, 2] - y0 + 0.5) * up - 0.5

    # Focus scoring window: left half of board where Group -6 bars live ([0.12..0.46, 0.20..0.82])
    c_pts = np.array([[0.12, 0.20, 1.0], [0.46, 0.20, 1.0], [0.46, 0.82, 1.0], [0.12, 0.82, 1.0]])
    p_4x = (M_4x @ c_pts.T).T
    fx0 = max(2, int(round(min(p_4x[:, 0]))))
    fx1 = min(ow - 2, int(round(max(p_4x[:, 0]))))
    fy0 = max(2, int(round(min(p_4x[:, 1]))))
    fy1 = min(oh - 2, int(round(max(p_4x[:, 1]))))

    # Auto fine digital refocus sweep covering both sign conventions around |s0|
    # Score only the board window during the sweep.
    cand_slopes = sorted(set(
        list(np.round(np.linspace(-0.75, 0.75, 19), 3))
        + list(np.round(np.linspace(s0 - 0.16, s0 + 0.16, 9), 3))
        + list(np.round(np.linspace(-s0 - 0.16, -s0 + 0.16, 9), 3))
    ))
    best_s = 0.0
    best_sharp = -1.0
    up_c = 2
    coarse_box = tuple(int(v * up_c / up) for v in (fx0, fy0, fx1, fy1))
    fine_box = (fx0, fy0, fx1, fy1)

    def focus_score(s: float, oversample: int, box: tuple[int, int, int, int]) -> float:
        patch = _shift_and_add_4x(views_45, valid_45, uv_45, s, up=oversample, box=box)
        if patch.size < 16 or not np.isfinite(patch).all():
            return -math.inf
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.mean(gx * gx + gy * gy))

    for sc in cand_slopes:
        sharp = focus_score(float(sc), up_c, coarse_box)
        if sharp > best_sharp:
            best_sharp = sharp
            best_s = float(sc)

    # Fine 4x refinement around best_s (+-0.06 in 0.02 steps)
    best_sharp_4x = -1.0
    for sf in np.linspace(best_s - 0.06, best_s + 0.06, 7):
        sh = focus_score(float(sf), up, fine_box)
        if sh > best_sharp_4x:
            best_sharp_4x = sh
            best_s = float(sf)
    best_im_4x = _shift_and_add_4x(views_45, valid_45, uv_45, best_s, up=up)
    M_4x_ref, ecc = _refine_board_pose(best_im_4x, tmpl_u8, M_4x, up=up)

    return {
        "recon_4x": best_im_4x,
        "center_4x": ctr_4x,
        "M_board2recon": M_4x_ref,
        "M_board2center": M_4x,
        "roi_box_view": (x0, y0, x1, y1),
        "best_slope": round(best_s, 4),
        "roi_sat_px": roi_sat_px,
        "board_sat_px": board_sat_px,
        "recon_ecc": round(ecc, 4) if ecc is not None else None,
        "valid_views": int(np.count_nonzero(valid_45.any(axis=(1, 2)))),
        "focus_scored": best_sharp_4x >= 0,
        "up": up,
    }


# =============================================================================
# 4. Exact Test-Outline §3.4.1 / §3.4.3 MTF Calculation on USAF 3-Bar Elements
# =============================================================================
def _measure_triplet_mtf(
    img_lin: np.ndarray,
    M_board2img: np.ndarray,
    box_norm: list[float],
    ori: str,
    patch_n: int = 100,
) -> dict[str, Any]:
    """Warp a single 3-bar USAF triplet (H or V) into a canonical 100x100 axis-aligned linear patch
    and measure exact §3.4.1.2 MTF = (I_max - I_min) / (I_max + I_min).

    Canonical 100x100 geometry of a standard 5:1 USAF 3-bar element:
      - 3 dark bars occupy [0..20], [40..60], [80..100] -> bar centers at 10, 50, 90
      - 2 bright gaps occupy [20..40], [60..80] -> gap centers at 30, 70
      - Central 60% along bar length [20..80] is averaged to form a clean 1D intensity profile.
    """
    x0, y0, x1, y1 = [float(v) for v in box_norm]
    src_norm = np.array([
        [x0, y0, 1.0],
        [x1, y0, 1.0],
        [x0, y1, 1.0],
    ], dtype=np.float64)
    src_img = (M_board2img @ src_norm.T).T.astype(np.float32)
    corners = np.vstack([src_img, src_img[1] + src_img[2] - src_img[0]])
    if np.any(corners < -0.5) or np.any(corners > np.array(img_lin.shape[::-1]) - 0.5):
        return {"mtf": None}
    dst_can = np.array([[-0.5, -0.5], [patch_n - 0.5, -0.5], [-0.5, patch_n - 0.5]], dtype=np.float32)
    M_warp = cv2.getAffineTransform(src_img, dst_can)
    patch = cv2.warpAffine(img_lin, M_warp, (patch_n, patch_n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if not np.isfinite(patch).all():
        return {"mtf": None}

    c0, c1 = int(round(0.20 * patch_n)), int(round(0.80 * patch_n))
    if ori == "H":
        # Horizontal bars vary along Y (axis 0), uniform along X (axis 1)
        prof = np.mean(patch[:, c0:c1], axis=1)
    else:
        # Vertical bars vary along X (axis 1), uniform along Y (axis 0)
        prof = np.mean(patch[c0:c1, :], axis=0)

    # Locate 3 troughs around 10, 50, 90 and 2 peaks around 30, 70 (within +-8 px search window)
    t_ctrs = [int(patch_n * f) for f in (0.1, 0.5, 0.9)]
    p_ctrs = [int(patch_n * f) for f in (0.3, 0.7)]
    win = max(1, round(patch_n * 0.08))
    troughs, t_pos = [], []
    for tc in t_ctrs:
        lo, hi = max(0, tc - win), min(patch_n, tc + win + 1)
        seg = prof[lo:hi]
        idx = int(np.argmin(seg)) + lo
        troughs.append(float(prof[idx]))
        t_pos.append(idx)

    peaks, p_pos = [], []
    for pc in p_ctrs:
        lo, hi = max(0, pc - win), min(patch_n, pc + win + 1)
        seg = prof[lo:hi]
        idx = int(np.argmax(seg)) + lo
        peaks.append(float(prof[idx]))
        p_pos.append(idx)

    i_max = float(np.mean(peaks))
    i_min = float(np.mean(troughs))
    denom = i_max + i_min
    mtf = max(0.0, (i_max - i_min) / denom) if denom > 1e-6 and i_min >= 0 else None

    return {
        "mtf": mtf,
        "i_max": round(i_max, 2),
        "i_min": round(i_min, 2),
        "peaks": [round(v, 2) for v in peaks],
        "troughs": [round(v, 2) for v in troughs],
        "peak_pos": p_pos,
        "trough_pos": t_pos,
        "profile": [round(float(v), 2) for v in prof[::2]],  # 50 samples for compact live plotting
        "patch": patch,
    }


def evaluate_usaf_elements(
    recon_4x: np.ndarray,
    center_4x: np.ndarray,
    M_board2recon: np.ndarray,
    spec: dict[str, Any],
    z_ref_m: float | None,
    usaf_override: str = "auto",
    M_board2center: np.ndarray | None = None,
    up: int = 4,
) -> dict[str, Any]:
    """Measure both axes and report Table 9 and registered-pitch element choices."""
    sel_usaf, sel_lp = select_table9_element(z_ref_m, override=usaf_override)
    elements_cfg = spec.get("elements") or {}
    center_pose = M_board2recon if M_board2center is None else M_board2center
    basis = center_pose[:, :2] / up
    det_basis = abs(float(np.linalg.det(basis)))

    all_el: dict[str, Any] = {}
    for el_name, ecfg in elements_cfg.items():
        el_res: dict[str, Any] = {"lp_mm": ecfg.get("lp_mm_nominal")}
        mtf_lf_vals, mtf_ctr_vals = [], []
        frequencies = []
        for ori in ("H", "V"):
            if ori not in ecfg:
                continue
            r_lf = _measure_triplet_mtf(recon_4x, M_board2recon, ecfg[ori]["box_norm"], ori)
            r_ct = _measure_triplet_mtf(center_4x, center_pose, ecfg[ori]["box_norm"], ori)
            el_res[f"{ori}_lf4x"] = {k: v for k, v in r_lf.items() if k != "patch"}
            el_res[f"{ori}_center"] = {k: v for k, v in r_ct.items() if k != "patch"}
            mtf_lf_vals.append(r_lf["mtf"])
            mtf_ctr_vals.append(r_ct["mtf"])
            # Line spacing is perpendicular to the bars, including affine shear.
            bar_length = float(np.linalg.norm(basis[:, 0 if ori == "H" else 1]))
            period_px = float(ecfg[ori]["pitch_norm"]) * det_basis / max(bar_length, 1e-9)
            freq = 1.0 / (period_px * DEFAULT_PITCH_MM) if period_px > 0 else None
            el_res[f"{ori}_period_px"] = period_px
            el_res[f"{ori}_img_lp_mm"] = freq
            if freq is not None:
                frequencies.append(freq)
        el_res["mtf_lf4x"] = float(np.mean(mtf_lf_vals)) if len(mtf_lf_vals) == 2 and None not in mtf_lf_vals else None
        el_res["mtf_center"] = float(np.mean(mtf_ctr_vals)) if len(mtf_ctr_vals) == 2 and None not in mtf_ctr_vals else None
        el_res["img_lp_mm"] = min(frequencies) if len(frequencies) == 2 else None
        all_el[el_name] = el_res

    sel = all_el.get(sel_usaf) or {}
    img_lp_mm = sel.get("img_lp_mm")
    eligible = [
        (r["img_lp_mm"], name) for name, r in all_el.items()
        if r["img_lp_mm"] is not None and r["img_lp_mm"] >= 10.0
    ]

    return {
        "usaf_id": sel_usaf,
        "obj_lp_mm": sel_lp,
        "img_lp_mm": img_lp_mm,
        "nearest_10_usaf_id": min(eligible)[1] if eligible else None,
        "mtf_lf4x": sel.get("mtf_lf4x"),
        "mtf_h_lf4x": (sel.get("H_lf4x") or {}).get("mtf"),
        "mtf_v_lf4x": (sel.get("V_lf4x") or {}).get("mtf"),
        "mtf_center": sel.get("mtf_center"),
        "pass_0p2": bool(sel.get("mtf_lf4x") is not None and float(sel["mtf_lf4x"]) > 0.2),
        "all_elements": all_el,
    }


MAX_STATION_GAP_M = 1.5


def valid_perception_record(r: dict[str, Any]) -> bool:
    z, m = r.get("z_ref_m"), r.get("mtf")
    return (
        z is not None and math.isfinite(float(z)) and 90.0 <= float(z) <= 110.0
        and m is not None and math.isfinite(float(m))
        and not r.get("occluded")
        and r.get("status_tag") not in {"过曝", "遮挡", "未检出"}
        and r.get("measurement_valid", True)
    )


def compute_perception_range_summary(records: list[dict[str, Any]], threshold: float = 0.2) -> dict[str, Any]:
    """Conservative measured span of the passing component that brackets 100 m."""
    by_depth: dict[float, float | None] = {}
    invalid_zs: list[float] = []
    for r in records:
        z = r.get("z_ref_m")
        if z is None or not math.isfinite(float(z)) or not 90.0 <= float(z) <= 110.0:
            continue
        z = float(z)
        if valid_perception_record(r):
            m = float(r["mtf"])
            old = by_depth.get(z)
            by_depth[z] = min(old, m) if old is not None else m
        else:
            invalid_zs.append(z)
    valid_zs = sorted(by_depth.keys())
    for zi in invalid_zs:
        # Keep an un-retried invalid/occluded station as a gap break, but let a
        # clean retry at the same station (within +-0.35 m) supersede it.
        if not any(abs(zi - zv) <= 0.35 for zv in valid_zs):
            by_depth.setdefault(zi, None)
    pts = sorted(by_depth.items())
    vals = [m for _, m in pts if m is not None]
    lo = hi = start = prev = None
    for z, m in pts:
        if m is None or m <= threshold:
            start = prev = None
            continue
        if prev is None or z - prev > MAX_STATION_GAP_M:
            start = z
        prev = z
        if start <= 100.0 <= z:
            lo, hi = start, z
    span = hi - lo if hi is not None else 0.0
    return {
        "n": len(vals),
        "n_pass": sum(m > threshold for m in vals),
        "range_m": round(span, 2),
        "z_min_pass_m": lo,
        "z_max_pass_m": hi,
        "mtf_max": round(max(vals), 4) if vals else None,
        "passed_10m": span >= 10.0,
        "curve_points": pts,
        "max_gap_m": MAX_STATION_GAP_M,
    }


# =============================================================================
# 5. Clean Visual Overlay Builder (matches 1.4 Viewer aesthetic)
# =============================================================================
def render_usaf_shot_overlay(
    ctr_view: np.ndarray,
    det: dict[str, Any] | None,
    recon_res: dict[str, Any] | None,
    mtf_res: dict[str, Any] | None,
    spec: dict[str, Any],
    out_w: int = 828,
    out_h: int = 620,
) -> np.ndarray:
    """Render clean 4:3 diagnostic overlay: corridor view + 4x refocused USAF inset + 1D bar profile."""
    # Auto-stretched center view for crisp human inspection (MTF was strictly computed on linear float32!)
    lo, hi = float(np.percentile(ctr_view, 1)), float(np.percentile(ctr_view, 99.5))
    u8 = np.clip((ctr_view - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.resize(u8, (out_w, out_h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    sx = float(out_w) / float(ctr_view.shape[1])
    sy = float(out_h) / float(ctr_view.shape[0])

    if det and det.get("ok"):
        M = np.asarray(det["M_board2img"], dtype=np.float64)
        corners_n = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
        pts_v = (M @ corners_n.T).T
        pts_d = np.round(pts_v * np.array([[sx, sy]])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts_d], True, (34, 197, 94), 2, cv2.LINE_AA)

    if recon_res is not None and mtf_res is not None and recon_res["focus_scored"]:
        r4 = recon_res["recon_4x"]
        M4 = np.asarray(recon_res["M_board2recon"], dtype=np.float64)
        # Warp exact clean board square [0..1]x[0..1] -> 240x240 display inset
        ins_sz = 240
        src_n = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float64)
        src_p = (M4 @ src_n.T).T.astype(np.float32)
        dst_p = np.array([[0, 0], [ins_sz - 1, 0], [0, ins_sz - 1]], dtype=np.float32)
        Mw = cv2.getAffineTransform(src_p, dst_p)
        b_lin = cv2.warpAffine(r4, Mw, (ins_sz, ins_sz), flags=cv2.INTER_CUBIC)
        b_u8 = (_norm_f32(b_lin) * 255.0).astype(np.uint8)
        ins_bgr = cv2.cvtColor(b_u8, cv2.COLOR_GRAY2BGR)

        # Draw crisp boxes around active Table-9 USAF element H (emerald) & V (cobalt)
        sel_id = str(mtf_res.get("usaf_id") or "-6-4")
        ecfg = (spec.get("elements") or {}).get(sel_id) or {}
        for ori, col in (("H", (16, 185, 129)), ("V", (235, 99, 37))):  # BGR!
            if ori in ecfg:
                bx0, by0, bx1, by1 = [int(round(v * ins_sz)) for v in ecfg[ori]["box_norm"]]
                cv2.rectangle(ins_bgr, (bx0 - 1, by0 - 1), (bx1 + 1, by1 + 1), col, 2, cv2.LINE_AA)

        # Place 4x refocused USAF board inset at bottom-right cleanly
        ix1, iy1 = out_w - 14, out_h - 14
        ix0, iy0 = ix1 - ins_sz, iy1 - ins_sz
        cv2.rectangle(vis, (ix0 - 3, iy0 - 3), (ix1 + 3, iy1 + 3), (255, 255, 255), -1)
        vis[iy0:iy1, ix0:ix1] = ins_bgr
        cv2.rectangle(vis, (ix0 - 2, iy0 - 2), (ix1 + 2, iy1 + 2), (34, 197, 94) if mtf_res.get("pass_0p2") else (68, 68, 239), 2)

        # Draw compact 1D bar-profile waveform card directly above the inset (240x86)
        all_el = mtf_res.get("all_elements") or {}
        sel_d = all_el.get(sel_id) or {}
        prof_h = (sel_d.get("H_lf4x") or {}).get("profile") or []
        prof_v = (sel_d.get("V_lf4x") or {}).get("profile") or []
        if prof_h or prof_v:
            ph, pw = 86, ins_sz
            py1 = iy0 - 10
            py0 = py1 - ph
            px0, px1 = ix0, ix1
            cv2.rectangle(vis, (px0 - 2, py0 - 2), (px1 + 2, py1 + 2), (248, 250, 252), -1)
            cv2.rectangle(vis, (px0 - 2, py0 - 2), (px1 + 2, py1 + 2), (203, 213, 225), 1)
            vals = prof_h + prof_v
            vmax = max(max(vals), 1e-3)
            for prof, col in ((prof_h, (16, 185, 129)), (prof_v, (235, 99, 37))):
                if len(prof) < 4:
                    continue
                pts_pl = []
                for k, v in enumerate(prof):
                    xp = px0 + 8 + int(round(k / float(len(prof) - 1) * (pw - 16)))
                    yp = py1 - 8 - int(round(max(0.0, v) / vmax * (ph - 28)))
                    pts_pl.append([xp, yp])
                cv2.polylines(vis, [np.array(pts_pl, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
            cv2.putText(vis, f"{sel_id} H/V 1D", (px0 + 8, py0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (51, 65, 85), 1, cv2.LINE_AA)

    return vis
