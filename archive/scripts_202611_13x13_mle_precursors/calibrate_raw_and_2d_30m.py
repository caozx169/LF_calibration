"""Calibrate 65MP RAW-domain and 2D cv2.remap-only 4D optical forward models on the 30.60 m scan.

Optical parameters, target border width ratio (`alpha_border`), and interior crosshair ratios are fitted
on the 31 retained unique focus steps (`is_unique_31 == True`) of `scan30m_200mm`; the 3 clean
repeat/anchor stations (`s10`, `s34`, `s35`) are held out for 30.60 m self-consistency verification.
Note: the shot-noise weight `gain_single` (default 0.3726 ADU/e-) comes from a preliminary 100 m burst
PTC estimate and is audited separately via `run_sol62_blocking_controls.py` Control 1.

Models calibrated & frozen:
  Domain 1 — 65MP RAW pixel domain (physical 1x1 CMOS boxcar + CMOS blur, RAW observations not
             spatially resampled, forward white multiplication, heteroscedastic Gaussian 2-step IRLS):
    - RAW_P_chrome      : t_gap = 0 negative control
    - RAW_P1_step_only  : t_gap = 1, c_sa free, h_border = 0
    - RAW_P0_gap        : t_gap = 1, c_sa = 0, scaled target border
    - RAW_P1_gap_sa     : t_gap = 1, c_sa free, scaled target border
    - RAW_P2_gap_rim_sa : free t_gap, weak-power rim, c_sa, scaled target border
    - RAW_P1_cross30    : t_gap = 1, c_sa free, calibrated strictly on the interior black '+' crosshair
                          (zero white staircase tape border)

  Domain 2 — 2D sub-aperture cv2.remap-only domain (INTER_LINEAR only, zero 5th-order B-spline,
             phase-averaged quadratic B-spline remap kernel, forward white multiplication, 2-step IRLS):
    - R2D_P_chrome
    - R2D_P1_step_only
    - R2D_P0_gap
    - R2D_P1_gap_sa

Usage:
    C:\\Users\\Admin\\.conda\\envs\\soap\\python.exe scripts/tools/calibrate_raw_and_2d_30m.py ^
        --cache-dir runs/20261129_raw_domain_mle_100m/raw_roi_cache ^
        --out-dir runs/20261129_raw_domain_mle_100m
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import asdict

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares, minimize
from scipy.special import erf

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parents[1] / "scripts" / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import raw_domain_mle_core as core


def calibrate_target_geometry_s17_no_bspline(
    c_ff: np.ndarray,
    cxl: float,
    cyl: float,
    rin: float,
    contour_coef: tuple[float, float, float, float, float],
) -> tuple[dict, dict]:
    """Measure target bright inner border (alpha_border, h_border) and black '+' crosshair strictly on 30 m s17."""
    h, w = c_ff.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - cxl, yy - cyl
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    ang_mod = np.abs(((th * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)

    a0, a1, b1, a2, b2 = contour_coef
    rc = rin + a0 + a1 * np.cos(th) + b1 * np.sin(th) + a2 * np.cos(2 * th) + b2 * np.sin(2 * th)
    s_px = rr - rc

    # Border profile from bilinear-sampled radial rays (no 5th-order B-spline!)
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    nx, ny = np.cos(thetas), np.sin(thetas)
    am_t = np.abs(((thetas * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    cl_t = am_t >= 14.0
    rc_t = rin + a0 + a1 * np.cos(thetas) + b1 * np.sin(thetas) + a2 * np.cos(2 * thetas) + b2 * np.sin(2 * thetas)
    s_grid = np.round(np.arange(-8.0, 8.0 + 1e-9, 0.20), 4)
    xs = (cxl + rc_t[cl_t, None] * nx[cl_t, None] + nx[cl_t, None] * s_grid[None, :]).astype(np.float32)
    ys = (cyl + rc_t[cl_t, None] * ny[cl_t, None] + ny[cl_t, None] * s_grid[None, :]).astype(np.float32)
    rays = cv2.remap(c_ff.astype(np.float32), xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    esf = np.median(rays, axis=0)
    v_hi = float(np.median(esf[s_grid <= -6.0]))
    v_lo = float(np.median(esf[s_grid >= 6.0]))
    esf_n = (esf - v_lo) / max(v_hi - v_lo, 1e-6)

    sm = np.abs(s_grid) <= 7.5
    s_m, o_m = s_grid[sm], esf_n[sm]

    def _mod(p):
        s0, sig, wb, hb, a, b = p
        sq2 = math.sqrt(2.0) * sig
        step = 0.5 * (1.0 - erf((s_m - s0) / sq2))
        box = 0.5 * (erf((s_m - s0 + wb) / sq2) - erf((s_m - s0) / sq2))
        return a * (step + hb * box) + b

    sol = least_squares(
        lambda p: _mod(p) - o_m,
        [0.0, 0.45, 2.7, 0.20, 1.0, 0.0],
        bounds=([-1.0, 0.1, 0.3, 0.0, 0.5, -0.2], [1.0, 2.0, 6.0, 1.0, 1.5, 0.2]),
    )
    s0, sig, wb, hb, _, _ = [float(v) for v in sol.x]
    rmse_b = float(np.sqrt(np.mean((_mod(sol.x) - o_m) ** 2)))
    sol0 = least_squares(lambda p: _mod([p[0], p[1], 1.0, 0.0, p[2], p[3]]) - o_m, [0.0, 0.50, 1.0, 0.0])
    rmse_0 = float(np.sqrt(np.mean((_mod([sol0.x[0], sol0.x[1], 1.0, 0.0, sol0.x[2], sol0.x[3]]) - o_m) ** 2)))
    border_info = {
        "r_in_s17_px": round(rin, 3),
        "w_border_30m_px": round(wb, 4),
        "alpha_border_w_over_rin": round(wb / rin, 6),
        "h_border_init_30m": round(hb, 5),
        "sigma_center_no_bspline_px": round(sig, 4),
        "rmse_pure_step": round(rmse_0, 5),
        "rmse_with_border": round(rmse_b, 5),
    }

    # Measure exact black '+' crosshair geometry on 30 m s17 center view
    w_val = float(np.median(c_ff[(rr > 0.35 * rin) & (rr < 0.78 * rin) & (np.abs(dx) > 0.2 * rin) & (np.abs(dy) > 0.2 * rin)]))
    b_val = float(np.median(c_ff[(rr > rin + 3.0) & (rr < rin + 8.0)]))
    cn = (c_ff - b_val) / max(w_val - b_val, 1e-6)
    m_cr = (rr < 0.85 * rin) & (cn < 0.45)
    mv = m_cr & (np.abs(dy) > 0.22 * rin) & (np.abs(dy) < 0.65 * rin) & (np.abs(dx) < 0.22 * rin)
    mh = m_cr & (np.abs(dx) > 0.22 * rin) & (np.abs(dx) < 0.65 * rin) & (np.abs(dy) < 0.22 * rin)
    pv_c = np.polyfit(dy[mv], dx[mv], 1)
    ph_c = np.polyfit(dx[mh], dy[mh], 1)
    ang_init = float(0.5 * (math.atan(-pv_c[0]) + math.atan(ph_c[0])))

    # Refine (hw, hl, angle, cdx, cdy, sig_c) by least-squares fit of 2D analytical cross on s17 center view (r < 0.85*rin)
    m_fit = rr < 0.84 * rin
    dxf, dyf, y_f = dx[m_fit], dy[m_fit], cn[m_fit]

    def _cross_mod(p):
        hw, hl, ang, cdx, cdy, sig_c, ac, bc = p
        ca, sa = math.cos(ang), math.sin(ang)
        uc = (dxf - cdx) * ca + (dyf - cdy) * sa
        vc = -(dxf - cdx) * sa + (dyf - cdy) * ca
        qu_v, qv_v = np.abs(uc) - hw, np.abs(vc) - hl
        sd_v = np.hypot(np.maximum(qu_v, 0.0), np.maximum(qv_v, 0.0)) + np.minimum(np.maximum(qu_v, qv_v), 0.0)
        qu_h, qv_h = np.abs(uc) - hl, np.abs(vc) - hw
        sd_h = np.hypot(np.maximum(qu_h, 0.0), np.maximum(qv_h, 0.0)) + np.minimum(np.maximum(qu_h, qv_h), 0.0)
        sd = np.minimum(sd_v, sd_h)
        m_val = 0.5 * (1.0 + erf(sd / (math.sqrt(2.0) * sig_c)))
        return ac * m_val + bc

    sol_c = least_squares(
        lambda p: _cross_mod(p) - y_f,
        [0.093 * rin, 0.755 * rin, ang_init, 0.0, 0.0, 0.50, 1.0, 0.0],
        bounds=([0.05 * rin, 0.55 * rin, -0.25, -2.0, -2.0, 0.15, 0.6, -0.2], [0.16 * rin, 0.85 * rin, 0.25, 2.0, 2.0, 2.0, 1.4, 0.2]),
    )
    hw_f, hl_f, ang_f, cdx_f, cdy_f, sig_cf, _, _ = [float(v) for v in sol_c.x]
    cross_rmse = float(np.sqrt(np.mean((_cross_mod(sol_c.x) - y_f) ** 2)))
    cross_info = {
        "half_w_30m_px": round(hw_f, 4),
        "half_len_30m_px": round(hl_f, 4),
        "half_w_ratio": round(hw_f / rin, 6),
        "half_len_ratio": round(hl_f / rin, 6),
        "angle_rad_s17": round(ang_f, 5),
        "angle_deg_s17": round(math.degrees(ang_f), 3),
        "dx_s17_px": round(cdx_f, 4),
        "dy_s17_px": round(cdy_f, 4),
        "sigma_cross_s17_px": round(sig_cf, 4),
        "fit_rmse_s17": round(cross_rmse, 5),
    }
    return border_info, cross_info


def prepare_30m_stations_gpu(
    cache_dir: pathlib.Path,
    meta: dict,
    masters: dict,
    geom: core.LatticeGeometry,
    gain_single: float,
    device: torch.device,
) -> tuple[list[dict], list[dict], dict, dict]:
    """Load all 34 scan30m_200mm stations (31 unique + 3 repeats) into compact GPU tensors for RAW and 2D-remap domains."""
    my0, my1, mx0, mx1 = masters["master_box_yx"].tolist()
    white_m = masters["white_200mm"]
    d20_m = masters["dark20_mean"] + float(meta["dark_bl_offset_adu"])
    d20_s = masters["dark20_std"]

    st30_all = [s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"]
    st30_u31 = sorted([s for s in st30_all if s.get("is_unique_31", False)], key=lambda s: int(s["focus_pos"]))
    st30_rep = [s for s in st30_all if not s.get("is_unique_31", False)]
    assert len(st30_u31) == 31

    # Step 1: Fit s17 sharpest contour, border, and crosshair geometry (zero 5th-order B-spline, strictly 30 m!)
    st_s17 = min(st30_u31, key=lambda s: abs(int(s["focus_pos"]) - 32570))
    npz17 = np.load(cache_dir / st_s17["rel_file"])
    raw17 = npz17["raw_mean"].astype(np.float32)
    ry0, ry1, rx0, rx1 = st_s17["raw_box_yx"]
    mly0, mly1, mlx0, mlx1 = st_s17["ml_box_yx"]
    sx17 = np.ascontiguousarray(geom.cx_up[mly0:mly1, mlx0:mlx1] - rx0, dtype=np.float32)
    sy17 = np.ascontiguousarray(geom.cy_up[mly0:mly1, mlx0:mlx1] - ry0, dtype=np.float32)
    c_ff17 = cv2.remap(raw17 - d20_m[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0], sx17, sy17, cv2.INTER_LINEAR) / np.maximum(
        cv2.remap(white_m[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0], sx17, sy17, cv2.INTER_LINEAR), 10.0
    )
    cf17, _ = core.fit_center_contour_no_bspline(c_ff17, st_s17["cx"] - mlx0, st_s17["cy"] - mly0, float(st_s17["r_in"]))
    border_info, cross_info = calibrate_target_geometry_s17_no_bspline(
        c_ff17, st_s17["cx"] - mlx0, st_s17["cy"] - mly0, float(st_s17["r_in"]), cf17
    )

    # Also measure empirical white micro-image 29x29 profile around s17 ROI for white-consistency sanity check
    mp17 = geom.map_raw_box_pixels(st_s17["raw_box_yx"], st_s17["ml_box_yx"])
    wm17 = white_m[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
    w_emp_29 = np.full((core.RAW_N_U, core.RAW_N_U), np.nan, dtype=np.float64)
    in17 = mp17["in_ml"]
    du17, dv17, w17v = mp17["du"][in17], mp17["dv"][in17], wm17[in17]
    for iv in range(core.RAW_N_U):
        vg = core.RAW_U_MIN + iv * core.RAW_U_STEP
        mv = np.abs(dv17 - vg) <= 0.25
        for iu in range(core.RAW_N_U):
            ug = core.RAW_U_MIN + iu * core.RAW_U_STEP
            m = mv & (np.abs(du17 - ug) <= 0.25)
            if np.any(m):
                w_emp_29[iv, iu] = float(np.mean(w17v[m]))
    border_info["white_emp_29_center"] = round(float(w_emp_29[14, 14]), 2)
    border_info["white_emp_29"] = np.where(np.isfinite(w_emp_29), w_emp_29 / max(float(w_emp_29[14, 14]), 1e-6), np.nan).tolist()

    def _pack_one(st: dict) -> dict:
        npz = np.load(cache_dir / st["rel_file"])
        raw_m = npz["raw_mean"].astype(np.float32)
        sat_m = npz["sat_mask"] > 0
        nf = int(st.get("n_frames", 3))
        ry0, ry1, rx0, rx1 = st["raw_box_yx"]
        mly0, mly1, mlx0, mlx1 = st["ml_box_yx"]
        h_ml, w_ml = mly1 - mly0, mlx1 - mlx0
        cxl, cyl, rin = float(st["cx"]) - mlx0, float(st["cy"]) - mly0, float(st["r_in"])
        dm = d20_m[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
        ds = d20_s[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
        wm = white_m[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
        raw_sub = raw_m - dm
        dvar = (ds * ds) / float(nf)

        # Fit 5-term center contour without 5th-order B-spline
        sx = np.ascontiguousarray(geom.cx_up[mly0:mly1, mlx0:mlx1] - rx0, dtype=np.float32)
        sy = np.ascontiguousarray(geom.cy_up[mly0:mly1, mlx0:mlx1] - ry0, dtype=np.float32)
        c_ff = cv2.remap(raw_sub, sx, sy, cv2.INTER_LINEAR) / np.maximum(cv2.remap(wm, sx, sy, cv2.INTER_LINEAR), 10.0)
        cf_5, cinfo = core.fit_center_contour_no_bspline(c_ff, cxl, cyl, rin)

        # Map RAW pixels
        mp = geom.map_raw_box_pixels(st["raw_box_yx"], st["ml_box_yx"])
        dx_ml = mp["lx"].astype(np.float32) - cxl
        dy_ml = mp["ly"].astype(np.float32) - cyl
        rr_ml = np.hypot(dx_ml, dy_ml)
        th_ml = np.arctan2(dy_ml, dx_ml)
        ang_mod = np.abs(((th_ml * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
        ru = np.hypot(mp["du"], mp["dv"])
        base_ok = mp["in_ml"] & (~sat_m) & (ds < 6.0) & (wm > 10.0) & (ru <= 6.05)

        # Mask 1: clean circular edge annulus (s in [-7.5, +7.5], ang_mod >= 14 deg)
        m_circ = base_ok & (ang_mod >= 14.0) & (rr_ml >= rin - 7.5) & (rr_ml <= rin + 7.5)

        # Mask 2: interior black '+' crosshair region (r <= 0.83*rin, band within 7.5 px of cross edges)
        ang_c = float(cross_info["angle_rad_s17"])
        ca, sa = math.cos(ang_c), math.sin(ang_c)
        uc = (dx_ml - float(cross_info["dx_s17_px"])) * ca + (dy_ml - float(cross_info["dy_s17_px"])) * sa
        vc = -(dx_ml - float(cross_info["dx_s17_px"])) * sa + (dy_ml - float(cross_info["dy_s17_px"])) * ca
        hw = float(cross_info["half_w_ratio"]) * rin
        hl = float(cross_info["half_len_ratio"]) * rin
        qu_v, qv_v = np.abs(uc) - hw, np.abs(vc) - hl
        sd_v = np.hypot(np.maximum(qu_v, 0.0), np.maximum(qv_v, 0.0)) + np.minimum(np.maximum(qu_v, qv_v), 0.0)
        qu_h, qv_h = np.abs(uc) - hl, np.abs(vc) - hw
        sd_h = np.hypot(np.maximum(qu_h, 0.0), np.maximum(qv_h, 0.0)) + np.minimum(np.maximum(qu_h, qv_h), 0.0)
        sd_cross = np.minimum(sd_v, sd_h)
        m_cross = base_ok & (rr_ml <= 0.83 * rin) & (np.abs(sd_cross) <= 7.5)

        raw_circ = {
            "y": torch.from_numpy(raw_sub[m_circ].astype(np.float32)).to(device),
            "W": torch.from_numpy(wm[m_circ].astype(np.float32)).to(device),
            "vr": torch.from_numpy(dvar[m_circ].astype(np.float32)).to(device),
            "idx": core.precompute_raw_interp_indices_gpu(mp["ly"][m_circ], mp["lx"][m_circ], mp["du"][m_circ], mp["dv"][m_circ], device),
            "n_pix": int(m_circ.sum()),
        }
        raw_cross = {
            "y": torch.from_numpy(raw_sub[m_cross].astype(np.float32)).to(device),
            "W": torch.from_numpy(wm[m_cross].astype(np.float32)).to(device),
            "vr": torch.from_numpy(dvar[m_cross].astype(np.float32)).to(device),
            "idx": core.precompute_raw_interp_indices_gpu(mp["ly"][m_cross], mp["lx"][m_cross], mp["du"][m_cross], mp["dv"][m_cross], device),
            "n_pix": int(m_cross.sum()),
        }

        # Decode 2D cv2.remap views (137 views r <= 6.05, zero 5th-order B-spline)
        dec2d = geom.decode_remap2d_views(raw_sub, wm, dvar, sat_m.astype(np.float32), st["raw_box_yx"], st["ml_box_yx"], max_r_view=6.05)
        yy_ml, xx_ml = np.mgrid[0:h_ml, 0:w_ml].astype(np.float32)
        dx2, dy2 = xx_ml - cxl, yy_ml - cyl
        rr2 = np.hypot(dx2, dy2)
        th2 = np.arctan2(dy2, dx2)
        am2 = np.abs(((th2 * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
        m2d_sp = (am2 >= 14.0) & (rr2 >= rin - 7.5) & (rr2 <= rin + 7.5)
        m2d_full = m2d_sp[None, :, :] & (~dec2d["sat"]) & (dec2d["wv"] > 10.0)
        vk, ly2, lx2 = np.nonzero(m2d_full)
        views_arr = np.array(dec2d["views"], dtype=np.int64)
        iv2 = views_arr[vk, 0] + 6
        iu2 = views_arr[vk, 1] + 6
        remap_circ = {
            "y": torch.from_numpy(dec2d["rv"][m2d_full].astype(np.float32)).to(device),
            "W": torch.from_numpy(dec2d["wv"][m2d_full].astype(np.float32)).to(device),
            "vr": torch.from_numpy(dec2d["dvar"][m2d_full].astype(np.float32)).to(device),
            "iv": torch.from_numpy(iv2).to(device),
            "iu": torch.from_numpy(iu2).to(device),
            "ly": torch.from_numpy(ly2.astype(np.int64)).to(device),
            "lx": torch.from_numpy(lx2.astype(np.int64)).to(device),
            "n_pix": int(m2d_full.sum()),
        }

        pad_h = core.next_fast_fft_size(h_ml * core.OS + core.K_SIZE)
        pad_w = core.next_fast_fft_size(w_ml * core.OS + core.K_SIZE)
        return {
            "id": st["id"],
            "focus_pos": int(st["focus_pos"]),
            "h_ml": h_ml,
            "w_ml": w_ml,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "cxl": cxl,
            "cyl": cyl,
            "rin": rin,
            "contour_fourier": cf_5,
            "contour_info": cinfo,
            "gain_eff": gain_single / float(nf),
            "raw_circ": raw_circ,
            "raw_cross": raw_cross,
            "remap_circ": remap_circ,
        }

    packed_u31 = [_pack_one(s) for s in st30_u31]
    packed_rep = [_pack_one(s) for s in st30_rep]
    return packed_u31, packed_rep, border_info, cross_info


def _eval_30m_loss_for_params(
    crn: core.GPUCommonRandomRays,
    stations: list[dict],
    pr: core.OpticalParams,
    D_vals: np.ndarray,
    domain: str,
    region: str,
    alpha_border: float,
    h_border: float,
    cross_spec: dict | None,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate mean PG-NLL, mean chi2_red, and mean RMSE (ADU) across selected 30 m stations."""
    tr = core.trace_rays_gpu(crn, pr)
    psf_mode = "raw" if domain == "raw" else "remap2d"
    loss_sum, chi2_sum, rmse_sum = 0.0, 0.0, 0.0
    for st, Dv in zip(stations, D_vals):
        K = core.build_2d_psf_grid_gpu(tr, float(Dv), mode=psf_mode)
        K_fft = core.psf_to_fft_gpu(K, st["pad_h"], st["pad_w"])
        ab_use = alpha_border if (region == "circ" and abs(h_border) > 1e-8) else 0.0
        cs_use = cross_spec if region == "cross" else None
        T_s, T_b = core.render_2d_target_gpu(
            st["h_ml"], st["w_ml"], st["cxl"], st["cyl"], st["rin"],
            pr.sigma_edge_px, alpha_border=ab_use, contour_fourier=st["contour_fourier"],
            cross_spec=cs_use, device=device,
        )
        T_comb = T_s if (T_b is None or abs(h_border) <= 1e-8) else (T_s + float(h_border) * T_b)
        E_g = core.convolve_target_with_psf_fft_gpu(T_comb, K_fft, st["h_ml"], st["w_ml"], st["pad_h"], st["pad_w"])
        if domain == "raw":
            pack = st["raw_cross"] if region == "cross" else st["raw_circ"]
            E_p = core.sample_raw_from_grid_gpu(E_g, **pack["idx"])
        else:
            pack = st["remap_circ"]
            E_p = E_g[pack["iv"], pack["iu"], pack["ly"], pack["lx"]]
        lv, info = core.solve_pg_varproj_gpu(
            pack["y"], pack["W"], pack["vr"], E_p,
            E_border=None, h_border_fixed=0.0, gain_eff=st["gain_eff"], loss_mode="pg_nll", n_irls=1,
        )
        loss_sum += lv
        if "mean_std_resid_sq" in info:
            chi2_sum += info["mean_std_resid_sq"]
        elif "chi2_red" in info:
            chi2_sum += info["chi2_red"]
        else:
            raise KeyError("Expected 'mean_std_resid_sq' (or legacy 'chi2_red') in solve_pg_varproj_gpu info")
        rmse_sum += info["rmse_adu"]
    n = float(len(stations))
    return loss_sum / n, chi2_sum / n, rmse_sum / n


def fit_30m_model(
    name: str,
    domain: str,
    mode: str,
    region: str,
    crn_opt: core.GPUCommonRandomRays,
    stations_u31: list[dict],
    alpha_border: float,
    h_border_init: float,
    cross_spec: dict | None,
    device: torch.device,
) -> dict:
    """Two-stage optimization strictly on the 31 unique 30.60 m focus steps (subset coarse -> all-31 polish)."""
    t0 = time.time()
    f_all = np.array([s["focus_pos"] for s in stations_u31], dtype=np.float64)
    # Representative 13-station subset covering wings + dense merge zone [32525..32585] for fast initial Powell
    sub_idx = sorted(set([0, 2, 4, 6, 9, 11, 13, 15, 16, 17, 19, 22, 26, 30]))
    st_sub = [stations_u31[i] for i in sub_idx]
    f_sub = f_all[sub_idx]

    use_border = (region == "circ") and (mode != "gap_sa_step_only")
    f_ref_center = 32605.0

    if mode in ("chrome", "gap"):
        x0 = np.array([143.5, 3.20, 0.85, 0.35, 2.55, f_ref_center, 0.0, h_border_init])
        bounds = [(100.0, 175.0), (2.3, 4.2), (0.10, 2.4), (0.10, 1.4), (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6)]
    elif mode in ("gap_sa", "gap_sa_step_only"):
        x0 = np.array([143.5, 3.20, 0.85, 0.35, -0.04, 2.55, f_ref_center, 0.0, h_border_init if use_border else 0.0])
        bounds = [
            (100.0, 175.0), (2.3, 4.2), (0.10, 2.4), (0.10, 1.4), (-0.45, 0.45),
            (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6) if use_border else (0.0, 0.0),
        ]
    elif mode == "gap_rim_sa":
        x0 = np.array([145.0, 3.30, 1.00, 1.8, 0.50, 0.70, 0.35, -0.04, 2.55, f_ref_center, 0.0, h_border_init])
        bounds = [
            (100.0, 175.0), (2.3, 4.2), (0.2, 1.5), (0.0, 6.0), (0.0, 1.0),
            (0.10, 2.4), (0.10, 1.4), (-0.45, 0.45), (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6),
        ]
    else:
        raise ValueError(mode)

    def unpack(x: np.ndarray) -> tuple[core.OpticalParams, float, float, float, float]:
        if mode == "chrome":
            pr = core.OpticalParams(g_um=x[0], N_img=x[1], t_gap=0.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=0.0)
            return pr, x[4] * 1e-3, x[5], x[6], x[7]
        if mode == "gap":
            pr = core.OpticalParams(g_um=x[0], N_img=x[1], t_gap=1.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=0.0)
            return pr, x[4] * 1e-3, x[5], x[6], x[7]
        if mode in ("gap_sa", "gap_sa_step_only"):
            pr = core.OpticalParams(g_um=x[0], N_img=x[1], t_gap=1.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=x[4])
            return pr, x[5] * 1e-3, x[6], x[7], (x[8] if use_border else 0.0)
        pr = core.OpticalParams(
            g_um=x[0], N_img=x[1], t_gap=x[2], rim_width_um=x[3], rim_power_frac=x[4],
            blur_px=x[5], sigma_edge_px=x[6], c_sa=x[7],
        )
        return pr, x[8] * 1e-3, x[9], x[10], x[11]

    def _make_obj(st_list: list[dict], f_vec: np.ndarray):
        def _obj(x: np.ndarray) -> float:
            for val, (lo, hi) in zip(x, bounds):
                if val < lo - 1e-12 or val > hi + 1e-12:
                    return 1e5 + sum(max(0.0, lo - v, v - hi) ** 2 for v, (lo, hi) in zip(x, bounds)) * 1e3
            pr, k_f, f0, k_f2, hb = unpack(x)
            df = f0 - f_vec
            D_vals = k_f * df + k_f2 * ((df / 400.0) ** 2)
            lv, _, _ = _eval_30m_loss_for_params(crn_opt, st_list, pr, D_vals, domain, region, alpha_border, hb, cross_spec, device)
            return lv
        return _obj

    obj_sub = _make_obj(st_sub, f_sub)
    obj_all = _make_obj(stations_u31, f_all)

    # Multi-start over (g_um, N_img) on 14-station subset
    best_x = x0.copy()
    best_v = obj_sub(x0)
    for g_try in (122.0, 140.0, 155.0):
        for n_try in (2.8, 3.25):
            xt = x0.copy()
            xt[0], xt[1] = g_try, n_try
            v = obj_sub(xt)
            if v < best_v:
                best_v = v
                best_x = xt.copy()

    # Stage 1: Powell on 14-station subset
    res1 = minimize(obj_sub, best_x, method="Powell", bounds=bounds, options={"maxfev": 160, "ftol": 2e-4, "xtol": 2e-3})
    x_mid = np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(res1.x, bounds)], dtype=np.float64)

    # Stage 2: Final polish on ALL 31 unique focus steps
    res2 = minimize(obj_all, x_mid, method="Nelder-Mead", options={"maxfev": 90, "xatol": 2e-3, "fatol": 5e-4})
    xf = res2.x if res2.fun <= obj_all(x_mid) else x_mid
    xf = np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(xf, bounds)], dtype=np.float64)

    pr_f, k_f, f0, k_f2, hb_f = unpack(xf)
    df_all = f0 - f_all
    D_all = k_f * df_all + k_f2 * ((df_all / 400.0) ** 2)
    lv_f, chi2_f, rmse_f = _eval_30m_loss_for_params(crn_opt, stations_u31, pr_f, D_all, domain, region, alpha_border, hb_f, cross_spec, device)

    print(
        f"  [{name:18s}] PG_NLL={lv_f:6.3f} chi2={chi2_f:5.2f} rmse={rmse_f:5.1f}ADU | "
        f"g={pr_f.g_um:6.2f}um N={pr_f.N_img:.3f} t_gap={pr_f.t_gap:.3f} "
        f"rim=({pr_f.rim_width_um:.2f},{pr_f.rim_power_frac:.2f}) blur={pr_f.blur_px:.3f} "
        f"sig_e={pr_f.sigma_edge_px:.3f} c_sa={pr_f.c_sa:+.4f} hb={hb_f:.3f} "
        f"kf={k_f*1e3:.4f}e-3 f0={f0:.1f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "name": name,
        "domain": domain,
        "mode": mode,
        "region": region,
        "params": asdict(pr_f),
        "h_border_fit_30m": round(float(hb_f), 5),
        "motor_map_30m": {
            "k_f_per_step": round(float(k_f), 7),
            "f0_step": round(float(f0), 3),
            "k_f2_quad400": round(float(k_f2), 6),
        },
        "D_opt_31": [round(float(v), 5) for v in D_all],
        "fit_31_pg_nll": round(float(lv_f), 5),
        "fit_31_mean_std_resid_sq": round(float(chi2_f), 3),
        "fit_31_chi2_red": round(float(chi2_f), 3),  # legacy alias for fit_31_mean_std_resid_sq
        "fit_31_rmse_adu": round(float(rmse_f), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }


def self_check_30m_model(
    tr_hi: dict,
    fit_info: dict,
    stations_u31: list[dict],
    stations_rep: list[dict],
    alpha_border: float,
    cross_spec: dict | None,
    white_emp_29: np.ndarray,
    device: torch.device,
) -> dict:
    """Invert all 31 unique 30 m stations + 3 held-out repeats and compute white-field correlation."""
    domain = fit_info["domain"]
    region = fit_info["region"]
    pr = core.OpticalParams(**fit_info["params"])
    hb = float(fit_info["h_border_fit_30m"])
    psf_mode = "raw" if domain == "raw" else "remap2d"
    ab_use = alpha_border if (region == "circ" and abs(hb) > 1e-8) else 0.0
    cs_use = cross_spec if region == "cross" else None

    # White micro-image correlation sanity check (zero-order check on RAW domain)
    white_corr = None
    if domain == "raw":
        _, w_sim = core.build_2d_psf_grid_gpu(tr_hi, 0.0, mode="raw", return_white_sim=True)
        ws = w_sim.cpu().numpy()
        ws = ws / max(float(ws[14, 14]), 1e-6)
        ok_w = np.isfinite(white_emp_29) & (np.hypot(*np.meshgrid(
            np.arange(core.RAW_N_U) * core.RAW_U_STEP + core.RAW_U_MIN,
            np.arange(core.RAW_N_U) * core.RAW_U_STEP + core.RAW_U_MIN,
        )) <= 6.05)
        white_corr = round(float(np.corrcoef(ws[ok_w], white_emp_29[ok_w])[0, 1]), 4)

    # Precompute coarse D grid PSFs? Even cleaner: evaluate coarse scan [-1.20, +1.20] step 0.08 + local Brent refinement
    D_coarse = np.round(np.arange(-1.20, 1.201, 0.08), 4)
    K_coarse = [core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode) for Dv in D_coarse]

    def _invert_one(st: dict) -> tuple[float, float]:
        T_s, T_b = core.render_2d_target_gpu(
            st["h_ml"], st["w_ml"], st["cxl"], st["cyl"], st["rin"],
            pr.sigma_edge_px, alpha_border=ab_use, contour_fourier=st["contour_fourier"],
            cross_spec=cs_use, device=device,
        )
        T_comb = T_s if (T_b is None or abs(hb) <= 1e-8) else (T_s + hb * T_b)
        pack = (st["raw_cross"] if region == "cross" else st["raw_circ"]) if domain == "raw" else st["remap_circ"]

        def _eval_K(K_ten: torch.Tensor) -> tuple[float, dict]:
            Kf = core.psf_to_fft_gpu(K_ten, st["pad_h"], st["pad_w"])
            Eg = core.convolve_target_with_psf_fft_gpu(T_comb, Kf, st["h_ml"], st["w_ml"], st["pad_h"], st["pad_w"])
            Ep = core.sample_raw_from_grid_gpu(Eg, **pack["idx"]) if domain == "raw" else Eg[pack["iv"], pack["iu"], pack["ly"], pack["lx"]]
            return core.solve_pg_varproj_gpu(pack["y"], pack["W"], pack["vr"], Ep, gain_eff=st["gain_eff"], loss_mode="pg_nll", n_irls=1)

        c_losses = [_eval_K(Kc)[0] for Kc in K_coarse]
        k0 = int(np.argmin(c_losses))
        d_lo = float(D_coarse[max(0, k0 - 1)])
        d_hi = float(D_coarse[min(len(D_coarse) - 1, k0 + 1)])
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(
            lambda Dv: _eval_K(core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode))[0],
            bounds=(d_lo, d_hi),
            method="bounded",
            options={"xatol": 5e-4, "maxiter": 14},
        )
        d_hat = float(res.x)
        _, info_f = _eval_K(core.build_2d_psf_grid_gpu(tr_hi, d_hat, mode=psf_mode))
        return d_hat, info_f["rmse_adu"]

    f_u31 = np.array([s["focus_pos"] for s in stations_u31], dtype=np.float64)
    d_hats, rmses = [], []
    for st in stations_u31:
        dh, rm = _invert_one(st)
        d_hats.append(dh); rmses.append(rm)
    d_hats = np.array(d_hats)

    def _lin(x, y):
        c = np.polyfit(x, y, 1)
        yp = np.polyval(c, x)
        r2 = 1.0 - float(np.sum((y - yp) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
        return float(c[0]), r2

    m_dead = (f_u31 >= 32525) & (f_u31 <= 32585)
    m_posw = f_u31 <= 32420
    m_negw = f_u31 >= 32760
    sl_all, r2_all = _lin(f_u31, d_hats)
    sl_dead, r2_dead = _lin(f_u31[m_dead], d_hats[m_dead])
    sl_pw, _ = _lin(f_u31[m_posw], d_hats[m_posw])
    sl_nw, _ = _lin(f_u31[m_negw], d_hats[m_negw])

    rep_out = {}
    for st in stations_rep:
        dh_r, rm_r = _invert_one(st)
        j_m = int(np.argmin(np.abs(f_u31 - st["focus_pos"])))
        rep_out[st["id"]] = {
            "focus_pos": st["focus_pos"],
            "D_hat": round(dh_r, 5),
            "D_ref_u31": round(float(d_hats[j_m]), 5),
            "equiv_steps": round(float((dh_r - d_hats[j_m]) / sl_all), 2),
            "rmse_adu": round(rm_r, 2),
        }

    return {
        "slope_all_e3": round(sl_all * 1e3, 4),
        "R2_all": round(r2_all, 5),
        "slope_dead_32525_32585_e3": round(sl_dead * 1e3, 4),
        "R2_dead": round(r2_dead, 5),
        "dead_over_all_slope_ratio": round(sl_dead / sl_all, 4),
        "slope_pos_wing_e3": round(sl_pw * 1e3, 4),
        "slope_neg_wing_e3": round(sl_nw * 1e3, 4),
        "mean_rmse_adu": round(float(np.mean(rmses)), 2),
        "white_microimage_corr_r6": white_corr,
        "D_hat_u31": [round(float(v), 5) for v in d_hats],
        "heldout_repeats": rep_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate RAW-domain and 2D cv2.remap-only 4D forward models strictly on 30.60 m scan.")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-rays-opt", type=int, default=600_000)
    ap.add_argument("--n-rays-hi", type=int, default=4_000_000)
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = pathlib.Path(args.cache_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "raw_roi_meta.json").read_text(encoding="utf-8"))
    masters = np.load(cache_dir / meta["masters_file"])
    geom = core.LatticeGeometry(masters["mla_centers_ideal"])
    gain_single = core.DEFAULT_GAIN_ADU_PER_E

    print(f"[calibrate_raw_and_2d_30m] device={dev}, pitch=({geom.pitch_x:.5f},{geom.pitch_y:.5f}), gain={gain_single:.4f} ADU/e-", flush=True)
    st_u31, st_rep, border_info, cross_info = prepare_30m_stations_gpu(cache_dir, meta, masters, geom, gain_single, dev)
    alpha_border = float(border_info["alpha_border_w_over_rin"])
    h_border_init = float(border_info["h_border_init_30m"])
    white_emp_29 = np.array(border_info.pop("white_emp_29"), dtype=np.float64)
    cross_spec_30 = {
        "half_w_ratio": cross_info["half_w_ratio"],
        "half_len_ratio": cross_info["half_len_ratio"],
        "angle_rad": cross_info["angle_rad_s17"],
        "dx": cross_info["dx_s17_px"],
        "dy": cross_info["dy_s17_px"],
    }
    print(
        f"  30 m s17 border (no B-spline): w={border_info['w_border_30m_px']:.3f}px (alpha={alpha_border:.5f}), h_init={h_border_init:.4f}, "
        f"RMSE {border_info['rmse_pure_step']:.4f} -> {border_info['rmse_with_border']:.4f}",
        flush=True,
    )
    print(
        f"  30 m s17 crosshair: hw/rin={cross_info['half_w_ratio']:.4f}, hl/rin={cross_info['half_len_ratio']:.4f}, "
        f"angle={cross_info['angle_deg_s17']:+.2f} deg, RMSE={cross_info['fit_rmse_s17']:.4f}",
        flush=True,
    )

    crn_opt = core.GPUCommonRandomRays(args.n_rays_opt, geom.pix_um, dev, seed=42)
    crn_hi = core.GPUCommonRandomRays(args.n_rays_hi, geom.pix_um, dev, seed=1234)

    MODEL_SPECS = [
        ("RAW_P_chrome",      "raw",     "chrome",           "circ"),
        ("RAW_P1_step_only",  "raw",     "gap_sa_step_only", "circ"),
        ("RAW_P0_gap",        "raw",     "gap",              "circ"),
        ("RAW_P1_gap_sa",     "raw",     "gap_sa",           "circ"),
        ("RAW_P2_gap_rim_sa", "raw",     "gap_rim_sa",       "circ"),
        ("RAW_P1_cross30",    "raw",     "gap_sa_step_only", "cross"),
        ("R2D_P_chrome",      "remap2d", "chrome",           "circ"),
        ("R2D_P1_step_only",  "remap2d", "gap_sa_step_only", "circ"),
        ("R2D_P0_gap",        "remap2d", "gap",              "circ"),
        ("R2D_P1_gap_sa",     "remap2d", "gap_sa",           "circ"),
    ]

    summary = {
        "calibration_source": (
            "Optical parameters, target border ratio alpha_border, and crosshair ratios fitted strictly on 2026-11-27 30.60 m 31-step scan images; "
            "shot-noise gain weight gain_single originates from a preliminary 100 m burst PTC estimate (audited via 0.3333 datasheet-nominal refit in sol62_blocking_controls.json)."
        ),
        "lattice_geometry": {
            "pitch_x_px": round(geom.pitch_x, 6),
            "pitch_y_px": round(geom.pitch_y, 6),
            "pix_um": round(geom.pix_um, 6),
            "max_affine_resid_px": round(geom.max_affine_resid_px, 6),
        },
        "noise_model": {
            "gain_single_adu_per_e": gain_single,
            "dark_bl_offset_adu": float(meta["dark_bl_offset_adu"]),
            "n_frames_30m": 3,
        },
        "n_unique_steps": len(st_u31),
        "n_heldout_repeats": len(st_rep),
        "focus_steps_u31": [s["focus_pos"] for s in st_u31],
        "target_border_30m": border_info,
        "target_crosshair_30m": cross_info,
        "models": {},
        "self_consistency_30m": {},
    }

    for name, domain, mode, region in MODEL_SPECS:
        cs_use = cross_spec_30 if region == "cross" else None
        fit_info = fit_30m_model(name, domain, mode, region, crn_opt, st_u31, alpha_border, h_border_init, cs_use, dev)
        pr_f = core.OpticalParams(**fit_info["params"])
        tr_hi = core.trace_rays_gpu(crn_hi, pr_f)
        fit_info["derived_optics"] = {
            "r_img_px": round(float(tr_hi["r_img_px"]), 4),
            "p_norm_scale": round(float(tr_hi["p_norm_scale"]), 4),
            "g_over_f": round(pr_f.g_um / core.F_DESIGN_UM, 4),
        }
        sc = self_check_30m_model(tr_hi, fit_info, st_u31, st_rep, alpha_border, cs_use, white_emp_29, dev)
        summary["models"][name] = fit_info
        summary["self_consistency_30m"][name] = sc
        print(
            f"    -> 30m self-check [{name:18s}]: R2_all={sc['R2_all']:.5f}, dead/all={sc['dead_over_all_slope_ratio']:.3f}, "
            f"rmse={sc['mean_rmse_adu']:.1f} ADU, white_corr={sc['white_microimage_corr_r6']}",
            flush=True,
        )

    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    out_json = out_dir / "calibration_30m_raw_and_2d.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] saved {out_json} in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
