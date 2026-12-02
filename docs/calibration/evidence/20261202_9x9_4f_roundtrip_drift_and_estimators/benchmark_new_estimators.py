"""Comprehensive Bake-Off of New Light-Field Disparity Estimators on Full 9x9 (81-View) Dataset.

Evaluates baselines + 6 physically diverse new estimator families across strict out-of-sample
benchmarks M1-M5, pupil-radius sweep (21v-69v), view-weighting / (D_u, D_v) anisotropy,
multi-estimator precision fusion, salvaged pedestrian & early cooling checks, single-threaded
runtime, and synthetic blur/crosstalk ground-truth stress tests.

All inputs read-only from:
  ../full_9x9_benchmark/ (87 stations)
  ../calib_9x9_b1_frozen.json
  ../all_stations_summary.json
All outputs written ONLY inside sub_new_estimators/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import least_squares, minimize, minimize_scalar

sys.path.insert(0, r"D:\BBNC\LF_calibration_v2\scripts\tools")
import b1_9x9_core as core  # noqa: E402

ROOT = pathlib.Path(r"d:\BBNC\LF_calibration_v2\runs\20261202_turbulence_obs\4F_fast_sweep")
FB_DIR = ROOT / "full_9x9_benchmark"
OUT_DIR = ROOT / "sub_new_estimators"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_DIR / "raw_87_cache.json"


# =============================================================================
# 1. View Selection & Shared Utilities
# =============================================================================
def filter_views(
    views_ff: np.ndarray,
    gain_ratio: np.ndarray,
    uv81: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    max_r2: int = 13,
    square_7x7: bool = False,
    min_gain: float = 0.55,
    min_valid_frac: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Select view subset strictly from gain_ratio mask inside r <= 1.38*r_in."""
    h, w = views_ff.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    m138 = np.hypot(xx - cx_loc, yy - cy_loc) <= 1.38 * r_in

    r2_all = np.round(uv81[:, 0] ** 2 + uv81[:, 1] ** 2).astype(int)
    if square_7x7:
        cand = np.where((np.abs(uv81[:, 0]) <= 3.1) & (np.abs(uv81[:, 1]) <= 3.1))[0]
    else:
        cand = np.where(r2_all <= max_r2)[0]

    keep = []
    view_gains = []
    for k in cand:
        if r2_all[k] == 0:
            keep.append(k)
            view_gains.append(1.0)
        else:
            gk = gain_ratio[k][m138].astype(np.float64)
            if float(np.mean(gk >= min_gain)) >= min_valid_frac:
                keep.append(k)
                view_gains.append(float(np.mean(gk)))
    keep_arr = np.array(keep, dtype=int)
    uv = uv81[keep_arr]
    cidx = int(np.where((uv[:, 0] == 0) & (uv[:, 1] == 0))[0][0])
    return (
        views_ff[keep_arr].astype(np.float32, copy=False),
        gain_ratio[keep_arr].astype(np.float32, copy=False),
        uv,
        np.array(view_gains, dtype=np.float64),
        cidx,
    )


def _gauss_peak_1d(arr: np.ndarray, idxs: np.ndarray) -> float:
    """Sub-pixel Gaussian (log-parabolic) peak position in sample index units."""
    ip = int(idxs[int(np.argmax(arr[idxs]))])
    if 0 < ip < len(arr) - 1:
        y0, y1, y2 = float(arr[ip - 1]), float(arr[ip]), float(arr[ip + 1])
        if y0 > 0.1 * y1 and y2 > 0.1 * y1 and y1 > 0.0:
            l0, l1, l2 = math.log(y0), math.log(y1), math.log(y2)
            den = l0 - 2.0 * l1 + l2
            if abs(den) > 1e-12:
                return float(ip + max(-0.5, min(0.5, 0.5 * (l0 - l2) / den)))
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            return float(ip + max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)))
    return float(ip)


def _tight_crop_views(
    views: np.ndarray, cx_loc: float, cy_loc: float, r_in: float, mult: float = 1.48, pad: int = 4
) -> tuple[np.ndarray, float, float]:
    """Tightly crop views around target circle to avoid wasting compute on empty border."""
    _, h, w = views.shape
    half = int(math.ceil(mult * r_in)) + pad
    y0 = max(0, int(round(cy_loc)) - half)
    y1 = min(h, int(round(cy_loc)) + half + 1)
    x0 = max(0, int(round(cx_loc)) - half)
    x1 = min(w, int(round(cx_loc)) + half + 1)
    return views[:, y0:y1, x0:x1], cx_loc - x0, cy_loc - y0


# =============================================================================
# 2. Baselines + View-Weighted ECC Variants
# =============================================================================
def est_ecc_variants(
    views: np.ndarray,
    gain_sub: np.ndarray,
    uv: np.ndarray,
    cidx: int,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    view_gains: np.ndarray,
) -> dict[str, float]:
    """Compute baseline D_2d_ecc (uniform, gain-weighted, Huber-IRLS, u/v) & core baselines."""
    n_v, h, w = views.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - cx_loc, yy - cy_loc)
    mask_2d = rr <= 1.38 * r_in
    mask_u8 = mask_2d.astype(np.uint8) * 255
    ref = views[cidx]

    uu, vv, dxs, dys, ccs, gws = [], [], [], [], [], []
    for k in range(n_v):
        if k == cidx:
            continue
        dx, dy, cc = core._ecc_shift_2d(ref, views[k], mask_u8)
        if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(cc) and cc > 0.55:
            uu.append(float(uv[k, 0]))
            vv.append(float(uv[k, 1]))
            dxs.append(dx)
            dys.append(dy)
            ccs.append(cc)
            gws.append(float(view_gains[k]))

    if len(uu) < 6:
        return {"iso": float("nan"), "u": float("nan"), "v": float("nan"), "gainw": float("nan"), "irls": float("nan")}

    ua, va = np.array(uu), np.array(vv)
    dxa, dya = np.array(dxs), np.array(dys)
    ga = np.array(gws)
    r2a = ua * ua + va * va

    d_iso = float(-(np.dot(ua, dxa) + np.dot(va, dya)) / max(np.sum(r2a), 1e-9))
    d_u = float(-np.dot(ua, dxa) / max(np.dot(ua, ua), 1e-9))
    d_v = float(-np.dot(va, dya) / max(np.dot(va, va), 1e-9))
    d_gainw = float(-(np.dot(ga * ua, dxa) + np.dot(ga * va, dya)) / max(np.sum(ga * r2a), 1e-9))

    # Huber-IRLS across per-view vector residual ||(dx, dy) + D*(u, v)||
    d_irls = d_iso
    for _ in range(5):
        res = np.hypot(dxa + ua * d_irls, dya + va * d_irls)
        mad = float(np.median(res))
        thr = max(0.015, 2.0 * 1.4826 * mad)
        w = np.where(res <= thr, 1.0, thr / np.maximum(res, 1e-12))
        d_irls = float(-(np.sum(w * ua * dxa) + np.sum(w * va * dya)) / max(np.sum(w * r2a), 1e-9))

    return {"iso": d_iso, "u": d_u, "v": d_v, "gainw": d_gainw, "irls": d_irls}


# =============================================================================
# 3. Fixed D_esf_cent_v2
# =============================================================================
def est_esf_cent_v2(
    views: np.ndarray,
    uv: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    two_pass: bool = False,
    huber: bool = False,
) -> float:
    """Fixed ESF centroid keeping inner bright plateau strictly inside [0.66*r_in, 0.88*r_in]."""
    n_v = views.shape[0]
    angs = np.linspace(0.0, 2.0 * math.pi, 192, endpoint=False)
    nx_a, ny_a = np.cos(angs), np.sin(angs)
    ds = 0.20
    s_lim = min(10.0, 0.34 * r_in)
    s_grid = np.arange(-s_lim, s_lim + 1e-6, ds, dtype=np.float64)
    sx_rad = (cx_loc + nx_a[:, None] * (r_in + s_grid[None, :])).astype(np.float32)
    sy_rad = (cy_loc + ny_a[:, None] * (r_in + s_grid[None, :])).astype(np.float32)

    r_frac = 1.0 + s_grid / r_in
    m_inner_fix = (r_frac >= 0.66) & (r_frac <= 0.88)
    m_outer_fix = (r_frac >= 1.12) & (r_frac <= 1.34)
    if int(m_inner_fix.sum()) < 4:
        m_inner_fix = s_grid <= -0.65 * s_lim
    if int(m_outer_fix.sum()) < 4:
        m_outer_fix = s_grid >= 0.65 * s_lim

    m_int_fix = np.abs(s_grid) <= max(2.5, s_lim - 1.0)
    heav_fall = (s_grid < 0.0).astype(np.float64)
    kx = np.arange(-4, 5, dtype=np.float64)
    g_ker = np.exp(-0.5 * (kx / 1.4) ** 2)
    g_ker /= g_ker.sum()

    q_list, s_list = [], []
    for k in range(n_v):
        du, dv = float(uv[k, 0]), float(uv[k, 1])
        q_r = math.hypot(du, dv)
        if q_r < 0.5:
            continue
        profs = cv2.remap(
            views[k].astype(np.float32, copy=False), sx_rad, sy_rad, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float64)
        cos_al = (du * nx_a + dv * ny_a) / q_r
        for sgn in (1.0, -1.0):
            ms = (cos_al >= 0.70) if sgn > 0 else (cos_al <= -0.70)
            if int(ms.sum()) < 12:
                continue
            prof = np.mean(profs[ms], axis=0)
            b_v = float(np.median(prof[m_inner_fix]))
            d_v = float(np.median(prof[m_outer_fix]))
            if b_v - d_v < 1e-4:
                continue

            if two_pass:
                esf0 = (prof - d_v) / (b_v - d_v)
                esf_sm = np.convolve(np.pad(esf0, 4, mode="edge"), g_ker, mode="valid")
                lsf = -np.gradient(esf_sm, ds)
                m_pk = np.abs(s_grid) <= 0.22 * r_in
                idxs = np.nonzero(m_pk)[0]
                s_c = float(s_grid[idxs[int(np.argmax(lsf[idxs]))]]) if len(idxs) else 0.0
                m_in2 = (s_grid >= s_c - min(10.0, 0.34 * r_in)) & (s_grid <= s_c - min(3.0, 0.12 * r_in))
                m_out2 = (s_grid >= s_c + min(3.0, 0.12 * r_in)) & (s_grid <= s_c + min(10.0, 0.34 * r_in))
                if int(m_in2.sum()) >= 4 and int(m_out2.sum()) >= 4:
                    b_v = float(np.median(prof[m_in2]))
                    d_v = float(np.median(prof[m_out2]))
                if b_v - d_v < 1e-4:
                    continue
                esf = (prof - d_v) / (b_v - d_v)
                half_w = min(s_lim - abs(s_c) - 0.2, 0.24 * r_in, 7.5)
                if half_w < 2.0:
                    half_w = s_lim - 1.0
                    s_c = 0.0
                m_win = (s_grid >= s_c - half_w) & (s_grid <= s_c + half_w)
                heav_c = (s_grid < s_c).astype(np.float64)
                s_ct = s_c + float(np.sum((esf[m_win] - heav_c[m_win]) * ds))
            else:
                esf = (prof - d_v) / (b_v - d_v)
                s_ct = float(np.sum((esf[m_int_fix] - heav_fall[m_int_fix]) * ds))

            q_list.append(float(np.mean(du * nx_a[ms] + dv * ny_a[ms])))
            s_list.append(s_ct)

    if len(q_list) < 6:
        return float("nan")
    qa = np.array(q_list, dtype=np.float64)
    sa = np.array(s_list, dtype=np.float64)
    D = float(-np.dot(qa, sa) / max(np.dot(qa, qa), 1e-9))
    if huber:
        for _ in range(4):
            res = sa + qa * D
            mad = float(np.median(np.abs(res)))
            sc = max(1.4826 * mad, 0.015)
            w = np.minimum(1.0, (2.0 * sc) / np.maximum(np.abs(res), 1e-9))
            D = float(-np.sum(w * qa * sa) / max(np.sum(w * qa * qa), 1e-9))
    return D


# =============================================================================
# 4. 2D Fourier Band-Pass Joint 4D Phase-Slope & Fourier Crosstalk Unmixing
# =============================================================================
def est_fft_bandpass(
    views: np.ndarray,
    uv: np.ndarray,
    cidx: int,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    f_lo: float = 0.04,
    f_hi: float = 0.34,
    weight_mode: str = "grad",
    mode: str = "global",
    view_weights: np.ndarray | None = None,
    aniso: bool = False,
) -> float | tuple[float, float, float]:
    """2D Fourier band-pass phase-slope estimator with dark-ring background subtraction."""
    vc, cxc, cyc = _tight_crop_views(views, cx_loc, cy_loc, r_in)
    n_v, h, w = vc.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - cxc, yy - cyc)

    r_flat, r_out = 1.12 * r_in, 1.38 * r_in
    w_sp = np.zeros((h, w), dtype=np.float64)
    w_sp[rr <= r_flat] = 1.0
    taper = (rr > r_flat) & (rr < r_out)
    w_sp[taper] = 0.5 * (1.0 + np.cos(math.pi * (rr[taper] - r_flat) / (r_out - r_flat)))
    dark_ring = (rr >= 1.14 * r_in) & (rr <= 1.38 * r_in)

    patches = np.empty((n_v, h, w), dtype=np.float64)
    vw = np.ones(n_v, dtype=np.float64) if view_weights is None else np.asarray(view_weights, dtype=np.float64)
    has_dr = int(dark_ring.sum()) >= 10
    for k in range(n_v):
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

    fr_b = fr[band]
    wf = np.ones(int(band.sum()), dtype=np.float64)
    bw_t = 0.12 * (f_hi - f_lo)
    if bw_t > 1e-4:
        lo_m = fr_b < (f_lo + bw_t)
        hi_m = fr_b > (f_hi - bw_t)
        wf[lo_m] *= 0.5 * (1.0 - np.cos(math.pi * (fr_b[lo_m] - f_lo) / bw_t))
        wf[hi_m] *= 0.5 * (1.0 + np.cos(math.pi * (fr_b[hi_m] - (f_hi - bw_t)) / bw_t))
    if weight_mode == "grad":
        wf *= (2.0 * math.pi * fr_b) ** 2

    iy_b, ix_b = np.where(band)
    wx = (2.0 * math.pi * fx)[0, ix_b]
    wy = (2.0 * math.pi * fy)[iy_b, 0]
    Fb = F_all[:, band]
    if weight_mode == "phat":
        mag = np.abs(Fb)
        eps = 0.05 * float(np.median(mag))
        Fb = Fb / np.maximum(mag, eps)

    norms = np.sqrt(np.sum(wf[None, :] * (np.abs(Fb) ** 2), axis=1))
    Fb_n = Fb / np.maximum(norms[:, None], 1e-12)

    u_a, v_a = uv[:, 0][:, None], uv[:, 1][:, None]
    theta = u_a * wx[None, :] + v_a * wy[None, :]

    if mode == "pair":
        F0c = np.conj(Fb_n[cidx])[None, :]
        mask_off = np.arange(n_v) != cidx
        C = wf[None, :] * vw[mask_off, None] * Fb_n[mask_off] * F0c
        th_o = theta[mask_off]
        d_grid = np.linspace(-0.70, 0.85, 21)
        vals = [float(np.sum(np.real(C * np.exp(-1j * th_o * float(d))))) for d in d_grid]
        D = float(d_grid[int(np.argmax(vals))])
        for _ in range(6):
            E = C * np.exp(-1j * th_o * D)
            g1 = float(np.sum(np.real(-1j * th_o * E)))
            g2 = float(np.sum(np.real(-(th_o ** 2) * E)))
            if g2 >= -1e-12:
                break
            step = max(-0.08, min(0.08, -g1 / g2))
            D += step
            if abs(step) < 1e-7:
                break
        return (D, D, D) if aniso else D

    wF = vw[:, None] * Fb_n
    pwr = np.sum(np.abs(wF) ** 2, axis=0) * wf
    top_idx = np.argpartition(pwr, -1200)[-1200:] if len(pwr) > 1200 else np.arange(len(pwr))
    wF_c, th_c, wf_c = wF[:, top_idx], theta[:, top_idx], wf[top_idx]
    d_grid = np.linspace(-0.70, 0.85, 21)
    vals = []
    for d in d_grid:
        Zc = np.sum(wF_c * np.exp(-1j * th_c * float(d)), axis=0)
        vals.append(float(np.sum(wf_c * (Zc.real ** 2 + Zc.imag ** 2))))
    D = float(d_grid[int(np.argmax(vals))])
    for _ in range(6):
        wFp = wF * np.exp(-1j * theta * D)
        Z = np.sum(wFp, axis=0)
        Zp = np.sum((-1j * theta) * wFp, axis=0)
        Zpp = np.sum((-(theta ** 2)) * wFp, axis=0)
        g1 = 2.0 * float(np.sum(wf * np.real(np.conj(Z) * Zp)))
        g2 = 2.0 * float(np.sum(wf * (np.abs(Zp) ** 2 + np.real(np.conj(Z) * Zpp))))
        if g2 >= -1e-12:
            break
        step = max(-0.08, min(0.08, -g1 / g2))
        D += step
        if abs(step) < 1e-7:
            break

    if not aniso:
        return D

    theta_u = u_a * wx[None, :]
    theta_v = v_a * wy[None, :]
    du_val, dv_val = D, D
    for _ in range(6):
        wFp = wF * np.exp(-1j * (theta_u * du_val + theta_v * dv_val))
        Z = np.sum(wFp, axis=0)
        Zu = np.sum((-1j * theta_u) * wFp, axis=0)
        Zv = np.sum((-1j * theta_v) * wFp, axis=0)
        Zuu = np.sum((-(theta_u ** 2)) * wFp, axis=0)
        Zvv = np.sum((-(theta_v ** 2)) * wFp, axis=0)
        Zuv = np.sum((-theta_u * theta_v) * wFp, axis=0)
        gu = 2.0 * float(np.sum(wf * np.real(np.conj(Z) * Zu)))
        gv = 2.0 * float(np.sum(wf * np.real(np.conj(Z) * Zv)))
        huu = 2.0 * float(np.sum(wf * (np.abs(Zu) ** 2 + np.real(np.conj(Z) * Zuu))))
        hvv = 2.0 * float(np.sum(wf * (np.abs(Zv) ** 2 + np.real(np.conj(Z) * Zvv))))
        huv = 2.0 * float(np.sum(wf * (np.real(np.conj(Zu) * Zv) + np.real(np.conj(Z) * Zuv))))
        H = np.array([[huu, huv], [huv, hvv]], dtype=np.float64)
        try:
            delta = -np.linalg.solve(H, np.array([gu, gv]))
        except np.linalg.LinAlgError:
            break
        if huu >= -1e-12 or hvv >= -1e-12:
            break
        du_val += float(max(-0.08, min(0.08, delta[0])))
        dv_val += float(max(-0.08, min(0.08, delta[1])))
        if max(abs(delta[0]), abs(delta[1])) < 1e-7:
            break
    return D, du_val, dv_val


def est_fft_unmix(
    views: np.ndarray,
    uv: np.ndarray,
    cidx: int,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    d_init: float,
    f_lo: float = 0.04,
    f_hi: float = 0.34,
    unmix_nbr: bool = True,
    n_iter: int = 4,
) -> float:
    """Fast analytical Fourier ring crosstalk + neighbor-microlens unmixing estimator."""
    vc, cxc, cyc = _tight_crop_views(views, cx_loc, cy_loc, r_in)
    n_v, h, w = vc.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.hypot(xx - cxc, yy - cyc)
    r_flat, r_out = 1.12 * r_in, 1.38 * r_in
    w_sp = np.zeros((h, w), dtype=np.float64)
    w_sp[rr <= r_flat] = 1.0
    taper = (rr > r_flat) & (rr < r_out)
    w_sp[taper] = 0.5 * (1.0 + np.cos(math.pi * (rr[taper] - r_flat) / (r_out - r_flat)))
    dark_ring = (rr >= 1.14 * r_in) & (rr <= 1.38 * r_in)
    has_dr = int(dark_ring.sum()) >= 10

    patches = np.empty((n_v, h, w), dtype=np.float64)
    for k in range(n_v):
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
    fr_b = fr[band]
    wf = (2.0 * math.pi * fr_b) ** 2
    bw_t = 0.12 * (f_hi - f_lo)
    if bw_t > 1e-4:
        lo_m = fr_b < (f_lo + bw_t)
        hi_m = fr_b > (f_hi - bw_t)
        wf[lo_m] *= 0.5 * (1.0 - np.cos(math.pi * (fr_b[lo_m] - f_lo) / bw_t))
        wf[hi_m] *= 0.5 * (1.0 + np.cos(math.pi * (fr_b[hi_m] - (f_hi - bw_t)) / bw_t))

    iy_b, ix_b = np.where(band)
    wx = (2.0 * math.pi * fx)[0, ix_b]
    wy = (2.0 * math.pi * fy)[iy_b, 0]
    Fb = F_all[:, band]
    c_norm = max(float(np.sqrt(np.sum(wf * (np.abs(Fb[cidx]) ** 2)))), 1e-12)
    Fb = Fb / c_norm

    u_a, v_a = uv[:, 0][:, None], uv[:, 1][:, None]
    theta = u_a * wx[None, :] + v_a * wy[None, :]
    su_a = np.where(np.abs(uv[:, 0]) >= 3, np.sign(uv[:, 0]), 0.0)[:, None]
    sv_a = np.where(np.abs(uv[:, 1]) >= 3, np.sign(uv[:, 1]), 0.0)[:, None]
    theta_nbr = (u_a - 9.0 * su_a) * wx[None, :] + (v_a - 9.0 * sv_a) * wy[None, :]
    phi_nbr = su_a * wx[None, :] + sv_a * wy[None, :]
    has_nbr = (np.abs(uv[:, 0]) >= 3) | (np.abs(uv[:, 1]) >= 3)

    r2_arr = np.round(uv[:, 0] ** 2 + uv[:, 1] ** 2).astype(int)
    unique_r2 = sorted(set(r2_arr.tolist()))
    sqrt_wf = np.sqrt(wf)
    pwr = np.sum(np.abs(Fb) ** 2, axis=0) * wf
    top_idx = np.argpartition(pwr, -1500)[-1500:] if len(pwr) > 1500 else np.arange(len(pwr))

    D = float(d_init)
    c_main = np.ones(n_v)
    c_ctr = np.zeros(n_v)
    c_nbr = np.zeros(n_v)
    w_v = np.ones(n_v)

    for it in range(n_iter):
        S = c_main[:, None] * np.exp(1j * theta * D) + c_ctr[:, None] + c_nbr[:, None] * np.exp(1j * (theta_nbr * D + phi_nbr))
        FT = np.sum(w_v[:, None] * np.conj(S) * Fb, axis=0) / np.maximum(np.sum(w_v[:, None] * (np.abs(S) ** 2), axis=0), 1e-12)

        E_main = np.exp(1j * theta * D) * FT[None, :]
        E_nbr = np.exp(1j * (theta_nbr * D + phi_nbr)) * FT[None, :]
        for r2v in unique_r2:
            if r2v == 0:
                continue
            idx_r = np.where(r2_arr == r2v)[0]
            use_n = unmix_nbr and any(has_nbr[k] for k in idx_r)
            Xs, ys = [], []
            for k in idx_r:
                em = E_main[k] * sqrt_wf
                ec = FT * sqrt_wf
                fk = Fb[k] * sqrt_wf
                if use_n:
                    en = E_nbr[k] * sqrt_wf
                    Xs.append(np.vstack([np.column_stack([em.real, ec.real, en.real]), np.column_stack([em.imag, ec.imag, en.imag])]))
                else:
                    Xs.append(np.vstack([np.column_stack([em.real, ec.real]), np.column_stack([em.imag, ec.imag])]))
                ys.append(np.concatenate([fk.real, fk.imag]))
            coef = np.linalg.lstsq(np.vstack(Xs), np.concatenate(ys), rcond=None)[0]
            cm = max(0.30, float(coef[0]))
            cc = max(0.0, min(0.45, float(coef[1])))
            cn = max(0.0, min(0.45, float(coef[2]))) if use_n else 0.0
            for k in idx_r:
                c_main[k] = cm
                c_ctr[k] = cc
                c_nbr[k] = cn

        S = c_main[:, None] * np.exp(1j * theta * D) + c_ctr[:, None] + c_nbr[:, None] * np.exp(1j * (theta_nbr * D + phi_nbr))
        res_v = np.sqrt(np.sum(wf[None, :] * np.abs(Fb - S * FT[None, :]) ** 2, axis=1))
        med_r = float(np.median(res_v))
        mad_r = float(np.median(np.abs(res_v - med_r)))
        thr = med_r + 2.0 * max(1.4826 * mad_r, 0.1 * med_r)
        w_v = np.where(res_v <= thr, 1.0, thr / np.maximum(res_v, 1e-12))

        # Fast bounded optimization on top_idx, then final polish on full band
        idx_opt = np.arange(len(wf)) if it == n_iter - 1 else top_idx
        Fb_o = Fb[:, idx_opt]
        th_o = theta[:, idx_opt]
        thn_o = theta_nbr[:, idx_opt]
        phn_o = phi_nbr[:, idx_opt]
        wf_o = wf[idx_opt]

        def neg_beam(d_cand: float) -> float:
            Sc = c_main[:, None] * np.exp(1j * th_o * d_cand) + c_ctr[:, None] + c_nbr[:, None] * np.exp(1j * (thn_o * d_cand + phn_o))
            num = np.abs(np.sum(w_v[:, None] * np.conj(Sc) * Fb_o, axis=0)) ** 2
            den = np.maximum(np.sum(w_v[:, None] * (np.abs(Sc) ** 2), axis=0), 1e-12)
            return -float(np.sum(wf_o * num / den))

        res = minimize_scalar(neg_beam, bounds=(D - 0.06, D + 0.06), method="bounded", options={"xatol": 1e-5})
        D = float(res.x)
    return D


# =============================================================================
# 5. 2D Spatial-Gradient Joint 4D Gauss-Newton (D_grad_4d_gn)
# =============================================================================
def est_grad_4d_gn(
    views: np.ndarray,
    uv: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    d_init: float,
    huber_irls: bool = True,
    n_iter: int = 8,
    aniso: bool = False,
) -> float | tuple[float, float, float]:
    """2D Scharr-Gradient Joint 4D Gauss-Newton with exact cubic B-spline & IRLS view weights."""
    vc, cxc, cyc = _tight_crop_views(views, cx_loc, cy_loc, r_in)
    n_v, h, w = vc.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask = np.hypot(xx - cxc, yy - cyc) <= 1.35 * r_in
    mask[:2, :] = mask[-2:, :] = mask[:, :2] = mask[:, -2:] = False
    ym, xm = yy[mask], xx[mask]
    n_m = int(mask.sum())

    Gx_cf, Gy_cf = [], []
    for k in range(n_v):
        vk = vc[k].astype(np.float32, copy=False)
        gx = cv2.Scharr(vk, cv2.CV_32F, 1, 0, scale=1.0 / 32.0).astype(np.float64)
        gy = cv2.Scharr(vk, cv2.CV_32F, 0, 1, scale=1.0 / 32.0).astype(np.float64)
        Gx_cf.append(spline_filter(gx, order=3, mode="nearest"))
        Gy_cf.append(spline_filter(gy, order=3, mode="nearest"))

    D = float(d_init)
    g_scales = np.ones(n_v, dtype=np.float64)
    w_views = np.ones(n_v, dtype=np.float64)

    for it in range(n_iter):
        Gx_w = np.empty((n_v, n_m), dtype=np.float64)
        Gy_w = np.empty((n_v, n_m), dtype=np.float64)
        tx_m = np.zeros(n_m, dtype=np.float64)
        ty_m = np.zeros(n_m, dtype=np.float64)
        denom = 0.0
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            wx = map_coordinates(Gx_cf[k], [ym - dv * D, xm - du * D], order=3, mode="nearest", prefilter=False)
            wy = map_coordinates(Gy_cf[k], [ym - dv * D, xm - du * D], order=3, mode="nearest", prefilter=False)
            Gx_w[k] = wx
            Gy_w[k] = wy
            wt = w_views[k] * g_scales[k]
            tx_m += wt * wx
            ty_m += wt * wy
            denom += w_views[k] * (g_scales[k] ** 2)
        tx_m /= max(denom, 1e-12)
        ty_m /= max(denom, 1e-12)

        Tx_grid = np.zeros((h, w), dtype=np.float64)
        Ty_grid = np.zeros((h, w), dtype=np.float64)
        Tx_grid[mask] = tx_m
        Ty_grid[mask] = ty_m
        dTx_dx = cv2.Scharr(Tx_grid.astype(np.float32), cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTx_dy = cv2.Scharr(Tx_grid.astype(np.float32), cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTy_dx = cv2.Scharr(Ty_grid.astype(np.float32), cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTy_dy = cv2.Scharr(Ty_grid.astype(np.float32), cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[mask].astype(np.float64)
        tt = max(float(np.dot(tx_m, tx_m) + np.dot(ty_m, ty_m)), 1e-12)

        num = den = 0.0
        view_rms = np.zeros(n_v, dtype=np.float64)
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            gk = max(0.3, min(1.5, float((np.dot(tx_m, Gx_w[k]) + np.dot(ty_m, Gy_w[k])) / tt)))
            g_scales[k] = gk
            rx = gk * tx_m - Gx_w[k]
            ry = gk * ty_m - Gy_w[k]
            view_rms[k] = math.sqrt(float(np.mean(rx * rx + ry * ry)))
            jx = gk * (du * dTx_dx + dv * dTx_dy)
            jy = gk * (du * dTy_dx + dv * dTy_dy)
            wt = w_views[k]
            num += wt * float(np.dot(jx, rx) + np.dot(jy, ry))
            den += wt * float(np.dot(jx, jx) + np.dot(jy, jy))

        g_scales /= max(float(np.mean(g_scales)), 1e-9)
        if huber_irls and it >= 1:
            med_r = float(np.median(view_rms))
            mad_r = float(np.median(np.abs(view_rms - med_r)))
            thr = med_r + 2.0 * max(1.4826 * mad_r, 0.1 * med_r)
            w_views = np.where(view_rms <= thr, 1.0, thr / np.maximum(view_rms, 1e-12))

        dD = max(-0.08, min(0.08, -num / max(den, 1e-12)))
        D += dD
        if abs(dD) < 2e-6 and it >= 3:
            break

    if not aniso:
        return float(D)

    # 3-iteration anisotropic (D_u, D_v) joint polish
    Du, Dv = float(D), float(D)
    for _ in range(4):
        Gx_w = np.empty((n_v, n_m), dtype=np.float64)
        Gy_w = np.empty((n_v, n_m), dtype=np.float64)
        tx_m = np.zeros(n_m, dtype=np.float64)
        ty_m = np.zeros(n_m, dtype=np.float64)
        denom = 0.0
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            wx = map_coordinates(Gx_cf[k], [ym - dv * Dv, xm - du * Du], order=3, mode="nearest", prefilter=False)
            wy = map_coordinates(Gy_cf[k], [ym - dv * Dv, xm - du * Du], order=3, mode="nearest", prefilter=False)
            Gx_w[k] = wx
            Gy_w[k] = wy
            wt = w_views[k] * g_scales[k]
            tx_m += wt * wx
            ty_m += wt * wy
            denom += w_views[k] * (g_scales[k] ** 2)
        tx_m /= max(denom, 1e-12)
        ty_m /= max(denom, 1e-12)
        Tx_grid = np.zeros((h, w), dtype=np.float64)
        Ty_grid = np.zeros((h, w), dtype=np.float64)
        Tx_grid[mask] = tx_m
        Ty_grid[mask] = ty_m
        dTx_dx = cv2.Scharr(Tx_grid.astype(np.float32), cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTx_dy = cv2.Scharr(Tx_grid.astype(np.float32), cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTy_dx = cv2.Scharr(Ty_grid.astype(np.float32), cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[mask].astype(np.float64)
        dTy_dy = cv2.Scharr(Ty_grid.astype(np.float32), cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[mask].astype(np.float64)
        H2 = np.zeros((2, 2), dtype=np.float64)
        g2 = np.zeros(2, dtype=np.float64)
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            gk = g_scales[k]
            rx = gk * tx_m - Gx_w[k]
            ry = gk * ty_m - Gy_w[k]
            Jux, Juy = gk * du * dTx_dx, gk * du * dTy_dx
            Jvx, Jvy = gk * dv * dTx_dy, gk * dv * dTy_dy
            wt = w_views[k]
            H2[0, 0] += wt * float(np.dot(Jux, Jux) + np.dot(Juy, Juy))
            H2[1, 1] += wt * float(np.dot(Jvx, Jvx) + np.dot(Jvy, Jvy))
            H2[0, 1] += wt * float(np.dot(Jux, Jvx) + np.dot(Juy, Jvy))
            g2[0] += wt * float(np.dot(Jux, rx) + np.dot(Juy, ry))
            g2[1] += wt * float(np.dot(Jvx, rx) + np.dot(Jvy, ry))
        H2[1, 0] = H2[0, 1]
        try:
            delta = -np.linalg.solve(H2, g2)
        except np.linalg.LinAlgError:
            break
        Du += float(max(-0.08, min(0.08, delta[0])))
        Dv += float(max(-0.08, min(0.08, delta[1])))
        if max(abs(delta[0]), abs(delta[1])) < 2e-6:
            break
    return float(D), float(Du), float(Dv)


# =============================================================================
# 6. Explicit Crosstalk-Unmixed 4D Joint Intensity Fit (D_unmix_4d)
# =============================================================================
def est_unmix_4d(
    views: np.ndarray,
    uv: np.ndarray,
    cidx: int,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    d_init: float,
    unmix_mode: str = "ring_ctr",
    n_iter: int = 6,
) -> float:
    """Explicit ring crosstalk-unmixed 4D joint fit using exact cubic B-splines."""
    vc, cxc, cyc = _tight_crop_views(views, cx_loc, cy_loc, r_in)
    n_v, h, w = vc.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask = np.hypot(xx - cxc, yy - cyc) <= 1.38 * r_in
    mask[:2, :] = mask[-2:, :] = mask[:, :2] = mask[:, -2:] = False
    ym, xm = yy[mask], xx[mask]
    n_m = int(mask.sum())

    r2_arr = np.round(uv[:, 0] ** 2 + uv[:, 1] ** 2).astype(int)
    unique_r2 = sorted(set(r2_arr.tolist()))
    v_mask = np.stack([vc[k][mask].astype(np.float64) for k in range(n_v)], axis=0)

    D = float(d_init)
    T = vc[cidx].astype(np.float64).copy()
    g_k = np.ones(n_v, dtype=np.float64)
    b_k = np.zeros(n_v, dtype=np.float64)
    alpha_k = np.zeros(n_v, dtype=np.float64)
    beta_k = np.zeros(n_v, dtype=np.float64)
    w_views = np.ones(n_v, dtype=np.float64)

    for it in range(n_iter):
        T_cf_prev = spline_filter(T, order=3, mode="nearest")
        T_num = np.zeros((h, w), dtype=np.float64)
        T_den = 0.0
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            vk = vc[k].astype(np.float64)
            res_nat = (vk - b_k[k]) / max(g_k[k], 0.25) - alpha_k[k] * T
            if unmix_mode == "ring_ctr_nbr" and (abs(du) >= 3 or abs(dv) >= 3) and beta_k[k] > 1e-4:
                su = np.sign(du) if abs(du) >= 3 else 0.0
                sv = np.sign(dv) if abs(dv) >= 3 else 0.0
                t_nbr = map_coordinates(
                    T_cf_prev, [yy + (dv - 9.0 * sv) * D + sv, xx + (du - 9.0 * su) * D + su],
                    order=3, mode="nearest", prefilter=False,
                )
                res_nat -= beta_k[k] * t_nbr
            c_m = max(0.35, 1.0 - alpha_k[k] - beta_k[k])
            res_cf = spline_filter(res_nat / c_m, order=3, mode="nearest")
            vk_back = map_coordinates(res_cf, [yy - dv * D, xx - du * D], order=3, mode="nearest", prefilter=False)
            wt = w_views[k] * (c_m ** 2)
            T_num += wt * vk_back
            T_den += wt
        T = T_num / max(T_den, 1e-12)
        T_cf = spline_filter(T, order=3, mode="nearest")
        T_m = T[mask]

        # Fast Jacobian derivatives on T via Scharr + bilinear remap (fixed point depends ONLY on exact order=3 residual!)
        dTx_arr = cv2.Scharr(T.astype(np.float32), cv2.CV_32F, 1, 0, scale=1.0 / 32.0).astype(np.float64)
        dTy_arr = cv2.Scharr(T.astype(np.float32), cv2.CV_32F, 0, 1, scale=1.0 / 32.0).astype(np.float64)

        tm_list = []
        jx_list = []
        for k in range(n_v):
            du, dv = float(uv[k, 0]), float(uv[k, 1])
            yq = ym + dv * D
            xq = xm + du * D
            tm_k = map_coordinates(T_cf, [yq, xq], order=3, mode="nearest", prefilter=False)
            dtx = map_coordinates(dTx_arr, [yq, xq], order=1, mode="nearest", prefilter=False)
            dty = map_coordinates(dTy_arr, [yq, xq], order=1, mode="nearest", prefilter=False)
            tm_list.append(tm_k)
            jx_list.append(du * dtx + dv * dty)

        if unmix_mode == "none":
            for k in range(n_v):
                X = np.column_stack([tm_list[k], np.ones(n_m)])
                coef = np.linalg.lstsq(X, v_mask[k], rcond=None)[0]
                g_k[k] = max(0.3, min(1.5, float(coef[0])))
                b_k[k] = float(coef[1])
        else:
            for r2v in unique_r2:
                if r2v == 0:
                    continue
                idx_r = np.where(r2_arr == r2v)[0]
                use_nbr = (unmix_mode == "ring_ctr_nbr") and any(abs(uv[k, 0]) >= 3 or abs(uv[k, 1]) >= 3 for k in idx_r)
                Xs, ys = [], []
                for k in idx_r:
                    tm_k = tm_list[k]
                    vk_m = v_mask[k]
                    if use_nbr:
                        du, dv = float(uv[k, 0]), float(uv[k, 1])
                        su = np.sign(du) if abs(du) >= 3 else 0.0
                        sv = np.sign(dv) if abs(dv) >= 3 else 0.0
                        tn_k = map_coordinates(
                            T_cf, [ym + (dv - 9.0 * sv) * D + sv, xm + (du - 9.0 * su) * D + su],
                            order=3, mode="nearest", prefilter=False,
                        )
                        Xs.append(np.column_stack([tm_k - tm_k.mean(), T_m - T_m.mean(), tn_k - tn_k.mean()]))
                    else:
                        Xs.append(np.column_stack([tm_k - tm_k.mean(), T_m - T_m.mean()]))
                    ys.append(vk_m - vk_m.mean())
                coef = np.linalg.lstsq(np.vstack(Xs), np.concatenate(ys), rcond=None)[0]
                cm = max(0.25, float(coef[0]))
                cc_v = max(0.0, min(0.45, float(coef[1])))
                cn_v = max(0.0, min(0.45, float(coef[2]))) if use_nbr else 0.0
                tot = cm + cc_v + cn_v
                al_r = cc_v / tot
                bt_r = cn_v / tot
                for k in idx_r:
                    alpha_k[k] = al_r
                    beta_k[k] = bt_r
                    g_k[k] = max(0.35, min(1.5, tot))
                    b_k[k] = float(v_mask[k].mean() - g_k[k] * ((1.0 - al_r - bt_r) * tm_list[k].mean() + al_r * T_m.mean()))

        num = den = 0.0
        view_rms = np.zeros(n_v, dtype=np.float64)
        for k in range(n_v):
            cm_eff = g_k[k] * (1.0 - alpha_k[k] - beta_k[k])
            pred = g_k[k] * ((1.0 - alpha_k[k] - beta_k[k]) * tm_list[k] + alpha_k[k] * T_m) + b_k[k]
            if unmix_mode == "ring_ctr_nbr" and beta_k[k] > 1e-4:
                du, dv = float(uv[k, 0]), float(uv[k, 1])
                su = np.sign(du) if abs(du) >= 3 else 0.0
                sv = np.sign(dv) if abs(dv) >= 3 else 0.0
                tn_k = map_coordinates(
                    T_cf, [ym + (dv - 9.0 * sv) * D + sv, xm + (du - 9.0 * su) * D + su],
                    order=3, mode="nearest", prefilter=False,
                )
                pred += g_k[k] * beta_k[k] * tn_k
            rk = pred - v_mask[k]
            view_rms[k] = math.sqrt(float(np.mean(rk * rk)))
            jk = cm_eff * jx_list[k]
            num += w_views[k] * float(np.dot(jk, rk))
            den += w_views[k] * float(np.dot(jk, jk))

        if it >= 1:
            med_r = float(np.median(view_rms))
            mad_r = float(np.median(np.abs(view_rms - med_r)))
            thr = med_r + 2.0 * max(1.4826 * mad_r, 0.1 * med_r)
            w_views = np.where(view_rms <= thr, 1.0, thr / np.maximum(view_rms, 1e-12))

        dD = max(-0.08, min(0.08, -num / max(den, 1e-12)))
        D += dD
        if abs(dD) < 2e-6 and it >= 3:
            break
    return float(D)


# =============================================================================
# 7. Geometric Edge Estimators (D_circle_fit, D_dual_edge_peak, D_lsf_peak_v2)
# =============================================================================
def est_circle_fit_and_lsf_v2(
    views: np.ndarray,
    uv: np.ndarray,
    cidx: int,
    cx_loc: float,
    cy_loc: float,
    r_in: float,
    compute_dual: bool = True,
) -> dict[str, float]:
    """Compute D_circle_fit, D_lsf_peak_v2 (cubic B-spline + Gaussian log-LSF + IRLS), and D_dual_edge_peak."""
    n_v = views.shape[0]
    ds = 0.12
    s_lim = min(10.0, max(5.0, 0.34 * r_in))
    s_grid = np.arange(-s_lim, s_lim + 1e-6, ds, dtype=np.float64)
    n_rays = 192
    angs = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    nx_a, ny_a = np.cos(angs), np.sin(angs)
    sx_rad = cx_loc + nx_a[:, None] * (r_in + s_grid[None, :])
    sy_rad = cy_loc + ny_a[:, None] * (r_in + s_grid[None, :])

    kx = np.arange(-7, 8, dtype=np.float64)
    g_ker = np.exp(-0.5 * ((kx * ds) / 0.30) ** 2)
    g_ker /= g_ker.sum()
    idxs_rad = np.nonzero(np.abs(s_grid) <= s_lim - 1.0)[0]

    cfs = [spline_filter(views[k].astype(np.float64), order=3, mode="nearest") for k in range(n_v)]

    # Circle fit arrays
    uu_c, vv_c, cxs, cys = [], [], [], []
    # LSF v2 arrays
    q_lsf, s_lsf = [], []

    # Dual-edge arm setup
    if compute_dual:
        w_c = np.arange(-0.32 * r_in, 0.32 * r_in + 1e-6, ds, dtype=np.float64)
        arm_p = np.linspace(0.24 * r_in, 0.44 * r_in, 8)
        arm_defs = [
            (cx_loc + arm_p, cy_loc + w_c, 1, 1),
            (cx_loc - arm_p, cy_loc + w_c, 1, 1),
            (cx_loc + w_c, cy_loc + arm_p, 0, 0),
            (cx_loc + w_c, cy_loc - arm_p, 0, 0),
        ]
        idx_c = np.nonzero(np.abs(w_c) <= 0.25 * r_in)[0]
        arm_refs = []
        for xs, ys, ax_m, dir_uv in arm_defs:
            gx, gy = np.meshgrid(xs, ys)
            p0 = map_coordinates(cfs[cidx], [gy, gx], order=3, mode="nearest", prefilter=False).mean(axis=ax_m)
            dp0 = np.gradient(np.convolve(np.pad(p0, 7, mode="edge"), g_ker, mode="valid"), ds)
            e_n0 = w_c[0] + _gauss_peak_1d(-dp0, idx_c) * ds
            e_p0 = w_c[0] + _gauss_peak_1d(+dp0, idx_c) * ds
            arm_refs.append((gx, gy, ax_m, dir_uv, e_n0, e_p0))
        arm_obs = {i: [] for i in range(len(arm_refs) * 2)}

    for k in range(n_v):
        du, dv = float(uv[k, 0]), float(uv[k, 1])
        profs = map_coordinates(cfs[k], [sy_rad, sx_rad], order=3, mode="nearest", prefilter=False)

        # 1) Per-ray radial LSF Gaussian peaks -> sub-pixel circle fit (cx_k, cy_k, R_k)
        profs_sm = np.apply_along_axis(lambda p: np.convolve(np.pad(p, 7, mode="edge"), g_ker, mode="valid"), 1, profs)
        lsf_all = -np.gradient(profs_sm, ds, axis=1)
        px_l, py_l = [], []
        for i in range(n_rays):
            rk = r_in + s_grid[0] + _gauss_peak_1d(lsf_all[i], idxs_rad) * ds
            px_l.append(cx_loc + rk * nx_a[i])
            py_l.append(cy_loc + rk * ny_a[i])
        px = np.array(px_l)
        py = np.array(py_l)
        A = np.column_stack([2.0 * px, 2.0 * py, np.ones_like(px)])
        rhs = px * px + py * py
        coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        cx_k, cy_k = float(coef[0]), float(coef[1])
        R_k = math.sqrt(max(float(coef[2]) + cx_k * cx_k + cy_k * cy_k, 1.0))
        for _ in range(2):
            res = np.hypot(px - cx_k, py - cy_k) - R_k
            mad = float(np.median(np.abs(res)))
            inl = np.abs(res) <= max(0.25, 2.5 * 1.4826 * mad + 0.03)
            if int(inl.sum()) < 40:
                break
            coef = np.linalg.lstsq(A[inl], rhs[inl], rcond=None)[0]
            cx_k, cy_k = float(coef[0]), float(coef[1])
            R_k = math.sqrt(max(float(coef[2]) + cx_k * cx_k + cy_k * cy_k, 1.0))
        uu_c.append(du)
        vv_c.append(dv)
        cxs.append(cx_k)
        cys.append(cy_k)

        # 2) Sector-averaged radial LSF Gaussian peaks (LSF_v2)
        q_r = math.hypot(du, dv)
        if q_r >= 0.5:
            cos_al = (du * nx_a + dv * ny_a) / q_r
            for sgn in (1.0, -1.0):
                ms = (cos_al >= 0.70) if sgn > 0 else (cos_al <= -0.70)
                if int(ms.sum()) < 12:
                    continue
                prof = np.mean(profs[ms], axis=0)
                lsf = -np.gradient(np.convolve(np.pad(prof, 7, mode="edge"), g_ker, mode="valid"), ds)
                s_pk = s_grid[0] + _gauss_peak_1d(lsf, idxs_rad) * ds
                q_lsf.append(float(np.mean(du * nx_a[ms] + dv * ny_a[ms])))
                s_lsf.append(s_pk)

        # 3) Inner cross 4-arm tracking
        if compute_dual:
            for ia, (gx, gy, ax_m, dir_uv, e_n0, e_p0) in enumerate(arm_refs):
                qv = du if dir_uv == 0 else dv
                p = map_coordinates(cfs[k], [gy, gx], order=3, mode="nearest", prefilter=False).mean(axis=ax_m)
                dp = np.gradient(np.convolve(np.pad(p, 7, mode="edge"), g_ker, mode="valid"), ds)
                mn = np.abs(w_c - e_n0) <= 3.0
                mp = np.abs(w_c - e_p0) <= 3.0
                if int(mn.sum()) >= 5:
                    arm_obs[2 * ia].append((qv, w_c[0] + _gauss_peak_1d(-dp, np.nonzero(mn)[0]) * ds))
                if int(mp.sum()) >= 5:
                    arm_obs[2 * ia + 1].append((qv, w_c[0] + _gauss_peak_1d(+dp, np.nonzero(mp)[0]) * ds))

    ua, va = np.array(uu_c), np.array(vv_c)
    xa = np.array(cxs) - np.mean(cxs)
    ya = np.array(cys) - np.mean(cys)
    d_circ = float(-(np.dot(ua, xa) + np.dot(va, ya)) / max(np.dot(ua, ua) + np.dot(va, va), 1e-9))

    qa = np.array(q_lsf)
    sa = np.array(s_lsf)
    d_lsf_v2 = float(-np.dot(qa, sa) / max(np.dot(qa, qa), 1e-9))
    d_lsf_irls = d_lsf_v2
    for _ in range(4):
        res = sa + qa * d_lsf_irls
        mad = float(np.median(np.abs(res)))
        thr = max(0.015, 2.0 * 1.4826 * mad)
        w = np.where(np.abs(res) <= thr, 1.0, thr / np.maximum(np.abs(res), 1e-12))
        d_lsf_irls = float(-np.sum(w * qa * sa) / max(np.sum(w * qa * qa), 1e-9))

    d_dual = float("nan")
    if compute_dual:
        q_all = list(q_lsf)
        s_all = list(s_lsf)
        w_all = [1.0] * len(q_lsf)
        for lst in arm_obs.values():
            if len(lst) < 6:
                continue
            qs = np.array([x[0] for x in lst])
            es = np.array([x[1] for x in lst])
            es -= np.mean(es)
            for qv, ev in zip(qs, es):
                if abs(qv) >= 0.5:
                    q_all.append(qv)
                    s_all.append(ev)
                    w_all.append(0.35)
        qaa, saa, waa = map(np.array, (q_all, s_all, w_all))
        d_dual = float(-np.sum(waa * qaa * saa) / max(np.sum(waa * qaa * qaa), 1e-9))

    return {"circle_fit": d_circ, "lsf_v2": d_lsf_v2, "lsf_v2_irls": d_lsf_irls, "dual_edge": d_dual}


# =============================================================================
# 8. Per-Station Full Extraction Worker (All 87 Stations)
# =============================================================================
_UV81: np.ndarray | None = None


def _init_pool(uv81_list: list[list[float]]) -> None:
    global _UV81
    _UV81 = np.array(uv81_list, dtype=np.float64)


def process_station_all_estimators(station: dict[str, Any]) -> dict[str, Any]:
    uv81 = _UV81
    assert uv81 is not None
    d = np.load(FB_DIR / station["npz_file"])
    v_all = d["views_ff"]
    g_all = d["gain_ratio"]
    cx, cy, rin = float(d["cx_loc"]), float(d["cy_loc"]), float(d["r_in"])
    est: dict[str, float] = {}

    # 1) 45v (max_r2=13) core + all new estimators
    v45, g45, uv45, vg45, c45 = filter_views(v_all, g_all, uv81, cx, cy, rin, max_r2=13)
    vm45 = g45 >= 0.55
    b45 = core.measure_b1_disparities(v45, uv45, c45, cx, cy, rin, valid_mask=vm45)
    est["D_2d_ecc_45v"] = float(b45["D_2d_ecc"])
    est["D_lsf_peak_45v"] = float(b45["D_lsf_peak"])
    est["D_disk_cent_45v"] = float(b45["D_disk_cent"])
    est["D_esf_cent_45v_buggy"] = float(b45["D_esf_cent"])

    ecc45 = est_ecc_variants(v45, g45, uv45, c45, cx, cy, rin, vg45)
    est["D_2d_ecc_45v_u"] = ecc45["u"]
    est["D_2d_ecc_45v_v"] = ecc45["v"]
    est["D_2d_ecc_gainw_45v"] = ecc45["gainw"]
    est["D_2d_ecc_irls_45v"] = ecc45["irls"]

    # Fixed ESF v2 (clean 1-pass strictly inside [0.66*r_in, 0.88*r_in]; 2-pass kept as ablation)
    est["D_esf_cent_v2_45v"] = est_esf_cent_v2(v45, uv45, cx, cy, rin, two_pass=False, huber=False)
    est["D_esf_cent_v2_huber_45v"] = est_esf_cent_v2(v45, uv45, cx, cy, rin, two_pass=False, huber=True)
    est["D_esf_cent_v2_2pass_45v"] = est_esf_cent_v2(v45, uv45, cx, cy, rin, two_pass=True, huber=False)

    # Fourier band-pass family (45v)
    d_fftg, d_fftu, d_fftv = est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.04, f_hi=0.34, weight_mode="grad", mode="global", aniso=True)
    est["D_fft_bp_global_45v"] = d_fftg
    est["D_fft_bp_global_45v_u"] = d_fftu
    est["D_fft_bp_global_45v_v"] = d_fftv
    est["D_fft_bp_l2_45v"] = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.04, f_hi=0.34, weight_mode="l2", mode="global"))
    est["D_fft_bp_mid_45v"] = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.06, f_hi=0.26, weight_mode="grad", mode="global"))
    est["D_fft_bp_phat_45v"] = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.04, f_hi=0.32, weight_mode="phat", mode="global"))
    est["D_fft_bp_pair_45v"] = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.04, f_hi=0.34, weight_mode="grad", mode="pair"))
    est["D_fft_bp_gainw_45v"] = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin, f_lo=0.04, f_hi=0.34, weight_mode="grad", mode="global", view_weights=vg45))
    est["D_fft_unmix_45v"] = est_fft_unmix(v45, uv45, c45, cx, cy, rin, d_init=d_fftg)

    # Spatial gradient 4D GN (45v)
    dg45, dgu45, dgv45 = est_grad_4d_gn(v45, uv45, cx, cy, rin, d_init=d_fftg, huber_irls=True, n_iter=8, aniso=True)
    est["D_grad_4d_gn_45v"] = dg45
    est["D_grad_4d_gn_45v_u"] = dgu45
    est["D_grad_4d_gn_45v_v"] = dgv45
    est["D_grad_4d_gn_noIRLS_45v"] = float(est_grad_4d_gn(v45, uv45, cx, cy, rin, d_init=d_fftg, huber_irls=False, n_iter=8))

    # Explicit Crosstalk-Unmixed 4D Joint Fit (45v)
    est["D_joint_4d_int_45v"] = est_unmix_4d(v45, uv45, c45, cx, cy, rin, d_init=d_fftg, unmix_mode="none")
    est["D_unmix_4d_ctr_45v"] = est_unmix_4d(v45, uv45, c45, cx, cy, rin, d_init=d_fftg, unmix_mode="ring_ctr")
    est["D_unmix_4d_full_45v"] = est_unmix_4d(v45, uv45, c45, cx, cy, rin, d_init=d_fftg, unmix_mode="ring_ctr_nbr")

    # Geometric edge-peak estimators (45v)
    geom45 = est_circle_fit_and_lsf_v2(v45, uv45, c45, cx, cy, rin, compute_dual=True)
    est["D_circle_fit_45v"] = geom45["circle_fit"]
    est["D_lsf_peak_v2_45v"] = geom45["lsf_v2"]
    est["D_lsf_peak_v2_irls_45v"] = geom45["lsf_v2_irls"]
    est["D_dual_edge_peak_45v"] = geom45["dual_edge"]

    # 2) Pupil-radius sweep: 5 (21v), 8 (25v), 9 (29v), 10 (37v), 7x7sq (49v), 16 (49v_r16), 18 (61v), 20 (69v)
    sweep_specs = [
        ("21v", 5, False),
        ("25v", 8, False),
        ("29v", 9, False),
        ("37v", 10, False),
        ("49v_sq", 18, True),
        ("49v_r16", 16, False),
        ("61v", 18, False),
        ("69v", 20, False),
    ]
    for tag, mr2, sq7 in sweep_specs:
        vs, gs, uv, vgs, ci = filter_views(v_all, g_all, uv81, cx, cy, rin, max_r2=mr2, square_7x7=sq7)
        vms = gs >= 0.55
        bs = core.measure_b1_disparities(vs, uv, ci, cx, cy, rin, valid_mask=vms)
        est[f"D_2d_ecc_{tag}"] = float(bs["D_2d_ecc"])
        est[f"D_lsf_peak_{tag}"] = float(bs["D_lsf_peak"])
        est[f"D_esf_cent_v2_{tag}"] = est_esf_cent_v2(vs, uv, cx, cy, rin, two_pass=False)
        d_f = float(est_fft_bandpass(vs, uv, ci, cx, cy, rin, f_lo=0.04, f_hi=0.34, weight_mode="grad", mode="global"))
        est[f"D_fft_bp_global_{tag}"] = d_f

        if tag in ("29v", "49v_sq", "61v", "69v"):
            est[f"D_fft_unmix_{tag}"] = est_fft_unmix(vs, uv, ci, cx, cy, rin, d_init=d_f)
            est[f"D_grad_4d_gn_{tag}"] = float(est_grad_4d_gn(vs, uv, cx, cy, rin, d_init=d_f, huber_irls=True, n_iter=7))
            est[f"D_unmix_4d_ctr_{tag}"] = est_unmix_4d(vs, uv, ci, cx, cy, rin, d_init=d_f, unmix_mode="ring_ctr")
            if tag in ("49v_sq", "61v", "69v"):
                est[f"D_unmix_4d_full_{tag}"] = est_unmix_4d(vs, uv, ci, cx, cy, rin, d_init=d_f, unmix_mode="ring_ctr_nbr")
            if tag in ("29v", "49v_sq"):
                gm = est_circle_fit_and_lsf_v2(vs, uv, ci, cx, cy, rin, compute_dual=False)
                est[f"D_circle_fit_{tag}"] = gm["circle_fit"]
                est[f"D_lsf_peak_v2_{tag}"] = gm["lsf_v2"]

    return {"key": station["key"], "estimates": est}


def measure_single_thread_runtimes(stations: list[dict[str, Any]], uv81: np.ndarray) -> dict[str, dict[str, float]]:
    """Measure true single-threaded ms/station on 10 representative stations (5 far + 5 mid/near)."""
    sample_keys = [
        "d1202_ST01", "d1202_ST06", "d1202_ST10", "d1202_ST24", "d1202_ST30",
        "d1201_pos_007", "d1201_pos_015", "d1201_pos_020", "d1202_ST14", "d1202_ST18",
    ]
    by_key = {s["key"]: s for s in stations}
    timings: dict[str, list[float]] = {
        "D_2d_ecc_45v": [],
        "D_lsf_peak_45v": [],
        "D_esf_cent_v2_45v": [],
        "D_fft_bp_global_45v": [],
        "D_fft_unmix_45v": [],
        "D_grad_4d_gn_45v": [],
        "D_unmix_4d_ctr_45v": [],
        "D_unmix_4d_full_61v": [],
        "D_unmix_4d_full_69v": [],
        "D_circle_fit_45v": [],
        "D_lsf_peak_v2_45v": [],
        "D_dual_edge_peak_45v": [],
    }

    for k_id in sample_keys:
        s = by_key[k_id]
        d = np.load(FB_DIR / s["npz_file"])
        v_all, g_all = d["views_ff"], d["gain_ratio"]
        cx, cy, rin = float(d["cx_loc"]), float(d["cy_loc"]), float(d["r_in"])
        v45, g45, uv45, _, c45 = filter_views(v_all, g_all, uv81, cx, cy, rin, max_r2=13)
        v61, g61, uv61, _, c61 = filter_views(v_all, g_all, uv81, cx, cy, rin, max_r2=18)
        v69, g69, uv69, _, c69 = filter_views(v_all, g_all, uv81, cx, cy, rin, max_r2=20)

        # ECC alone (isolate from measure_b1_disparities)
        h, w = v45.shape[1:]
        yy, xx = np.mgrid[0:h, 0:w]
        m_u8 = (np.hypot(xx - cx, yy - cy) <= 1.38 * rin).astype(np.uint8) * 255
        t0 = time.perf_counter()
        for idx in range(len(uv45)):
            if idx != c45:
                core._ecc_shift_2d(v45[c45], v45[idx], m_u8)
        timings["D_2d_ecc_45v"].append((time.perf_counter() - t0) * 1e3)

        # LSF peak alone
        t0 = time.perf_counter()
        core.measure_b1_disparities(v45, uv45, c45, cx, cy, rin, valid_mask=(g45 >= 0.55))
        t_all_core = (time.perf_counter() - t0) * 1e3
        timings["D_lsf_peak_45v"].append(max(2.0, t_all_core - timings["D_2d_ecc_45v"][-1]))

        t0 = time.perf_counter()
        est_esf_cent_v2(v45, uv45, cx, cy, rin, two_pass=False)
        timings["D_esf_cent_v2_45v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        di = float(est_fft_bandpass(v45, uv45, c45, cx, cy, rin))
        timings["D_fft_bp_global_45v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        est_fft_unmix(v45, uv45, c45, cx, cy, rin, d_init=di)
        timings["D_fft_unmix_45v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        est_grad_4d_gn(v45, uv45, cx, cy, rin, d_init=di)
        timings["D_grad_4d_gn_45v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        est_unmix_4d(v45, uv45, c45, cx, cy, rin, d_init=di, unmix_mode="ring_ctr")
        timings["D_unmix_4d_ctr_45v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        d61 = float(est_fft_bandpass(v61, uv61, c61, cx, cy, rin))
        est_unmix_4d(v61, uv61, c61, cx, cy, rin, d_init=d61, unmix_mode="ring_ctr_nbr")
        timings["D_unmix_4d_full_61v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        d69 = float(est_fft_bandpass(v69, uv69, c69, cx, cy, rin))
        est_unmix_4d(v69, uv69, c69, cx, cy, rin, d_init=d69, unmix_mode="ring_ctr_nbr")
        timings["D_unmix_4d_full_69v"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        est_circle_fit_and_lsf_v2(v45, uv45, c45, cx, cy, rin, compute_dual=False)
        t_c = (time.perf_counter() - t0) * 1e3
        timings["D_circle_fit_45v"].append(t_c)
        timings["D_lsf_peak_v2_45v"].append(t_c)

        t0 = time.perf_counter()
        est_circle_fit_and_lsf_v2(v45, uv45, c45, cx, cy, rin, compute_dual=True)
        timings["D_dual_edge_peak_45v"].append((time.perf_counter() - t0) * 1e3)

    return {
        nm: {
            "far5_mean_ms": round(float(np.mean(vs[:5])), 1),
            "all10_mean_ms": round(float(np.mean(vs)), 1),
            "all10_median_ms": round(float(np.median(vs)), 1),
        }
        for nm, vs in timings.items()
    }


# =============================================================================
# 9. Strict Out-of-Sample Evaluation Suite (M1-M5)
# =============================================================================
def apply_ku(d: np.ndarray | float, cx: np.ndarray | float, cal: dict[str, Any]) -> Any:
    du = np.asarray(cx, dtype=np.float64) - float(cal.get("u0_px", 512.0))
    return np.asarray(d, dtype=np.float64) - (
        float(cal.get("k_u_per_px", 0.0)) * du + float(cal.get("k_u2_per_px2", 0.0)) * du * du
    )


def err_stats(e: np.ndarray) -> dict[str, Any]:
    ef = np.asarray(e, dtype=np.float64)
    ef = ef[np.isfinite(ef)]
    if len(ef) == 0:
        return {"n": 0, "rmse": None, "mae": None, "bias": None, "p95": None, "max": None, "pct_le_1m": None}
    ae = np.abs(ef)
    return {
        "n": int(len(ef)),
        "rmse": round(float(np.sqrt(np.mean(ef * ef))), 4),
        "mae": round(float(np.mean(ae)), 4),
        "bias": round(float(np.mean(ef)), 4),
        "p95": round(float(np.percentile(ae, 95)), 4),
        "max": round(float(np.max(ae)), 4),
        "pct_le_1m": round(100.0 * float(np.mean(ae <= 1.0)), 1),
    }


def fit_lin_dc(zs: np.ndarray, dc: np.ndarray) -> tuple[float, float]:
    des = np.column_stack([1.0 / zs, np.ones_like(zs)])
    c = np.linalg.lstsq(des, dc, rcond=None)[0]
    return float(c[0]), float(c[1])


def pred_lin(dc: np.ndarray, A: float, C: float) -> np.ndarray:
    den = dc - C
    out = np.full_like(dc, np.nan, dtype=np.float64)
    m = np.abs(den) > 1e-6
    z = np.empty_like(dc, dtype=np.float64)
    z[m] = A / den[m]
    ok = m & np.isfinite(z) & (z > 1.0) & (z < 500.0)
    out[ok] = z[ok]
    return out


def fit_quad_invz(zs: np.ndarray, dc: np.ndarray) -> tuple[float, float, float]:
    p = np.polyfit(dc, 1.0 / zs, 2)
    return float(p[0]), float(p[1]), float(p[2])


def pred_quad(dc: np.ndarray, p2: float, p1: float, p0: float) -> np.ndarray:
    iv = p2 * dc * dc + p1 * dc + p0
    out = np.full_like(dc, np.nan, dtype=np.float64)
    m = np.isfinite(iv) & (iv > 1e-4)
    z = np.empty_like(dc, dtype=np.float64)
    z[m] = 1.0 / iv[m]
    ok = m & (z > 1.0) & (z < 500.0)
    out[ok] = z[ok]
    return out


def solve_poly_depth(poly_desc: np.ndarray, d_target: float, z_hint: float) -> float:
    c = np.array(poly_desc, dtype=np.float64)
    c[-1] -= float(d_target)
    roots = np.roots(c)
    real_iz = [float(r.real) for r in roots if abs(r.imag) < 1e-7 and 0.002 < r.real < 0.08]
    if not real_iz:
        return float("nan")
    best_iz = min(real_iz, key=lambda iz: abs(1.0 / iz - z_hint))
    return float(1.0 / best_iz)


def evaluate_single_estimator(
    est_name: str,
    raw_by_key: dict[str, dict[str, float]],
    stations: list[dict[str, Any]],
    cal: dict[str, Any],
    compute_m5_lodo: bool = True,
) -> dict[str, Any]:
    """Compute M1, M2, M3, M4, M5, Pedestrian & Early-Cooling diagnostics for one estimator."""
    # Partition stations cleanly
    s1_cal = [s for s in stations if s["day"] == "1201" and s["subset"] == "calib"]
    s1_ret = [s for s in stations if s["day"] == "1201" and s["subset"] == "eval_return"]
    s1_all = s1_cal + s1_ret  # N=53

    s2_clean = [s for s in stations if s["day"] == "1202" and (not s["pedestrian"]) and s["subset"] != "early_cooling"]  # N=27
    s2_w1 = [s for s in s2_clean if s["subset"].startswith("w1_")]  # N=17
    s2_w2 = [s for s in s2_clean if s["subset"].startswith("w2_")]  # N=10
    s2_ped = [s for s in stations if s["day"] == "1202" and s["pedestrian"]]  # ST07, ST21, ST29
    s2_early = [s for s in stations if s["subset"] == "early_cooling"]

    def get_zd(lst: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zs = np.array([float(s["z_apd2_m"]) for s in lst], dtype=np.float64)
        cxs = np.array([float(s["cx"]) for s in lst], dtype=np.float64)
        dr = np.array([float(raw_by_key[s["key"]][est_name]) for s in lst], dtype=np.float64)
        return zs, apply_ku(dr, cxs, cal), dr

    z1_c, dc1_c, _ = get_zd(s1_cal)
    z1_r, dc1_r, _ = get_zd(s1_ret)
    z1_a, dc1_a, _ = get_zd(s1_all)

    z2, dc2, _ = get_zd(s2_clean)
    z2_w1, dc2_w1, _ = get_zd(s2_w1)
    z2_w2, dc2_w2, _ = get_zd(s2_w2)
    t2 = np.array(
        [(datetime.fromisoformat(s["timestamp"]) - datetime.fromisoformat("2026-12-02 23:33:38")).total_seconds() / 60.0 for s in s2_clean],
        dtype=np.float64,
    )

    # Check finite validity
    if not (np.all(np.isfinite(dc1_a)) and np.all(np.isfinite(dc2))):
        return {"valid": False}

    # --- M1: 12/01 calib (28) -> eval_return (25) ---
    A1c, C1c = fit_lin_dc(z1_c, dc1_c)
    p2_1c, p1_1c, p0_1c = fit_quad_invz(z1_c, dc1_c)
    m1_lin = err_stats(pred_lin(dc1_r, A1c, C1c) - z1_r)
    m1_quad = err_stats(pred_quad(dc1_r, p2_1c, p1_1c, p0_1c) - z1_r)

    # --- M2: 12/01 (53) -> 12/02 (27 raw & 26 ST01-anchored) ---
    A1a, C1a = fit_lin_dc(z1_a, dc1_a)
    p2_1a, p1_1a, p0_1a = fit_quad_invz(z1_a, dc1_a)
    q2_1a, _, _ = np.polyfit(1.0 / z1_a, dc1_a, 2)

    e_m2_raw_lin = pred_lin(dc2, A1a, C1a) - z2
    e_m2_raw_quad = pred_quad(dc2, p2_1a, p1_1a, p0_1a) - z2

    st01_idx = [s["station_id"] for s in s2_clean].index("ST01")
    z_anc, dc_anc = z2[st01_idx], dc2[st01_idx]
    shift_lin = dc_anc - (A1a / z_anc + C1a)
    disc = p1_1a * p1_1a - 4.0 * p2_1a * (p0_1a - 1.0 / z_anc)
    if disc >= 0.0 and abs(p2_1a) > 1e-12:
        d_exp_q = (-p1_1a + math.sqrt(disc)) / (2.0 * p2_1a)
    else:
        d_exp_q = dc_anc
    shift_q = dc_anc - d_exp_q
    m_no01 = np.arange(len(s2_clean)) != st01_idx
    m_far = z2 >= 84.0
    m_far_no01 = m_no01 & m_far

    e_m2_anc_lin = pred_lin(dc2[m_no01] - shift_lin, A1a, C1a) - z2[m_no01]
    e_m2_anc_quad = pred_quad(dc2[m_no01] - shift_q, p2_1a, p1_1a, p0_1a) - z2[m_no01]
    e_m2_anc_far_lin = pred_lin(dc2[m_far_no01] - shift_lin, A1a, C1a) - z2[m_far_no01]
    e_m2_anc_far_quad = pred_quad(dc2[m_far_no01] - shift_q, p2_1a, p1_1a, p0_1a) - z2[m_far_no01]

    # --- M3: 12/02 W1 (17) -> W2 (10) ---
    Aw1, Cw1 = fit_lin_dc(z2_w1, dc2_w1)
    p2_w1, p1_w1, p0_w1 = fit_quad_invz(z2_w1, dc2_w1)
    m3_lin = err_stats(pred_lin(dc2_w2, Aw1, Cw1) - z2_w2)
    m3_quad = err_stats(pred_quad(dc2_w2, p2_w1, p1_w1, p0_w1) - z2_w2)

    # --- M4: 12/02 Grouped-LODO (+-0.5m) Raw & Detrended (Linear & Quad) ---
    n2 = len(s2_clean)
    e4_raw_l = np.full(n2, np.nan)
    e4_raw_q = np.full(n2, np.nan)
    e4_det_l = np.full(n2, np.nan)
    e4_det_q = np.full(n2, np.nan)
    for i in range(n2):
        mtr = np.abs(z2 - z2[i]) > 0.5
        zt, dt, tt = z2[mtr], dc2[mtr], t2[mtr]
        izt = 1.0 / zt
        Ai, Ci = fit_lin_dc(zt, dt)
        p2i, p1i, p0i = fit_quad_invz(zt, dt)
        e4_raw_l[i] = float(pred_lin(np.array([dc2[i]]), Ai, Ci)[0]) - z2[i]
        e4_raw_q[i] = float(pred_quad(np.array([dc2[i]]), p2i, p1i, p0i)[0]) - z2[i]

        Xl = np.column_stack([izt, np.ones_like(izt), tt])
        bl = np.linalg.lstsq(Xl, dt, rcond=None)[0]
        e4_det_l[i] = float(pred_lin(np.array([dc2[i] - bl[2] * t2[i]]), bl[0], bl[1])[0]) - z2[i]

        Xq = np.column_stack([izt * izt, izt, np.ones_like(izt), tt])
        bq = np.linalg.lstsq(Xq, dt, rcond=None)[0]
        e4_det_q[i] = solve_poly_depth(bq[:-1], dc2[i] - bq[-1] * t2[i], z2[i]) - z2[i]

    # Full-set 12/02 slope, curvature q2, and drift rate beta_t
    iz2 = 1.0 / z2
    X2_qt = np.column_stack([iz2 * iz2, iz2, np.ones_like(iz2), t2])
    b2_qt = np.linalg.lstsq(X2_qt, dc2, rcond=None)[0]
    X2_lt = np.column_stack([iz2, np.ones_like(iz2), t2])
    b2_lt = np.linalg.lstsq(X2_lt, dc2, rcond=None)[0]

    # --- M5: Combined Two-Day Grouped-LODO (N=80: 53 + 27) ---
    m5_res: dict[str, Any] = {}
    if compute_m5_lodo:
        zc = np.concatenate([z1_a, z2])
        dcc = np.concatenate([dc1_a, dc2])
        dayc = np.concatenate([np.zeros(len(z1_a)), np.ones(len(z2))])
        nc = len(zc)
        e5_uni_l = np.full(nc, np.nan)
        e5_uni_q = np.full(nc, np.nan)
        e5_aln_l = np.full(nc, np.nan)
        e5_aln_q = np.full(nc, np.nan)
        for i in range(nc):
            mtr = np.abs(zc - zc[i]) > 0.5
            zt, dt, dyt = zc[mtr], dcc[mtr], dayc[mtr]
            izt = 1.0 / zt
            Ai, Ci = fit_lin_dc(zt, dt)
            p2i, p1i, p0i = fit_quad_invz(zt, dt)
            e5_uni_l[i] = float(pred_lin(np.array([dcc[i]]), Ai, Ci)[0]) - zc[i]
            e5_uni_q[i] = float(pred_quad(np.array([dcc[i]]), p2i, p1i, p0i)[0]) - zc[i]

            Xl = np.column_stack([izt, np.ones_like(izt), dyt * izt, dyt])
            bl = np.linalg.lstsq(Xl, dt, rcond=None)[0]
            e5_aln_l[i] = float(pred_lin(np.array([dcc[i]]), bl[0] + dayc[i] * bl[2], bl[1] + dayc[i] * bl[3])[0]) - zc[i]

            r_q = least_squares(
                lambda p: p[0] * (dt - dyt * (p[3] + p[4] * dt)) ** 2 + p[1] * (dt - dyt * (p[3] + p[4] * dt)) + p[2] - izt,
                [p2_1a, p1_1a, p0_1a, 0.0, 0.0],
                max_nfev=80,
            )
            pq = r_q.x
            daq = dcc[i] - dayc[i] * (pq[3] + pq[4] * dcc[i])
            e5_aln_q[i] = float(pred_quad(np.array([daq]), pq[0], pq[1], pq[2])[0]) - zc[i]

        m5_res = {
            "unified_raw_lin_all": err_stats(e5_uni_l),
            "unified_raw_quad_all": err_stats(e5_uni_q),
            "day_aligned_lin_all": err_stats(e5_aln_l),
            "day_aligned_quad_all": err_stats(e5_aln_q),
            "day_aligned_quad_day2far": err_stats(e5_aln_q[(dayc == 1) & (zc >= 84.0)]),
        }

    # --- Salvaged Pedestrian Twins (ST07/08, ST21/22, ST29/30) + Detrended Model Error ---
    by_sid = {s["station_id"]: s for s in stations if s["day"] == "1202"}
    ped_res = {}
    A_det = float(b2_lt[0])
    for pid, cid in [("ST07", "ST08"), ("ST21", "ST22"), ("ST29", "ST30")]:
        sp, sc = by_sid[pid], by_sid[cid]
        dp = float(apply_ku(raw_by_key[sp["key"]][est_name], sp["cx"], cal))
        dc_t = float(apply_ku(raw_by_key[sc["key"]][est_name], sc["cx"], cal))
        zp = float(sp["z_apd2_m"])
        tp = (datetime.fromisoformat(sp["timestamp"]) - datetime.fromisoformat("2026-12-02 23:33:38")).total_seconds() / 60.0
        # Predict from full clean 12/02 detrended linear & quad
        z_pred_l = float(pred_lin(np.array([dp - b2_lt[2] * tp]), b2_lt[0], b2_lt[1])[0])
        z_pred_q = solve_poly_depth(b2_qt[:-1], dp - b2_qt[-1] * tp, zp)
        ped_res[pid] = {
            "twin": cid,
            "z_m": zp,
            "dD_vs_twin_mpx": round((dp - dc_t) * 1e3, 2),
            "dZ_vs_twin_m": round(-(zp * zp / A_det) * (dp - dc_t), 3),
            "err_det_lin_m": round(z_pred_l - zp, 3),
            "err_det_quad_m": round(z_pred_q - zp, 3),
        }

    # --- Early Cooling Offset vs 12/01 Linear/Quad ---
    early_res = {}
    for se in s2_early:
        de = float(apply_ku(raw_by_key[se["key"]][est_name], se["cx"], cal))
        ze = float(se["z_apd2_m"])
        d_exp = A1a / ze + C1a
        early_res[se["station_id"]] = round((de - d_exp) * 1e3, 2)

    return {
        "valid": True,
        "params": {
            "A_1201": round(A1a, 3),
            "C_1201": round(C1a, 5),
            "q2_1201": round(float(q2_1a), 2),
            "A_1202_det": round(float(b2_lt[0]), 3),
            "q2_1202_det": round(float(b2_qt[0]), 2),
            "beta_t_mpx_min": round(float(b2_qt[3] * 1e3), 3),
        },
        "M1_1201_return_25": {"linear": m1_lin, "quad": m1_quad},
        "M2_cross_day": {
            "raw_all27_lin": err_stats(e_m2_raw_lin),
            "raw_all27_quad": err_stats(e_m2_raw_quad),
            "raw_far20_lin": err_stats(e_m2_raw_lin[m_far]),
            "raw_far20_quad": err_stats(e_m2_raw_quad[m_far]),
            "st01_anc_all26_lin": err_stats(e_m2_anc_lin),
            "st01_anc_all26_quad": err_stats(e_m2_anc_quad),
            "st01_anc_far19_lin": err_stats(e_m2_anc_far_lin),
            "st01_anc_far19_quad": err_stats(e_m2_anc_far_quad),
            "st01_shift_lin_mpx": round(float(shift_lin * 1e3), 2),
        },
        "M3_w1_to_w2_10": {"linear": m3_lin, "quad": m3_quad},
        "M4_1202_lodo": {
            "raw_all27_lin": err_stats(e4_raw_l),
            "raw_all27_quad": err_stats(e4_raw_q),
            "raw_far20_lin": err_stats(e4_raw_l[m_far]),
            "raw_far20_quad": err_stats(e4_raw_q[m_far]),
            "det_all27_lin": err_stats(e4_det_l),
            "det_all27_quad": err_stats(e4_det_q),
            "det_far20_lin": err_stats(e4_det_l[m_far]),
            "det_far20_quad": err_stats(e4_det_q[m_far]),
        },
        "M5_combined_80": m5_res,
        "pedestrian_salvage": ped_res,
        "early_cooling_dD_mpx": early_res,
    }


def evaluate_fusion_and_aniso(
    raw_by_key: dict[str, dict[str, float]],
    stations: list[dict[str, Any]],
    cal: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate strictly out-of-sample precision-weighted multi-estimator fusions & (D_u, D_v) weighting."""
    # Test clean fixed-weight and 12/01-normalized fusions added to raw_by_key virtually
    s1_all = [s for s in stations if s["day"] == "1201"]
    s2_clean = [s for s in stations if s["day"] == "1202" and (not s["pedestrian"]) and s["subset"] != "early_cooling"]
    z1 = np.array([float(s["z_apd2_m"]) for s in s1_all])
    cx1 = np.array([float(s["cx"]) for s in s1_all])

    # Normalize estimator B into estimator A's scale on 12/01 ONLY (zero 12/02 peeking!)
    def make_fusion_key(name: str, est_a: str, est_b: str, w_a: float) -> None:
        da1 = apply_ku(np.array([raw_by_key[s["key"]][est_a] for s in s1_all]), cx1, cal)
        db1 = apply_ku(np.array([raw_by_key[s["key"]][est_b] for s in s1_all]), cx1, cal)
        Aa, Ca = fit_lin_dc(z1, da1)
        Ab, Cb = fit_lin_dc(z1, db1)
        # Affine map from B -> A scale trained ONLY on 12/01: A_a/Z + C_a ~= s*(A_b/Z + C_b) + o
        sc = Aa / Ab
        off = Ca - sc * Cb
        for s in stations:
            k = s["key"]
            va = raw_by_key[k][est_a]
            vb_mapped = sc * raw_by_key[k][est_b] + off
            raw_by_key[k][name] = float(w_a * va + (1.0 - w_a) * vb_mapped)

    fusions = [
        ("FUSION_lsf_fft_50_50", "D_lsf_peak_45v", "D_fft_bp_global_45v", 0.50),
        ("FUSION_lsfv2_fftunmix_50_50", "D_lsf_peak_v2_45v", "D_fft_unmix_45v", 0.50),
        ("FUSION_lsf_grad4d_50_50", "D_lsf_peak_45v", "D_grad_4d_gn_45v", 0.50),
        ("FUSION_lsf_ecc_50_50", "D_lsf_peak_45v", "D_2d_ecc_45v", 0.50),
        ("FUSION_fft_unmix4d_50_50", "D_fft_bp_global_45v", "D_unmix_4d_ctr_45v", 0.50),
    ]
    out = {}
    for fn, ea, eb, wa in fusions:
        make_fusion_key(fn, ea, eb, wa)
        out[fn] = evaluate_single_estimator(fn, raw_by_key, stations, cal, compute_m5_lodo=True)

    # Also test (D_u, D_v) optimal weighting for ECC, FFT, Grad4D
    for prefix in ("D_2d_ecc_45v", "D_fft_bp_global_45v", "D_grad_4d_gn_45v"):
        for w_u, tag in [(1.0, "u_only"), (0.0, "v_only"), (0.65, "w65u35v")]:
            fn = f"{prefix}_{tag}"
            make_fusion_key(fn, f"{prefix}_u", f"{prefix}_v", w_u)
            out[fn] = evaluate_single_estimator(fn, raw_by_key, stations, cal, compute_m5_lodo=False)

    return out


# =============================================================================
# 10. Synthetic Blur & Crosstalk Ground-Truth Stress Test
# =============================================================================
def run_synthetic_stress_test() -> dict[str, Any]:
    """Verify curvature q2 and linear RMS under exact linear ground truth D = 39/Z - 0.78."""
    uv81 = np.array([[du, dv] for dv in range(-4, 5) for du in range(-4, 5)], dtype=np.float64)
    uv45 = uv81[np.round(uv81[:, 0] ** 2 + uv81[:, 1] ** 2).astype(int) <= 13]
    c45 = int(np.where((uv45[:, 0] == 0) & (uv45[:, 1] == 0))[0][0])

    zs = np.array([29.5, 35.0, 45.0, 55.0, 75.0, 95.0, 115.9])
    d_true = 39.0 / zs - 0.78
    est_names = [
        "D_2d_ecc", "D_lsf_peak", "D_esf_v2", "D_fft_bp_global",
        "D_fft_unmix", "D_grad_4d_gn", "D_unmix_4d_ctr", "D_circle_fit", "D_dual_edge",
    ]
    res_all: dict[str, Any] = {}

    for sigma in (0.6, 1.2, 1.8, 2.4):
        for alpha in (0.0, 0.10):
            cond = f"sigma{sigma:.1f}_alpha{int(alpha*100)}"
            vals: dict[str, list[float]] = {n: [] for n in est_names}
            for zt, dt in zip(zs, d_true):
                rin = 2097.0 / zt
                sz = int(math.ceil(1.65 * rin)) + 16
                h = w = 2 * sz + 1
                cx = cy = float(sz)
                os_f = 4
                yy_o, xx_o = np.mgrid[0 : h * os_f, 0 : w * os_f].astype(np.float64) / os_f - 0.375

                def render(dx_s: float, dy_s: float) -> np.ndarray:
                    xr = xx_o - (cx + dx_s)
                    yr = yy_o - (cy + dy_s)
                    in_c = np.hypot(xr, yr) <= rin
                    in_cr = ((np.abs(xr) <= 0.15 * rin) & (np.abs(yr) <= 0.53 * rin)) | (
                        (np.abs(yr) <= 0.15 * rin) & (np.abs(xr) <= 0.53 * rin)
                    )
                    im = np.where(in_c & (~in_cr), 0.57, 0.045)
                    return cv2.GaussianBlur(cv2.resize(im.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), (0, 0), sigma)

                v0 = render(0.0, 0.0)
                vs = np.empty((len(uv45), h, w), dtype=np.float32)
                for k, (du, dv) in enumerate(uv45):
                    al = alpha * (du * du + dv * dv) / 13.0
                    vs[k] = (1.0 - al) * render(-du * dt, -dv * dt) + al * v0

                b_r = core.measure_b1_disparities(vs, uv45, c45, cx, cy, rin)
                vals["D_2d_ecc"].append(float(b_r["D_2d_ecc"]))
                vals["D_lsf_peak"].append(float(b_r["D_lsf_peak"]))
                vals["D_esf_v2"].append(est_esf_cent_v2(vs, uv45, cx, cy, rin))
                df = float(est_fft_bandpass(vs, uv45, c45, cx, cy, rin))
                vals["D_fft_bp_global"].append(df)
                vals["D_fft_unmix"].append(est_fft_unmix(vs, uv45, c45, cx, cy, rin, d_init=df))
                vals["D_grad_4d_gn"].append(float(est_grad_4d_gn(vs, uv45, cx, cy, rin, d_init=df)))
                vals["D_unmix_4d_ctr"].append(est_unmix_4d(vs, uv45, c45, cx, cy, rin, d_init=df, unmix_mode="ring_ctr"))
                gm = est_circle_fit_and_lsf_v2(vs, uv45, c45, cx, cy, rin, compute_dual=True)
                vals["D_circle_fit"].append(gm["circle_fit"])
                vals["D_dual_edge"].append(gm["dual_edge"])

            iz = 1.0 / zs
            cond_out = {}
            for nm, arr in vals.items():
                va = np.array(arr, dtype=np.float64)
                A_s, C_s = np.polyfit(iz, va, 1)
                q2, _, _ = np.polyfit(iz, va, 2)
                lin_rms = float(np.std(va - (A_s * iz + C_s)) * 1e3)
                cond_out[nm] = {
                    "A": round(float(A_s), 3),
                    "C": round(float(C_s), 5),
                    "q2": round(float(q2), 2),
                    "lin_rms_mpx": round(lin_rms, 2),
                }
            res_all[cond] = cond_out
    return res_all


# =============================================================================
# 11. Leaderboard Figure Generation
# =============================================================================
def generate_leaderboard_figure(summary: dict[str, Any]) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    res = summary["estimators"]
    fusions = summary["fusions_and_aniso"]
    merged = {**res, **fusions}
    runtimes = summary["runtimes_ms"]

    # Curated showcase estimators for clean 4-panel figure
    showcase = [
        ("D_2d_ecc_29v", "Baseline ECC 29v", "#7f8c8d", "quad"),
        ("D_2d_ecc_45v", "Baseline ECC 45v", "#34495e", "quad"),
        ("D_disk_cent_45v", "Baseline DiskCent 45v", "#95a5a6", "quad"),
        ("D_lsf_peak_45v", "Baseline LSF Peak 45v", "#2980b9", "lin"),
        ("D_esf_cent_v2_45v", "Fixed ESF v2 45v", "#1abc9c", "lin"),
        ("D_circle_fit_45v", "Circle Fit 45v", "#16a085", "lin"),
        ("D_lsf_peak_v2_45v", "LSF Peak v2 45v", "#3498db", "lin"),
        ("D_dual_edge_peak_45v", "Dual-Edge Peak 45v", "#9b59b6", "lin"),
        ("D_fft_bp_global_45v", "FFT BandPass 45v", "#e67e22", "quad"),
        ("D_fft_unmix_61v", "FFT Unmix 61v", "#d35400", "lin"),
        ("D_grad_4d_gn_45v", "Grad 4D GN 45v", "#e74c3c", "quad"),
        ("D_unmix_4d_ctr_45v", "Unmix 4D Ctr 45v", "#c0392b", "lin"),
        ("D_unmix_4d_full_69v", "Unmix 4D Full 69v", "#8e44ad", "lin"),
        ("FUSION_lsfv2_fftunmix_50_50", "Fusion LSFv2+FFTunmix", "#27ae60", "lin"),
    ]
    showcase = [s for s in showcase if s[0] in merged and merged[s[0]].get("valid")]

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.8), dpi=150)

    # Panel A: Grouped Bar Leaderboard across M1, M2 (ST01 Far19), M4 (Far20 Raw & Detrended)
    ax = axes[0, 0]
    labels = [s[1] for s in showcase]
    y = np.arange(len(showcase))
    h_b = 0.19
    m1_v = [merged[k]["M1_1201_return_25"]["linear" if mt == "lin" else "quad"]["rmse"] for k, _, _, mt in showcase]
    m2_v = [merged[k]["M2_cross_day"]["st01_anc_far19_lin" if mt == "lin" else "st01_anc_far19_quad"]["rmse"] for k, _, _, mt in showcase]
    m4r_v = [merged[k]["M4_1202_lodo"]["raw_far20_lin" if mt == "lin" else "raw_far20_quad"]["rmse"] for k, _, _, mt in showcase]
    m4d_v = [merged[k]["M4_1202_lodo"]["det_far20_lin" if mt == "lin" else "det_far20_quad"]["rmse"] for k, _, _, mt in showcase]

    ax.barh(y - 1.5 * h_b, m1_v, height=h_b, color="#95a5a6", label="M1: 12/01 Return 3f (N=25)")
    ax.barh(y - 0.5 * h_b, m2_v, height=h_b, color="#e67e22", label="M2: 12/01->12/02 ST01-Anc Far19")
    ax.barh(y + 0.5 * h_b, m4r_v, height=h_b, color="#3498db", label="M4 Raw: 12/02 Far20 LODO")
    ax.barh(y + 1.5 * h_b, m4d_v, height=h_b, color="#27ae60", label="M4 Detrended: 12/02 Far20 LODO")
    ax.axvline(1.0, color="#c0392b", ls="--", lw=1.1, alpha=0.7)
    ax.axvline(0.5, color="#27ae60", ls=":", lw=1.1, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Sample Ranging RMSE (m)")
    ax.set_title("(a) Strict Out-of-Sample Ranging Leaderboard Across M1, M2 & M4 (Best Model per Family)")
    ax.set_xlim(0, max(2.2, max(m1_v + m2_v + m4r_v) * 1.12))
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Panel B: Linearity vs Curvature (Linear A/Z+C vs quad_invz on M4 Detrended Far20)
    ax = axes[0, 1]
    lin_m4 = [merged[k]["M4_1202_lodo"]["det_far20_lin"]["rmse"] for k, _, _, _ in showcase]
    quad_m4 = [merged[k]["M4_1202_lodo"]["det_far20_quad"]["rmse"] for k, _, _, _ in showcase]
    x_pos = np.arange(len(showcase))
    ax.bar(x_pos - 0.18, lin_m4, width=0.35, color="#2980b9", label="2-param Linear A/Z + C")
    ax.bar(x_pos + 0.18, quad_m4, width=0.35, color="#e74c3c", label="3-param quad_invz")
    ax.axhline(0.60, color="#27ae60", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(0.35, color="#e67e22", ls=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s[1] for s in showcase], rotation=35, ha="right", fontsize=8.2)
    ax.set_ylabel("M4 Drift-Detrended Far20 LODO RMSE (m)")
    ax.set_title("(b) Intrinsic Linearity Check: 2-Param Linear (A/Z+C) vs 3-Param quad_invz")
    ax.set_ylim(0, max(1.3, max(lin_m4 + quad_m4) * 1.15))
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Pupil-Radius & View-Count Sweep (21v -> 69v) on Far20 LODO Detrended
    ax = axes[1, 0]
    sweep_tags = [("21v", 21), ("25v", 25), ("29v", 29), ("37v", 37), ("45v", 45), ("49v_sq", 49), ("61v", 61), ("69v", 69)]
    curves = [
        ("D_2d_ecc", "ECC (quad)", "#34495e", "o-", "quad"),
        ("D_lsf_peak", "LSF Peak (lin)", "#2980b9", "s-", "lin"),
        ("D_esf_cent_v2", "Fixed ESF v2 (lin)", "#1abc9c", "^-", "lin"),
        ("D_fft_bp_global", "FFT BandPass (quad)", "#e67e22", "D-", "quad"),
    ]
    for pref, lbl, col, sty, mt in curves:
        ys_r = [res[f"{pref}_{tg}"]["M4_1202_lodo"][f"det_far20_{mt}"]["rmse"] for tg, _ in sweep_tags if f"{pref}_{tg}" in res]
        xs_c = [n for tg, n in sweep_tags if f"{pref}_{tg}" in res]
        ax.plot(xs_c, ys_r, sty, color=col, lw=2.0, ms=6.0, label=lbl)

    for pref, lbl, col, sty in [
        ("D_fft_unmix", "FFT Unmix (lin)", "#d35400", "*--"),
        ("D_unmix_4d_ctr", "Unmix 4D Ctr (lin)", "#c0392b", "P--"),
        ("D_unmix_4d_full", "Unmix 4D Full (lin)", "#8e44ad", "X--"),
    ]:
        xs_u, ys_u = [], []
        for tg, n_v in sweep_tags:
            key = f"{pref}_{tg}"
            if key in res and res[key].get("valid"):
                xs_u.append(n_v)
                ys_u.append(res[key]["M4_1202_lodo"]["det_far20_lin"]["rmse"])
        if xs_u:
            ax.plot(xs_u, ys_u, sty, color=col, lw=2.0, ms=7.5, label=lbl)

    ax.axvline(49, color="#7f8c8d", ls=":", lw=1.3)
    ax.text(50.0, 1.38, "|u|,|v|=4 boundary\n(neighbor ML spillover)", fontsize=8.2, color="#444", va="top")
    ax.set_xlabel("Number of Views in Pupil Aperture (21v -> 69v)")
    ax.set_ylabel("M4 Detrended Far20 LODO RMSE (m)")
    ax.set_title("(c) Pupil-Radius Sweep & Neighbor-Crosstalk Unmixing (21-69 Views)")
    ax.set_xticks([21, 25, 29, 37, 45, 49, 61, 69])
    ax.set_ylim(0.22, 1.55)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.93)

    # Panel D: Accuracy vs Runtime Pareto (Far20 M4 Detrended Best vs M1 3f RMSE vs Far5 Runtime ms)
    ax = axes[1, 1]
    rt_keys = [
        ("D_esf_cent_v2_45v", "Fixed ESF v2 45v", "#1abc9c", (8, 4)),
        ("D_lsf_peak_45v", "LSF Peak 45v", "#2980b9", (-32, 16)),
        ("D_2d_ecc_45v", "ECC 45v", "#34495e", (10, -2)),
        ("D_fft_bp_global_45v", "FFT BP 45v", "#e67e22", (8, -6)),
        ("D_fft_unmix_45v", "FFT Unmix 45v", "#d35400", (-56, -24)),
        ("D_grad_4d_gn_45v", "Grad 4D GN 45v", "#e74c3c", (-88, 16)),
        ("D_unmix_4d_ctr_45v", "Unmix 4D Ctr 45v", "#c0392b", (10, -4)),
        ("D_circle_fit_45v", "Circle Fit 45v", "#16a085", (-88, -22)),
        ("D_lsf_peak_v2_45v", "LSF v2 45v", "#3498db", (10, 6)),
        ("D_dual_edge_peak_45v", "Dual-Edge 45v", "#9b59b6", (-52, -24)),
        ("D_unmix_4d_full_61v", "Unmix 4D Full 61v", "#8e44ad", (8, 12)),
        ("D_unmix_4d_full_69v", "Unmix 4D Full 69v", "#6c3483", (-74, -22)),
    ]
    for rk, rlbl, rcol, (dx_pt, dy_pt) in rt_keys:
        if rk not in merged or rk not in runtimes:
            continue
        ms_far = runtimes[rk]["far5_mean_ms"]
        best_m4 = min(
            merged[rk]["M4_1202_lodo"]["det_far20_lin"]["rmse"],
            merged[rk]["M4_1202_lodo"]["det_far20_quad"]["rmse"],
        )
        best_m1 = min(
            merged[rk]["M1_1201_return_25"]["linear"]["rmse"],
            merged[rk]["M1_1201_return_25"]["quad"]["rmse"],
        )
        sz = max(60, 230 - 65 * (best_m1 - 1.2))
        ax.scatter(ms_far, best_m4, s=sz, color=rcol, edgecolors="k", linewidths=0.8, zorder=4)
        ax.annotate(
            f"{rlbl} (M1:{best_m1:.2f}m)",
            (ms_far, best_m4),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.8,
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.6) if abs(dx_pt) > 15 or abs(dy_pt) > 12 else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(3, 1200)
    ax.set_ylim(0.25, 0.98)
    ax.set_xlabel("Single-Threaded Far-Target Runtime (ms / station, log scale)")
    ax.set_ylabel("Best M4 Detrended Far20 LODO RMSE (m)")
    ax.set_title("(d) Speed vs Accuracy Pareto (Marker Size Inversely Scaled by M1 3f RMSE)")
    ax.grid(True, which="both", alpha=0.28)

    fig.tight_layout()
    out_png = OUT_DIR / "new_estimators_leaderboard.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved leaderboard figure -> {out_png}")


# =============================================================================
# 12. Main Driver
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Reuse cached raw_87_cache.json")
    parser.add_argument("--refresh-esf", action="store_true", help="Refresh ESF v2 1-pass sweep & 69v runtime in cache")
    args = parser.parse_args()

    t_start = time.time()
    man = json.loads((FB_DIR / "manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((ROOT / "calib_9x9_b1_frozen.json").read_text(encoding="utf-8"))
    stations = man["stations"]
    uv81 = np.array(man["uv_81"], dtype=np.float64)

    if args.refresh_esf and CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        raw_by_key = cache["raw_by_key"]
        runtimes = cache["runtimes_ms"]
        syn_res = cache["synthetic_stress"]
        sweep_specs = [
            ("21v", 5, False), ("25v", 8, False), ("29v", 9, False), ("37v", 10, False),
            ("45v", 13, False), ("49v_sq", 18, True), ("49v_r16", 16, False), ("61v", 18, False), ("69v", 20, False),
        ]
        for s in stations:
            d = np.load(FB_DIR / s["npz_file"])
            cx, cy, rin = float(d["cx_loc"]), float(d["cy_loc"]), float(d["r_in"])
            k = s["key"]
            if "D_esf_cent_v2_2pass_45v" not in raw_by_key[k] and "D_esf_cent_v2_45v" in raw_by_key[k]:
                raw_by_key[k]["D_esf_cent_v2_2pass_45v"] = raw_by_key[k]["D_esf_cent_v2_45v"]
            for tg, mr2, sq7 in sweep_specs:
                vs, _, uv, _, _ = filter_views(d["views_ff"], d["gain_ratio"], uv81, cx, cy, rin, max_r2=mr2, square_7x7=sq7)
                raw_by_key[k][f"D_esf_cent_v2_{tg}"] = est_esf_cent_v2(vs, uv, cx, cy, rin, two_pass=False)
                if tg == "45v":
                    raw_by_key[k]["D_esf_cent_v2_huber_45v"] = est_esf_cent_v2(vs, uv, cx, cy, rin, two_pass=False, huber=True)
                    raw_by_key[k].pop("D_esf_cent_v2_fix_45v", None)
        # Add D_unmix_4d_full_69v & clean ESF v2 1-pass runtime
        sample_keys = [
            "d1202_ST01", "d1202_ST06", "d1202_ST10", "d1202_ST24", "d1202_ST30",
            "d1201_pos_007", "d1201_pos_015", "d1201_pos_020", "d1202_ST14", "d1202_ST18",
        ]
        by_key = {st["key"]: st for st in stations}
        t_esf, t_69 = [], []
        for sk in sample_keys:
            d = np.load(FB_DIR / by_key[sk]["npz_file"])
            cx, cy, rin = float(d["cx_loc"]), float(d["cy_loc"]), float(d["r_in"])
            v45, _, uv45, _, _ = filter_views(d["views_ff"], d["gain_ratio"], uv81, cx, cy, rin, max_r2=13)
            v69, _, uv69, _, c69 = filter_views(d["views_ff"], d["gain_ratio"], uv81, cx, cy, rin, max_r2=20)
            t0 = time.perf_counter()
            est_esf_cent_v2(v45, uv45, cx, cy, rin, two_pass=False)
            t_esf.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            d69 = float(est_fft_bandpass(v69, uv69, c69, cx, cy, rin))
            est_unmix_4d(v69, uv69, c69, cx, cy, rin, d_init=d69, unmix_mode="ring_ctr_nbr")
            t_69.append((time.perf_counter() - t0) * 1e3)
        runtimes["D_esf_cent_v2_45v"] = {"far5_mean_ms": round(float(np.mean(t_esf[:5])), 1), "all10_mean_ms": round(float(np.mean(t_esf)), 1), "all10_median_ms": round(float(np.median(t_esf)), 1)}
        runtimes["D_unmix_4d_full_69v"] = {"far5_mean_ms": round(float(np.mean(t_69[:5])), 1), "all10_mean_ms": round(float(np.mean(t_69)), 1), "all10_median_ms": round(float(np.median(t_69)), 1)}
        CACHE_PATH.write_text(json.dumps({"raw_by_key": raw_by_key, "runtimes_ms": runtimes, "synthetic_stress": syn_res}, indent=2), encoding="utf-8")
    elif args.eval_only and CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        raw_by_key = cache["raw_by_key"]
        runtimes = cache["runtimes_ms"]
        syn_res = cache["synthetic_stress"]
        print(f"Loaded cached 87-station estimates from {CACHE_PATH.name}")
    else:
        print(f"Running all estimators across {len(stations)} stations with 6 workers...", flush=True)
        raw_by_key = {}
        with ProcessPoolExecutor(max_workers=6, initializer=_init_pool, initargs=(man["uv_81"],)) as ex:
            futs = {ex.submit(process_station_all_estimators, s): s["key"] for s in stations}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                raw_by_key[r["key"]] = r["estimates"]
                done += 1
                if done % 15 == 0 or done == len(stations):
                    print(f"  [{done:02d}/{len(stations)}] done ({time.time() - t_start:.1f}s)", flush=True)

        print("Measuring single-threaded per-station wall-clock runtimes (10 stations)...", flush=True)
        runtimes = measure_single_thread_runtimes(stations, uv81)

        print("Running synthetic ground-truth blur/crosstalk stress test...", flush=True)
        syn_res = run_synthetic_stress_test()

        CACHE_PATH.write_text(
            json.dumps({"raw_by_key": raw_by_key, "runtimes_ms": runtimes, "synthetic_stress": syn_res}, indent=2),
            encoding="utf-8",
        )
        print(f"Cached raw estimates -> {CACHE_PATH}")

    # Evaluate every estimator in raw_by_key on M1-M5
    est_keys = sorted(next(iter(raw_by_key.values())).keys())
    # Skip _u / _v / _21v etc. from heavy M5 LODO only? No, 80-pt LODO takes ~4ms per estimator so we can compute M5 for ALL main + sweep estimators!
    print(f"Evaluating M1-M5 across {len(est_keys)} estimator variants...", flush=True)
    eval_results: dict[str, Any] = {}
    for ek in est_keys:
        do_m5 = not (ek.endswith("_u") or ek.endswith("_v"))
        eval_results[ek] = evaluate_single_estimator(ek, raw_by_key, stations, cal, compute_m5_lodo=do_m5)

    # Evaluate precision-weighted fusions & anisotropic (D_u, D_v)
    fusions_res = evaluate_fusion_and_aniso(raw_by_key, stations, cal)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "n_total": len(stations),
            "n_1201_calib": sum(1 for s in stations if s["day"] == "1201" and s["subset"] == "calib"),
            "n_1201_return": sum(1 for s in stations if s["day"] == "1201" and s["subset"] == "eval_return"),
            "n_1202_clean": sum(1 for s in stations if s["day"] == "1202" and (not s["pedestrian"]) and s["subset"] != "early_cooling"),
            "n_1202_pedestrian": sum(1 for s in stations if s["pedestrian"]),
            "n_1202_early_cooling": sum(1 for s in stations if s["subset"] == "early_cooling"),
            "note_pos001": "12/01 pos_001 had role='fov_center' and was excluded in full_9x9_benchmark extraction (53+27=80 combined clean).",
        },
        "runtimes_ms": runtimes,
        "synthetic_stress": syn_res,
        "estimators": eval_results,
        "fusions_and_aniso": fusions_res,
    }

    out_json = OUT_DIR / "new_estimators_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary JSON -> {out_json}")

    generate_leaderboard_figure(summary)

    # Print crisp leaderboard to stdout
    print("\n=== LEADERBOARD SUMMARY (M1..M5 RMSE in meters) ===")
    hdr = f"{'Estimator':28s} | {'M1(L/Q)':13s} | {'M2_ST01(L/Q)':13s} | {'M3_W2(L/Q)':13s} | {'M4_Raw20(L/Q)':13s} | {'M4_Det20(L/Q)':13s} | {'M5_80(Uni/Aln)':14s} | {'ms(F10)'}"
    print(hdr)
    print("-" * len(hdr))
    merged = {**eval_results, **fusions_res}
    main_order = [
        "D_2d_ecc_29v", "D_2d_ecc_45v", "D_2d_ecc_gainw_45v", "D_2d_ecc_irls_45v",
        "D_lsf_peak_45v", "D_disk_cent_45v", "D_esf_cent_45v_buggy",
        "D_esf_cent_v2_45v", "D_esf_cent_v2_huber_45v", "D_esf_cent_v2_2pass_45v",
        "D_fft_bp_global_45v", "D_fft_bp_l2_45v", "D_fft_bp_mid_45v", "D_fft_bp_phat_45v", "D_fft_bp_pair_45v", "D_fft_bp_gainw_45v",
        "D_fft_unmix_45v", "D_fft_unmix_49v_sq", "D_fft_unmix_61v", "D_fft_unmix_69v",
        "D_grad_4d_gn_45v", "D_grad_4d_gn_noIRLS_45v", "D_grad_4d_gn_29v", "D_grad_4d_gn_49v_sq",
        "D_joint_4d_int_45v", "D_unmix_4d_ctr_45v", "D_unmix_4d_ctr_49v_sq", "D_unmix_4d_ctr_61v", "D_unmix_4d_ctr_69v",
        "D_unmix_4d_full_45v", "D_unmix_4d_full_61v", "D_unmix_4d_full_69v",
        "D_circle_fit_45v", "D_lsf_peak_v2_45v", "D_lsf_peak_v2_irls_45v", "D_dual_edge_peak_45v",
        "FUSION_lsf_fft_50_50", "FUSION_lsfv2_fftunmix_50_50", "FUSION_lsf_grad4d_50_50", "FUSION_fft_unmix4d_50_50",
    ]
    for nm in main_order:
        r = merged.get(nm)
        if not r or not r.get("valid"):
            continue
        m1s = f"{r['M1_1201_return_25']['linear']['rmse']:.2f}/{r['M1_1201_return_25']['quad']['rmse']:.2f}"
        m2s = f"{r['M2_cross_day']['st01_anc_far19_lin']['rmse']:.2f}/{r['M2_cross_day']['st01_anc_far19_quad']['rmse']:.2f}"
        m3s = f"{r['M3_w1_to_w2_10']['linear']['rmse']:.2f}/{r['M3_w1_to_w2_10']['quad']['rmse']:.2f}"
        m4rs = f"{r['M4_1202_lodo']['raw_far20_lin']['rmse']:.2f}/{r['M4_1202_lodo']['raw_far20_quad']['rmse']:.2f}"
        m4ds = f"{r['M4_1202_lodo']['det_far20_lin']['rmse']:.2f}/{r['M4_1202_lodo']['det_far20_quad']['rmse']:.2f}"
        m5 = r.get("M5_combined_80", {})
        if m5:
            u_b = min(m5["unified_raw_lin_all"]["rmse"], m5["unified_raw_quad_all"]["rmse"])
            a_b = min(m5["day_aligned_lin_all"]["rmse"], m5["day_aligned_quad_all"]["rmse"])
            m5s = f"{u_b:.2f}/{a_b:.2f}"
        else:
            m5s = "-"
        rt = f"{runtimes[nm]['far5_mean_ms']:.0f}" if nm in runtimes else "-"
        print(f"{nm:28s} | {m1s:13s} | {m2s:13s} | {m3s:13s} | {m4rs:13s} | {m4ds:13s} | {m5s:14s} | {rt}")

    print(f"\nTotal benchmark time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
