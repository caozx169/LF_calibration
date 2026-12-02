"""Calibrate 200 mm 4D optical forward models STRICTLY on the 2026-11-27 30.60 m focus scan.

Zero 100 m data is loaded or referenced anywhere in this script.

Explicitly separates camera+MLA+lens 4D optical PSF from the physical circular target's radial
reflectance profile:
    T_target(s; r_in) = H(-s) + h_border * 1_{[-w_border, 0]}(s),   w_border = alpha_border * r_in
where the bright white inner border between the retroreflective inner disc and the outer black ring
is modeled via exact linear superposition:
    ESF_target(s; D, r_in) = E_step(s; D) + h_border * [E_step(s; D) - E_step(s + w_border; D)].

Models built & frozen from the 31 retained unique focus steps of `esf_cache_scan30m_200mm.npz`:
  1. Model P (Parametric 4D Ray-Optics, Common-Random-Numbers Monte Carlo, pure step E_step stored
     on s_lib in [-12, +14] px so w_border = alpha_border * r_in scales geometrically to any range):
     - P_chrome:      t_gap = 0, rim = 0, c_sa = 0 (chrome-masked ablation control)
     - P0_gap:        unchromed t_gap = 1.0, fit (g_um, N_img, blur_px, sigma_edge_px)
     - P1_gap_sa:     adds radial primary spherical aberration c_sa * (||rho||^2 - 0.5)
     - P2_gap_rim_sa: adds weak-power lenslet rim (rim_width_um, rim_power_frac) + free t_gap + c_sa
     - P1_step_only:  ablation without target border (h_border = 0) to isolate border modeling effect
  2. Model E (Semi-Parametric Empirical 30.60 m 13x13 ESF Library, unscaled 30.60 m ESF):
     - E_phys: indexed by physically linearized first-moment defocus D_phys(f) from smoothed D_2d_cent_r1_4(f)
     - E_linf: indexed strictly linearly by motor focus step D_linf(f) = k_ref * (f0 - f)

Usage:
    C:\\Users\\Admin\\.conda\\envs\\soap\\python.exe scripts/tools/calibrate_13x13_forward_model.py ^
        --cache-dir runs/20261127_forward_model_100m/esf_cache ^
        --out-dir runs/20261127_forward_model_100m
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, minimize
from scipy.special import erf

P_UM = 41.6
A_R_UM = 19.8
F_DESIGN_UM = 116.48
N_ANG = 13.0114
PIX_UM = P_UM / N_ANG

THETAS = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
NX_OUT = np.cos(THETAS)
NY_OUT = np.sin(THETAS)
ANG_MOD = np.abs(((THETAS * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
CLEAN_RING = ANG_MOD >= 14.0

VIEW_ANGLES_POS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
for _dv in range(-6, 7):
    for _du in range(-6, 7):
        _ru = math.hypot(_du, _dv)
        if _ru < 1e-9:
            _sel = CLEAN_RING
        else:
            _proj = _du * NX_OUT + _dv * NY_OUT
            _sel = CLEAN_RING & ((_proj / _ru) >= 0.70)
        VIEW_ANGLES_POS[(_dv, _du)] = (NX_OUT[_sel].astype(np.float64), NY_OUT[_sel].astype(np.float64))

FIT_VIEWS = [
    (0, 0),
    (0, 1), (1, 1),
    (0, 2), (1, 2),
    (0, 3), (2, 2),
    (0, 4), (3, 3),
    (0, 5), (3, 4),
    (0, 6), (4, 4), (3, 5),
]

S_LIB_STEP = 0.10
S_LIB = np.round(np.arange(-12.0, 14.0 + 1e-9, S_LIB_STEP), 4)  # 261 pts


def _bspline2(t: np.ndarray) -> np.ndarray:
    t = np.abs(t)
    return np.where(t <= 0.5, 0.75 - t * t, np.where(t <= 1.5, 0.5 * (1.5 - t) ** 2, 0.0))


@dataclass
class OpticalParams:
    g_um: float = 135.0
    N_img: float = 2.95
    t_gap: float = 1.0
    rim_width_um: float = 0.0
    rim_power_frac: float = 1.0
    blur_px: float = 1.0
    sigma_edge_px: float = 0.40
    c_sa: float = 0.0


class CommonRandomRays:
    def __init__(self, n_rays: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.n_rays = n_rays
        self.x_um = rng.uniform(-1.5 * P_UM, 1.5 * P_UM, size=(n_rays, 2)).astype(np.float64)
        self.c_um = np.round(self.x_um / P_UM) * P_UM
        self.dx_c = self.x_um - self.c_um
        self.rad_c = np.hypot(self.dx_c[:, 0], self.dx_c[:, 1])
        self.b_view = -self.x_um / P_UM
        self.in_center_cell = (np.abs(self.c_um[:, 0]) < 1e-3) & (np.abs(self.c_um[:, 1]) < 1e-3)

        u_r = rng.uniform(0.0, 1.0, size=n_rays)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_rays)
        r = np.sqrt(u_r)
        self.rho_r2 = u_r
        self.rho = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        self.z_blur = rng.standard_normal(size=(n_rays, 2))


def trace_rays(crn: CommonRandomRays, pr: OpticalParams) -> dict:
    th = 1.0 / (2.0 * pr.N_img)
    in_lens = crn.rad_c <= A_R_UM
    power = np.zeros(crn.n_rays, dtype=np.float64)
    if pr.rim_width_um > 1e-4:
        r_inner = max(0.0, A_R_UM - pr.rim_width_um)
        in_core_zone = crn.rad_c <= r_inner
        in_rim = in_lens & (~in_core_zone)
        power[in_core_zone] = 1.0
        frac = (crn.rad_c[in_rim] - r_inner) / max(pr.rim_width_um, 1e-6)
        power[in_rim] = 1.0 - (1.0 - pr.rim_power_frac) * frac
    else:
        power[in_lens] = 1.0

    w = np.where(in_lens, 1.0, float(pr.t_gap))
    theta = -th * crn.rho
    s_um = crn.c_um + crn.dx_c * (1.0 - power[:, None] * (pr.g_um / F_DESIGN_UM)) + pr.g_um * theta
    if pr.blur_px > 0.0:
        s_um = s_um + (pr.blur_px * PIX_UM) * crn.z_blur
    s_px = s_um / PIX_UM

    keep = (np.abs(s_px[:, 0]) < 8.5) & (np.abs(s_px[:, 1]) < 8.5) & (w > 0.0)
    s_k = s_px[keep]
    b_k = crn.b_view[keep]
    rho_k = crn.rho[keep]
    r2_k = crn.rho_r2[keep]
    w_k = w[keep]
    is_core = in_lens[keep] & crn.in_center_cell[keep]

    r_img_px = pr.g_um / (2.0 * pr.N_img * PIX_UM)
    p_raw = -r_img_px * rho_k

    k_u1 = _bspline2(s_k[:, 0] - 1.0) * _bspline2(s_k[:, 1]) * w_k
    m_core = is_core & (k_u1 > 0.0)
    core_p1 = float(np.sum(k_u1[m_core] * p_raw[m_core, 0]) / np.sum(k_u1[m_core])) if np.any(m_core) else 1.0
    p_norm_scale = 1.0 / max(abs(core_p1), 1e-6)
    p_k = p_raw * p_norm_scale

    return {
        "s_px": s_k, "b_view": b_k, "p_view": p_k, "rho_r2": r2_k, "w": w_k,
        "r_img_px": r_img_px, "p_norm_scale": p_norm_scale,
    }


def _gaussian_kernel(sigma_px: float, step: float) -> np.ndarray:
    sig = max(float(sigma_px), 0.05)
    rad = int(math.ceil(4.5 * sig / step))
    t = np.arange(-rad, rad + 1, dtype=np.float64) * step
    k = np.exp(-0.5 * (t / sig) ** 2)
    return k / np.sum(k)


def render_step_esf(
    traced: dict,
    views: list[tuple[int, int]],
    D_vals: np.ndarray,
    s_out: np.ndarray,
    sigma_edge_px: float,
    c_sa: float,
    include_full_ap: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute pure-step optical ESF E_pos(view_idx, D_idx, s_idx) on s_out (step 0.10 px)."""
    step = float(round(s_out[1] - s_out[0], 6))
    s_ext = np.round(np.arange(-18.0, 18.0 + 1e-9, step), 5)
    edges = np.concatenate([s_ext - 0.5 * step, [s_ext[-1] + 0.5 * step]])
    i0 = int(round((float(s_out[0]) - float(s_ext[0])) / step))
    sl = slice(i0, i0 + len(s_out))
    gk = _gaussian_kernel(sigma_edge_px, step)

    s_px = traced["s_px"]
    b_v = traced["b_view"]
    p_v = traced["p_view"]
    r2_v = traced["rho_r2"]
    w_v = traced["w"]

    n_v, n_d = len(views), len(D_vals)
    out = np.empty((n_v, n_d, len(s_out)), dtype=np.float64)

    for vi, (dv, du) in enumerate(views):
        kv = _bspline2(s_px[:, 0] - du) * _bspline2(s_px[:, 1] - dv) * w_v
        sel = kv > 0.0
        if not np.any(sel):
            out[vi] = 0.5
            continue
        wv, bv, pv, r2s = kv[sel], b_v[sel], p_v[sel], r2_v[sel]
        cx_a, cy_a = VIEW_ANGLES_POS[(dv, du)]
        idx_a = np.arange(len(wv)) % len(cx_a)
        nx, ny = cx_a[idx_a], cy_a[idx_a]

        b_proj = bv[:, 0] * nx + bv[:, 1] * ny
        p_proj = pv[:, 0] * nx + pv[:, 1] * ny
        base_proj = b_proj - c_sa * (r2s - 0.5) * p_proj

        for di, D in enumerate(D_vals):
            x_proj = base_proj - float(D) * p_proj
            hist, _ = np.histogram(x_proj, bins=edges, weights=wv)
            h_sum = float(np.sum(hist))
            if h_sum <= 1e-12:
                out[vi, di] = 0.5
                continue
            lsf = np.convolve(hist / h_sum, gk, mode="same")
            lsf /= max(float(np.sum(lsf)), 1e-12)
            cdf = np.cumsum(lsf)
            out[vi, di] = (1.0 - (cdf - 0.5 * lsf))[sl]

    fa_out = None
    if include_full_ap:
        w_su = np.zeros_like(w_v)
        w_sv = np.zeros_like(w_v)
        for d in range(-6, 7):
            w_su += _bspline2(s_px[:, 0] - d)
            w_sv += _bspline2(s_px[:, 1] - d)
        w_fa = w_v * w_su * w_sv
        sel = w_fa > 0.0
        wf, bf, pf, r2f = w_fa[sel], b_v[sel], p_v[sel], r2_v[sel]
        cx_a, cy_a = VIEW_ANGLES_POS[(0, 0)]
        idx_a = np.arange(len(wf)) % len(cx_a)
        nx, ny = cx_a[idx_a], cy_a[idx_a]
        b_proj = bf[:, 0] * nx + bf[:, 1] * ny
        p_proj = pf[:, 0] * nx + pf[:, 1] * ny
        base_proj = b_proj - c_sa * (r2f - 0.5) * p_proj
        fa_out = np.empty((n_d, len(s_out)), dtype=np.float64)
        for di, D in enumerate(D_vals):
            x_proj = base_proj - float(D) * p_proj
            hist, _ = np.histogram(x_proj, bins=edges, weights=wf)
            lsf = np.convolve(hist / max(float(np.sum(hist)), 1e-12), gk, mode="same")
            lsf /= max(float(np.sum(lsf)), 1e-12)
            cdf = np.cumsum(lsf)
            fa_out[di] = (1.0 - (cdf - 0.5 * lsf))[sl]

    return out, fa_out


def apply_target_border(
    E_step: np.ndarray,
    s_lib: np.ndarray,
    s_eval: np.ndarray,
    w_border_px: float,
    h_border: float,
) -> np.ndarray:
    """Evaluate E_step(s) + h_border * [E_step(s) - E_step(s + w_border)] on s_eval."""
    step = float(round(s_lib[1] - s_lib[0], 6))
    s0 = float(s_lib[0])
    n_lib = len(s_lib)

    def _sample(s_q: np.ndarray) -> np.ndarray:
        u = np.clip((s_q - s0) / step, 0.0, float(n_lib - 1) - 1e-9)
        j = np.floor(u).astype(np.int32)
        t = u - j
        return (1.0 - t) * E_step[..., j] + t * E_step[..., j + 1]

    e0 = _sample(s_eval)
    if abs(h_border) <= 1e-8 or w_border_px <= 1e-4:
        return e0
    e_sh = _sample(s_eval + w_border_px)
    return e0 + h_border * (e0 - e_sh)


def make_neg_step_esf(E_pos: np.ndarray, s_lib: np.ndarray) -> np.ndarray:
    """Compute pure-step optical E_neg(s) = 1 - E_pos(-s) on asymmetric s_lib in [-12, +14]."""
    step = float(round(s_lib[1] - s_lib[0], 6))
    s0 = float(s_lib[0])
    n_lib = len(s_lib)
    u = np.clip((-s_lib - s0) / step, 0.0, float(n_lib - 1) - 1e-9)
    j = np.floor(u).astype(np.int32)
    t = u - j
    e_neg_s = (1.0 - t) * E_pos[..., j] + t * E_pos[..., j + 1]
    return 1.0 - e_neg_s


def normalize_30m_esf(esf: np.ndarray, s_grid: np.ndarray) -> np.ndarray:
    lo_b = s_grid <= -7.8
    hi_b = s_grid >= 7.8
    v_hi = np.median(esf[..., lo_b], axis=-1, keepdims=True)
    v_lo = np.median(esf[..., hi_b], axis=-1, keepdims=True)
    span = np.maximum(v_hi - v_lo, 1e-6)
    return (esf - v_lo) / span


def varproj_loss(pred: np.ndarray, obs: np.ndarray) -> tuple[float, float]:
    pm = pred - np.mean(pred, axis=-1, keepdims=True)
    om = obs - np.mean(obs, axis=-1, keepdims=True)
    num = np.sum(pm * om, axis=-1, keepdims=True)
    den = np.sum(pm * pm, axis=-1, keepdims=True) + 1e-12
    a = np.maximum(num / den, 0.0)
    b = np.mean(obs, axis=-1, keepdims=True) - a * np.mean(pred, axis=-1, keepdims=True)
    res = obs - (a * pred + b)
    rmse = float(np.sqrt(np.mean(res * res)))
    ss_res = float(np.sum(res * res))
    ss_tot = max(float(np.sum(om * om)), 1e-12)
    return rmse, 1.0 - ss_res / ss_tot


def fit_target_border_30m_center(ep_u31: np.ndarray, f_u31: np.ndarray, rin_30_med: float, s_grid: np.ndarray) -> dict:
    """Calibrate target bright white border (alpha_border, h_border) strictly on 30.60 m sharpest center view."""
    j_sharp = int(np.argmin(np.abs(f_u31 - 32570.0)))
    obs = ep_u31[j_sharp, 6, 6]
    sm = np.abs(s_grid) <= 7.5
    s_m = s_grid[sm]
    o_m = obs[sm]

    def mod(p):
        s0, sig, wb, hb, a, b = p
        sq2 = math.sqrt(2.0) * sig
        step = 0.5 * (1.0 - erf((s_m - s0) / sq2))
        box = 0.5 * (erf((s_m - s0 + wb) / sq2) - erf((s_m - s0) / sq2))
        return a * (step + hb * box) + b

    sol = least_squares(
        lambda p: mod(p) - o_m,
        [0.0, 0.40, 2.7, 0.22, 1.0, 0.0],
        bounds=([-1.0, 0.1, 0.3, 0.0, 0.5, -0.2], [1.0, 2.0, 6.0, 1.0, 1.5, 0.2]),
    )
    s0, sig, wb, hb, a, b = [float(v) for v in sol.x]
    rmse_b = float(np.sqrt(np.mean((mod(sol.x) - o_m) ** 2)))
    sol0 = least_squares(lambda p: mod([p[0], p[1], 1.0, 0.0, p[2], p[3]]) - o_m, [0.0, 0.45, 1.0, 0.0])
    rmse_0 = float(np.sqrt(np.mean((mod([sol0.x[0], sol0.x[1], 1.0, 0.0, sol0.x[2], sol0.x[3]]) - o_m) ** 2)))
    alpha_b = wb / rin_30_med
    return {
        "focus_step_used": int(f_u31[j_sharp]),
        "r_in_30m_px": round(rin_30_med, 3),
        "w_border_30m_px": round(wb, 4),
        "alpha_border_w_over_rin": round(alpha_b, 6),
        "w_border_phys_cm_est": round(alpha_b * 36.5, 3),
        "h_border_30m": round(hb, 5),
        "sigma_center_px": round(sig, 4),
        "rmse_pure_step": round(rmse_0, 5),
        "rmse_with_border": round(rmse_b, 5),
    }


def fit_parametric_model(
    name: str,
    mode: str,
    crn_opt: CommonRandomRays,
    obs_pos_fit: np.ndarray,
    obs_neg_fit: np.ndarray,
    obs_fa_fit: np.ndarray,
    f_vals: np.ndarray,
    s_grid: np.ndarray,
    s_mask: np.ndarray,
    w_border_30m: float,
    h_border_init: float,
) -> dict:
    """Optimize parametric 4D ray-optics model + 30.60 m border height strictly on 31 30.60 m stations."""
    t0 = time.time()
    f_ref_center = 32605.0
    s_eval = s_grid[s_mask]
    obs_p_m = obs_pos_fit[:, :, s_mask]
    obs_n_m = obs_neg_fit[:, :, s_mask]
    obs_fa_m = obs_fa_fit[:, s_mask]
    use_border = (mode != "gap_sa_step_only")

    if mode == "chrome":
        x0 = np.array([135.0, 2.95, 1.00, 0.40, 2.55, f_ref_center, 0.0, h_border_init])
        bounds = [(95.0, 175.0), (2.2, 4.2), (0.15, 2.4), (0.12, 1.4), (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6)]
    elif mode == "gap":
        x0 = np.array([135.0, 2.95, 1.00, 0.40, 2.55, f_ref_center, 0.0, h_border_init])
        bounds = [(95.0, 175.0), (2.2, 4.2), (0.15, 2.4), (0.12, 1.4), (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6)]
    elif mode in ("gap_sa", "gap_sa_step_only"):
        x0 = np.array([135.0, 2.95, 1.00, 0.40, -0.05, 2.55, f_ref_center, 0.0, h_border_init if use_border else 0.0])
        bounds = [
            (95.0, 175.0), (2.2, 4.2), (0.15, 2.4), (0.12, 1.4), (-0.45, 0.45),
            (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6) if use_border else (0.0, 0.0),
        ]
    elif mode == "gap_rim_sa":
        x0 = np.array([135.0, 2.95, 1.00, 2.5, 0.45, 0.90, 0.38, -0.05, 2.55, f_ref_center, 0.0, h_border_init])
        bounds = [
            (95.0, 175.0), (2.2, 4.2), (0.0, 1.5), (0.0, 7.0), (0.0, 1.0),
            (0.15, 2.4), (0.12, 1.4), (-0.45, 0.45), (1.5, 4.0), (32480.0, 32720.0), (-0.25, 0.25), (0.0, 0.6),
        ]
    else:
        raise ValueError(mode)

    def unpack(x: np.ndarray) -> tuple[OpticalParams, float, float, float, float]:
        if mode == "chrome":
            pr = OpticalParams(g_um=x[0], N_img=x[1], t_gap=0.0, rim_width_um=0.0, rim_power_frac=1.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=0.0)
            return pr, x[4] * 1e-3, x[5], x[6], x[7]
        if mode == "gap":
            pr = OpticalParams(g_um=x[0], N_img=x[1], t_gap=1.0, rim_width_um=0.0, rim_power_frac=1.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=0.0)
            return pr, x[4] * 1e-3, x[5], x[6], x[7]
        if mode in ("gap_sa", "gap_sa_step_only"):
            pr = OpticalParams(g_um=x[0], N_img=x[1], t_gap=1.0, rim_width_um=0.0, rim_power_frac=1.0, blur_px=x[2], sigma_edge_px=x[3], c_sa=x[4])
            return pr, x[5] * 1e-3, x[6], x[7], (x[8] if use_border else 0.0)
        pr = OpticalParams(g_um=x[0], N_img=x[1], t_gap=x[2], rim_width_um=x[3], rim_power_frac=x[4], blur_px=x[5], sigma_edge_px=x[6], c_sa=x[7])
        return pr, x[8] * 1e-3, x[9], x[10], x[11]

    def objective(x: np.ndarray) -> float:
        for val, (lo, hi) in zip(x, bounds):
            if val < lo - 1e-12 or val > hi + 1e-12:
                return 10.0 + sum(max(0.0, lo - v, v - hi) ** 2 for v, (lo, hi) in zip(x, bounds))
        pr, k_f, f0, k_f2, hb = unpack(x)
        df = f0 - f_vals
        D_vals = k_f * df + k_f2 * ((df / 400.0) ** 2)
        tr = trace_rays(crn_opt, pr)
        E_pos_lib, E_fa_lib = render_step_esf(tr, FIT_VIEWS, D_vals, S_LIB, pr.sigma_edge_px, pr.c_sa, include_full_ap=True)
        E_neg_lib = make_neg_step_esf(E_pos_lib, S_LIB)
        pred_p = apply_target_border(E_pos_lib, S_LIB, s_eval, w_border_30m, hb)
        pred_n = apply_target_border(E_neg_lib, S_LIB, s_eval, w_border_30m, hb)
        pred_fa = apply_target_border(E_fa_lib, S_LIB, s_eval, w_border_30m, hb)
        rmse_p, _ = varproj_loss(pred_p, obs_p_m)
        rmse_n, _ = varproj_loss(pred_n, obs_n_m)
        rmse_fa, _ = varproj_loss(pred_fa, obs_fa_m)
        return 0.45 * rmse_p + 0.45 * rmse_n + 0.10 * rmse_fa

    best_x = x0.copy()
    best_val = objective(x0)
    for g_try in (116.5, 132.0, 148.0, 162.0):
        for n_try in (2.6, 3.0, 3.4):
            xt = x0.copy()
            xt[0], xt[1] = g_try, n_try
            v = objective(xt)
            if v < best_val:
                best_val = v
                best_x = xt.copy()

    res1 = minimize(objective, best_x, method="Powell", bounds=bounds, options={"maxiter": 60, "ftol": 2e-5, "xtol": 5e-4})
    res2 = minimize(objective, res1.x, method="Nelder-Mead", options={"maxiter": 250, "xatol": 5e-4, "fatol": 1e-5})
    xf = res2.x if res2.fun < res1.fun else res1.x
    xf = np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(xf, bounds)], dtype=np.float64)
    pr_f, k_f, f0, k_f2, hb_f = unpack(xf)
    df = f0 - f_vals
    D_vals = k_f * df + k_f2 * ((df / 400.0) ** 2)

    print(
        f"  [{name:15s}] loss={min(res1.fun, res2.fun):.5f}  g={pr_f.g_um:.2f}um  N={pr_f.N_img:.3f}  "
        f"t_gap={pr_f.t_gap:.3f}  rim=({pr_f.rim_width_um:.2f}um,p={pr_f.rim_power_frac:.3f})  "
        f"blur={pr_f.blur_px:.3f}  sig_e={pr_f.sigma_edge_px:.3f}  c_sa={pr_f.c_sa:+.4f}  hb={hb_f:.3f}  "
        f"kf={k_f*1e3:.4f}e-3  f0={f0:.1f}  kf2={k_f2:+.4f}  ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "name": name,
        "mode": mode,
        "params": asdict(pr_f),
        "h_border_fit_30m": round(float(hb_f), 5),
        "motor_map_30m": {
            "k_f_per_step": round(float(k_f), 7),
            "f0_step": round(float(f0), 3),
            "k_f2_quad400": round(float(k_f2), 6),
        },
        "D_opt_31": D_vals.tolist(),
        "fit_loss_subset": round(float(min(res1.fun, res2.fun)), 6),
        "elapsed_s": round(time.time() - t0, 2),
    }


def eval_full_13x13_fit(
    traced_hi: dict,
    pr: OpticalParams,
    D_vals: np.ndarray,
    obs_pos_norm: np.ndarray,
    obs_neg_norm: np.ndarray,
    obs_fa_norm: np.ndarray,
    s_grid: np.ndarray,
    s_mask: np.ndarray,
    w_border_30m: float,
    h_border: float,
) -> dict:
    all_views = [(dv, du) for dv in range(-6, 7) for du in range(-6, 7) if math.hypot(du, dv) <= 6.05]
    E_p, E_fa = render_step_esf(traced_hi, all_views, D_vals, S_LIB, pr.sigma_edge_px, pr.c_sa, include_full_ap=True)
    E_n = make_neg_step_esf(E_p, S_LIB)

    s_eval = s_grid[s_mask]
    pred_p = apply_target_border(E_p, S_LIB, s_eval, w_border_30m, h_border)
    pred_n = apply_target_border(E_n, S_LIB, s_eval, w_border_30m, h_border)
    pred_fa = apply_target_border(E_fa, S_LIB, s_eval, w_border_30m, h_border)

    obs_p = np.stack([obs_pos_norm[:, dv + 6, du + 6, :][:, s_mask] for (dv, du) in all_views], axis=0)
    obs_n = np.stack([obs_neg_norm[:, dv + 6, du + 6, :][:, s_mask] for (dv, du) in all_views], axis=0)

    r_arr = np.array([math.hypot(du, dv) for (dv, du) in all_views])
    m_r5 = r_arr <= 5.05
    m_r6 = (r_arr > 5.05) & (r_arr <= 6.05)

    rmse_all_p, r2_all_p = varproj_loss(pred_p, obs_p)
    rmse_all_n, r2_all_n = varproj_loss(pred_n, obs_n)
    rmse_r5_p, r2_r5_p = varproj_loss(pred_p[m_r5], obs_p[m_r5])
    rmse_r5_n, r2_r5_n = varproj_loss(pred_n[m_r5], obs_n[m_r5])
    rmse_r6_p, _ = varproj_loss(pred_p[m_r6], obs_p[m_r6])
    rmse_r6_n, _ = varproj_loss(pred_n[m_r6], obs_n[m_r6])
    rmse_fa, r2_fa = varproj_loss(pred_fa, obs_fa_norm[:, s_mask])

    return {
        "rmse_r0_6_pos": round(rmse_all_p, 5),
        "rmse_r0_6_neg": round(rmse_all_n, 5),
        "r2_r0_6_mean": round(0.5 * (r2_all_p + r2_all_n), 5),
        "rmse_r0_5_mean": round(0.5 * (rmse_r5_p + rmse_r5_n), 5),
        "r2_r0_5_mean": round(0.5 * (r2_r5_p + r2_r5_n), 5),
        "rmse_r6_mean": round(0.5 * (rmse_r6_p + rmse_r6_n), 5),
        "rmse_full_ap": round(rmse_fa, 5),
        "r2_full_ap": round(r2_fa, 5),
    }


def build_step_lookup_tensor(
    traced_hi: dict,
    pr: OpticalParams,
    D_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate full (13, 13, n_D, n_s_lib) pure-step E_pos & E_neg tensors on S_LIB [-12, +14]."""
    all_views = [(dv, du) for dv in range(-6, 7) for du in range(-6, 7)]
    E_p, _ = render_step_esf(traced_hi, all_views, D_grid, S_LIB, pr.sigma_edge_px, pr.c_sa, include_full_ap=False)
    E_p_13 = E_p.reshape(13, 13, len(D_grid), len(S_LIB)).astype(np.float32)
    E_n_13 = make_neg_step_esf(E_p_13.astype(np.float64), S_LIB).astype(np.float32)
    return E_p_13, E_n_13


def build_empirical_library(
    obs_pos_norm: np.ndarray,
    obs_neg_norm: np.ndarray,
    x_coord: np.ndarray,
    D_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x_coord)
    xs = x_coord[order]
    ep = obs_pos_norm[order]
    en = obs_neg_norm[order]
    n_s = ep.shape[-1]
    out_p = np.empty((13, 13, len(D_grid), n_s), dtype=np.float32)
    out_n = np.empty((13, 13, len(D_grid), n_s), dtype=np.float32)
    dq = np.clip(D_grid, float(xs[0]), float(xs[-1]))
    for iv in range(13):
        for iu in range(13):
            ip = PchipInterpolator(xs, ep[:, iv, iu, :], axis=0, extrapolate=False)
            in_ = PchipInterpolator(xs, en[:, iv, iu, :], axis=0, extrapolate=False)
            out_p[iv, iu] = ip(dq).astype(np.float32)
            out_n[iv, iu] = in_(dq).astype(np.float32)
    return out_p, out_n


def invert_30m_self_check(
    esf_pos_st: np.ndarray,
    esf_neg_st: np.ndarray,
    lib_pos: np.ndarray,
    lib_neg: np.ndarray,
    s_lib_this: np.ndarray,
    D_grid: np.ndarray,
    s_grid: np.ndarray,
    s_fit_mask: np.ndarray,
    w_border_px: float = 0.0,
    h_border: float = 0.0,
    max_r: float = 5.05,
) -> tuple[float, float]:
    views = [(dv + 6, du + 6) for dv in range(-6, 7) for du in range(-6, 7) if math.hypot(du, dv) <= max_r]
    iv_a = np.array([v[0] for v in views])
    iu_a = np.array([v[1] for v in views])
    s_eval = s_grid[s_fit_mask]

    obs_p = esf_pos_st[iv_a, iu_a][:, s_fit_mask].astype(np.float64)
    obs_n = esf_neg_st[iv_a, iu_a][:, s_fit_mask].astype(np.float64)
    obs = np.concatenate([obs_p, obs_n], axis=0)
    om = obs - np.mean(obs, axis=-1, keepdims=True)
    om_norm = np.maximum(np.percentile(obs, 92, axis=-1, keepdims=True) - np.percentile(obs, 8, axis=-1, keepdims=True), 1e-4)
    om_u = om / om_norm

    mp = apply_target_border(lib_pos[iv_a, iu_a].astype(np.float64), s_lib_this, s_eval, w_border_px, h_border)
    mn = apply_target_border(lib_neg[iv_a, iu_a].astype(np.float64), s_lib_this, s_eval, w_border_px, h_border)
    M = np.concatenate([mp, mn], axis=0)
    Mm = M - np.mean(M, axis=-1, keepdims=True)

    num = np.sum(Mm * om_u[:, None, :], axis=-1)
    den = np.sum(Mm * Mm, axis=-1) + 1e-12
    a = np.maximum(num / den, 0.0)
    res = om_u[:, None, :] - a[:, :, None] * Mm
    loss_d = np.mean(res * res, axis=(0, 2))
    k0 = int(np.argmin(loss_d))

    if 1 <= k0 <= len(D_grid) - 2:
        y0, y1, y2 = loss_d[k0 - 1], loss_d[k0], loss_d[k0 + 1]
        den_p = y0 - 2.0 * y1 + y2
        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den_p)) if abs(den_p) > 1e-15 else 0.0
        D_hat = float(D_grid[k0] + delta * float(D_grid[1] - D_grid[0]))
    else:
        D_hat = float(D_grid[k0])
    return D_hat, float(math.sqrt(loss_d[k0]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate 200mm 4D forward models strictly on 30.60m focus scan.")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-rays-opt", type=int, default=300_000)
    ap.add_argument("--n-rays-hi", type=int, default=3_000_000)
    args = ap.parse_args()

    t_all = time.time()
    cache_dir = pathlib.Path(args.cache_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "esf_cache_meta.json").read_text(encoding="utf-8"))
    ds_info = meta["datasets"]["scan30m_200mm"]
    st_all = ds_info["stations"]
    npz = np.load(cache_dir / ds_info["npz_file"])
    s_grid = npz["s_grid_px"].astype(np.float64)
    esf_pos_raw = npz["esf_pos"].astype(np.float64)
    esf_neg_raw = npz["esf_neg"].astype(np.float64)
    esf_fa_raw = npz["esf_full_ap"].astype(np.float64)
    d2d_all = npz["d2d_cent"].astype(np.float64)

    idx_u31 = sorted([i for i, s in enumerate(st_all) if s.get("is_unique_31", False)], key=lambda i: int(st_all[i]["focus_pos"]))
    idx_rep = [i for i, s in enumerate(st_all) if not s.get("is_unique_31", False)]
    assert len(idx_u31) == 31
    f_u31 = np.array([int(st_all[i]["focus_pos"]) for i in idx_u31], dtype=np.float64)
    rin_30_med = float(np.median([st_all[i]["r_in"] for i in idx_u31]))

    ep_u31 = normalize_30m_esf(esf_pos_raw[idx_u31], s_grid)
    en_u31 = normalize_30m_esf(esf_neg_raw[idx_u31], s_grid)
    efa_u31 = normalize_30m_esf(esf_fa_raw[idx_u31], s_grid)

    # Step 1: Calibrate physical circular target bright white border strictly on 30.60 m sharpest center view
    border_cal = fit_target_border_30m_center(ep_u31, f_u31, rin_30_med, s_grid)
    alpha_border = float(border_cal["alpha_border_w_over_rin"])
    w_border_30m = float(border_cal["w_border_30m_px"])
    h_border_init = float(border_cal["h_border_30m"])
    print(
        f"[calibrate_13x13_forward_model] 30.60m target border: w={w_border_30m:.3f}px "
        f"(alpha=w/r_in={alpha_border:.5f}, ~{border_cal['w_border_phys_cm_est']:.2f}cm), "
        f"h={h_border_init:.4f}, center RMSE {border_cal['rmse_pure_step']:.4f} -> {border_cal['rmse_with_border']:.4f}",
        flush=True,
    )

    s_fit_mask = np.abs(s_grid) <= 7.5
    m_r14 = np.array([[1 <= round(math.hypot(du, dv)) <= 4 for du in range(-6, 7)] for dv in range(-6, 7)])
    d2d_u31 = np.array([float(np.nanmedian(d2d_all[i][m_r14])) for i in idx_u31], dtype=np.float64)

    obs_p_fit = np.stack([ep_u31[:, dv + 6, du + 6, :] for (dv, du) in FIT_VIEWS], axis=0)
    obs_n_fit = np.stack([en_u31[:, dv + 6, du + 6, :] for (dv, du) in FIT_VIEWS], axis=0)

    crn_opt = CommonRandomRays(args.n_rays_opt, seed=42)
    crn_hi = CommonRandomRays(args.n_rays_hi, seed=1234)
    D_grid_P = np.round(np.arange(-1.40, 1.80 + 1e-9, 0.025), 4)

    summary = {
        "calibration_source": "scan30m_200mm (31 retained unique focus steps, ZERO 100m data)",
        "n_unique_steps": len(idx_u31),
        "n_heldout_repeats": len(idx_rep),
        "focus_steps_u31": [int(v) for v in f_u31],
        "target_border_30m": border_cal,
        "D_grid_P_min_max_step": [float(D_grid_P[0]), float(D_grid_P[-1]), float(D_grid_P[1] - D_grid_P[0])],
        "parametric_models": {},
        "empirical_models": {},
        "self_consistency_30m": {},
    }

    npz_libs: dict[str, np.ndarray] = {
        "s_grid_px": s_grid.astype(np.float32),
        "s_lib_px": S_LIB.astype(np.float32),
        "D_grid_P": D_grid_P.astype(np.float32),
        "alpha_border": np.array([alpha_border], dtype=np.float32),
    }

    for name, mode in [
        ("P_chrome", "chrome"),
        ("P0_gap", "gap"),
        ("P1_gap_sa", "gap_sa"),
        ("P2_gap_rim_sa", "gap_rim_sa"),
        ("P1_step_only", "gap_sa_step_only"),
    ]:
        fit_info = fit_parametric_model(
            name, mode, crn_opt, obs_p_fit, obs_n_fit, efa_u31, f_u31, s_grid, s_fit_mask, w_border_30m, h_border_init
        )
        pr = OpticalParams(**fit_info["params"])
        hb = float(fit_info["h_border_fit_30m"])
        tr_hi = trace_rays(crn_hi, pr)
        D_u31_m = np.array(fit_info["D_opt_31"], dtype=np.float64)
        eval137 = eval_full_13x13_fit(tr_hi, pr, D_u31_m, ep_u31, en_u31, efa_u31, s_grid, s_fit_mask, w_border_30m, hb)
        fit_info["full_137v_30m_fit"] = eval137
        fit_info["derived_optics"] = {
            "r_img_px": round(float(tr_hi["r_img_px"]), 4),
            "p_norm_scale": round(float(tr_hi["p_norm_scale"]), 4),
            "g_over_f": round(pr.g_um / F_DESIGN_UM, 4),
        }
        print(
            f"    -> full 137v 30m fit: r0-5 RMSE={eval137['rmse_r0_5_mean']:.5f} (R2={eval137['r2_r0_5_mean']:.5f}), "
            f"r6 RMSE={eval137['rmse_r6_mean']:.5f}, full_ap RMSE={eval137['rmse_full_ap']:.5f}",
            flush=True,
        )
        lib_p, lib_n = build_step_lookup_tensor(tr_hi, pr, D_grid_P)
        npz_libs[f"{name}_pos"] = lib_p
        npz_libs[f"{name}_neg"] = lib_n
        summary["parametric_models"][name] = fit_info

    # Build Model E-phys & Model E-linf strictly from the 31 unique 30.60 m stations
    p1_D = np.array(summary["parametric_models"]["P1_gap_sa"]["D_opt_31"], dtype=np.float64)
    fc = (f_u31 - 32600.0) / 400.0
    c_d2 = np.polyfit(fc, d2d_u31, 2)
    d2_smooth = np.polyval(c_d2, fc)
    ab_map = np.polyfit(d2_smooth, p1_D, 1)
    D_ephys_u31 = ab_map[0] * d2_smooth + ab_map[1]
    ab_linf = np.polyfit(f_u31, p1_D, 1)
    D_elinf_u31 = ab_linf[0] * f_u31 + ab_linf[1]

    D_grid_E_phys = np.round(np.linspace(float(D_ephys_u31.min()), float(D_ephys_u31.max()), 121), 5)
    D_grid_E_linf = np.round(np.linspace(float(D_elinf_u31.min()), float(D_elinf_u31.max()), 121), 5)

    ep_lib_p, ep_lib_n = build_empirical_library(ep_u31, en_u31, D_ephys_u31, D_grid_E_phys)
    el_lib_p, el_lib_n = build_empirical_library(ep_u31, en_u31, D_elinf_u31, D_grid_E_linf)

    npz_libs["D_grid_E_phys"] = D_grid_E_phys.astype(np.float32)
    npz_libs["E_phys_pos"] = ep_lib_p
    npz_libs["E_phys_neg"] = ep_lib_n
    npz_libs["D_grid_E_linf"] = D_grid_E_linf.astype(np.float32)
    npz_libs["E_linf_pos"] = el_lib_p
    npz_libs["E_linf_neg"] = el_lib_n

    summary["empirical_models"] = {
        "E_phys": {
            "axis_definition": "Smooth quadratic D_2d_cent_r1_4(f) mapped affinely to P1_gap_sa physical defocus units",
            "d2_poly2_fc400": [round(float(v), 6) for v in c_d2],
            "affine_d2_to_D": [round(float(v), 6) for v in ab_map],
            "D_range": [round(float(D_grid_E_phys[0]), 5), round(float(D_grid_E_phys[-1]), 5)],
            "D_u31": [round(float(v), 5) for v in D_ephys_u31],
        },
        "E_linf": {
            "axis_definition": "Strictly linear focus_step mapped affinely to P1_gap_sa units",
            "affine_f_to_D": [round(float(v), 7) for v in ab_linf],
            "D_range": [round(float(D_grid_E_linf[0]), 5), round(float(D_grid_E_linf[-1]), 5)],
            "D_u31": [round(float(v), 5) for v in D_elinf_u31],
        },
    }

    # 30.60 m self-consistency & dead-zone linearity check across all 31 unique steps + 3 held-out repeats
    s_check_mask = (s_grid >= -5.5) & (s_grid <= 5.0)
    m_dead = (f_u31 >= 32525) & (f_u31 <= 32585)
    m_posw = f_u31 <= 32420
    m_negw = f_u31 >= 32760

    check_specs = [
        ("P_chrome", D_grid_P, S_LIB, w_border_30m, float(summary["parametric_models"]["P_chrome"]["h_border_fit_30m"])),
        ("P0_gap", D_grid_P, S_LIB, w_border_30m, float(summary["parametric_models"]["P0_gap"]["h_border_fit_30m"])),
        ("P1_gap_sa", D_grid_P, S_LIB, w_border_30m, float(summary["parametric_models"]["P1_gap_sa"]["h_border_fit_30m"])),
        ("P2_gap_rim_sa", D_grid_P, S_LIB, w_border_30m, float(summary["parametric_models"]["P2_gap_rim_sa"]["h_border_fit_30m"])),
        ("P1_step_only", D_grid_P, S_LIB, 0.0, 0.0),
        ("E_phys", D_grid_E_phys, s_grid, 0.0, 0.0),
        ("E_linf", D_grid_E_linf, s_grid, 0.0, 0.0),
    ]

    for mname, dgrid, slib_m, wb_m, hb_m in check_specs:
        lp, ln = npz_libs[f"{mname}_pos"], npz_libs[f"{mname}_neg"]
        dh_u31, rms_u31 = [], []
        for ii in idx_u31:
            dh, rm = invert_30m_self_check(esf_pos_raw[ii], esf_neg_raw[ii], lp, ln, slib_m, dgrid, s_grid, s_check_mask, wb_m, hb_m)
            dh_u31.append(dh); rms_u31.append(rm)
        dh_u31 = np.array(dh_u31)

        def _lin_slope_r2(x, y):
            c = np.polyfit(x, y, 1)
            yp = np.polyval(c, x)
            r2 = 1.0 - float(np.sum((y - yp) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
            return float(c[0]), r2

        sl_all, r2_all = _lin_slope_r2(f_u31, dh_u31)
        sl_dead, r2_dead = _lin_slope_r2(f_u31[m_dead], dh_u31[m_dead])
        sl_posw, _ = _lin_slope_r2(f_u31[m_posw], dh_u31[m_posw])
        sl_negw, _ = _lin_slope_r2(f_u31[m_negw], dh_u31[m_negw])

        rep_out = {}
        for ii in idx_rep:
            dh_r, rm_r = invert_30m_self_check(esf_pos_raw[ii], esf_neg_raw[ii], lp, ln, slib_m, dgrid, s_grid, s_check_mask, wb_m, hb_m)
            f_r = int(st_all[ii]["focus_pos"])
            j_match = int(np.argmin(np.abs(f_u31 - f_r)))
            rep_out[st_all[ii]["id"]] = {
                "focus_pos": f_r,
                "D_hat": round(dh_r, 5),
                "D_ref_u31": round(float(dh_u31[j_match]), 5),
                "diff": round(float(dh_r - dh_u31[j_match]), 5),
                "equiv_steps": round(float((dh_r - dh_u31[j_match]) / sl_all), 2),
                "esf_rmse": round(rm_r, 5),
            }

        summary["self_consistency_30m"][mname] = {
            "slope_all_e3": round(sl_all * 1e3, 4),
            "R2_all": round(r2_all, 5),
            "slope_dead_32525_32585_e3": round(sl_dead * 1e3, 4),
            "R2_dead": round(r2_dead, 5),
            "dead_over_all_slope_ratio": round(sl_dead / sl_all, 4),
            "slope_pos_wing_e3": round(sl_posw * 1e3, 4),
            "slope_neg_wing_e3": round(sl_negw * 1e3, 4),
            "mean_esf_rmse": round(float(np.mean(rms_u31)), 5),
            "D_hat_u31": [round(float(v), 5) for v in dh_u31],
            "heldout_repeats": rep_out,
        }
        print(
            f"  [30m self-check {mname:14s}] R2_all={r2_all:.5f}  dead/all_slope={sl_dead/sl_all:.3f} (R2_dead={r2_dead:.4f})  "
            f"esf_rmse={np.mean(rms_u31):.5f}",
            flush=True,
        )

    lib_path = out_dir / "forward_models_30m.npz"
    np.savez_compressed(lib_path, **npz_libs)
    summary["elapsed_total_s"] = round(time.time() - t_all, 2)
    sum_path = out_dir / "calibration_30m_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {lib_path.name} ({lib_path.stat().st_size/1e6:.2f} MB) and {sum_path.name} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
