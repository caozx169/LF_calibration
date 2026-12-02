"""Blind 100 m evaluation of 30.60 m-calibrated 4D optical forward-model MLE vs archived baselines.

Zero 100 m data is used to calibrate any optical parameter or target border width: every forward
library (`P_chrome`, `P0_gap`, `P1_gap_sa`, `P2_gap_rim_sa`, `P1_step_only`, `E_phys`, `E_linf`)
and `alpha_border = w_border / r_in` are loaded frozen from `forward_models_30m.npz` and
`calibration_30m_summary.json` (calibrated strictly on the 31 unique 30.60 m focus steps).

Clean 100 m inversion front-end:
  1. Shared flat-fielded center-view contrast `span_0` (prevents per-arc normalization collapse
     when the outer corridor wall shifts into off-axis views on defocused 100 m targets).
  2. Adaptive bright-side window `s_lo = -min(8.5, max(4.5, 0.48 * r_in))` (prevents close-range
     clipping at Z = 15.7-20 m) and per-arc black-ring trough truncation `s <= s_trough - margin`
     (eliminates outer-corridor-wall intrusion on defocused 100 m arcs without fitting wall depth).
  3. Reports complete side-by-side inversion-space ablations (ESF, derivative LSF, Joint ESF+LSF,
     frozen vs per-station free border height h_b, view-ring r<=4/5/6, and trough margin).

Usage:
    C:\\Users\\Admin\\.conda\\envs\\soap\\python.exe scripts/tools/eval_100m_forward_mle.py ^
        --work-dir runs/20261127_forward_model_100m
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EV100_DIR = REPO_ROOT / "docs" / "calibration" / "evidence" / "20261127_4f_3focus_100m"

EXCL_32220 = {
    "pos_001", "pos_002", "pos_004", "pos_007", "pos_008",
    "pos_012", "pos_013", "pos_016", "pos_023",
}
EXCL_32560 = {"pos_011", "pos_016"}


# =============================================================================
# 1. Exact LODO / Alternating-Split / UV-Confound Metrics (from reproduce_3focus_analysis.py)
# =============================================================================
def fit_lin(z: np.ndarray, d: np.ndarray):
    iz = 1.0 / z
    M = np.column_stack([iz, np.ones_like(iz)])
    c, *_ = np.linalg.lstsq(M, d, rcond=None)
    A, C0 = float(c[0]), float(c[1])
    res = d - (A * iz + C0)
    ss_res = float(np.sum(res ** 2))
    ss_tot = max(float(np.sum((d - np.mean(d)) ** 2)), 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    rms_d = float(np.sqrt(np.mean(res ** 2)))
    dof = max(len(z) - 2, 1)
    cov = (ss_res / dof) * np.linalg.inv(M.T @ M)
    se_A = float(math.sqrt(max(float(cov[0, 0]), 0.0)))
    return A, C0, se_A, rms_d, r2


def lodo_vec(z: np.ndarray, d: np.ndarray) -> np.ndarray:
    out = []
    for i in range(len(z)):
        tr = np.abs(z - z[i]) > 0.05
        Ai, Ci, *_ = fit_lin(z[tr], d[tr])
        denom = d[i] - Ci
        if abs(denom) < 1e-9 or Ai / denom <= 0:
            out.append(float("nan"))
        else:
            out.append(float(Ai / denom - z[i]))
    return np.array(out)


def cluster_distance_groups(z: np.ndarray, tol: float = 0.05) -> list[list[int]]:
    order = np.argsort(z)
    groups: list[list[int]] = []
    for idx in order:
        if not groups or abs(float(z[idx]) - float(np.mean(z[groups[-1]]))) > tol:
            groups.append([int(idx)])
        else:
            groups[-1].append(int(idx))
    return groups


def eval_lodo_and_split(z: np.ndarray, d: np.ndarray, pos_ids: list[str]) -> dict:
    A, C0, se_A, rms_d, r2 = fit_lin(z, d)
    zp_in = A / (d - C0)
    e_in = zp_in - z
    lodo_e = lodo_vec(z, d)

    groups = cluster_distance_groups(z, tol=0.05)
    gz = np.array([float(np.mean(z[g])) for g in groups])
    gd = np.array([float(np.mean(d[g])) for g in groups])
    Ag, Cg, _, _, _ = fit_lin(gz, gd)
    grp_vals = [float(np.nanmean(np.abs(lodo_e[g]))) for g in groups if np.any(np.isfinite(lodo_e[g]))]
    grp_lodo_mae = float(np.mean(grp_vals)) if grp_vals else float("nan")

    m95 = (z >= 95.0) & (z <= 105.0)
    e95 = lodo_e[m95]

    odd_idx = [i for k, g in enumerate(groups) if k % 2 == 0 for i in g]
    even_idx = [i for k, g in enumerate(groups) if k % 2 == 1 for i in g]
    A_oe, C_oe, *_ = fit_lin(z[odd_idx], d[odd_idx])
    e_oe = A_oe / (d[even_idx] - C_oe) - z[even_idx]
    A_eo, C_eo, *_ = fit_lin(z[even_idx], d[even_idx])
    e_eo = A_eo / (d[odd_idx] - C_eo) - z[odd_idx]

    return {
        "n": int(len(z)),
        "n_dist_groups": len(groups),
        "z_range": [round(float(z.min()), 2), round(float(z.max()), 2)],
        "A": round(A, 3),
        "se_A_ols_nominal": round(se_A, 3),
        "A_merged_groups": round(Ag, 3),
        "C0": round(C0, 5),
        "D100": round(A * 0.01 + C0, 5),
        "R2": round(r2, 4),
        "res_D_rms": round(rms_d, 5),
        "in_mae_m": round(float(np.nanmean(np.abs(e_in))), 3),
        "lodo_mae_m": round(float(np.nanmean(np.abs(lodo_e))), 3),
        "lodo_group_weighted_mae_m": round(grp_lodo_mae, 3),
        "lodo_rmse_m": round(float(np.sqrt(np.nanmean(lodo_e ** 2))), 3),
        "lodo_max_m": round(float(np.nanmax(np.abs(lodo_e))), 3),
        "lodo_le1m": f"{int(np.sum(np.abs(lodo_e) <= 1.0))}/{len(z)}",
        "lodo_95_105_n": int(m95.sum()),
        "lodo_95_105_mae_m": round(float(np.nanmean(np.abs(e95))), 3) if m95.sum() else None,
        "lodo_95_105_max_m": round(float(np.nanmax(np.abs(e95))), 3) if m95.sum() else None,
        "lodo_95_105_le1m": f"{int(np.sum(np.abs(e95) <= 1.0))}/{int(m95.sum())}" if m95.sum() else None,
        "alt_split_odd_to_even_mae_m": round(float(np.nanmean(np.abs(e_oe))), 3),
        "alt_split_even_to_odd_mae_m": round(float(np.nanmean(np.abs(e_eo))), 3),
        "all_rho": round(float(spearmanr(z, zp_in).statistic), 4) if len(z) >= 3 else None,
        "lodo_errors_by_pos": {pos_ids[i]: (round(float(lodo_e[i]), 3) if math.isfinite(float(lodo_e[i])) else None) for i in range(len(z))},
    }


def check_uv_confound(z: np.ndarray, d: np.ndarray, u: np.ndarray, v: np.ndarray) -> dict:
    iz = 1.0 / z
    A0, C0, _, rms0, _ = fit_lin(z, d)
    res0 = d - (A0 * iz + C0)
    Mu = np.column_stack([iz, u - 360.0, np.ones_like(iz)])
    cu, *_ = np.linalg.lstsq(Mu, d, rcond=None)
    Mv = np.column_stack([iz, v - 232.0, np.ones_like(iz)])
    cv, *_ = np.linalg.lstsq(Mv, d, rcond=None)
    return {
        "A_plain": round(A0, 3),
        "A_ctrl_u": round(float(cu[0]), 3),
        "k_u_fit": round(float(cu[1]), 6),
        "A_ctrl_v_collinear": round(float(cv[0]), 3),
        "corr_resD_u": round(float(np.corrcoef(res0, u)[0, 1]), 4),
        "rms_plain": round(rms0, 5),
        "rms_ctrl_u": round(float(np.sqrt(np.mean((d - Mu @ cu) ** 2))), 5),
    }


# =============================================================================
# 2. Frozen Forward Library & Trough-Masked Variable-Projection ESF/LSF MLE
# =============================================================================
class ForwardLibrary:
    def __init__(
        self,
        name: str,
        lib_pos: np.ndarray,
        lib_neg: np.ndarray,
        D_grid: np.ndarray,
        s_lib: np.ndarray,
        is_parametric: bool = True,
        alpha_border: float = 0.0,
        h_border_frozen: float = 0.0,
    ):
        self.name = name
        self.lib_pos = lib_pos.astype(np.float64)
        self.lib_neg = lib_neg.astype(np.float64)
        self.D_grid = D_grid.astype(np.float64)
        self.s_lib = s_lib.astype(np.float64)
        self.is_parametric = is_parametric
        self.alpha_border = float(alpha_border)
        self.h_border_frozen = float(h_border_frozen)
        self.d_min = float(D_grid[0])
        self.d_max = float(D_grid[-1])
        self.d_step = float(D_grid[1] - D_grid[0])
        self.s_min = float(s_lib[0])
        self.s_step = float(s_lib[1] - s_lib[0])
        self.n_D = len(D_grid)
        self.n_s = len(s_lib)


def _sample_lib_linear(arr: np.ndarray, s_q: np.ndarray, s_min: float, s_step: float, n_s: int) -> np.ndarray:
    u = np.clip((s_q - s_min) / s_step, 0.0, float(n_s - 1) - 1e-9)
    j = np.floor(u).astype(np.int32)
    t = u - j
    return (1.0 - t) * arr[..., j] + t * arr[..., j + 1]


def invert_station_trough_mle(
    lib: ForwardLibrary,
    s_obs: np.ndarray,
    esf_pos: np.ndarray,
    esf_neg: np.ndarray,
    r_in: float,
    r_out: float,
    w_esf: float = 0.0,
    w_lsf: float = 1.0,
    free_hb: bool = False,
    max_r: float = 5.05,
    trough_margin_px: float = 0.20,
    view_subset_81: list[tuple[int, int]] | None = None,
) -> dict:
    """Invert multi-view radial ESF/LSF via trough-masked variable-projection MLE."""
    ring_w_est = max(float(r_out) - float(r_in), 3.0)
    if view_subset_81 is None:
        c_esf = esf_pos[6, 6].astype(np.float64)
    else:
        c_idx = view_subset_81.index((0, 0))
        c_esf = esf_pos[c_idx].astype(np.float64)

    # Shared flat-fielded center-view contrast (immune to outer-wall intrusion in side views)
    m_c_hi = (s_obs >= -min(6.0, 0.45 * float(r_in))) & (s_obs <= -2.2)
    m_c_lo = (s_obs >= 0.8) & (s_obs <= min(max(2.5, ring_w_est - 1.5), 7.5))
    span_0 = max(float(np.median(c_esf[m_c_hi]) - np.min(c_esf[m_c_lo])), 1e-4)

    s_lo = -min(8.5, max(4.5, 0.48 * float(r_in)))
    s_hi_max = min(6.0, max(2.8, ring_w_est - 1.2))
    s_mask = (s_obs >= s_lo - 1e-6) & (s_obs <= s_hi_max + 1e-6)
    s_eval = s_obs[s_mask]
    n_se = len(s_eval)

    w_border = (lib.alpha_border * float(r_in)) if lib.is_parametric else 0.0
    h_init = lib.h_border_frozen if lib.is_parametric else 0.0
    use_free_hb = bool(free_hb and lib.is_parametric and w_border > 1e-4)

    if view_subset_81 is None:
        views = [(dv, du) for dv in range(-6, 7) for du in range(-6, 7) if math.hypot(du, dv) <= max_r]
        iv_a = np.array([dv + 6 for (dv, du) in views])
        iu_a = np.array([du + 6 for (dv, du) in views])
        is_nc = np.array([math.hypot(du, dv) > 1e-9 for (dv, du) in views], dtype=bool)
        obs_p = esf_pos[iv_a, iu_a][:, s_mask].astype(np.float64)
        obs_n = esf_neg[iv_a, iu_a][is_nc][:, s_mask].astype(np.float64)
    else:
        keep_k = [k for k, (dv, du) in enumerate(view_subset_81) if math.hypot(du, dv) <= max_r]
        views = [view_subset_81[k] for k in keep_k]
        iv_a = np.array([dv + 6 for (dv, du) in views])
        iu_a = np.array([du + 6 for (dv, du) in views])
        is_nc = np.array([math.hypot(du, dv) > 1e-9 for (dv, du) in views], dtype=bool)
        obs_p = esf_pos[keep_k][:, s_mask].astype(np.float64)
        obs_n = esf_neg[keep_k][is_nc][:, s_mask].astype(np.float64)

    obs = np.concatenate([obs_p, obs_n], axis=0) / span_0
    n_a = obs.shape[0]

    # Per-arc black-ring trough masking (excludes outer corridor wall cleanly on every arc)
    w_e = np.ones((n_a, n_se), dtype=np.float64)
    if ring_w_est < 10.0:
        m_tr = (s_eval >= 0.5) & (s_eval <= s_hi_max)
        if np.any(m_tr):
            idx_tr = np.flatnonzero(m_tr)
            for ai in range(n_a):
                i_min = int(idx_tr[np.argmin(obs[ai, idx_tr])])
                s_cut = max(float(s_eval[i_min]) - trough_margin_px, 1.5)
                w_e[ai, s_eval > s_cut] = 0.0

    # Erode LSF mask by 2 samples on each side so finite difference never sees truncated edge
    w_l = w_e.copy()
    for ai in range(n_a):
        nz = np.flatnonzero(w_e[ai] > 0)
        if len(nz) > 4:
            w_l[ai, nz[-2:]] = 0.0
            w_l[ai, nz[:2]] = 0.0

    obs_l = -np.gradient(obs, 0.1, axis=-1)
    ws_e = np.maximum(np.sum(w_e, axis=-1, keepdims=True), 1.0)
    ye_c = (obs - np.sum(obs * w_e, axis=-1, keepdims=True) / ws_e) * w_e
    yl_c = obs_l * w_l
    tot_we = float(np.sum(w_e))
    tot_wl = float(np.sum(w_l))

    M_work = np.concatenate([lib.lib_pos[iv_a, iu_a], lib.lib_neg[iv_a, iu_a][is_nc]], axis=0)

    def _eval_m(m_arr: np.ndarray, s_q: np.ndarray, hb: float) -> np.ndarray:
        e0 = _sample_lib_linear(m_arr, s_q, lib.s_min, lib.s_step, lib.n_s)
        if abs(hb) > 1e-8 and w_border > 1e-4:
            return e0 + hb * (e0 - _sample_lib_linear(m_arr, s_q + w_border, lib.s_min, lib.s_step, lib.n_s))
        return e0

    # 1) Global 1D coarse scan over full D_grid
    Me = _eval_m(M_work, s_eval, h_init)
    loss_d = np.zeros(lib.n_D, dtype=np.float64)
    if w_esf > 0.0:
        we3 = w_e[:, None, :]
        mec = (Me - np.sum(Me * we3, axis=-1, keepdims=True) / ws_e[:, None, :]) * we3
        ae = np.maximum(np.sum(mec * ye_c[:, None, :], axis=-1) / (np.sum(mec * mec, axis=-1) + 1e-12), 0.0)
        ar = np.abs(ye_c[:, None, :] - ae[:, :, None] * mec)
        loss_d += w_esf * np.sum(np.where(ar <= 0.04, 0.5 * ar * ar, 0.04 * (ar - 0.02)) * we3, axis=(0, 2)) / tot_we
    if w_lsf > 0.0:
        wl3 = w_l[:, None, :]
        mlc = (-np.gradient(Me, 0.1, axis=-1)) * wl3
        al = np.maximum(np.sum(mlc * yl_c[:, None, :], axis=-1) / (np.sum(mlc * mlc, axis=-1) + 1e-12), 0.0)
        ar = np.abs(yl_c[:, None, :] - al[:, :, None] * mlc)
        loss_d += (w_lsf / 6.25) * np.sum(np.where(ar <= 0.10, 0.5 * ar * ar, 0.10 * (ar - 0.05)) * wl3, axis=(0, 2)) / tot_wl

    k0 = int(np.argmin(loss_d))
    D0 = float(lib.D_grid[k0])

    # 2) Local continuous refinement over (D_opt, ds_0[, h_border])
    i_lo, i_hi = max(0, k0 - 6), min(lib.n_D, k0 + 7)
    M_sub = M_work[:, i_lo:i_hi, :]
    d_sub_min = float(lib.D_grid[i_lo])
    n_D_sub = i_hi - i_lo

    def _loss(p: np.ndarray) -> float:
        Dv, ds0 = float(p[0]), float(p[1])
        hb = float(p[2]) if use_free_hb else h_init
        if Dv < lib.d_min or Dv > lib.d_max or abs(ds0) > 1.5 or hb < 0.0 or hb > 0.85:
            return 1e3 + (max(0.0, lib.d_min - Dv, Dv - lib.d_max) ** 2 + max(0.0, abs(ds0) - 1.5) ** 2) * 1e2
        u_d = max(0.0, min(float(n_D_sub - 1) - 1e-9, (Dv - d_sub_min) / lib.d_step))
        j = int(math.floor(u_d))
        t = u_d - j
        m_d = (1.0 - t) * M_sub[:, j, :] + t * M_sub[:, j + 1, :]
        me = _eval_m(m_d, s_eval - ds0, hb)
        val = 0.0
        if w_esf > 0.0:
            mec = (me - np.sum(me * w_e, axis=-1, keepdims=True) / ws_e) * w_e
            ae = np.maximum(np.sum(mec * ye_c, axis=-1, keepdims=True) / (np.sum(mec * mec, axis=-1, keepdims=True) + 1e-12), 0.0)
            ar = np.abs(ye_c - ae * mec)
            val += w_esf * float(np.sum(np.where(ar <= 0.04, 0.5 * ar * ar, 0.04 * (ar - 0.02)) * w_e) / tot_we)
        if w_lsf > 0.0:
            mlc = (-np.gradient(me, 0.1, axis=-1)) * w_l
            al = np.maximum(np.sum(mlc * yl_c, axis=-1, keepdims=True) / (np.sum(mlc * mlc, axis=-1, keepdims=True) + 1e-12), 0.0)
            ar = np.abs(yl_c - al * mlc)
            val += (w_lsf / 6.25) * float(np.sum(np.where(ar <= 0.10, 0.5 * ar * ar, 0.10 * (ar - 0.05)) * w_l) / tot_wl)
        return val

    if use_free_hb:
        simp = np.array([[D0, 0.0, h_init], [min(lib.d_max, D0 + 0.02), 0.0, h_init], [D0, 0.08, h_init], [D0, 0.0, min(0.8, h_init + 0.12)]])
        sol = minimize(_loss, np.array([D0, 0.0, h_init]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 220, "initial_simplex": simp})
        D_hat = float(np.clip(sol.x[0], lib.d_min, lib.d_max))
        ds0_hat = float(np.clip(sol.x[1], -1.5, 1.5))
        hb_hat = float(np.clip(sol.x[2], 0.0, 0.85))
    else:
        simp = np.array([[D0, 0.0], [min(lib.d_max, D0 + 0.02), 0.0], [D0, 0.08]])
        sol = minimize(_loss, np.array([D0, 0.0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 180, "initial_simplex": simp})
        D_hat = float(np.clip(sol.x[0], lib.d_min, lib.d_max))
        ds0_hat = float(np.clip(sol.x[1], -1.5, 1.5))
        hb_hat = h_init

    # Final ESF and LSF RMSE diagnostics
    u_d = max(0.0, min(float(n_D_sub - 1) - 1e-9, (D_hat - d_sub_min) / lib.d_step))
    j = int(math.floor(u_d)); t = u_d - j
    m_d = (1.0 - t) * M_sub[:, j, :] + t * M_sub[:, j + 1, :]
    me = _eval_m(m_d, s_eval - ds0_hat, hb_hat)
    mec = (me - np.sum(me * w_e, axis=-1, keepdims=True) / ws_e) * w_e
    ae = np.maximum(np.sum(mec * ye_c, axis=-1, keepdims=True) / (np.sum(mec * mec, axis=-1, keepdims=True) + 1e-12), 0.0)
    esf_rmse = float(math.sqrt(np.sum(((ye_c - ae * mec) ** 2) * w_e) / tot_we))
    mlc = (-np.gradient(me, 0.1, axis=-1)) * w_l
    al = np.maximum(np.sum(mlc * yl_c, axis=-1, keepdims=True) / (np.sum(mlc * mlc, axis=-1, keepdims=True) + 1e-12), 0.0)
    lsf_rmse = float(math.sqrt(np.sum(((yl_c - al * mlc) ** 2) * w_l) / tot_wl))

    hit_boundary = bool((D_hat <= lib.d_min + 1e-3) or (D_hat >= lib.d_max - 1e-3))
    return {
        "D_hat": D_hat,
        "ds0_hat": ds0_hat,
        "h_border_hat": round(hb_hat, 4),
        "esf_rmse": esf_rmse,
        "lsf_rmse": lsf_rmse,
        "hit_boundary": hit_boundary,
        "s_window_max": [round(s_lo, 2), round(s_hi_max, 2)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind 100 m evaluation of 30.60 m-calibrated 4D forward models.")
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = pathlib.Path(args.work_dir)
    cache_dir = work_dir / "esf_cache"

    cal30 = json.loads((work_dir / "calibration_30m_summary.json").read_text(encoding="utf-8"))
    fw_npz = np.load(work_dir / "forward_models_30m.npz")
    s_grid = fw_npz["s_grid_px"].astype(np.float64)
    s_lib = fw_npz["s_lib_px"].astype(np.float64)
    D_grid_P = fw_npz["D_grid_P"].astype(np.float64)
    D_grid_Ep = fw_npz["D_grid_E_phys"].astype(np.float64)
    D_grid_El = fw_npz["D_grid_E_linf"].astype(np.float64)
    alpha_border = float(fw_npz["alpha_border"][0])

    libs: dict[str, ForwardLibrary] = {}
    for pname in ("P_chrome", "P0_gap", "P1_gap_sa", "P2_gap_rim_sa", "P1_step_only"):
        hb = float(cal30["parametric_models"][pname]["h_border_fit_30m"])
        ab = 0.0 if pname == "P1_step_only" else alpha_border
        libs[pname] = ForwardLibrary(pname, fw_npz[f"{pname}_pos"], fw_npz[f"{pname}_neg"], D_grid_P, s_lib, True, ab, hb)
    libs["E_phys"] = ForwardLibrary("E_phys", fw_npz["E_phys_pos"], fw_npz["E_phys_neg"], D_grid_Ep, s_grid, False, 0.0, 0.0)
    libs["E_linf"] = ForwardLibrary("E_linf", fw_npz["E_linf_pos"], fw_npz["E_linf_neg"], D_grid_El, s_grid, False, 0.0, 0.0)

    # Complete method specification: (key, lib_name, w_esf, w_lsf, free_hb, max_r, trough_margin)
    METHOD_SPECS = [
        # LSF-space forward MLE (all 7 frozen 30.60 m models, frozen border albedo)
        ("P_chrome_lsf",       "P_chrome",      0.0, 1.0, False, 5.05, 0.20),
        ("P1_step_only_lsf",   "P1_step_only",  0.0, 1.0, False, 5.05, 0.20),
        ("P0_gap_lsf",         "P0_gap",        0.0, 1.0, False, 5.05, 0.20),
        ("P1_gap_sa_lsf",      "P1_gap_sa",     0.0, 1.0, False, 5.05, 0.20),
        ("P2_gap_rim_sa_lsf",  "P2_gap_rim_sa", 0.0, 1.0, False, 5.05, 0.20),
        ("E_phys_lsf",         "E_phys",        0.0, 1.0, False, 5.05, 0.20),
        ("E_linf_lsf",         "E_linf",        0.0, 1.0, False, 5.05, 0.20),
        # Free per-station shared border albedo h_b (accounts for corridor lighting angle on retroreflective sheet)
        ("P0_gap_lsf_fhb",         "P0_gap",        0.0, 1.0, True,  5.05, 0.20),
        ("P1_gap_sa_lsf_fhb",      "P1_gap_sa",     0.0, 1.0, True,  5.05, 0.20),
        ("P2_gap_rim_sa_lsf_fhb",  "P2_gap_rim_sa", 0.0, 1.0, True,  5.05, 0.20),
        # ESF-space & Joint (0.5 ESF + 0.5 LSF) ablations
        ("P1_gap_sa_esf",          "P1_gap_sa",     1.0, 0.0, False, 5.05, 0.20),
        ("P1_gap_sa_esf_fhb",      "P1_gap_sa",     1.0, 0.0, True,  5.05, 0.20),
        ("P2_gap_rim_sa_jnt_fhb",  "P2_gap_rim_sa", 0.5, 0.5, True,  5.05, 0.20),
        # Ring (r<=4, r<=6) & trough-margin (-0.5 px) sensitivity checks on key models
        ("P1_gap_sa_lsf_fhb_r4",   "P1_gap_sa",     0.0, 1.0, True,  4.05, 0.20),
        ("P1_gap_sa_lsf_fhb_r6",   "P1_gap_sa",     0.0, 1.0, True,  6.05, 0.20),
        ("P1_gap_sa_lsf_fhb_m05",  "P1_gap_sa",     0.0, 1.0, True,  5.05, 0.50),
        ("E_phys_lsf_r4",          "E_phys",        0.0, 1.0, False, 4.05, 0.20),
        ("E_phys_lsf_r6",          "E_phys",        0.0, 1.0, False, 6.05, 0.20),
        ("E_phys_lsf_m05",         "E_phys",        0.0, 1.0, False, 5.05, 0.50),
    ]

    c_meta = json.loads((cache_dir / "esf_cache_meta.json").read_text(encoding="utf-8"))
    offs_81 = [tuple(x) for x in c_meta["offs_81"]]
    m_r14 = np.array([[1 <= round(math.hypot(du, dv)) <= 4 for du in range(-6, 7)] for dv in range(-6, 7)])
    m_r14_81 = np.array([1 <= round(math.hypot(du, dv)) <= 4 for (dv, du) in offs_81])

    d344_full = json.loads((EV100_DIR / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
    d344_aa = json.loads((EV100_DIR / "aa_ablation_4f_20261127.json").read_text(encoding="utf-8"))
    d322_eval = json.loads((EV100_DIR / "focus_32220_eval.json").read_text(encoding="utf-8"))
    d356_eval = json.loads((EV100_DIR / "focus_32560_eval.json").read_text(encoding="utf-8"))
    aa_map = {r["pos"]: r for r in d344_aa}
    r344_map = {r["pos"]: r for r in d344_full["records"]}
    r322_map = {r["pos"]: r for r in d322_eval["records"]}
    r356_map = {r["pos"]: r for r in d356_eval["records"]}

    per_ds_results: dict[str, dict[str, dict]] = {}
    for ds_name in ("focus_32344", "focus_32220", "focus_32560"):
        ds_m = c_meta["datasets"][ds_name]
        npz_d = np.load(cache_dir / ds_m["npz_file"])
        ep_all, en_all, d2d_all = npz_d["esf_pos"], npz_d["esf_neg"], npz_d["d2d_cent"]
        st_out: dict[str, dict] = {}
        print(f"[eval_100m] Inverting {ds_name} (n={len(ds_m['stations'])}) across {len(METHOD_SPECS)} specs...", flush=True)
        for s_rec in ds_m["stations"]:
            ci = int(s_rec["cache_idx"])
            pos = s_rec["pos"]
            rin, rout = float(s_rec["r_in"]), float(s_rec["r_out_est"])
            rec_res = {
                "pos": pos, "z": float(s_rec["z_apd2"]), "u": float(s_rec["cx"]), "v": float(s_rec["cy"]),
                "r_in": rin, "r_out": rout, "exp_ms": float(s_rec["exp_ms"]),
                "D_2d_cent_r1_4": float(np.nanmedian(d2d_all[ci][m_r14])),
                "models": {},
            }
            for mkey, lname, we, wl, fhb, mr, tm in METHOD_SPECS:
                rec_res["models"][mkey] = invert_station_trough_mle(
                    libs[lname], s_grid, ep_all[ci], en_all[ci], rin, rout,
                    w_esf=we, w_lsf=wl, free_hb=fhb, max_r=mr, trough_margin_px=tm,
                )
            st_out[pos] = rec_res
        per_ds_results[ds_name] = st_out
        print(f"  done {ds_name} ({time.time()-t0:.1f}s)", flush=True)

    # 5x1f burst slice evaluation on 32220_vis & 32560_vis
    PF_METHODS = [
        ("P1_gap_sa_lsf",         "P1_gap_sa",     0.0, 1.0, False),
        ("P1_gap_sa_lsf_fhb",     "P1_gap_sa",     0.0, 1.0, True),
        ("P2_gap_rim_sa_lsf_fhb", "P2_gap_rim_sa", 0.0, 1.0, True),
        ("P2_gap_rim_sa_jnt_fhb", "P2_gap_rim_sa", 0.5, 0.5, True),
        ("E_phys_lsf",            "E_phys",        0.0, 1.0, False),
        ("E_linf_lsf",            "E_linf",        0.0, 1.0, False),
    ]
    pf_eval: dict[str, dict] = {}
    for ds_name, excl in [("focus_32220", EXCL_32220), ("focus_32560", EXCL_32560)]:
        ds_m = c_meta["datasets"][ds_name]
        npz_d = np.load(cache_dir / ds_m["npz_file"])
        pf_pos, pf_neg, pf_d2d = npz_d["pf_pos_81"], npz_d["pf_neg_81"], npz_d["pf_d2d_81"]
        vis_recs = [s for s in ds_m["stations"] if s["pos"] not in excl]
        print(f"[eval_100m] Inverting 5x1f burst slices on {ds_name} (n_vis={len(vis_recs)})...", flush=True)
        ds_pf = {m[0]: {s["pos"]: [] for s in vis_recs} for m in PF_METHODS}
        ds_pf["D_2d_cent_r1_4"] = {s["pos"]: [] for s in vis_recs}
        for s_rec in vis_recs:
            ci = int(s_rec["cache_idx"])
            pos = s_rec["pos"]
            rin, rout = float(s_rec["r_in"]), float(s_rec["r_out_est"])
            for fk in range(5):
                ds_pf["D_2d_cent_r1_4"][pos].append(float(np.nanmedian(pf_d2d[ci, fk][m_r14_81])))
                for mkey, lname, we, wl, fhb in PF_METHODS:
                    iv = invert_station_trough_mle(
                        libs[lname], s_grid, pf_pos[ci, fk], pf_neg[ci, fk], rin, rout,
                        w_esf=we, w_lsf=wl, free_hb=fhb, max_r=5.05, trough_margin_px=0.20, view_subset_81=offs_81,
                    )
                    ds_pf[mkey][pos].append(iv["D_hat"])
        pf_eval[ds_name] = ds_pf

    # Frozen station sets
    pos_344_full45 = [r["pos"] for r in d344_full["records"] if r["is_clean"]]
    pos_344_cln22 = [r["pos"] for r in d344_full["records"] if r["is_clean"] and r["lidar"]["z_apd2_med_m"] >= 89.5]
    pos_344_edge0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0]
    pos_344_both0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0 and r344_map[p]["sat"]["disc_sat_pct"] == 0]
    pos_344_sat27 = [ar["pos"] for ar in d344_aa if ar["z"] >= 89.5]

    pos_322_vis = [r["pos"] for r in d322_eval["records"] if r["pos"] not in EXCL_32220 and r["est"].get("aa0_81") is not None]
    pos_322_auto = [r["pos"] for r in d322_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_322_no003 = [p for p in pos_322_vis if p != "pos_003"]
    pos_322_no019 = [p for p in pos_322_vis if p != "pos_019"]

    pos_356_vis = [r["pos"] for r in d356_eval["records"] if r["pos"] not in EXCL_32560 and r["est"].get("aa0_81") is not None]
    pos_356_auto = [r["pos"] for r in d356_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_356_no14 = [p for p in pos_356_vis if p != "pos_014"]
    pos_356_no14_15 = [p for p in pos_356_vis if p not in ("pos_014", "pos_015")]

    def _get_series(ds_name: str, pos_list: list[str], est_name: str):
        zs, ds, us, vs = [], [], [], []
        n_bnd, esf_r, lsf_r = 0, [], []
        for p in pos_list:
            rec = per_ds_results[ds_name][p]
            zs.append(rec["z"]); us.append(rec["u"]); vs.append(rec["v"])
            if est_name == "D_2d_cent_r1_4":
                ds.append(rec["D_2d_cent_r1_4"])
            elif est_name == "aa0_81":
                if ds_name == "focus_32344":
                    ds.append(float(aa_map[p]["aa0_81_full"]) if p in aa_map else float(r344_map[p]["est"]["EP_disk5_81v"]))
                elif ds_name == "focus_32220":
                    ds.append(float(r322_map[p]["est"]["aa0_81"]))
                else:
                    ds.append(float(r356_map[p]["est"]["aa0_81"]))
            elif est_name == "aa080_81_hp":
                if ds_name == "focus_32344":
                    ds.append(float(r344_map[p]["est"]["EP_disk5_81v_hp"]))
                elif ds_name == "focus_32220":
                    ds.append(float(r322_map[p]["est"]["aa080_81_hp"]))
                else:
                    ds.append(float(r356_map[p]["est"]["aa080_81_hp"]))
            elif est_name == "EP_disk5_81v":
                ds.append(float(r344_map[p]["est"]["EP_disk5_81v"]))
            elif est_name == "IndepCtr_mean":
                if ds_name == "focus_32344":
                    ds.append(float(r344_map[p]["est"]["IndepCtr_mean"]))
                elif ds_name == "focus_32220":
                    ds.append(float(r322_map[p]["est"]["IndepCtr_mean"]))
                else:
                    ds.append(float(r356_map[p]["est"]["IndepCtr_mean"]))
            else:
                mo = rec["models"][est_name]
                ds.append(float(mo["D_hat"]))
                if mo["hit_boundary"]:
                    n_bnd += 1
                esf_r.append(float(mo["esf_rmse"]))
                lsf_r.append(float(mo["lsf_rmse"]))
        return (
            np.array(zs), np.array(ds), np.array(us), np.array(vs), n_bnd,
            (float(np.mean(esf_r)) if esf_r else float("nan")),
            (float(np.mean(lsf_r)) if lsf_r else float("nan")),
        )

    est_list_100m = ["aa0_81", "aa080_81_hp", "IndepCtr_mean", "D_2d_cent_r1_4"] + [m[0] for m in METHOD_SPECS]
    datasets_100m = [
        ("32220_vis(n=15)", "focus_32220", pos_322_vis),
        ("32220_auto(n=17)", "focus_32220", pos_322_auto),
        ("32220_no003(n=14)", "focus_32220", pos_322_no003),
        ("32220_no019(n=14)", "focus_32220", pos_322_no019),
        ("32344_clean(n=22)", "focus_32344", pos_344_cln22),
        ("32344_edge0(n=19)", "focus_32344", pos_344_edge0),
        ("32344_both0(n=11)", "focus_32344", pos_344_both0),
        ("32344_incl_sat(n=27)", "focus_32344", pos_344_sat27),
        ("32560_vis(n=14)", "focus_32560", pos_356_vis),
        ("32560_auto(n=13)", "focus_32560", pos_356_auto),
        ("32560_no14(n=13)", "focus_32560", pos_356_no14),
        ("32560_no14_15(n=12)", "focus_32560", pos_356_no14_15),
    ]

    summary: dict = {
        "protocol_note": "Forward models & target border ratio alpha_border calibrated strictly on 2026-11-27 30.60 m 31-step scan (zero 100 m data). Evaluated on frozen 2026-11-27 100 m station sets with shared center-view contrast span_0 and per-arc black-ring trough masking.",
        "models_100m": {},
        "fullrange_32344": {},
        "single_frame_vs_burst": {},
        "repeatability": {},
        "uv_confound": {},
        "cross_focus_summary": {},
        "per_station_32344_full45": [],
        "per_station_32220_vis": [],
        "per_station_32560_vis": [],
    }

    for dlabel, ds_name, plist in datasets_100m:
        summary["models_100m"][dlabel] = {}
        for ek in est_list_100m:
            zs, ds, us, vs, nb, er, lr = _get_series(ds_name, plist, ek)
            res_e = eval_lodo_and_split(zs, ds, plist)
            res_e["n_boundary_hits"] = nb
            if math.isfinite(er):
                res_e["mean_esf_rmse"] = round(er, 5)
                res_e["mean_lsf_rmse"] = round(lr, 5)
            summary["models_100m"][dlabel][ek] = res_e
        if dlabel in ("32220_vis(n=15)", "32344_clean(n=22)", "32560_vis(n=14)"):
            summary["uv_confound"][dlabel] = {}
            for ek in ("aa0_81", "D_2d_cent_r1_4", "P1_gap_sa_lsf", "P1_gap_sa_lsf_fhb", "P2_gap_rim_sa_jnt_fhb", "P1_gap_sa_esf", "E_phys_lsf", "E_linf_lsf"):
                zs, ds, us, vs, _, _, _ = _get_series(ds_name, plist, ek)
                summary["uv_confound"][dlabel][ek] = check_uv_confound(zs, ds, us, vs)

    # Full-range 32344 (n=45 clean, 15.7-117.5 m; AND n=36 Z>=25 m strictly inside 30.60 m span!)
    pos_344_ge25 = [p for p in pos_344_full45 if per_ds_results["focus_32344"][p]["z"] >= 25.0]
    pos_344_out = [p for p in pos_344_full45 if r344_map[p]["leg"] == "outbound"]
    full_est = [
        "EP_disk5_81v", "aa080_81_hp", "IndepCtr_mean", "D_2d_cent_r1_4",
        "P_chrome_lsf", "P1_step_only_lsf", "P0_gap_lsf", "P1_gap_sa_lsf", "P2_gap_rim_sa_lsf",
        "P1_gap_sa_lsf_fhb", "P2_gap_rim_sa_lsf_fhb", "P1_gap_sa_esf", "P1_gap_sa_esf_fhb", "P2_gap_rim_sa_jnt_fhb",
        "E_phys_lsf", "E_linf_lsf",
    ]
    for ek in full_est:
        zs45, ds45, _, _, nb45, er45, lr45 = _get_series("focus_32344", pos_344_full45, ek)
        zs25, ds25, _, _, nb25, _, _ = _get_series("focus_32344", pos_344_ge25, ek)
        zso, dso, _, _, _, _, _ = _get_series("focus_32344", pos_344_out, ek)

        def _seg(zv, dv, lo, hi):
            m = (zv >= lo) & (zv < hi)
            if int(m.sum()) < 3:
                return None
            A, C0, seA, rmsd, r2 = fit_lin(zv[m], dv[m])
            return {"n": int(m.sum()), "A": round(A, 3), "se_A": round(seA, 3), "R2": round(r2, 4), "rmsD": round(rmsd, 5)}

        ev45 = eval_lodo_and_split(zs45, ds45, pos_344_full45)
        ev25 = eval_lodo_and_split(zs25, ds25, pos_344_ge25)
        A_g25, C_g25, *_ = fit_lin(zs25, ds25)
        m_far25 = zs25 >= 89.5
        e_far_g25 = A_g25 / (ds25[m_far25] - C_g25) - zs25[m_far25]
        A_g45, C_g45, *_ = fit_lin(zs45, ds45)
        m_far45 = zs45 >= 89.5
        e_far_g45 = A_g45 / (ds45[m_far45] - C_g45) - zs45[m_far45]

        m_tr25 = (zs25 >= 25.0) & (zs25 < 75.0)
        A_m25, C_m25, *_ = fit_lin(zs25[m_tr25], ds25[m_tr25])
        e_mid25 = A_m25 / (ds25[m_far25] - C_m25) - zs25[m_far25]

        m_tr15 = (zs45 >= 15.0) & (zs45 < 75.0)
        A_m15, C_m15, *_ = fit_lin(zs45[m_tr15], ds45[m_tr15])
        e_mid15 = A_m15 / (ds45[m_far45] - C_m15) - zs45[m_far45]

        s_mid = _seg(zs45, ds45, 35.0, 72.0)
        s_far = _seg(zs45, ds45, 89.5, 120.0)
        summary["fullrange_32344"][ek] = {
            "n_45_boundary_hits": nb45,
            "n_ge25_boundary_hits": nb25,
            "mean_esf_rmse_45": round(er45, 5) if math.isfinite(er45) else None,
            "mean_lsf_rmse_45": round(lr45, 5) if math.isfinite(lr45) else None,
            "global_45": {k: ev45[k] for k in ("n", "A", "se_A_ols_nominal", "R2", "res_D_rms", "lodo_mae_m", "lodo_max_m")},
            "global_ge25": {k: ev25[k] for k in ("n", "A", "se_A_ols_nominal", "R2", "res_D_rms", "lodo_mae_m", "lodo_max_m")},
            "global_45_far22_mae_m": round(float(np.nanmean(np.abs(e_far_g45))), 3),
            "global_ge25_far22_mae_m": round(float(np.nanmean(np.abs(e_far_g25))), 3),
            "train_15_75m_test_90_118m": {
                "n_train": int(m_tr15.sum()), "n_test": int(m_far45.sum()), "A_train": round(A_m15, 3),
                "test_mae_m": round(float(np.nanmean(np.abs(e_mid15))), 3),
                "test_bias_m": round(float(np.nanmean(e_mid15)), 3),
                "test_max_m": round(float(np.nanmax(np.abs(e_mid15))), 3),
            },
            "train_25_75m_test_90_118m": {
                "n_train": int(m_tr25.sum()), "n_test": int(m_far25.sum()), "A_train": round(A_m25, 3),
                "test_mae_m": round(float(np.nanmean(np.abs(e_mid25))), 3),
                "test_bias_m": round(float(np.nanmean(e_mid25)), 3),
                "test_max_m": round(float(np.nanmax(np.abs(e_mid25))), 3),
            },
            "seg_all_15_35m": _seg(zs45, ds45, 15.0, 35.0),
            "seg_all_35_72m": s_mid,
            "seg_all_72_120m": _seg(zs45, ds45, 72.0, 120.0),
            "seg_all_89p5_120m": s_far,
            "seg_outbound_72_120m": _seg(zso, dso, 72.0, 120.0),
            "far_over_mid_slope_ratio": round(s_far["A"] / s_mid["A"], 4) if (s_mid and s_far) else None,
        }

    # Single-frame vs burst
    for dlabel, ds_name, plist in [("32220_vis(n=15)", "focus_32220", pos_322_vis), ("32560_vis(n=14)", "focus_32560", pos_356_vis)]:
        zz = np.array([per_ds_results[ds_name][p]["z"] for p in plist])
        summary["single_frame_vs_burst"][dlabel] = {}
        for mname in [m[0] for m in PF_METHODS] + ["D_2d_cent_r1_4"]:
            a1s, r1s, l1s, le1s = [], [], [], []
            for fk in range(5):
                dk = np.array([pf_eval[ds_name][mname][p][fk] for p in plist])
                Ak, _, _, rmsk, _ = fit_lin(zz, dk)
                ek = lodo_vec(zz, dk)
                a1s.append(Ak); r1s.append(rmsk); l1s.append(float(np.nanmean(np.abs(ek)))); le1s.append(float(np.nanmean(np.abs(ek) <= 1.0)))
            dstd_1f = math.sqrt(sum(4 * float(np.var(pf_eval[ds_name][mname][p], ddof=1)) for p in plist) / (4 * len(plist)))
            A5 = summary["models_100m"][dlabel][mname]["A"]
            summary["single_frame_vs_burst"][dlabel][mname] = {
                "1f_A_mean": round(float(np.mean(a1s)), 3),
                "1f_rmsD_mean": round(float(np.mean(r1s)), 5),
                "1f_lodo_mae_mean_m": round(float(np.mean(l1s)), 3),
                "1f_lodo_mae_minmax_m": [round(min(l1s), 3), round(max(l1s), 3)],
                "1f_le1m_pct": round(100.0 * float(np.mean(le1s)), 1),
                "5f_lodo_mae_m": summary["models_100m"][dlabel][mname]["lodo_mae_m"],
                "1f_Dstd_pooled": round(dstd_1f, 6),
                "1f_Zstd100_m": round(dstd_1f * 10000.0 / abs(A5), 3) if abs(A5) > 1e-6 else None,
            }

    # Near-same-distance repeatability
    rep_groups = {
        "32220_vis(n=15)": ("focus_32220", [["pos_005", "pos_006"], ["pos_010", "pos_011"], ["pos_022", "pos_024"]]),
        "32344_clean(n=22)": ("focus_32344", [["pos_074", "pos_075"], ["pos_064", "pos_065"], ["pos_057", "pos_059", "pos_060"], ["pos_053", "pos_054"]]),
        "32560_vis(n=14)": ("focus_32560", [["pos_006", "pos_007"], ["pos_012", "pos_013"]]),
    }
    for dlabel, (ds_name, grps) in rep_groups.items():
        summary["repeatability"][dlabel] = {}
        dof = sum(len(g) - 1 for g in grps)
        for mname in ("aa0_81", "aa080_81_hp", "D_2d_cent_r1_4", "P1_gap_sa_lsf", "P1_gap_sa_lsf_fhb", "P2_gap_rim_sa_lsf_fhb", "P2_gap_rim_sa_jnt_fhb", "P1_gap_sa_esf", "E_phys_lsf", "E_linf_lsf"):
            A_ref = summary["models_100m"][dlabel][mname]["A"]
            ss = 0.0
            for g in grps:
                _, vals, _, _, _, _, _ = _get_series(ds_name, g, mname)
                ss += (len(g) - 1) * float(np.var(vals, ddof=1))
            dstd = math.sqrt(ss / dof)
            summary["repeatability"][dlabel][mname] = {
                "dof": dof,
                "D_std": round(dstd, 6),
                "Z_std100_m": round(dstd * 10000.0 / abs(A_ref), 3) if abs(A_ref) > 1e-6 else None,
            }

    # Cross-focus summary
    for mname in est_list_100m:
        a322 = summary["models_100m"]["32220_vis(n=15)"][mname]["A"]
        a344 = summary["models_100m"]["32344_clean(n=22)"][mname]["A"]
        a356 = summary["models_100m"]["32560_vis(n=14)"][mname]["A"]
        summary["cross_focus_summary"][mname] = {
            "A_32220": a322, "A_32344": a344, "A_32560": a356,
            "ratio_322_over_356": round(a322 / a356, 3) if abs(a356) > 1e-6 else None,
            "ratio_max_over_min": round(max(a322, a344, a356) / max(min(a322, a344, a356), 1e-6), 3),
            "mae_32220": summary["models_100m"]["32220_vis(n=15)"][mname]["lodo_mae_m"],
            "mae_32344": summary["models_100m"]["32344_clean(n=22)"][mname]["lodo_mae_m"],
            "mae_32560": summary["models_100m"]["32560_vis(n=14)"][mname]["lodo_mae_m"],
            "max_32220": summary["models_100m"]["32220_vis(n=15)"][mname]["lodo_max_m"],
            "max_32344": summary["models_100m"]["32344_clean(n=22)"][mname]["lodo_max_m"],
            "max_32560": summary["models_100m"]["32560_vis(n=14)"][mname]["lodo_max_m"],
            "mae95_32220": summary["models_100m"]["32220_vis(n=15)"][mname]["lodo_95_105_mae_m"],
            "mae95_32344": summary["models_100m"]["32344_clean(n=22)"][mname]["lodo_95_105_mae_m"],
            "mae95_32560": summary["models_100m"]["32560_vis(n=14)"][mname]["lodo_95_105_mae_m"],
        }

    # Per-station dumps
    dump_keys = ["P_chrome_lsf", "P1_step_only_lsf", "P0_gap_lsf", "P1_gap_sa_lsf", "P1_gap_sa_lsf_fhb", "P2_gap_rim_sa_lsf_fhb", "P2_gap_rim_sa_jnt_fhb", "P1_gap_sa_esf", "P1_gap_sa_esf_fhb", "E_phys_lsf", "E_linf_lsf"]
    for key_out, ds_name, plist in [
        ("per_station_32344_full45", "focus_32344", pos_344_full45),
        ("per_station_32220_vis", "focus_32220", pos_322_vis),
        ("per_station_32560_vis", "focus_32560", pos_356_vis),
    ]:
        rows = []
        for p in plist:
            r = per_ds_results[ds_name][p]
            row = {
                "pos": p, "z": round(r["z"], 4), "u": round(r["u"], 2), "v": round(r["v"], 2),
                "r_in": round(r["r_in"], 3), "r_out": round(r["r_out"], 3), "exp_ms": r["exp_ms"],
                "D_2d_cent_r1_4": round(r["D_2d_cent_r1_4"], 5),
            }
            if ds_name == "focus_32344":
                row["leg"] = r344_map[p]["leg"]
                row["aa0_81"] = round(float(aa_map[p]["aa0_81_full"]), 5) if p in aa_map else None
                row["EP_disk5_81v"] = round(float(r344_map[p]["est"]["EP_disk5_81v"]), 5)
                row["aa080_81_hp"] = round(float(r344_map[p]["est"]["EP_disk5_81v_hp"]), 5)
            elif ds_name == "focus_32220":
                row["aa0_81"] = round(float(r322_map[p]["est"]["aa0_81"]), 5)
                row["aa080_81_hp"] = round(float(r322_map[p]["est"]["aa080_81_hp"]), 5)
            else:
                row["aa0_81"] = round(float(r356_map[p]["est"]["aa0_81"]), 5)
                row["aa080_81_hp"] = round(float(r356_map[p]["est"]["aa080_81_hp"]), 5)
            for mk in dump_keys:
                row[mk] = round(float(r["models"][mk]["D_hat"]), 5)
                row[f"{mk}_lsf_rmse"] = round(float(r["models"][mk]["lsf_rmse"]), 5)
                row[f"{mk}_esf_rmse"] = round(float(r["models"][mk]["esf_rmse"]), 5)
            rows.append(row)
        summary[key_out] = rows

    out_json = work_dir / "eval_100m_forward_mle_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CROSS-FOCUS 100 m SUMMARY (32220 n=15 / 32344 n=22 / 32560 n=14) ===")
    print(f"{'Estimator':22s} | {'A_322':>6s} {'A_344':>6s} {'A_356':>6s} {'max/min':>7s} | {'MAE_322':>7s} {'MAE_344':>7s} {'MAE_356':>7s} | {'95-105m (322/344/356)':>22s}")
    for ek, v in summary["cross_focus_summary"].items():
        print(
            f"{ek:22s} | {v['A_32220']:6.2f} {v['A_32344']:6.2f} {v['A_32560']:6.2f} {v['ratio_max_over_min']:7.2f} | "
            f"{v['mae_32220']:7.3f} {v['mae_32344']:7.3f} {v['mae_32560']:7.3f} | "
            f"{v['mae95_32220']:6.3f} / {v['mae95_32344']:6.3f} / {v['mae95_32560']:6.3f}"
        )

    print("\n=== 32344 FULL-RANGE LINEARITY (15.7-117.5 m n=45, Z>=25 m n=38) ===")
    print(f"{'Estimator':22s} | {'A(15-35)':>8s} {'A(35-72)':>8s} {'A(90-118)':>9s} {'far/mid':>7s} | {'R2_38':>7s} {'25-75->far':>10s} {'g38->far':>8s}")
    for ek, v in summary["fullrange_32344"].items():
        a1 = v["seg_all_15_35m"]["A"]
        a2 = v["seg_all_35_72m"]["A"]
        a3 = v["seg_all_89p5_120m"]["A"]
        fr = v["far_over_mid_slope_ratio"]
        print(
            f"{ek:22s} | {a1:8.2f} {a2:8.2f} {a3:9.2f} {fr:7.3f} | "
            f"{v['global_ge25']['R2']:7.4f} {v['train_25_75m_test_90_118m']['test_mae_m']:10.3f} {v['global_ge25_far22_mae_m']:8.3f}"
        )

    _make_figures(work_dir, cal30, summary, per_ds_results, libs, cache_dir, c_meta, s_grid)
    print(f"\n[DONE] Wrote {out_json.name} and diagnostic figures in {time.time()-t0:.1f}s", flush=True)


def _eval_pred_curve(lib: ForwardLibrary, iv: int, iu: int, D_val: float, ds0: float, r_in: float, hb: float, s_eval: np.ndarray) -> np.ndarray:
    u_d = max(0.0, min(float(lib.n_D - 1) - 1e-9, (D_val - lib.d_min) / lib.d_step))
    j = int(math.floor(u_d)); t = u_d - j
    m_d = (1.0 - t) * lib.lib_pos[iv, iu, j, :] + t * lib.lib_pos[iv, iu, j + 1, :]
    e0 = _sample_lib_linear(m_d, s_eval - ds0, lib.s_min, lib.s_step, lib.n_s)
    wb = (lib.alpha_border * r_in) if lib.is_parametric else 0.0
    if abs(hb) > 1e-8 and wb > 1e-4:
        return e0 + hb * (e0 - _sample_lib_linear(m_d, s_eval - ds0 + wb, lib.s_min, lib.s_step, lib.n_s))
    return e0


def _make_figures(work_dir, cal30, summary, per_ds_results, libs, cache_dir, c_meta, s_grid) -> None:
    plt.rcParams.update({"font.size": 8.6, "axes.grid": True, "grid.alpha": 0.25})

    # -------------------------------------------------------------------------
    # Fig 1: 30.60 m Calibration Fit & Local Sensitivity Recovery
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5), dpi=160)
    f_u31 = np.array(cal30["focus_steps_u31"], dtype=np.float64)
    ds30_m = c_meta["datasets"]["scan30m_200mm"]
    npz30 = np.load(cache_dir / ds30_m["npz_file"])
    ep30 = npz30["esf_pos"].astype(np.float64)
    st30 = ds30_m["stations"]
    idx31 = sorted([i for i, s in enumerate(st30) if s.get("is_unique_31", False)], key=lambda i: int(st30[i]["focus_pos"]))

    ax = axes[0, 0]
    lo_b, hi_b = s_grid <= -7.8, s_grid >= 7.8
    rin30 = float(cal30["target_border_30m"]["r_in_30m_px"])
    for fp, col in [(32344, "#1f77b4"), (32555, "#d62728"), (32615, "#2ca02c"), (32800, "#9467bd")]:
        j = int(np.argmin(np.abs(f_u31 - fp)))
        raw_e = ep30[idx31[j], 6, 10, :]
        v_hi, v_lo = float(np.median(raw_e[lo_b])), float(np.median(raw_e[hi_b]))
        obs_n = (raw_e - v_lo) / max(v_hi - v_lo, 1e-6)
        ax.plot(s_grid, obs_n, color=col, lw=1.7, label=f"Obs f={fp}")
        D_p2 = cal30["parametric_models"]["P2_gap_rim_sa"]["D_opt_31"][j]
        pred_p2 = _eval_pred_curve(libs["P2_gap_rim_sa"], 6, 10, D_p2, 0.0, rin30, libs["P2_gap_rim_sa"].h_border_frozen, s_grid)
        ax.plot(s_grid, pred_p2, color=col, lw=1.2, ls="--")
        if fp == 32555:
            D_ch = cal30["parametric_models"]["P_chrome"]["D_opt_31"][j]
            pred_ch = _eval_pred_curve(libs["P_chrome"], 6, 10, D_ch, 0.0, rin30, libs["P_chrome"].h_border_frozen, s_grid)
            ax.plot(s_grid, pred_ch, color="#ff7f0e", lw=1.2, ls=":", label="P_chrome f=32555")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-0.08, 1.32)
    ax.set_xlabel("Radial Edge Coord s (px) [dv=0, du=+4, pos arc]")
    ax.set_ylabel("Normalized ESF(s)")
    ax.set_title("A. 30.60 m ESF Calibration: Obs (solid) vs P2_gap_rim_sa (dashed)")
    ax.legend(fontsize=7.3, ncol=2)

    ax = axes[0, 1]
    mnames = ["P_chrome", "P1_step_only", "P0_gap", "P1_gap_sa", "P2_gap_rim_sa"]
    r5_vals = [cal30["parametric_models"][m]["full_137v_30m_fit"]["rmse_r0_5_mean"] for m in mnames]
    r6_vals = [cal30["parametric_models"][m]["full_137v_30m_fit"]["rmse_r6_mean"] for m in mnames]
    fa_vals = [cal30["parametric_models"][m]["full_137v_30m_fit"]["rmse_full_ap"] for m in mnames]
    x_pos = np.arange(len(mnames)); w = 0.25
    ax.bar(x_pos - w, r5_vals, w, label="r = 0..5 (81v) ESF RMSE")
    ax.bar(x_pos, r6_vals, w, label="r = 6 (56v) ESF RMSE")
    ax.bar(x_pos + w, fa_vals, w, label="Full-aperture ESF RMSE")
    for xi, v1, v2, v3 in zip(x_pos, r5_vals, r6_vals, fa_vals):
        ax.text(xi - w, v1 + 0.001, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(xi, v2 + 0.001, f"{v2:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(xi + w, v3 + 0.001, f"{v3:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x_pos); ax.set_xticklabels(mnames, rotation=12, ha="right")
    ax.set_ylabel("Variable-Projection ESF RMSE (norm units)")
    ax.set_title("B. 30.60 m 31-Step 137-View ESF Fit Error by Model")
    ax.legend(fontsize=7.6)

    ax = axes[1, 0]
    aa_u31 = np.array([st30[i]["est_ref"]["aa0_81"] for i in idx31], dtype=np.float64)
    ax.plot(f_u31, aa_u31, "o-", ms=3.2, lw=1.3, color="#7f7f7f", label="aa0_81 (peak baseline)")
    for mn, col, mk in [("P0_gap", "#1f77b4", "s"), ("P1_gap_sa", "#d62728", "^"), ("P2_gap_rim_sa", "#9467bd", "v"), ("E_phys", "#2ca02c", "d")]:
        sc = cal30["self_consistency_30m"][mn]
        ax.plot(f_u31, sc["D_hat_u31"], marker=mk, ms=3.0, lw=1.3, color=col,
                label=f"{mn} (R2={sc['R2_all']:.4f}, dead/all={sc['dead_over_all_slope_ratio']:.2f})")
    ax.axvspan(32525, 32585, color="#ffcccc", alpha=0.35, label="Low-slope band [32525..32585]")
    ax.set_xlabel("Focus Motor Step (zoom=35150, Z=30.60 m)")
    ax.set_ylabel("Recovered Latent Defocus / Disparity D")
    ax.set_title("C. 30.60 m Self-Consistency Across [32525..32585]")
    ax.legend(fontsize=7.1)

    ax = axes[1, 1]
    fm = 0.5 * (f_u31[:-1] + f_u31[1:]); df = np.diff(f_u31)
    ax.plot(fm, -np.diff(aa_u31) / df * 1e3, "o-", ms=3.0, lw=1.2, color="#7f7f7f", label="aa0_81")
    for mn, col in [("P0_gap", "#1f77b4"), ("P1_gap_sa", "#d62728"), ("P2_gap_rim_sa", "#9467bd"), ("E_phys", "#2ca02c")]:
        dh = np.array(cal30["self_consistency_30m"][mn]["D_hat_u31"])
        ax.plot(fm, -np.diff(dh) / df * 1e3, ".-", ms=3.8, lw=1.3, color=col, label=mn)
    ax.axvspan(32525, 32585, color="#ffcccc", alpha=0.35)
    ax.set_xlabel("Focus Motor Step Midpoint")
    ax.set_ylabel("Local Slope -dD/df (1e-3 / motor step)")
    ax.set_title("D. 30.60 m Local Sensitivity -dD/df Across Focus Scan")
    ax.legend(fontsize=7.6)

    fig.suptitle("Fig 1. 30.60 m Forward-Model Calibration Fit and Inverted Disparity Slope (Zero 100 m Data)", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(work_dir / "fig1_30m_forward_model_fit.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: Blind Focus=32344 Full-Range Linearization (15.7 - 117.5 m)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), dpi=160)
    rows45 = summary["per_station_32344_full45"]
    z45 = np.array([r["z"] for r in rows45]); iz45 = 1.0 / z45

    ax = axes[0]
    for ek, col, mk, lbl in [
        ("EP_disk5_81v", "#7f7f7f", "o", "EP_disk5_81v"),
        ("D_2d_cent_r1_4", "#ff7f0e", "s", "D_2d_cent_r1_4"),
        ("P1_gap_sa_esf", "#d62728", "^", "P1_gap_sa (ESF)"),
        ("P1_gap_sa_lsf", "#9467bd", "v", "P1_gap_sa (LSF)"),
        ("E_linf_lsf", "#2ca02c", "d", "E_linf (LSF, Z>=25m)"),
    ]:
        dv = np.array([r[ek] for r in rows45], dtype=np.float64)
        mask_p = (z45 >= 25.0) if ek.startswith("E_") else np.ones_like(z45, dtype=bool)
        m_mid = (z45 >= 35.0) & (z45 < 72.0)
        Am, Cm, *_ = fit_lin(z45[m_mid], dv[m_mid])
        fr = summary["fullrange_32344"][ek]["far_over_mid_slope_ratio"]
        ax.scatter(iz45[mask_p], dv[mask_p], s=20, color=col, marker=mk, alpha=0.85, label=f"{lbl} (far/mid={fr:.2f})")
        xs = np.linspace(iz45[mask_p].min(), iz45[mask_p].max(), 100)
        ax.plot(xs, Am * xs + Cm, color=col, lw=1.0, ls="--", alpha=0.7)
    ax.set_xlabel("Inverse Distance 1 / Z_APD2 (1/m)")
    ax.set_ylabel("Estimated Disparity / Latent Defocus D")
    ax.set_title("A. 32344 (15.7-117.5 m): D vs 1/Z (dashed = 35-72 m line)")
    ax.legend(fontsize=7.1)

    ax = axes[1]
    m25 = z45 >= 25.0
    m_tr = (z45 >= 25.0) & (z45 < 75.0)
    for ek, col, mk, lbl in [
        ("EP_disk5_81v", "#7f7f7f", "o", "EP_disk5_81v"),
        ("D_2d_cent_r1_4", "#ff7f0e", "s", "D_2d_cent_r1_4"),
        ("P1_gap_sa_esf", "#d62728", "^", "P1_gap_sa (ESF)"),
        ("E_phys_lsf", "#1f77b4", "v", "E_phys (LSF)"),
        ("E_linf_lsf", "#2ca02c", "d", "E_linf (LSF)"),
    ]:
        dv = np.array([r[ek] for r in rows45], dtype=np.float64)
        At, Ct, *_ = fit_lin(z45[m_tr], dv[m_tr])
        err = At / (dv[m25] - Ct) - z45[m25]
        mae_f = summary["fullrange_32344"][ek]["train_25_75m_test_90_118m"]["test_mae_m"]
        ax.plot(z45[m25], err, marker=mk, ms=3.8, ls="none", color=col, label=f"{lbl} (90-118m MAE={mae_f:.2f}m)")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhspan(-1.0, 1.0, color="#d0f0d0", alpha=0.35)
    ax.axvline(75.0, color="k", ls=":", lw=1.0)
    ax.set_xlim(24, 120); ax.set_ylim(-16, 28)
    ax.set_xlabel("LiDAR Z_APD2 (m) [train 25-75 m, blind test >= 89.5 m]")
    ax.set_ylabel("Depth Error Z_pred - Z_APD2 (m)")
    ax.set_title("B. Out-of-Range Extrapolation (Train 25-75 m -> Test 90-118 m)")
    ax.legend(fontsize=7.0)

    ax = axes[2]
    eks_bar = ["EP_disk5_81v", "IndepCtr_mean", "D_2d_cent_r1_4", "P_chrome_lsf", "P1_gap_sa_lsf", "P1_gap_sa_esf", "E_phys_lsf", "E_linf_lsf"]
    x_b = np.arange(len(eks_bar)); wb = 0.25
    a_15 = [summary["fullrange_32344"][e]["seg_all_15_35m"]["A"] if not e.startswith("E_") else 0.0 for e in eks_bar]
    a_35 = [summary["fullrange_32344"][e]["seg_all_35_72m"]["A"] for e in eks_bar]
    a_90 = [summary["fullrange_32344"][e]["seg_all_89p5_120m"]["A"] for e in eks_bar]
    ax.bar(x_b - wb, a_15, wb, label="15-35 m (E_* N/A: >30m span)")
    ax.bar(x_b, a_35, wb, label="35-72 m")
    ax.bar(x_b + wb, a_90, wb, label="90-118 m")
    ax.set_xticks(x_b)
    ax.set_xticklabels([e.replace("EP_disk5_81v", "EP_81v").replace("IndepCtr_mean", "IndepCtr").replace("D_2d_cent_r1_4", "2D_cent") for e in eks_bar], rotation=24, ha="right")
    ax.set_ylabel("Local Slope A = dD / d(1/Z) (px*m)")
    ax.set_title("C. 32344 Piecewise Slopes Across Distance Bands")
    ax.legend(fontsize=7.2)

    fig.suptitle("Fig 2. Blind Focus=32344 Full-Range (15.7-117.5 m) Linearity Under 30.60 m Forward Models", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(work_dir / "fig2_100m_32344_fullrange_linearization.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: Blind 3-Focus 100 m Benchmark (Trough-Masked LSF/ESF Forward MLE)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=160)
    cmp_est = ["aa0_81", "aa080_81_hp", "D_2d_cent_r1_4", "P_chrome_lsf", "P1_step_only_lsf", "P1_gap_sa_lsf", "P1_gap_sa_lsf_fhb", "P2_gap_rim_sa_jnt_fhb", "E_phys_lsf", "E_linf_lsf"]
    lbl_short = ["aa0_81", "aa080_hp", "2D_cent", "P_chrome\n(lsf)", "P1_step\n(lsf)", "P1_gap\n(lsf)", "P1_gap\n(lsf+fhb)", "P2_rim\n(jnt+fhb)", "E_phys\n(lsf)", "E_linf\n(lsf)"]
    x_c = np.arange(len(cmp_est)); wc = 0.25

    ax = axes[0, 0]
    for off, dlab, col in [(-wc, "32220_vis(n=15)", "#1f77b4"), (0.0, "32344_clean(n=22)", "#d62728"), (wc, "32560_vis(n=14)", "#2ca02c")]:
        vals = [summary["models_100m"][dlab][e]["A"] for e in cmp_est]
        ax.bar(x_c + off, vals, wc, color=col, label=dlab)
    ax.set_xticks(x_c); ax.set_xticklabels(lbl_short, fontsize=7.6)
    ax.set_ylabel("90-118 m Slope A (px*m)")
    ax.set_title("A. 90-118 m Local Slopes A Across 3 Focus Steps")
    ax.legend(fontsize=7.6)

    ax = axes[0, 1]
    ymax = 4.4
    for off, dlab, col in [(-wc, "32220_vis(n=15)", "#1f77b4"), (0.0, "32344_clean(n=22)", "#d62728"), (wc, "32560_vis(n=14)", "#2ca02c")]:
        vals = [summary["models_100m"][dlab][e]["lodo_mae_m"] for e in cmp_est]
        ax.bar(x_c + off, vals, wc, color=col, label=dlab)
        for xi, v in zip(x_c + off, vals):
            if v <= ymax - 0.35:
                ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax.set_xticks(x_c); ax.set_xticklabels(lbl_short, fontsize=7.6)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Full-Range LODO MAE (m)")
    ax.set_title("B. 90-118 m LODO MAE (Primary Frozen Station Sets)")
    ax.legend(fontsize=7.6)

    ax = axes[1, 0]
    for dlab, ds_k, col_b, col_m, mk, m_sel, m_lbl in [
        ("32220_vis(n=15)", "focus_32220", "#aec7e8", "#1f77b4", "o", "P1_gap_sa_lsf_fhb", "32220 P1_lsf+fhb"),
        ("32344_clean(n=22)", "focus_32344", "#ff9896", "#d62728", "^", "E_linf_lsf", "32344 E_linf_lsf"),
        ("32560_vis(n=14)", "focus_32560", "#98df8a", "#2ca02c", "s", "P1_gap_sa_lsf_fhb", "32560 P1_lsf+fhb"),
    ]:
        e_aa = summary["models_100m"][dlab]["aa0_81"]["lodo_errors_by_pos"]
        e_m = summary["models_100m"][dlab][m_sel]["lodo_errors_by_pos"]
        ps = sorted(e_aa.keys(), key=lambda p: per_ds_results[ds_k][p]["z"])
        zs = [per_ds_results[ds_k][p]["z"] for p in ps]
        ax.plot(zs, [e_aa[p] for p in ps], marker=mk, ms=3.2, ls=":", lw=1.0, color=col_b, label=f"{dlab[:5]} aa0_81")
        ax.plot(zs, [e_m[p] for p in ps], marker=mk, ms=4.0, ls="-", lw=1.3, color=col_m, label=m_lbl)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhspan(-1.0, 1.0, color="#e0f5e0", alpha=0.35)
    ax.set_xlabel("LiDAR Z_APD2 (m)")
    ax.set_ylabel("LODO Depth Error (m)")
    ax.set_title("C. Per-Station LODO Depth Error Across All 3 Focus Steps")
    ax.legend(fontsize=7.0, ncol=2)

    # Panel D: Clean Trough-Masked 100 m LSF Fit (Obs solid vs Frozen P1_gap_sa_lsf_fhb dashed)
    ax = axes[1, 1]
    lib_p1 = libs["P1_gap_sa"]
    for ds_k, pos_ex, col, lbl in [
        ("focus_32220", "pos_018", "#1f77b4", "32220 pos_018 (100.8m)"),
        ("focus_32344", "pos_066", "#d62728", "32344 pos_066 (100.1m)"),
        ("focus_32560", "pos_006", "#2ca02c", "32560 pos_006 (99.7m)"),
    ]:
        ds_m = c_meta["datasets"][ds_k]
        npz_d = np.load(cache_dir / ds_m["npz_file"])
        ci = next(s["cache_idx"] for s in ds_m["stations"] if s["pos"] == pos_ex)
        rec = per_ds_results[ds_k][pos_ex]
        mo = rec["models"]["P1_gap_sa_lsf_fhb"]
        c_esf = npz_d["esf_pos"][ci, 6, 6].astype(np.float64)
        span0 = max(float(np.median(c_esf[(s_grid >= -5.5) & (s_grid <= -2.2)]) - np.min(c_esf[(s_grid >= 0.8) & (s_grid <= 4.0)])), 1e-4)
        obs_e = npz_d["esf_pos"][ci, 6, 10].astype(np.float64) / span0
        # Find trough cut
        m_tr = (s_grid >= 0.5) & (s_grid <= rec["r_out"] - rec["r_in"] - 1.2)
        s_cut = max(float(s_grid[np.flatnonzero(m_tr)[np.argmin(obs_e[m_tr])]]) - 0.4, 1.5)
        sm = (s_grid >= -5.0) & (s_grid <= s_cut)
        s_ev = s_grid[sm]
        obs_lsf = -np.gradient(obs_e, 0.1)[sm]
        pred_e = _eval_pred_curve(lib_p1, 6, 10, mo["D_hat"], mo["ds0_hat"], rec["r_in"], mo["h_border_hat"], s_grid)
        pred_lsf = -np.gradient(pred_e, 0.1)[sm]
        scale = float(np.dot(pred_lsf, obs_lsf) / max(np.dot(pred_lsf, pred_lsf), 1e-12))
        ax.plot(s_ev, obs_lsf, color=col, lw=1.7, label=f"Obs {lbl}")
        ax.plot(s_ev, scale * pred_lsf, color=col, lw=1.2, ls="--")
    ax.axvline(0.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Radial Edge Coord s (px) [trough-masked clean window, dv=0, du=+4]")
    ax.set_ylabel("Radial Derivative LSF(s) = -d(ESF)/ds")
    ax.set_title("D. 100 m Trough-Masked LSF Fit: Obs (solid) vs P1_gap_sa_lsf_fhb (dashed)")
    ax.legend(fontsize=7.3)

    fig.suptitle("Fig 3. Blind 100 m Three-Focus Benchmark: Trough-Masked 30.60 m Forward-Model MLE", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(work_dir / "fig3_100m_3focus_mle_vs_baselines.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
