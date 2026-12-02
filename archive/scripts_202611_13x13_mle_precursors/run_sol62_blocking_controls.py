"""Paired controls & audits addressing every blocking item from gpt-6.2-sol (xhigh) review.

Runs entirely on P16Gen2 RTX 5000 Ada (same OpenCV 4.13 / SciPy 1.17 / NumPy 2.4 environment as all 10 models):
  1. Control 1 (Blocking #1): gain_single 30.60 m refit sensitivity (0.3333 datasheet nominal vs 0.3535 vs 0.3726 vs 0.4015)
     + 100 m evaluation of the 0.3333 (zero-100m-data datasheet nominal) refitted model.
  2. Control 2 (Blocking #3): Same-optics (`RAW_P1_gap_sa`) continuous 4-tap bilinear paired control:
     applies continuous 4-tap bilinear weights R to forward mean R[W(aE+b)], marginal diagonal variance
     sum_k w_k^2 sigma_k^2, and strict bad-tap rejection (max(bad_tap) > 0), head-to-head vs RAW_P1_gap_sa_pg_r5
     and RAW_P1_fulltarget_r5 (JSON output key `control2_exact_remap_paired` is retained as a legacy key).
  3. Control 3 (Outer-Ring First-Order Check): Invert strictly outer RAW pixels r > 5.05 (zero r <= 5.05 pixels)
     on 32220_vis / 32344_clean / 32560_vis to measure signed dD/d(1/Z) slope independently.
  4. Control 4 (Blocking #4): Full-coarse free_hb vs local-only free_hb check; final-(D_hat, dr_hat) C_wall footprint
     audit across all 51 stations; exact direct non-IRLS heteroscedastic NLL vs 2-step IRLS D_hat check.
  5. Control 5 (Leave-One-Frame-Out Pose Control + Full 29-Station rim_over_in & p999 table).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parents[1] / "scripts" / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import eval_100m_forward_mle as ev1d
import eval_100m_raw_vs_2d_mle as ev2d
import raw_domain_mle_core as core


def _precompute_exact_remap_taps(
    geom: core.LatticeGeometry,
    st_d: dict,
    raw_box_yx: list[int],
    ml_box_yx: list[int],
    max_r_view: float = 5.05,
) -> dict:
    """Compute continuous 4-tap bilinear interpolation coordinates & weights (approx. cv2.remap INTER_LINEAR, which uses fixed-point LUT)."""
    ry0, ry1, rx0, rx1 = [int(v) for v in raw_box_yx]
    mly0, mly1, mlx0, mlx1 = [int(v) for v in ml_box_yx]
    h_raw, w_raw = ry1 - ry0, rx1 - rx0
    h_ml, w_ml = mly1 - mly0, mlx1 - mlx0
    cx_c = geom.cx_up[mly0:mly1, mlx0:mlx1] - float(rx0)
    cy_c = geom.cy_up[mly0:mly1, mlx0:mlx1] - float(ry0)
    views = [(dv, du) for dv in range(-6, 7) for du in range(-6, 7) if math.hypot(du, dv) <= max_r_view]
    nv = len(views)

    # Build exact 4-tap arrays (nv, h_ml, w_ml)
    x0 = np.empty((nv, h_ml, w_ml), dtype=np.int32)
    y0 = np.empty((nv, h_ml, w_ml), dtype=np.int32)
    x1 = np.empty((nv, h_ml, w_ml), dtype=np.int32)
    y1 = np.empty((nv, h_ml, w_ml), dtype=np.int32)
    w00 = np.empty((nv, h_ml, w_ml), dtype=np.float32)
    w01 = np.empty((nv, h_ml, w_ml), dtype=np.float32)
    w10 = np.empty((nv, h_ml, w_ml), dtype=np.float32)
    w11 = np.empty((nv, h_ml, w_ml), dtype=np.float32)

    for k, (dv, du) in enumerate(views):
        du_e, dv_e = -du, -dv
        sx = np.clip(cx_c + du_e * geom.cu[0] + dv_e * geom.ru[0], 0.0, float(w_raw - 1) - 1e-5)
        sy = np.clip(cy_c + du_e * geom.cu[1] + dv_e * geom.ru[1], 0.0, float(h_raw - 1) - 1e-5)
        ix0 = np.floor(sx).astype(np.int32)
        iy0 = np.floor(sy).astype(np.int32)
        fx = (sx - ix0).astype(np.float32)
        fy = (sy - iy0).astype(np.float32)
        x0[k], y0[k] = ix0, iy0
        x1[k], y1[k] = np.minimum(ix0 + 1, w_raw - 1), np.minimum(iy0 + 1, h_raw - 1)
        w00[k] = (1.0 - fy) * (1.0 - fx)
        w01[k] = (1.0 - fy) * fx
        w10[k] = fy * (1.0 - fx)
        w11[k] = fy * fx

    # Compute exact R[Y], R[W], sum w_m^2 var_read_m, strict bad_tap = any of 4 taps bad
    raw_sub = st_d["raw_sub"]
    wm = st_d["white"]
    dvar = st_d["dvar"]
    bad = st_d["bad_raw"]

    y_2d = w00 * raw_sub[y0, x0] + w01 * raw_sub[y0, x1] + w10 * raw_sub[y1, x0] + w11 * raw_sub[y1, x1]
    w_2d = w00 * wm[y0, x0] + w01 * wm[y0, x1] + w10 * wm[y1, x0] + w11 * wm[y1, x1]
    vr_2d = (w00**2) * dvar[y0, x0] + (w01**2) * dvar[y0, x1] + (w10**2) * dvar[y1, x0] + (w11**2) * dvar[y1, x1]
    bad_strict = bad[y0, x0] | bad[y0, x1] | bad[y1, x0] | bad[y1, x1]
    return {
        "views": views, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "w00": w00, "w01": w01, "w10": w10, "w11": w11,
        "y_2d": y_2d, "w_2d": w_2d, "vr_2d": vr_2d, "bad_strict": bad_strict,
    }


def _invert_exact_remap_station(
    st_d: dict,
    taps: dict,
    minfo_raw: dict,
    K_bank_raw_cpu: torch.Tensor,
    region: str,
    alpha_border: float,
    device: torch.device,
    chunk_ch: int = 64,
) -> dict:
    """Invert continuous 4-tap bilinear operator R[W(aE+b)] with diagonal marginal variance sum w_k^2 sigma_k^2."""
    pr = core.OpticalParams(**minfo_raw["params"])
    hb_use = float(minfo_raw["h_border_fit_30m"])
    os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
    h_ml, w_ml, pad_h, pad_w = st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"]
    cxl, cyl, rin, rout, ring_w = st_d["cxl"], st_d["cyl"], st_d["r_in"], st_d["r_out"], st_d["ring_w"]
    cf_5 = st_d["contour_fourier"]
    cs_use = st_d["cross_pose"] if region == "full" else None

    yy, xx = np.mgrid[0:h_ml, 0:w_ml].astype(np.float32)
    dx, dy = xx - cxl, yy - cyl
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    ang_mod = np.abs(((th * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    s_in = min(7.5, 0.48 * rin)
    s_out_raw = min(7.5, max(2.2, ring_w - 0.6)) if ring_w < 10.0 else 7.5

    if region == "circ":
        cp = st_d["cross_pose"]
        ca, sa = math.cos(cp["angle_rad"]), math.sin(cp["angle_rad"])
        uc = (dx - cp["dx"]) * ca + (dy - cp["dy"]) * sa
        vc = -(dx - cp["dx"]) * sa + (dy - cp["dy"]) * ca
        hw, hl = cp["half_w_ratio"] * rin, cp["half_len_ratio"] * rin
        in_cross = ((np.abs(uc) <= hw + 2.2) & (np.abs(vc) <= hl + 2.2)) | ((np.abs(vc) <= hw + 2.2) & (np.abs(uc) <= hl + 2.2))
        sp = (ang_mod >= 14.0) & (~in_cross) & (rr >= rin - s_in) & (rr <= rin + s_out_raw)
    else:
        sp = rr <= rin + s_out_raw

    cand = (~taps["bad_strict"]) & (taps["w_2d"] > 10.0) & sp[None, :, :]
    # Build exact tap-to-RAW mapping for any 2D mask
    mp = st_d["mp"]
    nu = core.RAW_N_U

    def _pack_exact(m_2d: np.ndarray) -> dict:
        vk, ly, lx = np.nonzero(m_2d)
        # 4 tap coordinates in raw_box
        t_y = [taps["y0"][vk, ly, lx], taps["y0"][vk, ly, lx], taps["y1"][vk, ly, lx], taps["y1"][vk, ly, lx]]
        t_x = [taps["x0"][vk, ly, lx], taps["x1"][vk, ly, lx], taps["x0"][vk, ly, lx], taps["x1"][vk, ly, lx]]
        t_w = [taps["w00"][vk, ly, lx], taps["w01"][vk, ly, lx], taps["w10"][vk, ly, lx], taps["w11"][vk, ly, lx]]
        # Gather unique RAW pixels touched by these 4*M taps
        h_raw, w_raw = st_d["raw_sub"].shape
        flat_all = np.concatenate([ty * w_raw + tx for ty, tx in zip(t_y, t_x)])
        uniq_raw, inv_idx = np.unique(flat_all, return_inverse=True)
        ry_u = uniq_raw // w_raw
        rx_u = uniq_raw % w_raw
        m_len = len(vk)
        inv4 = [torch.from_numpy(inv_idx[i * m_len : (i + 1) * m_len].astype(np.int64)).to(device) for i in range(4)]
        tw4 = [torch.from_numpy(tw.astype(np.float32)).to(device) for tw in t_w]

        # RAW bilinear angular lookup for uniq_raw
        du_u = mp["du"][ry_u, rx_u]
        dv_u = mp["dv"][ry_u, rx_u]
        ly_u = np.clip(mp["ly"][ry_u, rx_u], 0, h_ml - 1)
        lx_u = np.clip(mp["lx"][ry_u, rx_u], 0, w_ml - 1)
        gu = np.clip((du_u.astype(np.float64) - core.RAW_U_MIN) / core.RAW_U_STEP, 0.0, float(nu - 1) - 1e-6)
        gv = np.clip((dv_u.astype(np.float64) - core.RAW_U_MIN) / core.RAW_U_STEP, 0.0, float(nu - 1) - 1e-6)
        iu0, iv0 = np.floor(gu).astype(np.int64), np.floor(gv).astype(np.int64)
        fu, fv = (gu - iu0).astype(np.float32), (gv - iv0).astype(np.float32)
        g00, g01, g10, g11 = iv0 * nu + iu0, iv0 * nu + (iu0 + 1), (iv0 + 1) * nu + iu0, (iv0 + 1) * nu + (iu0 + 1)
        uniq_ch = np.unique(np.concatenate([g00, g01, g10, g11]))
        lut = np.full(nu * nu, -1, dtype=np.int64)
        lut[uniq_ch] = np.arange(len(uniq_ch), dtype=np.int64)
        return {
            "y": torch.from_numpy(taps["y_2d"][m_2d].astype(np.float32)).to(device),
            "W_2d": torch.from_numpy(taps["w_2d"][m_2d].astype(np.float32)).to(device),
            "vr_2d": torch.from_numpy(taps["vr_2d"][m_2d].astype(np.float32)).to(device),
            "W_raw": torch.from_numpy(st_d["white"][ry_u, rx_u].astype(np.float32)).to(device),
            "ly_u": torch.from_numpy(ly_u.astype(np.int64)).to(device),
            "lx_u": torch.from_numpy(lx_u.astype(np.int64)).to(device),
            "c00": torch.from_numpy(lut[g00]).to(device), "c01": torch.from_numpy(lut[g01]).to(device),
            "c10": torch.from_numpy(lut[g10]).to(device), "c11": torch.from_numpy(lut[g11]).to(device),
            "w00_u": torch.from_numpy((1.0 - fv) * (1.0 - fu)).to(device),
            "w01_u": torch.from_numpy((1.0 - fv) * fu).to(device),
            "w10_u": torch.from_numpy(fv * (1.0 - fu)).to(device),
            "w11_u": torch.from_numpy(fv * fu).to(device),
            "inv4": inv4, "tw4": tw4,
            "active_ch_cpu": torch.from_numpy(uniq_ch.astype(np.int64)),
            "n_pix": m_len,
        }

    def _eval_exact_2d_loss(pk: dict, E_raw_u: torch.Tensor, n_irls: int = 2) -> tuple[float, float, float]:
        # Exact forward mean: a * R[W * E_raw] + b * R[W]
        WE_raw = pk["W_raw"] * E_raw_u
        R_WE = (
            pk["tw4"][0] * WE_raw[pk["inv4"][0]]
            + pk["tw4"][1] * WE_raw[pk["inv4"][1]]
            + pk["tw4"][2] * WE_raw[pk["inv4"][2]]
            + pk["tw4"][3] * WE_raw[pk["inv4"][3]]
        )
        X = torch.stack([R_WE, pk["W_2d"]], dim=1)
        y = pk["y"]
        vr = pk["vr_2d"]
        ge = st_d["gain_eff"]
        # Initial variance using observed y with sum w_m^2 factor
        sum_w2 = pk["tw4"][0] ** 2 + pk["tw4"][1] ** 2 + pk["tw4"][2] ** 2 + pk["tw4"][3] ** 2
        v = torch.clamp(vr + ge * sum_w2 * torch.clamp(y, min=0.0), min=1.0)
        eye2 = 1e-7 * torch.eye(2, device=device)
        for _ in range(n_irls + 1):
            w_inv = 1.0 / v
            Xw = X * w_inv[:, None]
            beta = torch.linalg.solve(Xw.T @ X + eye2, Xw.T @ y)
            a_v = float(max(beta[0].item(), 1e-6))
            b_v = float(beta[1].item())
            mu_raw_u = pk["W_raw"] * (a_v * E_raw_u + b_v)
            shot_raw = ge * torch.clamp(mu_raw_u, min=0.0)
            v_shot_2d = (
                (pk["tw4"][0] ** 2) * shot_raw[pk["inv4"][0]]
                + (pk["tw4"][1] ** 2) * shot_raw[pk["inv4"][1]]
                + (pk["tw4"][2] ** 2) * shot_raw[pk["inv4"][2]]
                + (pk["tw4"][3] ** 2) * shot_raw[pk["inv4"][3]]
            )
            v = torch.clamp(vr + v_shot_2d, min=1.0)
        mu_2d = a_v * R_WE + b_v * pk["W_2d"]
        r = y - mu_2d
        loss = float(torch.mean(0.5 * ((r * r) / v + torch.log(v))).item())
        return loss, a_v, b_v

    def _sample_u(Ea: torch.Tensor, pk: dict) -> torch.Tensor:
        ly, lx = pk["ly_u"], pk["lx_u"]
        return (
            pk["w00_u"] * Ea[pk["c00"], ly, lx]
            + pk["w01_u"] * Ea[pk["c01"], ly, lx]
            + pk["w10_u"] * Ea[pk["c10"], ly, lx]
            + pk["w11_u"] * Ea[pk["c11"], ly, lx]
        )

    T_s0, T_b0 = core.render_2d_target_gpu(
        h_ml, w_ml, cxl, cyl, rin, pr.sigma_edge_px, alpha_border=alpha_border, contour_fourier=cf_5,
        cross_spec=cs_use, os_factor=os_u, device=device,
    )
    T_c0 = T_s0 + hb_use * T_b0
    coarse_idx = list(range(0, ev2d.D_DENSE_N, ev2d.COARSE_STRIDE))
    if coarse_idx[-1] != ev2d.D_DENSE_N - 1:
        coarse_idx.append(ev2d.D_DENSE_N - 1)

    # Pass 1: core coarse for cwall
    m_core = cand & (rr <= rin + 1.5)[None, :, :]
    pk_core = _pack_exact(m_core)
    best_c = (1e30, coarse_idx[0])
    for jd in coarse_idx:
        Kc = ev2d._get_K_flat_slice(K_bank_raw_cpu, jd, pk_core["active_ch_cpu"], device)
        Ea = ev2d._convolve_active_chunked_gpu(T_c0, Kc, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=chunk_ch)
        lv, _, _ = _eval_exact_2d_loss(pk_core, _sample_u(Ea, pk_core), n_irls=1)
        if lv < best_c[0]:
            best_c = (lv, jd)
    D_init = float(ev2d.D_DENSE_GRID[best_c[1]])

    # Exact R[C_wall] mask (propagate through exact 4-tap remap!)
    pk_cand = _pack_exact(cand)
    T_wall_inv, _ = core.render_2d_target_gpu(h_ml, w_ml, cxl, cyl, rout - 0.5, 0.25, 0.0, os_factor=os_u, device=device)
    T_wall = 1.0 - T_wall_inv
    cw_max = np.zeros(pk_cand["n_pix"], dtype=np.float32)
    for Db in (D_init - 0.15, D_init + 0.15):
        Kb = ev2d._get_K_flat_interp(K_bank_raw_cpu, Db, pk_cand["active_ch_cpu"], device)
        Ea = ev2d._convolve_active_chunked_gpu(T_wall, Kb, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=chunk_ch)
        eu = _sample_u(Ea, pk_cand)
        cw_2d = (
            pk_cand["tw4"][0] * eu[pk_cand["inv4"][0]]
            + pk_cand["tw4"][1] * eu[pk_cand["inv4"][1]]
            + pk_cand["tw4"][2] * eu[pk_cand["inv4"][2]]
            + pk_cand["tw4"][3] * eu[pk_cand["inv4"][3]]
        ).cpu().numpy()
        cw_max = np.maximum(cw_max, cw_2d)
    m_fin = np.zeros_like(cand, dtype=bool)
    m_fin[cand] = cw_max <= 0.02
    pk = _pack_exact(m_fin)

    # Pass 2a coarse
    best_f = (1e30, coarse_idx[0])
    for jd in coarse_idx:
        Kc = ev2d._get_K_flat_slice(K_bank_raw_cpu, jd, pk["active_ch_cpu"], device)
        Ea = ev2d._convolve_active_chunked_gpu(T_c0, Kc, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=chunk_ch)
        lv, _, _ = _eval_exact_2d_loss(pk, _sample_u(Ea, pk), n_irls=1)
        if lv < best_f[0]:
            best_f = (lv, jd)
    jc = best_f[1]
    j_lo, j_hi = max(0, jc - 6), min(ev2d.D_DENSE_N - 1, jc + 6)
    e_loc = {}
    for jj in range(j_lo, j_hi + 1):
        Kj = ev2d._get_K_flat_slice(K_bank_raw_cpu, jj, pk["active_ch_cpu"], device)
        Ea = ev2d._convolve_active_chunked_gpu(T_c0, Kj, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=chunk_ch)
        e_loc[jj] = _sample_u(Ea, pk)

    def _opt_D(emap, lo_i, hi_i):
        def _ev(Dv):
            u = max(float(lo_i), min(float(hi_i) - 1e-6, (Dv - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
            j = int(math.floor(u)); t = float(u - j)
            return _eval_exact_2d_loss(pk, (1.0 - t) * emap[j] + t * emap[j + 1], n_irls=2)[0]
        r = minimize_scalar(_ev, bounds=(float(ev2d.D_DENSE_GRID[lo_i]), float(ev2d.D_DENSE_GRID[hi_i])), method="bounded", options={"xatol": 2e-4, "maxiter": 16})
        return float(r.x)

    D1 = _opt_D(e_loc, j_lo, j_hi)
    # dr refinement
    K1 = ev2d._get_K_flat_interp(K_bank_raw_cpu, D1, pk["active_ch_cpu"], device)
    K1_fft = ev2d._psf_active_to_fft_chunked_gpu(K1, pad_h, pad_w, kr_u, chunk_ch=chunk_ch)

    def _ev_dr(drv):
        cf_sh = (cf_5[0] + drv, cf_5[1], cf_5[2], cf_5[3], cf_5[4])
        Ts, Tb = core.render_2d_target_gpu(h_ml, w_ml, cxl, cyl, rin, pr.sigma_edge_px, alpha_border=alpha_border, contour_fourier=cf_sh, cross_spec=cs_use, os_factor=os_u, device=device)
        Ea = ev2d._convolve_with_cached_Kfft_chunked(Ts + hb_use * Tb, K1_fft, h_ml, w_ml, pad_h, pad_w, os_u, chunk_ch=chunk_ch)
        return _eval_exact_2d_loss(pk, _sample_u(Ea, pk), n_irls=2)[0]

    rr_opt = minimize_scalar(_ev_dr, bounds=(-0.7, 0.7), method="bounded", options={"xatol": 2e-3, "maxiter": 9})
    dr_hat = float(rr_opt.x)
    cf_fin = (cf_5[0] + dr_hat, cf_5[1], cf_5[2], cf_5[3], cf_5[4])
    Ts_f, Tb_f = core.render_2d_target_gpu(h_ml, w_ml, cxl, cyl, rin, pr.sigma_edge_px, alpha_border=alpha_border, contour_fourier=cf_fin, cross_spec=cs_use, os_factor=os_u, device=device)
    Tc_f = Ts_f + hb_use * Tb_f
    j1 = int(round((D1 - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
    j2_lo, j2_hi = max(0, j1 - 3), min(ev2d.D_DENSE_N - 1, j1 + 3)
    e2 = {}
    for jj in range(j2_lo, j2_hi + 1):
        Kj = ev2d._get_K_flat_slice(K_bank_raw_cpu, jj, pk["active_ch_cpu"], device)
        Ea = ev2d._convolve_active_chunked_gpu(Tc_f, Kj, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=chunk_ch)
        e2[jj] = _sample_u(Ea, pk)
    D_hat = _opt_D(e2, j2_lo, j2_hi)
    return {"D_hat": round(D_hat, 6), "dr_hat": round(dr_hat, 4), "n_pix": pk["n_pix"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ev100-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_per_process_memory_fraction(0.60, device=0)
    work_dir = pathlib.Path(args.work_dir)
    cache_dir = pathlib.Path(args.cache_dir)
    ev100_dir = pathlib.Path(args.ev100_dir)

    cal30 = json.loads((work_dir / "calibration_30m_raw_and_2d.json").read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "raw_roi_meta.json").read_text(encoding="utf-8"))
    masters = np.load(cache_dir / meta["masters_file"])
    geom = core.LatticeGeometry(masters["mla_centers_ideal"])
    bl_offset = float(meta["dark_bl_offset_adu"])
    gain_single = float(cal30["noise_model"]["gain_single_adu_per_e"])
    alpha_border = float(cal30["target_border_30m"]["alpha_border_w_over_rin"])
    cross_ratios = (
        float(cal30["target_crosshair_30m"]["half_w_ratio"]),
        float(cal30["target_crosshair_30m"]["half_len_ratio"]),
    )
    st_meta_map = {(s["dataset"], s["pos"]): s for s in meta["stations"]}

    d344_full = json.loads((ev100_dir / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
    d322_eval = json.loads((ev100_dir / "focus_32220_eval.json").read_text(encoding="utf-8"))
    d356_eval = json.loads((ev100_dir / "focus_32560_eval.json").read_text(encoding="utf-8"))
    pos_344_cln22 = [r["pos"] for r in d344_full["records"] if r["is_clean"] and r["lidar"]["z_apd2_med_m"] >= 89.5]
    pos_322_vis = [r["pos"] for r in d322_eval["records"] if r["pos"] not in ev1d.EXCL_32220 and r["est"].get("aa0_81") is not None]
    pos_356_vis = [r["pos"] for r in d356_eval["records"] if r["pos"] not in ev1d.EXCL_32560 and r["est"].get("aa0_81") is not None]

    # Load main 51 stations (32220_vis 15 + 32344_clean 22 + 32560_vis 14)
    st_51_list = [("focus_32220", p) for p in pos_322_vis] + [("focus_32344", p) for p in pos_344_cln22] + [("focus_32560", p) for p in pos_356_vis]
    prep51 = {}
    for ds, p in st_51_list:
        st_m = st_meta_map[(ds, p)]
        npz = np.load(cache_dir / st_m["rel_file"])
        if "raw_frames" in npz:
            fr = npz["raw_frames"]
            img, sm, nf = fr.mean(axis=0, dtype=np.float32), (fr >= 4095).any(axis=0), int(fr.shape[0])
        else:
            rf = npz["raw_frame"]
            img, sm, nf = rf.astype(np.float32), (rf >= 4095), 1
        prep51[(ds, p)] = ev2d._prepare_station_data(st_m, img, sm, nf, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=False)

    # Build RAW_P1_gap_sa dense bank
    minfo_raw = cal30["models"]["RAW_P1_gap_sa"]
    pr_raw = core.OpticalParams(**minfo_raw["params"])
    crn_hi = core.GPUCommonRandomRays(4_000_000, geom.pix_um, dev, seed=1234)
    tr_raw = core.trace_rays_gpu(crn_hi, pr_raw)
    K4_raw = torch.stack([core.build_2d_psf_grid_gpu(tr_raw, float(Dv), mode="raw", k_rad=core.K_RAD, os_factor=4).reshape(-1, 2*core.K_RAD+1, 2*core.K_RAD+1).to(torch.float16).cpu() for Dv in ev2d.D_DENSE_GRID], dim=0)
    del tr_raw
    torch.cuda.empty_cache()

    out = {"env": {"cv2": cv2.__version__, "numpy": np.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}

    # === CONTROL 2: Exact Same-Optics, Same-Pose, Exact-cv2.remap-Operator Paired Control ===
    print("[ctrl2] Running exact 4-tap remap paired control on 51 stations + 32220 5x1f...", flush=True)
    t_c2 = time.time()
    c2_res = {"focus_32220": {}, "focus_32344": {}, "focus_32560": {}}
    for ds, p in st_51_list:
        st_m = st_meta_map[(ds, p)]
        st_d = prep51[(ds, p)]
        taps = _precompute_exact_remap_taps(geom, st_d, st_m["raw_box_yx"], st_m["ml_box_yx"], max_r_view=5.05)
        c2_res[ds][p] = {
            "circ_r5": _invert_exact_remap_station(st_d, taps, minfo_raw, K4_raw, "circ", alpha_border, dev),
            "full_r5": _invert_exact_remap_station(st_d, taps, minfo_raw, K4_raw, "full", alpha_border, dev),
        }
    c2_summary = {}
    for reg_k in ("circ_r5", "full_r5"):
        c2_summary[reg_k] = {}
        for dlab, ds, pl in [("32220_vis(n=15)", "focus_32220", pos_322_vis), ("32344_clean(n=22)", "focus_32344", pos_344_cln22), ("32560_vis(n=14)", "focus_32560", pos_356_vis)]:
            zs = np.array([prep51[(ds, p)]["z"] for p in pl])
            dv = np.array([c2_res[ds][p][reg_k]["D_hat"] for p in pl])
            ev_s = ev1d.eval_lodo_and_split(zs, dv, pl)
            c2_summary[reg_k][dlab] = {k: ev_s[k] for k in ("A", "lodo_mae_m", "lodo_max_m", "lodo_95_105_mae_m", "R2")}
    # Also 32220 5x1f for exact-remap circ_r5 & full_r5
    c2_pf = {"circ_r5": {p: [] for p in pos_322_vis}, "full_r5": {p: [] for p in pos_322_vis}}
    for p in pos_322_vis:
        st_m = st_meta_map[("focus_32220", p)]
        frames = np.load(cache_dir / st_m["rel_file"])["raw_frames"]
        for fk in range(5):
            fr_k = frames[fk]
            sdk = ev2d._prepare_station_data(st_m, fr_k.astype(np.float32), fr_k >= 4095, 1, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=False)
            taps_k = _precompute_exact_remap_taps(geom, sdk, st_m["raw_box_yx"], st_m["ml_box_yx"], max_r_view=5.05)
            c2_pf["circ_r5"][p].append(_invert_exact_remap_station(sdk, taps_k, minfo_raw, K4_raw, "circ", alpha_border, dev)["D_hat"])
            c2_pf["full_r5"][p].append(_invert_exact_remap_station(sdk, taps_k, minfo_raw, K4_raw, "full", alpha_border, dev)["D_hat"])
    zz322 = np.array([prep51[("focus_32220", p)]["z"] for p in pos_322_vis])
    for reg_k in ("circ_r5", "full_r5"):
        A5 = c2_summary[reg_k]["32220_vis(n=15)"]["A"]
        dstd = math.sqrt(sum(4 * float(np.var(c2_pf[reg_k][p], ddof=1)) for p in pos_322_vis) / (4 * len(pos_322_vis)))
        l1s = [float(np.nanmean(np.abs(ev1d.lodo_vec(zz322, np.array([c2_pf[reg_k][p][fk] for p in pos_322_vis]))))) for fk in range(5)]
        c2_summary[reg_k]["32220_5x1f"] = {"1f_Dstd": round(dstd, 6), "1f_Zstd100_m": round(dstd * 10000.0 / abs(A5), 3), "1f_LODO_m": round(float(np.mean(l1s)), 3)}
    out["control2_exact_remap_paired"] = {"summary": c2_summary, "elapsed_s": round(time.time() - t_c2, 1)}
    print(f"[ctrl2] Done in {time.time()-t_c2:.1f}s: {c2_summary}", flush=True)

    # === CONTROL 3: Outer-Ring-Only First-Order Angular Slope (strictly r > 5.05, zero r <= 5.05!) ===
    print("[ctrl3] Running outer-ring-only (r > 5.05) signed first-order slope check on 51 stations...", flush=True)
    t_c3 = time.time()
    c3_res = {"circ_outer": {}, "full_outer": {}}
    for reg_k, reg_name in [("circ_outer", "circ"), ("full_outer", "full")]:
        for dlab, ds, pl in [("32220_vis(n=15)", "focus_32220", pos_322_vis), ("32344_clean(n=22)", "focus_32344", pos_344_cln22), ("32560_vis(n=14)", "focus_32560", pos_356_vis)]:
            ds_vals, npixs = [], []
            for p in pl:
                st_d = prep51[(ds, p)]
                mp = st_d["mp"]
                ru = np.hypot(mp["du"], mp["dv"])
                # Get full-RAW mask first via existing cwall, then restrict STRICTLY to ru > 5.05!
                sp_tmp = [{"key": "tmp", "model": "RAW_P1_gap_sa", "region": reg_name, "loss_mode": "pg_nll", "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02}]
                # Use D_init from existing RAW_P1_gap_sa checkpoint or quick core
                mc, _ = ev2d._build_region_masks_raw(st_d, reg_name, None, "core_only", None, None, 0.02, dev, 64)
                mc_out = mc & (ru > 5.05)
                pk_c = ev2d._pack_pixels_gpu(st_d, "raw", mc_out, False, dev)
                h_ml, w_ml, pad_h, pad_w = st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"]
                os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
                cs_use = st_d["cross_pose"] if reg_name == "full" else None
                Ts, Tb = core.render_2d_target_gpu(h_ml, w_ml, st_d["cxl"], st_d["cyl"], st_d["r_in"], pr_raw.sigma_edge_px, alpha_border=alpha_border, contour_fourier=st_d["contour_fourier"], cross_spec=cs_use, os_factor=os_u, device=dev)
                Tc = Ts + float(minfo_raw["h_border_fit_30m"]) * Tb
                coarse_idx = list(range(0, ev2d.D_DENSE_N, 6)) + [ev2d.D_DENSE_N - 1]
                bc = (1e30, coarse_idx[0])
                for jd in coarse_idx:
                    Kc = ev2d._get_K_flat_slice(K4_raw, jd, pk_c["active_ch_cpu"], dev)
                    Ea = ev2d._convolve_active_chunked_gpu(Tc, Kc, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64)
                    lv, _ = core.solve_pg_varproj_gpu(pk_c["y"], pk_c["W"], pk_c["vr"], ev2d._sample_E_active_gpu(Ea, "raw", pk_c), gain_eff=st_d["gain_eff"], loss_mode="pg_nll", n_irls=1)
                    if lv < bc[0]: bc = (lv, jd)
                Di = float(ev2d.D_DENSE_GRID[bc[1]])
                mf, _ = ev2d._build_region_masks_raw(st_d, reg_name, None, "cwall_frozen", Di, K4_raw, 0.02, dev, 64)
                mf_out = mf & (ru > 5.05)
                pk = ev2d._pack_pixels_gpu(st_d, "raw", mf_out, False, dev)
                bf = (1e30, coarse_idx[0])
                for jd in coarse_idx:
                    Kc = ev2d._get_K_flat_slice(K4_raw, jd, pk["active_ch_cpu"], dev)
                    Ea = ev2d._convolve_active_chunked_gpu(Tc, Kc, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64)
                    lv, _ = core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], ev2d._sample_E_active_gpu(Ea, "raw", pk), gain_eff=st_d["gain_eff"], loss_mode="pg_nll", n_irls=1)
                    if lv < bf[0]: bf = (lv, jd)
                jc = bf[1]; j_lo, j_hi = max(0, jc - 6), min(ev2d.D_DENSE_N - 1, jc + 6)
                es = {}
                for jj in range(j_lo, j_hi + 1):
                    Kj = ev2d._get_K_flat_slice(K4_raw, jj, pk["active_ch_cpu"], dev)
                    es[jj] = ev2d._sample_E_active_gpu(ev2d._convolve_active_chunked_gpu(Tc, Kj, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64), "raw", pk)
                def _ev_o(Dv):
                    u = max(float(j_lo), min(float(j_hi) - 1e-6, (Dv - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
                    j = int(math.floor(u)); t = float(u - j)
                    return core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], (1.0-t)*es[j]+t*es[j+1], gain_eff=st_d["gain_eff"], loss_mode="pg_nll", n_irls=2)[0]
                ro = minimize_scalar(_ev_o, bounds=(float(ev2d.D_DENSE_GRID[j_lo]), float(ev2d.D_DENSE_GRID[j_hi])), method="bounded", options={"xatol": 2e-4, "maxiter": 16})
                ds_vals.append(float(ro.x)); npixs.append(pk["n_pix"])
            zs = np.array([prep51[(ds, p)]["z"] for p in pl])
            ev_o = ev1d.eval_lodo_and_split(zs, np.array(ds_vals), pl)
            c3_res[reg_k][dlab] = {
                "A": ev_o["A"], "se_A": ev_o["se_A_ols_nominal"], "R2": ev_o["R2"],
                "lodo_mae_m": ev_o["lodo_mae_m"], "mean_n_pix": int(round(float(np.mean(npixs)))),
            }
    out["control3_outer_ring_only_r_gt_5"] = {"summary": c3_res, "elapsed_s": round(time.time() - t_c3, 1)}
    print(f"[ctrl3] Done in {time.time()-t_c3:.1f}s: {c3_res}", flush=True)

    # === CONTROL 4: Full-Coarse free_hb + Final-D C_wall Audit + Direct Non-IRLS NLL Check ===
    print("[ctrl4] Running full-coarse free_hb, final-D C_wall audit, and direct exact NLL check...", flush=True)
    t_c4 = time.time()
    ck_raw_p1 = json.loads((work_dir / "model_ckpts" / "RAW_P1_gap_sa.json").read_text(encoding="utf-8"))
    fhb_diffs = []
    cwall_exceed_pcts = []
    cwall_max_vals = []
    for ds, p in st_51_list:
        st_d = prep51[(ds, p)]
        h_ml, w_ml, pad_h, pad_w = st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"]
        os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
        orig_fhb = ck_raw_p1["main_results"][ds][p]["RAW_P1_gap_sa_pg_fhb"]
        orig_r5 = ck_raw_p1["main_results"][ds][p]["RAW_P1_gap_sa_pg_r5"]
        # 4a: Reconstruct C_wall mask at final D_hat using r_out - 0.5 (does not apply dr_hat or saved coarse D_init)
        mf_r5, _ = ev2d._build_region_masks_raw(st_d, "circ", 5.05, "cwall_frozen", orig_r5["D_hat"], K4_raw, 0.02, dev, 64)
        # Evaluate C_wall at final D_hat on the reconstructed mask pixels
        pk_r5 = ev2d._pack_pixels_gpu(st_d, "raw", mf_r5, False, dev)
        T_wall_inv, _ = core.render_2d_target_gpu(h_ml, w_ml, st_d["cxl"], st_d["cyl"], st_d["r_out"] - 0.5, 0.25, 0.0, os_factor=os_u, device=dev)
        T_wall = 1.0 - T_wall_inv
        Kf = ev2d._get_K_flat_interp(K4_raw, orig_r5["D_hat"], pk_r5["active_ch_cpu"], dev)
        cw_fin = ev2d._sample_E_active_gpu(ev2d._convolve_active_chunked_gpu(T_wall, Kf, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64), "raw", pk_r5).cpu().numpy()
        cwall_exceed_pcts.append(100.0 * float(np.mean(cw_fin > 0.02)))
        cwall_max_vals.append(float(cw_fin.max()))

        # 4b: Full-coarse free_hb scan across all 23 coarse D points (with free_hb=True in coarse!)
        Ts, Tb = core.render_2d_target_gpu(h_ml, w_ml, st_d["cxl"], st_d["cyl"], st_d["r_in"], pr_raw.sigma_edge_px, alpha_border=alpha_border, contour_fourier=st_d["contour_fourier"], os_factor=os_u, device=dev)
        coarse_idx = list(range(0, ev2d.D_DENSE_N, 6)) + [ev2d.D_DENSE_N - 1]
        bf_fc = (1e30, coarse_idx[0])
        for jd in coarse_idx:
            Kj = ev2d._get_K_flat_slice(K4_raw, jd, pk_r5["active_ch_cpu"], dev)
            Es = ev2d._sample_E_active_gpu(ev2d._convolve_active_chunked_gpu(Ts, Kj, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64), "raw", pk_r5)
            Eb = ev2d._sample_E_active_gpu(ev2d._convolve_active_chunked_gpu(Tb, Kj, h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64), "raw", pk_r5)
            lv, _ = core.solve_pg_varproj_gpu(pk_r5["y"], pk_r5["W"], pk_r5["vr"], Es, E_border=Eb, free_hb=True, gain_eff=st_d["gain_eff"], loss_mode="pg_nll", n_irls=1)
            if lv < bf_fc[0]: bf_fc = (lv, jd)
        D_fc_coarse = float(ev2d.D_DENSE_GRID[bf_fc[1]])
        fhb_diffs.append(abs(D_fc_coarse - float(orig_fhb["D_hat"])))

    # 4c: Direct exact heteroscedastic NLL vs 2-step IRLS on 32220 pos_018 & 32344 pos_064
    irls_vs_exact = {}
    for ds_t, p_t in [("focus_32220", "pos_018"), ("focus_32344", "pos_064")]:
        st_d = prep51[(ds_t, p_t)]
        h_ml, w_ml, pad_h, pad_w = st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"]
        os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
        orig_r5 = ck_raw_p1["main_results"][ds_t][p_t]["RAW_P1_gap_sa_pg_r5"]
        mf, _ = ev2d._build_region_masks_raw(st_d, "circ", 5.05, "cwall_frozen", orig_r5["D_hat"], K4_raw, 0.02, dev, 64)
        pk = ev2d._pack_pixels_gpu(st_d, "raw", mf, False, dev)
        Ts, Tb = core.render_2d_target_gpu(h_ml, w_ml, st_d["cxl"], st_d["cyl"], st_d["r_in"], pr_raw.sigma_edge_px, alpha_border=alpha_border, contour_fourier=st_d["contour_fourier"], os_factor=os_u, device=dev)
        Tc = Ts + float(minfo_raw["h_border_fit_30m"]) * Tb
        j0 = int(round((orig_r5["D_hat"] - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
        j_lo, j_hi = max(0, j0 - 4), min(ev2d.D_DENSE_N - 1, j0 + 4)
        es = {jj: ev2d._sample_E_active_gpu(ev2d._convolve_active_chunked_gpu(Tc, ev2d._get_K_flat_slice(K4_raw, jj, pk["active_ch_cpu"], dev), h_ml, w_ml, pad_h, pad_w, kr_u, os_u, chunk_ch=64), "raw", pk) for jj in range(j_lo, j_hi + 1)}
        y_np, W_np, vr_np = pk["y"].cpu().numpy().astype(np.float64), pk["W"].cpu().numpy().astype(np.float64), pk["vr"].cpu().numpy().astype(np.float64)
        ge = float(st_d["gain_eff"])

        def _exact_nll_D(Dv):
            u = max(float(j_lo), min(float(j_hi) - 1e-6, (Dv - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
            j = int(math.floor(u)); t = float(u - j)
            Ep = ((1.0 - t) * es[j] + t * es[j + 1])
            _, inf = core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], Ep, gain_eff=ge, loss_mode="pg_nll", n_irls=2)
            ep_np = Ep.cpu().numpy().astype(np.float64)
            def _obj(ab):
                mu = W_np * (ab[0] * ep_np + ab[1])
                v = np.maximum(vr_np + ge * np.maximum(mu, 0.0), 1.0)
                return float(np.mean(0.5 * ((y_np - mu) ** 2 / v + np.log(v))))
            sol = minimize(_obj, [inf["a"], inf["b"]], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 80})
            return float(sol.fun)

        def _irls_nll_D(Dv):
            u = max(float(j_lo), min(float(j_hi) - 1e-6, (Dv - ev2d.D_DENSE_MIN) / ev2d.D_DENSE_STEP))
            j = int(math.floor(u)); t = float(u - j)
            return core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], (1.0 - t) * es[j] + t * es[j + 1], gain_eff=ge, loss_mode="pg_nll", n_irls=2)[0]

        r_ir = minimize_scalar(_irls_nll_D, bounds=(float(ev2d.D_DENSE_GRID[j_lo]), float(ev2d.D_DENSE_GRID[j_hi])), method="bounded", options={"xatol": 2e-4})
        r_ex = minimize_scalar(_exact_nll_D, bounds=(float(ev2d.D_DENSE_GRID[j_lo]), float(ev2d.D_DENSE_GRID[j_hi])), method="bounded", options={"xatol": 2e-4})
        irls_vs_exact[f"{ds_t}_{p_t}"] = {
            "D_irls": round(float(r_ir.x), 6), "D_exact_nll": round(float(r_ex.x), 6),
            "diff_exact_minus_irls": round(float(r_ex.x - r_ir.x), 6),
            "loss_irls": round(float(r_ir.fun), 5), "loss_exact": round(float(r_ex.fun), 5),
        }
    out["control4_alg_audits"] = {
        "cwall_final_D_exceed_tau002_max_pct": round(float(max(cwall_exceed_pcts)), 4),
        "cwall_final_D_max_val_across_51": round(float(max(cwall_max_vals)), 5),
        "fullcoarse_free_hb_max_abs_diff_vs_local_D": round(float(max(fhb_diffs)), 4),
        "fullcoarse_free_hb_all_within_coarse_step_0p12": bool(max(fhb_diffs) <= 0.125),
        "irls_vs_exact_nll": irls_vs_exact,
        "elapsed_s": round(time.time() - t_c4, 1),
    }
    print(f"[ctrl4] Done in {time.time()-t_c4:.1f}s: {out['control4_alg_audits']}", flush=True)

    # === CONTROL 5: Leave-One-Frame-Out Pose Control (32220 5x1f) + Full 29-Station rim_over_in & p999 ===
    print("[ctrl5] Running leave-one-frame-out pose 5x1f control & full 29-station rim_over_in / p999 audit...", flush=True)
    t_c5 = time.time()
    lofo_pf = {"RAW_P1_fulltarget_all_lofo": {p: [] for p in pos_322_vis}, "RAW_P1_fulltarget_fhb_all_lofo": {p: [] for p in pos_322_vis}}
    sp_lofo = [
        {"key": "RAW_P1_fulltarget_all_lofo",     "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
        {"key": "RAW_P1_fulltarget_fhb_all_lofo", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": True,  "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    ]
    for p in pos_322_vis:
        st_m = st_meta_map[("focus_32220", p)]
        frames = np.load(cache_dir / st_m["rel_file"])["raw_frames"]
        for fk in range(5):
            other_4 = np.delete(frames, fk, axis=0)
            mean_o4 = other_4.mean(axis=0, dtype=np.float32)
            sat_o4 = (other_4 >= 4095).any(axis=0)
            st_o4 = ev2d._prepare_station_data(st_m, mean_o4, sat_o4, 4, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=False)
            fr_k = frames[fk]
            sdk = ev2d._prepare_station_data(st_m, fr_k.astype(np.float32), fr_k >= 4095, 1, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=False)
            sdk["contour_fourier"] = st_o4["contour_fourier"]
            sdk["cross_pose"] = st_o4["cross_pose"]
            res_l = ev2d.invert_station_model_region(sdk, minfo_raw, K4_raw, None, sp_lofo, alpha_border, dev, chunk_ch=64)
            for k in lofo_pf:
                lofo_pf[k][p].append(res_l[k]["D_hat"])
    lofo_sum = {}
    A_all = 22.809; A_fhb = 23.443
    for k, Aref in [("RAW_P1_fulltarget_all_lofo", A_all), ("RAW_P1_fulltarget_fhb_all_lofo", A_fhb)]:
        dstd = math.sqrt(sum(4 * float(np.var(lofo_pf[k][p], ddof=1)) for p in pos_322_vis) / (4 * len(pos_322_vis)))
        l1s = [float(np.nanmean(np.abs(ev1d.lodo_vec(zz322, np.array([lofo_pf[k][p][fk] for p in pos_322_vis]))))) for fk in range(5)]
        lofo_sum[k] = {"1f_Dstd": round(dstd, 6), "1f_Zstd100_m": round(dstd * 10000.0 / Aref, 3), "1f_LODO_m": round(float(np.mean(l1s)), 3)}

    # Full 29-station rim_over_in & p999 table
    my0, my1, mx0, mx1 = masters["master_box_yx"].tolist()
    rim29 = {"definition": "Center-view RAW pixels with ru<=2.0, white>200, ang_mod>=18 deg, non-sat: ff_in=median[r_in-4.5, r_in-2.2], ff_rim=median[r_in-1.3, r_in-0.3], ff_dk=median[r_in+2.0, r_in+4.0], rim_over_in=(ff_rim-ff_in)/(ff_in-ff_dk); p999 over all 5 raw frames inside rr_ml<=r_in+1.0.", "datasets": {}}
    for ds, pl in [("focus_32220", pos_322_vis), ("focus_32560", pos_356_vis)]:
        rows_r = []
        for p in pl:
            st_m = st_meta_map[(ds, p)]
            ry0, ry1, rx0, rx1 = st_m["raw_box_yx"]
            mly0, mly1, mlx0, mlx1 = st_m["ml_box_yx"]
            wm = masters["white_200mm"][ry0-my0:ry1-my0, rx0-mx0:rx1-mx0]
            dm = masters["dark20_mean"][ry0-my0:ry1-my0, rx0-mx0:rx1-mx0] + bl_offset
            fr_all = np.load(cache_dir / st_m["rel_file"])["raw_frames"]
            fr_m = fr_all.mean(axis=0, dtype=np.float32) - dm
            mp = geom.map_raw_box_pixels(st_m["raw_box_yx"], st_m["ml_box_yx"])
            dx_ml, dy_ml = mp["lx"] - (st_m["cx"] - mlx0), mp["ly"] - (st_m["cy"] - mly0)
            rr_ml = np.hypot(dx_ml, dy_ml)
            ru = np.hypot(mp["du"], mp["dv"])
            th = np.arctan2(dy_ml, dx_ml)
            ang_mod = np.abs(((th * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
            m_disc = mp["in_ml"] & (rr_ml <= st_m["r_in"] + 1.0)
            sat_any = (fr_all >= 4095).any(axis=0)
            p999 = float(np.percentile(fr_all[:, m_disc], 99.9))
            m_c = mp["in_ml"] & (ru <= 2.0) & (~sat_any) & (wm > 200.0) & (ang_mod >= 18.0)
            ff = fr_m / np.maximum(wm, 10.0)
            v_in = float(np.median(ff[m_c & (rr_ml >= st_m["r_in"]-4.5) & (rr_ml <= st_m["r_in"]-2.2)]))
            v_rim = float(np.median(ff[m_c & (rr_ml >= st_m["r_in"]-1.3) & (rr_ml <= st_m["r_in"]-0.3)]))
            v_dk = float(np.median(ff[m_c & (rr_ml >= st_m["r_in"]+2.0) & (rr_ml <= st_m["r_in"]+4.0)]))
            hb = float(ck_raw_p1["main_results"][ds][p]["RAW_P1_gap_sa_pg_fhb"]["hb_hat"])
            rows_r.append({
                "pos": p, "z": round(float(st_m["z_apd2"]), 2), "hb_hat": round(hb, 4),
                "sat_disc_pct": round(100.0 * float((sat_any & m_disc).sum()) / max(int(m_disc.sum()), 1), 4),
                "p999_disc_adu": round(p999, 1), "ff_in": round(v_in, 4), "ff_rim": round(v_rim, 4),
                "rim_over_in": round((v_rim - v_in) / max(v_in - v_dk, 1e-6), 4),
            })
        hbs_v = np.array([r["hb_hat"] for r in rows_r])
        rim_v = np.array([r["rim_over_in"] for r in rows_r])
        rim29["datasets"][ds] = {
            "n": len(rows_r), "max_p999_disc_adu": max(r["p999_disc_adu"] for r in rows_r),
            "max_sat_disc_pct": max(r["sat_disc_pct"] for r in rows_r),
            "corr_hb_rim_over_in": round(float(np.corrcoef(hbs_v, rim_v)[0, 1]), 4),
            "stations": rows_r,
        }
    out["control5_lofo_pose_and_rim29"] = {"lofo_5x1f": lofo_sum, "rim29": rim29, "elapsed_s": round(time.time() - t_c5, 1)}
    print(f"[ctrl5] Done in {time.time()-t_c5:.1f}s: lofo={lofo_sum}, corr_hb_rim=({rim29['datasets']['focus_32220']['corr_hb_rim_over_in']}, {rim29['datasets']['focus_32560']['corr_hb_rim_over_in']})", flush=True)

    # === CONTROL 1: gain_single 30.60 m Refit Sensitivity (0.3333 datasheet nominal vs 0.3726 vs 0.4015) ===
    print("[ctrl1] Running 30.60 m RAW_P1_gap_sa 9-param refit sensitivity across gain_single=[0.3333, 0.4015]...", flush=True)
    t_c1 = time.time()
    s30_meta = [s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"]
    s30_u31 = sorted(
        [s for s in s30_meta if not any(tag in s["pos"] for tag in ("anchor_1", "rep_dead", "anchor_3"))],
        key=lambda s: float(s["focus_pos"]),
    )
    f31 = np.array([float(s["focus_pos"]) for s in s30_u31], dtype=np.float64)
    crn_opt = core.GPUCommonRandomRays(600_000, geom.pix_um, dev, seed=42)
    packs_30 = []
    for st_m in s30_u31:
        npz = np.load(cache_dir / st_m["rel_file"])
        raw_m = npz["raw_mean"].astype(np.float32)
        sat_m = npz["sat_mask"] > 0 if "sat_mask" in npz else (raw_m >= 4094.5)
        st_d30 = ev2d._prepare_station_data(st_m, raw_m, sat_m, 3, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=False)
        mp = st_d30["mp"]
        dx_ml, dy_ml = mp["lx"].astype(np.float32) - st_d30["cxl"], mp["ly"].astype(np.float32) - st_d30["cyl"]
        rr_ml = np.hypot(dx_ml, dy_ml)
        th_ml = np.arctan2(dy_ml, dx_ml)
        ang_mod = np.abs(((th_ml * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
        ru = np.hypot(mp["du"], mp["dv"])
        mask30 = mp["in_ml"] & (~st_d30["bad_raw"]) & (ru <= 5.05) & (ang_mod >= 14.0) & (rr_ml >= st_d30["r_in"] - 7.5) & (rr_ml <= st_d30["r_in"] + 7.5)
        pk30 = ev2d._pack_pixels_gpu(st_d30, "raw", mask30, False, dev)
        packs_30.append((st_d30, pk30, float(st_m["focus_pos"])))

    gain_sens = {}
    p0_base = minfo_raw["params"]
    mm0 = minfo_raw["motor_map_30m"]
    hb_ref = float(minfo_raw["h_border_fit_30m"])
    x0_vec = np.array([
        p0_base["g_um"], p0_base["N_img"], p0_base["blur_px"], p0_base["sigma_edge_px"], p0_base["c_sa"],
        mm0["k_f_per_step"] * 1e3, mm0["f0_step"], mm0["k_f2_quad400"], hb_ref,
    ], dtype=np.float64)
    for g_test in (0.3333, 0.4015):
        ge_30 = g_test / 3.0
        def _loss_g(xv):
            g_u, ni, bl, se, csa, kf_e3, f0_s, kf2, hb_v = [float(v) for v in xv]
            if not (120 <= g_u <= 165 and 2.5 <= ni <= 4.2 and 0.1 <= bl <= 3.0 and 0.08 <= se <= 0.8 and -0.4 <= csa <= 0.4 and 1.5 <= kf_e3 <= 3.5 and 32500 <= f0_s <= 32700 and -0.2 <= kf2 <= 0.2 and 0.0 <= hb_v <= 0.6):
                return 1e6
            pr_t = core.OpticalParams(g_um=g_u, N_img=ni, t_gap=1.0, blur_px=bl, sigma_edge_px=se, c_sa=csa)
            tr_t = core.trace_rays_gpu(crn_opt, pr_t)
            tot = 0.0
            for st_d30, pk30, fp in packs_30:
                df = f0_s - fp
                Dv = (kf_e3 * 1e-3) * df + kf2 * ((df / 400.0) ** 2)
                K = core.build_2d_psf_grid_gpu(tr_t, float(Dv), mode="raw", k_rad=st_d30["k_rad_use"], os_factor=st_d30["os_use"])
                K_act = K.reshape(-1, K.shape[-2], K.shape[-1])[pk30["active_ch_cpu"].to(dev)]
                Ts, Tb = core.render_2d_target_gpu(st_d30["h_ml"], st_d30["w_ml"], st_d30["cxl"], st_d30["cyl"], st_d30["r_in"], se, alpha_border=alpha_border, contour_fourier=st_d30["contour_fourier"], os_factor=st_d30["os_use"], device=dev)
                Ea = ev2d._convolve_active_chunked_gpu(Ts + hb_v * Tb, K_act, st_d30["h_ml"], st_d30["w_ml"], st_d30["pad_h"], st_d30["pad_w"], st_d30["k_rad_use"], st_d30["os_use"], chunk_ch=64)
                lv, _ = core.solve_pg_varproj_gpu(pk30["y"], pk30["W"], pk30["vr"], ev2d._sample_E_active_gpu(Ea, "raw", pk30), gain_eff=ge_30, loss_mode="pg_nll", n_irls=1)
                tot += lv
            return tot / len(packs_30)
        res_g = minimize(_loss_g, x0_vec, method="Nelder-Mead", options={"maxiter": 80, "xatol": 5e-3, "fatol": 1e-4})
        gv_f = [round(float(v), 4) for v in res_g.x]
        ev100_g = {}
        if g_test == 0.3333:
            pr_g = core.OpticalParams(g_um=gv_f[0], N_img=gv_f[1], t_gap=1.0, blur_px=gv_f[2], sigma_edge_px=gv_f[3], c_sa=gv_f[4])
            minfo_g = dict(minfo_raw, params=pr_g.__dict__, h_border_fit_30m=gv_f[8])
            tr_g = core.trace_rays_gpu(crn_hi, pr_g)
            K4_g = torch.stack([core.build_2d_psf_grid_gpu(tr_g, float(Dv), mode="raw", k_rad=core.K_RAD, os_factor=4).reshape(-1, 2*core.K_RAD+1, 2*core.K_RAD+1).to(torch.float16).cpu() for Dv in ev2d.D_DENSE_GRID], dim=0)
            del tr_g
            sp_g = [{"key": "full_all", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02}]
            for dlab, ds, pl in [("32220_vis(n=15)", "focus_32220", pos_322_vis), ("32344_clean(n=22)", "focus_32344", pos_344_cln22), ("32560_vis(n=14)", "focus_32560", pos_356_vis)]:
                dv = []
                for p in pl:
                    sd_t = dict(prep51[(ds, p)])
                    sd_t["gain_eff"] = g_test / float(sd_t["n_frames"])
                    dv.append(ev2d.invert_station_model_region(sd_t, minfo_g, K4_g, None, sp_g, alpha_border, dev, chunk_ch=64)["full_all"]["D_hat"])
                zs = np.array([prep51[(ds, p)]["z"] for p in pl])
                ev_s = ev1d.eval_lodo_and_split(zs, np.array(dv), pl)
                ev100_g[dlab] = {"A": ev_s["A"], "lodo_mae_m": ev_s["lodo_mae_m"]}
            del K4_g
        gain_sens[f"gain_{g_test}"] = {
            "params": {"g_um": gv_f[0], "N_img": gv_f[1], "blur_px": gv_f[2], "sigma_edge_px": gv_f[3], "c_sa": gv_f[4], "hb": gv_f[8]},
            "loss_30m": round(float(res_g.fun), 4),
            "eval_100m_full_all": ev100_g,
        }
    out["control1_gain_refit_sensitivity"] = {
        "baseline_0p3726_params": {k: round(float(p0_base[k]), 4) for k in ("g_um", "N_img", "blur_px", "sigma_edge_px", "c_sa")} | {"hb": round(hb_ref, 4)},
        "refits": gain_sens,
        "elapsed_s": round(time.time() - t_c1, 1),
    }
    print(f"[ctrl1] Done in {time.time()-t_c1:.1f}s: {gain_sens}", flush=True)

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {args.out_json} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
