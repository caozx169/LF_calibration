"""Same-batch 2026-11-27 100 m replay comparing 65MP RAW-domain vs 2D cv2.remap-only forward models vs 1D baselines.

All optical models (`RAW_*`, `R2D_*`), `alpha_border`, `h_border_fit_30m`, and crosshair ratios are
loaded frozen from `calibration_30m_raw_and_2d.json` (fitted on the 31 unique 30.60 m steps; shot-noise
weight `gain_single` comes from a preliminary 100 m burst PTC estimate and is audited separately).

Low-VRAM GPU execution & multi-machine checkpointing:
  - Keeps dense PSF banks (step=0.02, 4M CRN rays averaged across 8-fold D4 symmetry) in CPU RAM (fp16)
    and streams only the active angular channels needed by each pixel mask in small GPU FFT chunks.
  - Supports `--models` worker mode (saves `model_ckpts/<model>.json` after each model), `--merge-only`
    aggregation mode, `--vram-fraction` hard VRAM cap, `--chunk-ch` FFT chunk cap, and `--yield-ms`
    WDDM desktop yield so local workstation responsiveness is preserved while P16Gen2 handles heavy models.

Usage:
    # Run selected models (worker mode, saves checkpoints):
    python scripts/tools/eval_100m_raw_vs_2d_mle.py --work-dir runs/20261129_raw_domain_mle_100m ^
        --models R2D_P_chrome,R2D_P1_step_only,R2D_P0_gap,R2D_P1_gap_sa --vram-fraction 0.14 --chunk-ch 24 --yield-ms 25

    # Merge all 10 checkpoints and render figures:
    python scripts/tools/eval_100m_raw_vs_2d_mle.py --work-dir runs/20261129_raw_domain_mle_100m --merge-only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parents[1] / "scripts" / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import eval_100m_forward_mle as ev1d
import raw_domain_mle_core as core

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EV100_DIR_DEFAULT = REPO_ROOT / "docs" / "calibration" / "evidence" / "20261127_4f_3focus_100m"
PREV1D_DIR_DEFAULT = REPO_ROOT / "runs" / "20261127_forward_model_100m"

D_DENSE_MIN = -0.84
D_DENSE_STEP = 0.02
D_DENSE_N = 129  # [-0.84, +1.72] step 0.02
D_DENSE_GRID = np.round(D_DENSE_MIN + np.arange(D_DENSE_N) * D_DENSE_STEP, 5)
COARSE_STRIDE = 6  # step 0.12 -> 22 coarse points covering [-0.84, +1.72]


def _build_angular_basis(du: np.ndarray, dv: np.ndarray) -> np.ndarray:
    ru2 = (du * du + dv * dv) / 36.0 - 0.5
    return np.column_stack([ru2, du / 6.0, dv / 6.0]).astype(np.float32)


def _prepare_station_data(
    st: dict,
    raw_frame_or_mean: np.ndarray,
    sat_mask: np.ndarray,
    n_frames: int,
    masters: dict,
    geom: core.LatticeGeometry,
    bl_offset: float,
    gain_single: float,
    cross_ratios: tuple[float, float],
    need_remap2d: bool = True,
) -> dict:
    my0, my1, mx0, mx1 = masters["master_box_yx"].tolist()
    ry0, ry1, rx0, rx1 = [int(v) for v in st["raw_box_yx"]]
    mly0, mly1, mlx0, mlx1 = [int(v) for v in st["ml_box_yx"]]
    h_ml, w_ml = mly1 - mly0, mlx1 - mlx0
    cxl = float(st["cx"]) - mlx0
    cyl = float(st["cy"]) - mly0
    rin = float(st["r_in"])
    rout = float(st["r_out_est"])
    exp_ms = float(st.get("exp_ms", 20.0))

    d_mean_src = masters["dark20_mean"] if exp_ms <= 30.0 else masters["dark50_mean"]
    d_std_src = masters["dark20_std"] if exp_ms <= 30.0 else masters["dark50_std"]
    dm = d_mean_src[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0] + bl_offset
    ds = d_std_src[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
    wm = masters["white_200mm"][ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]

    raw_sub = raw_frame_or_mean.astype(np.float32) - dm.astype(np.float32)
    dvar = (ds.astype(np.float32) ** 2) / float(n_frames)
    bad_raw = sat_mask | (ds >= 6.0) | (wm <= 10.0)

    sx0 = np.ascontiguousarray(geom.cx_up[mly0:mly1, mlx0:mlx1] - float(rx0), dtype=np.float32)
    sy0 = np.ascontiguousarray(geom.cy_up[mly0:mly1, mlx0:mlx1] - float(ry0), dtype=np.float32)
    c_ff = cv2.remap(raw_sub, sx0, sy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / np.maximum(
        cv2.remap(wm, sx0, sy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 10.0
    )
    cf_5, cinfo = core.fit_center_contour_no_bspline(c_ff, cxl, cyl, rin)
    cross_pose = core.fit_crosshair_pose_center(c_ff, cxl, cyl, rin, cross_ratios[0], cross_ratios[1])

    mp = geom.map_raw_box_pixels(st["raw_box_yx"], st["ml_box_yx"])
    dec2d = (
        geom.decode_remap2d_views(raw_sub, wm, dvar, bad_raw.astype(np.float32), st["raw_box_yx"], st["ml_box_yx"], max_r_view=6.05)
        if need_remap2d else None
    )

    os_use = 4 if max(h_ml, w_ml) <= 100 else 2
    k_rad_use = int(round(core.K_HALF_VPX * os_use))
    k_size_use = 2 * k_rad_use + 1
    pad_h = core.next_fast_fft_size(h_ml * os_use + k_size_use)
    pad_w = core.next_fast_fft_size(w_ml * os_use + k_size_use)

    return {
        "pos": st["pos"],
        "dataset": st["dataset"],
        "z": float(st["z_apd2"]),
        "u": float(st["cx"]),
        "v": float(st["cy"]),
        "r_in": rin,
        "r_out": rout,
        "ring_w": max(rout - rin, 3.0),
        "exp_ms": exp_ms,
        "n_frames": n_frames,
        "gain_eff": gain_single / float(n_frames),
        "h_ml": h_ml,
        "w_ml": w_ml,
        "os_use": os_use,
        "k_rad_use": k_rad_use,
        "pad_h": pad_h,
        "pad_w": pad_w,
        "cxl": cxl,
        "cyl": cyl,
        "contour_fourier": cf_5,
        "contour_info": cinfo,
        "cross_pose": cross_pose,
        "raw_sub": raw_sub,
        "white": wm,
        "dvar": dvar,
        "bad_raw": bad_raw,
        "mp": mp,
        "dec2d": dec2d,
    }


def _get_K_flat_slice(K_bank_flat_cpu: torch.Tensor, j: int, ch_idx_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Fetch fp32 active channels K_act(C_act, Ky, Kx) on GPU from CPU fp16 bank K_bank_flat_cpu(N_D, N_ch, Ky, Kx)."""
    return K_bank_flat_cpu[j].index_select(0, ch_idx_cpu).to(device=device, dtype=torch.float32, non_blocking=True)


def _get_K_flat_interp(K_bank_flat_cpu: torch.Tensor, Dv: float, ch_idx_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Linearly interpolate CPU fp16 bank at continuous Dv for active channels -> fp32 on GPU."""
    u = max(0.0, min(float(D_DENSE_N - 1) - 1e-6, (float(Dv) - D_DENSE_MIN) / D_DENSE_STEP))
    j = int(math.floor(u))
    t = float(u - j)
    k0 = _get_K_flat_slice(K_bank_flat_cpu, j, ch_idx_cpu, device)
    if t < 1e-6:
        return k0
    k1 = _get_K_flat_slice(K_bank_flat_cpu, j + 1, ch_idx_cpu, device)
    return (1.0 - t) * k0 + t * k1


def _convolve_active_chunked_gpu(
    T_os: torch.Tensor,
    K_act: torch.Tensor,
    h_ml: int,
    w_ml: int,
    pad_h: int,
    pad_w: int,
    k_rad: int,
    os_factor: int,
    chunk_ch: int = 48,
) -> torch.Tensor:
    """Exact active-channel chunked 2D FFT convolution: K_act(C_act, Ky, Kx) -> E_act(C_act, h_ml, w_ml)."""
    C_act, k_size, _ = K_act.shape
    H_os, W_os = T_os.shape
    T_pad = F.pad(T_os[None, None, :, :], (0, pad_w - W_os, 0, pad_h - H_os), mode="replicate")[0, 0]
    T_fft = torch.fft.rfft2(T_pad)
    out = torch.empty((C_act, h_ml, w_ml), dtype=torch.float32, device=T_os.device)
    for c0 in range(0, C_act, chunk_ch):
        c1 = min(C_act, c0 + chunk_ch)
        buf = torch.zeros((c1 - c0, pad_h, pad_w), dtype=torch.float32, device=T_os.device)
        buf[:, :k_size, :k_size] = K_act[c0:c1]
        buf = torch.roll(buf, shifts=(-k_rad, -k_rad), dims=(-2, -1))
        Kf = torch.fft.rfft2(buf)
        conv = torch.fft.irfft2(T_fft[None, :, :] * Kf, s=(pad_h, pad_w))
        out[c0:c1] = conv[:, : H_os : os_factor, : W_os : os_factor][:, :h_ml, :w_ml]
        del buf, Kf, conv
    return out


def _psf_active_to_fft_chunked_gpu(K_act: torch.Tensor, pad_h: int, pad_w: int, k_rad: int, chunk_ch: int = 48) -> torch.Tensor:
    """Compute active-channel PSF FFT K_fft_act(C_act, pad_h, pad_w//2+1) in low-VRAM chunks."""
    C_act, k_size, _ = K_act.shape
    out = torch.empty((C_act, pad_h, pad_w // 2 + 1), dtype=torch.complex64, device=K_act.device)
    for c0 in range(0, C_act, chunk_ch):
        c1 = min(C_act, c0 + chunk_ch)
        buf = torch.zeros((c1 - c0, pad_h, pad_w), dtype=torch.float32, device=K_act.device)
        buf[:, :k_size, :k_size] = K_act[c0:c1]
        buf = torch.roll(buf, shifts=(-k_rad, -k_rad), dims=(-2, -1))
        out[c0:c1] = torch.fft.rfft2(buf)
        del buf
    return out


def _convolve_with_cached_Kfft_chunked(
    T_os: torch.Tensor,
    K_fft_act: torch.Tensor,
    h_ml: int,
    w_ml: int,
    pad_h: int,
    pad_w: int,
    os_factor: int,
    chunk_ch: int = 48,
) -> torch.Tensor:
    C_act = K_fft_act.shape[0]
    H_os, W_os = T_os.shape
    T_pad = F.pad(T_os[None, None, :, :], (0, pad_w - W_os, 0, pad_h - H_os), mode="replicate")[0, 0]
    T_fft = torch.fft.rfft2(T_pad)
    out = torch.empty((C_act, h_ml, w_ml), dtype=torch.float32, device=T_os.device)
    for c0 in range(0, C_act, chunk_ch):
        c1 = min(C_act, c0 + chunk_ch)
        conv = torch.fft.irfft2(T_fft[None, :, :] * K_fft_act[c0:c1], s=(pad_h, pad_w))
        out[c0:c1] = conv[:, : H_os : os_factor, : W_os : os_factor][:, :h_ml, :w_ml]
        del conv
    return out


def _build_region_masks_raw(
    st_d: dict,
    region: str,
    max_r_u: float | None,
    wall_mode: str,
    D_init: float | None,
    K_bank_flat_cpu: torch.Tensor | None,
    tau_wall: float,
    device: torch.device,
    chunk_ch: int,
) -> tuple[np.ndarray, dict]:
    mp = st_d["mp"]
    cxl, cyl, rin, rout, ring_w = st_d["cxl"], st_d["cyl"], st_d["r_in"], st_d["r_out"], st_d["ring_w"]
    dx_ml = mp["lx"].astype(np.float32) - cxl
    dy_ml = mp["ly"].astype(np.float32) - cyl
    rr_ml = np.hypot(dx_ml, dy_ml)
    th_ml = np.arctan2(dy_ml, dx_ml)
    ang_mod = np.abs(((th_ml * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    ru = np.hypot(mp["du"], mp["dv"])

    base = mp["in_ml"] & (~st_d["bad_raw"])
    if max_r_u is not None:
        base = base & (ru <= float(max_r_u))

    s_in = min(7.5, 0.48 * rin)
    s_out_raw = min(7.5, max(2.2, ring_w - 0.6)) if ring_w < 10.0 else 7.5

    if region == "circ":
        cp = st_d["cross_pose"]
        ca, sa = math.cos(cp["angle_rad"]), math.sin(cp["angle_rad"])
        uc = (dx_ml - cp["dx"]) * ca + (dy_ml - cp["dy"]) * sa
        vc = -(dx_ml - cp["dx"]) * sa + (dy_ml - cp["dy"]) * ca
        hw = cp["half_w_ratio"] * rin
        hl = cp["half_len_ratio"] * rin
        m_pad = 2.2
        in_cross_box = ((np.abs(uc) <= hw + m_pad) & (np.abs(vc) <= hl + m_pad)) | ((np.abs(vc) <= hw + m_pad) & (np.abs(uc) <= hl + m_pad))
        cand = base & (ang_mod >= 14.0) & (~in_cross_box) & (rr_ml >= rin - s_in) & (rr_ml <= rin + s_out_raw)
    elif region == "cross":
        cp = st_d["cross_pose"]
        ca, sa = math.cos(cp["angle_rad"]), math.sin(cp["angle_rad"])
        uc = (dx_ml - cp["dx"]) * ca + (dy_ml - cp["dy"]) * sa
        vc = -(dx_ml - cp["dx"]) * sa + (dy_ml - cp["dy"]) * ca
        hw = cp["half_w_ratio"] * rin
        hl = cp["half_len_ratio"] * rin
        qu_v, qv_v = np.abs(uc) - hw, np.abs(vc) - hl
        sd_v = np.hypot(np.maximum(qu_v, 0.0), np.maximum(qv_v, 0.0)) + np.minimum(np.maximum(qu_v, qv_v), 0.0)
        qu_h, qv_h = np.abs(uc) - hl, np.abs(vc) - hw
        sd_h = np.hypot(np.maximum(qu_h, 0.0), np.maximum(qv_h, 0.0)) + np.minimum(np.maximum(qu_h, qv_h), 0.0)
        sd_cross = np.minimum(sd_v, sd_h)
        r_safe_inner = min(0.82 * rin, rin - 2.6)
        cand = base & (rr_ml <= r_safe_inner) & (np.abs(sd_cross) <= 6.5)
        return cand, {"wall_mode": "none_interior", "n_pix": int(cand.sum())}
    elif region == "full":
        cand = base & (rr_ml <= rin + s_out_raw)
    else:
        raise ValueError(region)

    if ring_w >= 10.0 or wall_mode == "none":
        return cand, {"wall_mode": "near_no_wall", "n_pix": int(cand.sum())}

    if wall_mode == "core_only":
        ok = cand & (rr_ml <= rin + 1.5)
        return ok, {"wall_mode": "core_only", "n_pix": int(ok.sum())}

    if wall_mode == "static":
        nx_ml = dx_ml / np.maximum(rr_ml, 1e-6)
        ny_ml = dy_ml / np.maximum(rr_ml, 1e-6)
        u_par = np.abs(mp["du"] * nx_ml + mp["dv"] * ny_ml)
        s_allow = np.maximum(1.5, ring_w - 1.5 - 0.45 * u_par)
        ok = cand & ((rr_ml - rin) <= s_allow)
        return ok, {"wall_mode": "static", "n_pix": int(ok.sum())}

    if wall_mode == "cwall_frozen":
        assert D_init is not None and K_bank_flat_cpu is not None
        os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
        T_wall_inv, _ = core.render_2d_target_gpu(st_d["h_ml"], st_d["w_ml"], cxl, cyl, rout - 0.5, 0.25, 0.0, os_factor=os_u, device=device)
        T_wall = 1.0 - T_wall_inv
        pk_c = _pack_pixels_gpu(st_d, "raw", cand, False, device)
        cw_max = np.zeros(pk_c["n_pix"], dtype=np.float32)
        for D_b in (D_init - 0.15, D_init + 0.15):
            Kb = _get_K_flat_interp(K_bank_flat_cpu, D_b, pk_c["active_ch_cpu"], device)
            Ea = _convolve_active_chunked_gpu(T_wall, Kb, st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"], k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            cw = _sample_E_active_gpu(Ea, "raw", pk_c).cpu().numpy()
            cw_max = np.maximum(cw_max, cw)
            del Kb, Ea
        ok_sub = cw_max <= float(tau_wall)
        ok = np.zeros_like(cand, dtype=bool)
        ok[cand] = ok_sub
        return ok, {"wall_mode": f"cwall_{tau_wall}", "D_init": round(float(D_init), 4), "n_pix": int(ok.sum())}

    raise ValueError(wall_mode)


def _build_region_masks_2d(
    st_d: dict,
    region: str,
    max_r_view: float,
    wall_mode: str,
    D_init: float | None,
    K_bank_flat_cpu: torch.Tensor | None,
    tau_wall: float,
    device: torch.device,
    chunk_ch: int,
) -> tuple[np.ndarray, dict]:
    dec = st_d["dec2d"]
    views = dec["views"]
    h_ml, w_ml = st_d["h_ml"], st_d["w_ml"]
    cxl, cyl, rin, rout, ring_w = st_d["cxl"], st_d["cyl"], st_d["r_in"], st_d["r_out"], st_d["ring_w"]
    yy, xx = np.mgrid[0:h_ml, 0:w_ml].astype(np.float32)
    dx, dy = xx - cxl, yy - cyl
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    ang_mod = np.abs(((th * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)

    v_ok = np.array([math.hypot(du, dv) <= max_r_view for (dv, du) in views], dtype=bool)
    base = v_ok[:, None, None] & (~dec["sat"]) & (dec["wv"] > 10.0)
    s_in = min(7.5, 0.48 * rin)
    s_out_raw = min(7.5, max(2.2, ring_w - 0.6)) if ring_w < 10.0 else 7.5

    if region == "circ":
        cp = st_d["cross_pose"]
        ca, sa = math.cos(cp["angle_rad"]), math.sin(cp["angle_rad"])
        uc = (dx - cp["dx"]) * ca + (dy - cp["dy"]) * sa
        vc = -(dx - cp["dx"]) * sa + (dy - cp["dy"]) * ca
        hw = cp["half_w_ratio"] * rin
        hl = cp["half_len_ratio"] * rin
        m_pad = 2.2
        in_cross_box = ((np.abs(uc) <= hw + m_pad) & (np.abs(vc) <= hl + m_pad)) | ((np.abs(vc) <= hw + m_pad) & (np.abs(uc) <= hl + m_pad))
        sp = (ang_mod >= 14.0) & (~in_cross_box) & (rr >= rin - s_in) & (rr <= rin + s_out_raw)
        cand = base & sp[None, :, :]
    elif region == "full":
        cand = base & (rr <= rin + s_out_raw)[None, :, :]
    else:
        raise ValueError(region)

    if ring_w >= 10.0 or wall_mode == "none":
        return cand, {"wall_mode": "near_no_wall", "n_pix": int(cand.sum())}

    if wall_mode == "core_only":
        ok = cand & (rr <= rin + 1.5)[None, :, :]
        return ok, {"wall_mode": "core_only", "n_pix": int(ok.sum())}

    if wall_mode == "cwall_frozen":
        assert D_init is not None and K_bank_flat_cpu is not None
        os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
        T_wall_inv, _ = core.render_2d_target_gpu(h_ml, w_ml, cxl, cyl, rout - 0.5, 0.25, 0.0, os_factor=os_u, device=device)
        T_wall = 1.0 - T_wall_inv
        pk_c = _pack_pixels_gpu(st_d, "remap2d", cand, False, device)
        cw_max = np.zeros(pk_c["n_pix"], dtype=np.float32)
        for D_b in (D_init - 0.15, D_init + 0.15):
            Kb = _get_K_flat_interp(K_bank_flat_cpu, D_b, pk_c["active_ch_cpu"], device)
            Ea = _convolve_active_chunked_gpu(T_wall, Kb, h_ml, w_ml, st_d["pad_h"], st_d["pad_w"], k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            cw = _sample_E_active_gpu(Ea, "remap2d", pk_c).cpu().numpy()
            cw_max = np.maximum(cw_max, cw)
            del Kb, Ea
        ok_sub = cw_max <= float(tau_wall)
        ok = np.zeros_like(cand, dtype=bool)
        ok[cand] = ok_sub
        return ok, {"wall_mode": f"cwall_{tau_wall}", "D_init": round(float(D_init), 4), "n_pix": int(ok.sum())}

    raise ValueError(wall_mode)


def _pack_pixels_gpu(st_d: dict, domain: str, mask_np: np.ndarray, use_ang_shading: bool, device: torch.device) -> dict:
    if domain == "raw":
        mp = st_d["mp"]
        nu = core.RAW_N_U
        du_s, dv_s = mp["du"][mask_np], mp["dv"][mask_np]
        gu = np.clip((du_s.astype(np.float64) - core.RAW_U_MIN) / core.RAW_U_STEP, 0.0, float(nu - 1) - 1e-6)
        gv = np.clip((dv_s.astype(np.float64) - core.RAW_U_MIN) / core.RAW_U_STEP, 0.0, float(nu - 1) - 1e-6)
        iu0 = np.floor(gu).astype(np.int64)
        iv0 = np.floor(gv).astype(np.int64)
        fu = (gu - iu0).astype(np.float32)
        fv = (gv - iv0).astype(np.float32)

        g00 = iv0 * nu + iu0
        g01 = iv0 * nu + (iu0 + 1)
        g10 = (iv0 + 1) * nu + iu0
        g11 = (iv0 + 1) * nu + (iu0 + 1)
        uniq = np.unique(np.concatenate([g00, g01, g10, g11]))
        lut = np.full(nu * nu, -1, dtype=np.int64)
        lut[uniq] = np.arange(len(uniq), dtype=np.int64)

        return {
            "y": torch.from_numpy(st_d["raw_sub"][mask_np].astype(np.float32)).to(device),
            "W": torch.from_numpy(st_d["white"][mask_np].astype(np.float32)).to(device),
            "vr": torch.from_numpy(st_d["dvar"][mask_np].astype(np.float32)).to(device),
            "ly": torch.from_numpy(mp["ly"][mask_np].astype(np.int64)).to(device),
            "lx": torch.from_numpy(mp["lx"][mask_np].astype(np.int64)).to(device),
            "c00": torch.from_numpy(lut[g00]).to(device),
            "c01": torch.from_numpy(lut[g01]).to(device),
            "c10": torch.from_numpy(lut[g10]).to(device),
            "c11": torch.from_numpy(lut[g11]).to(device),
            "g00": g00, "g01": g01, "g10": g10, "g11": g11,
            "w00": torch.from_numpy((1.0 - fv) * (1.0 - fu)).to(device),
            "w01": torch.from_numpy((1.0 - fv) * fu).to(device),
            "w10": torch.from_numpy(fv * (1.0 - fu)).to(device),
            "w11": torch.from_numpy(fv * fu).to(device),
            "active_ch_np": uniq,
            "active_ch_cpu": torch.from_numpy(uniq.astype(np.int64)),
            "ang": torch.from_numpy(_build_angular_basis(du_s, dv_s)).to(device) if use_ang_shading else None,
            "n_pix": int(mask_np.sum()),
        }

    dec = st_d["dec2d"]
    nu = core.REMAP_N_U
    vk, ly, lx = np.nonzero(mask_np)
    v_arr = np.array(dec["views"], dtype=np.int64)
    iv = v_arr[vk, 0] + 6
    iu = v_arr[vk, 1] + 6
    g0 = iv * nu + iu
    uniq = np.unique(g0)
    lut = np.full(nu * nu, -1, dtype=np.int64)
    lut[uniq] = np.arange(len(uniq), dtype=np.int64)
    du_s = v_arr[vk, 1].astype(np.float32)
    dv_s = v_arr[vk, 0].astype(np.float32)
    return {
        "y": torch.from_numpy(dec["rv"][mask_np].astype(np.float32)).to(device),
        "W": torch.from_numpy(dec["wv"][mask_np].astype(np.float32)).to(device),
        "vr": torch.from_numpy(dec["dvar"][mask_np].astype(np.float32)).to(device),
        "ly": torch.from_numpy(ly.astype(np.int64)).to(device),
        "lx": torch.from_numpy(lx.astype(np.int64)).to(device),
        "c0": torch.from_numpy(lut[g0]).to(device),
        "g0": g0,
        "active_ch_np": uniq,
        "active_ch_cpu": torch.from_numpy(uniq.astype(np.int64)),
        "ang": torch.from_numpy(_build_angular_basis(du_s, dv_s)).to(device) if use_ang_shading else None,
        "n_pix": int(mask_np.sum()),
    }


def _make_group_remap(packs: dict[str, dict], domain: str, n_tot_ch: int, device: torch.device) -> tuple[torch.Tensor, dict[str, dict]]:
    """Build union active channel index across packs and per-pack local index tensors into E_union."""
    uniq = np.unique(np.concatenate([pk["active_ch_np"] for pk in packs.values()]))
    lut = np.full(n_tot_ch, -1, dtype=np.int64)
    lut[uniq] = np.arange(len(uniq), dtype=np.int64)
    remapped: dict[str, dict] = {}
    for k, pk in packs.items():
        if domain == "raw":
            remapped[k] = {
                "c00": torch.from_numpy(lut[pk["g00"]]).to(device),
                "c01": torch.from_numpy(lut[pk["g01"]]).to(device),
                "c10": torch.from_numpy(lut[pk["g10"]]).to(device),
                "c11": torch.from_numpy(lut[pk["g11"]]).to(device),
            }
        else:
            remapped[k] = {"c0": torch.from_numpy(lut[pk["g0"]]).to(device)}
    return torch.from_numpy(uniq.astype(np.int64)), remapped


def _sample_E_active_gpu(E_act: torch.Tensor, domain: str, pk: dict, remap: dict | None = None) -> torch.Tensor:
    ly, lx = pk["ly"], pk["lx"]
    if domain == "raw":
        src = remap if remap is not None else pk
        return (
            pk["w00"] * E_act[src["c00"], ly, lx]
            + pk["w01"] * E_act[src["c01"], ly, lx]
            + pk["w10"] * E_act[src["c10"], ly, lx]
            + pk["w11"] * E_act[src["c11"], ly, lx]
        )
    src = remap if remap is not None else pk
    return E_act[src["c0"], ly, lx]


def invert_station_model_region(
    st_d: dict,
    model_info: dict,
    K_bank_os4_flat_cpu: torch.Tensor,
    K_bank_os2_flat_cpu: torch.Tensor | None,
    specs_in_group: list[dict],
    alpha_border: float,
    device: torch.device,
    chunk_ch: int = 48,
    max_kfft_elems: int = 32_000_000,
) -> dict[str, dict]:
    """Invert all specs sharing (model, region) on one station using low-VRAM active-channel chunked FFTs."""
    domain = model_info["domain"]
    n_tot_ch = (core.RAW_N_U ** 2) if domain == "raw" else (core.REMAP_N_U ** 2)
    pr = core.OpticalParams(**model_info["params"])
    hb_frozen = float(model_info["h_border_fit_30m"])
    os_u, kr_u = st_d["os_use"], st_d["k_rad_use"]
    K_bank = K_bank_os4_flat_cpu if os_u == 4 else K_bank_os2_flat_cpu
    assert K_bank is not None

    region = specs_in_group[0]["region"]
    use_border = (region in ("circ", "full")) and (model_info["mode"] != "gap_sa_step_only") and (model_info["region"] == "circ")
    ab_use = alpha_border if use_border else 0.0
    hb_use = hb_frozen if use_border else 0.0
    cs_use = st_d["cross_pose"] if region in ("cross", "full") else None

    h_ml, w_ml, pad_h, pad_w = st_d["h_ml"], st_d["w_ml"], st_d["pad_h"], st_d["pad_w"]
    cxl, cyl, rin = st_d["cxl"], st_d["cyl"], st_d["r_in"]
    cf_5 = st_d["contour_fourier"]

    T_s0, T_b0 = core.render_2d_target_gpu(
        h_ml, w_ml, cxl, cyl, rin, pr.sigma_edge_px, alpha_border=ab_use, contour_fourier=cf_5,
        cross_spec=cs_use, os_factor=os_u, device=device,
    )
    T_c0 = T_s0 if (T_b0 is None or abs(hb_use) <= 1e-8) else (T_s0 + hb_use * T_b0)

    coarse_indices = list(range(0, D_DENSE_N, COARSE_STRIDE))
    if coarse_indices[-1] != D_DENSE_N - 1:
        coarse_indices.append(D_DENSE_N - 1)

    # Pass 1: streaming coarse scan on guaranteed wall-free core for 100 m cwall_frozen specs
    D_init_map: dict[str, float | None] = {sp["key"]: None for sp in specs_in_group}
    need_cwall = [sp for sp in specs_in_group if sp.get("wall_mode", "cwall_frozen") == "cwall_frozen" and st_d["ring_w"] < 10.0 and region in ("circ", "full")]
    if need_cwall:
        core_packs: dict[str, dict] = {}
        sp_to_ck: dict[str, str] = {}
        for sp in need_cwall:
            ck = f"{sp.get('max_r', 5.05)}_{int(bool(sp.get('ang_shading', False)))}"
            sp_to_ck[sp["key"]] = ck
            if ck not in core_packs:
                if domain == "raw":
                    mc, _ = _build_region_masks_raw(st_d, region, sp.get("max_r", 5.05), "core_only", None, None, 0.02, device, chunk_ch)
                else:
                    mc, _ = _build_region_masks_2d(st_d, region, float(sp.get("max_r", 5.05)), "core_only", None, None, 0.02, device, chunk_ch)
                core_packs[ck] = _pack_pixels_gpu(st_d, domain, mc, bool(sp.get("ang_shading", False)), device)
        u_ch_c, remap_c = _make_group_remap(core_packs, domain, n_tot_ch, device)
        best_c = {sp["key"]: (1e30, coarse_indices[0]) for sp in need_cwall}
        for j_d in coarse_indices:
            Kc = _get_K_flat_slice(K_bank, j_d, u_ch_c, device)
            Ea = _convolve_active_chunked_gpu(T_c0, Kc, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            for sp in need_cwall:
                ck = sp_to_ck[sp["key"]]
                pk = core_packs[ck]
                Ep = _sample_E_active_gpu(Ea, domain, pk, remap_c[ck])
                lv, _ = core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], Ep, ang_basis=pk["ang"], gain_eff=st_d["gain_eff"], loss_mode=sp["loss_mode"], n_irls=1)
                if lv < best_c[sp["key"]][0]:
                    best_c[sp["key"]] = (lv, j_d)
            del Ea, Kc
        for sp in need_cwall:
            D_init_map[sp["key"]] = float(D_DENSE_GRID[best_c[sp["key"]][1]])
        del core_packs, remap_c

    # Freeze final pixel packs for every spec in group (deduplicating identical masks)
    fin_packs: dict[str, dict] = {}
    mask_cache: dict = {}
    for sp in specs_in_group:
        wm = sp.get("wall_mode", "cwall_frozen")
        mr = sp.get("max_r", 5.05)
        tw = float(sp.get("tau_wall", 0.02))
        di = D_init_map[sp["key"]]
        mkey = (mr, wm, tw, round(di, 3) if di is not None else None)
        if mkey not in mask_cache:
            if domain == "raw":
                m_np, _ = _build_region_masks_raw(st_d, region, mr, wm, di, K_bank, tw, device, chunk_ch)
            else:
                m_np, _ = _build_region_masks_2d(st_d, region, float(mr), wm, di, K_bank, tw, device, chunk_ch)
            mask_cache[mkey] = m_np
        fin_packs[sp["key"]] = _pack_pixels_gpu(st_d, domain, mask_cache[mkey], bool(sp.get("ang_shading", False)), device)
    del mask_cache

    u_ch_f, remap_f = _make_group_remap(fin_packs, domain, n_tot_ch, device)

    # Pass 2a: streaming coarse scan across all specs in group (active channels only)
    t_c0 = time.time()
    best_fin = {sp["key"]: (1e30, coarse_indices[0]) for sp in specs_in_group}
    for j_d in coarse_indices:
        Kc = _get_K_flat_slice(K_bank, j_d, u_ch_f, device)
        Ea = _convolve_active_chunked_gpu(T_c0, Kc, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
        for sp in specs_in_group:
            k_sp = sp["key"]
            pk = fin_packs[k_sp]
            Ep = _sample_E_active_gpu(Ea, domain, pk, remap_f[k_sp])
            lv, _ = core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], Ep, ang_basis=pk["ang"], gain_eff=st_d["gain_eff"], loss_mode=sp["loss_mode"], n_irls=1)
            if lv < best_fin[k_sp][0]:
                best_fin[k_sp] = (lv, j_d)
        del Ea, Kc
    coarse_ms = (time.time() - t_c0) * 1000.0

    # Pass 2b: Pre-cache local 1D sampled vectors on union of [jc-6 .. jc+6] around coarse minima
    out_group: dict[str, dict] = {}
    d_min_b, d_max_b = float(D_DENSE_GRID[0]), float(D_DENSE_GRID[-1])
    br_half = COARSE_STRIDE
    local_j_union: set[int] = set()
    for sp in specs_in_group:
        jc = best_fin[sp["key"]][1]
        for jj in range(max(0, jc - br_half), min(D_DENSE_N, jc + br_half + 1)):
            local_j_union.add(jj)
    local_js = sorted(local_j_union)
    any_free_hb = any(bool(sp.get("free_hb", False)) for sp in specs_in_group)

    Es_loc: dict[str, dict[int, torch.Tensor]] = {sp["key"]: {} for sp in specs_in_group}
    Eb_loc: dict[str, dict[int, torch.Tensor]] = {sp["key"]: {} for sp in specs_in_group}
    for jj in local_js:
        Kj = _get_K_flat_slice(K_bank, jj, u_ch_f, device)
        if any_free_hb and T_b0 is not None:
            Ea_s = _convolve_active_chunked_gpu(T_s0, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            Ea_b = _convolve_active_chunked_gpu(T_b0, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            for sp in specs_in_group:
                k_sp = sp["key"]
                pk = fin_packs[k_sp]
                rm = remap_f[k_sp]
                Es_v = _sample_E_active_gpu(Ea_s, domain, pk, rm)
                if sp.get("free_hb", False):
                    Es_loc[k_sp][jj] = Es_v
                    Eb_loc[k_sp][jj] = _sample_E_active_gpu(Ea_b, domain, pk, rm)
                elif abs(hb_use) > 1e-8:
                    Es_loc[k_sp][jj] = Es_v + hb_use * _sample_E_active_gpu(Ea_b, domain, pk, rm)
                else:
                    Es_loc[k_sp][jj] = Es_v
            del Ea_s, Ea_b
        else:
            Ea_c = _convolve_active_chunked_gpu(T_c0, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)
            for sp in specs_in_group:
                k_sp = sp["key"]
                Es_loc[k_sp][jj] = _sample_E_active_gpu(Ea_c, domain, fin_packs[k_sp], remap_f[k_sp])
            del Ea_c
        del Kj

    def _opt_D_from_sampled(
        pk: dict,
        es_map: dict[int, torch.Tensor],
        eb_map: dict[int, torch.Tensor] | None,
        j_lo: int,
        j_hi: int,
        loss_mode: str,
        free_hb: bool,
    ) -> tuple[float, float, dict]:
        def _eval_cont(Dv: float) -> tuple[float, dict]:
            u = max(float(j_lo), min(float(j_hi) - 1e-6, (Dv - D_DENSE_MIN) / D_DENSE_STEP))
            j = int(math.floor(u))
            t = float(u - j)
            Es = (1.0 - t) * es_map[j] + t * es_map[j + 1]
            Eb = ((1.0 - t) * eb_map[j] + t * eb_map[j + 1]) if (eb_map is not None and j in eb_map) else None
            return core.solve_pg_varproj_gpu(
                pk["y"], pk["W"], pk["vr"], Es, E_border=Eb, h_border_fixed=(hb_use if free_hb else 0.0),
                free_hb=free_hb, ang_basis=pk["ang"], gain_eff=st_d["gain_eff"], loss_mode=loss_mode, n_irls=2,
            )

        res = minimize_scalar(
            lambda Dv: _eval_cont(float(Dv))[0],
            bounds=(float(D_DENSE_GRID[j_lo]), float(D_DENSE_GRID[j_hi])),
            method="bounded",
            options={"xatol": 2e-4, "maxiter": 16},
        )
        dh = float(res.x)
        lv, info = _eval_cont(dh)
        return dh, lv, info

    for sp in specs_in_group:
        t_s = time.time()
        k_sp = sp["key"]
        pk = fin_packs[k_sp]
        jc = best_fin[k_sp][1]
        j_lo, j_hi = max(0, jc - br_half), min(D_DENSE_N - 1, jc + br_half)
        loss_mode = sp["loss_mode"]
        free_hb = bool(sp.get("free_hb", False))
        refine_mode = sp.get("refine_mode", "D_dr")

        D1, lv_fin, info_fin = _opt_D_from_sampled(
            pk, Es_loc[k_sp], (Eb_loc[k_sp] if free_hb else None), j_lo, j_hi, loss_mode, free_hb
        )
        dr_hat, dcx_hat, dcy_hat = 0.0, 0.0, 0.0
        D_hat = D1

        if refine_mode in ("D_dr", "D_dr_xy") and region != "cross":
            ch_cpu = pk["active_ch_cpu"]
            K1_act = _get_K_flat_interp(K_bank, D1, ch_cpu, device)
            use_cached = (len(ch_cpu) * pad_h * pad_w <= max_kfft_elems)
            K1_fft_act = _psf_active_to_fft_chunked_gpu(K1_act, pad_h, pad_w, k_rad=kr_u, chunk_ch=chunk_ch) if use_cached else None

            def _eval_shift(dr: float, dcx: float, dcy: float) -> float:
                if abs(dr) > 1.0 or abs(dcx) > 1.0 or abs(dcy) > 1.0:
                    return 1e6
                cf_sh = (cf_5[0] + dr, cf_5[1], cf_5[2], cf_5[3], cf_5[4])
                Ts, Tb = core.render_2d_target_gpu(
                    h_ml, w_ml, cxl + dcx, cyl + dcy, rin, pr.sigma_edge_px,
                    alpha_border=ab_use, contour_fourier=cf_sh, cross_spec=cs_use, os_factor=os_u, device=device,
                )
                def _conv(T_in):
                    if K1_fft_act is not None:
                        return _convolve_with_cached_Kfft_chunked(T_in, K1_fft_act, h_ml, w_ml, pad_h, pad_w, os_u, chunk_ch=chunk_ch)
                    return _convolve_active_chunked_gpu(T_in, K1_act, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch)

                if free_hb and Tb is not None:
                    Es = _sample_E_active_gpu(_conv(Ts), domain, pk)
                    Eb = _sample_E_active_gpu(_conv(Tb), domain, pk)
                    return core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], Es, E_border=Eb, h_border_fixed=hb_use, free_hb=True, ang_basis=pk["ang"], gain_eff=st_d["gain_eff"], loss_mode=loss_mode, n_irls=2)[0]
                Tc = Ts if (Tb is None or abs(hb_use) <= 1e-8) else (Ts + hb_use * Tb)
                Ep = _sample_E_active_gpu(_conv(Tc), domain, pk)
                return core.solve_pg_varproj_gpu(pk["y"], pk["W"], pk["vr"], Ep, ang_basis=pk["ang"], gain_eff=st_d["gain_eff"], loss_mode=loss_mode, n_irls=2)[0]

            if refine_mode == "D_dr":
                rr = minimize_scalar(lambda drv: _eval_shift(float(drv), 0.0, 0.0), bounds=(-0.7, 0.7), method="bounded", options={"xatol": 2e-3, "maxiter": 9})
                dr_hat = float(rr.x)
            else:
                simp3 = np.array([[0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.06]], dtype=np.float64)
                s3 = minimize(
                    lambda q: _eval_shift(float(q[0]), float(q[1]), float(q[2])),
                    np.zeros(3), method="Nelder-Mead", options={"xatol": 3e-3, "fatol": 2e-5, "maxiter": 22, "initial_simplex": simp3},
                )
                dr_hat, dcx_hat, dcy_hat = float(s3.x[0]), float(s3.x[1]), float(s3.x[2])
            del K1_act, K1_fft_act

            # Step C: Exact lazy-expanding dense bracket around D1 with updated (dr, dcx, dcy)
            j1 = int(round((D1 - D_DENSE_MIN) / D_DENSE_STEP))
            j2_lo, j2_hi = max(0, j1 - 2), min(D_DENSE_N - 1, j1 + 2)
            cf_fin = (cf_5[0] + dr_hat, cf_5[1], cf_5[2], cf_5[3], cf_5[4])
            Ts_f, Tb_f = core.render_2d_target_gpu(
                h_ml, w_ml, cxl + dcx_hat, cyl + dcy_hat, rin, pr.sigma_edge_px,
                alpha_border=ab_use, contour_fourier=cf_fin, cross_spec=cs_use, os_factor=os_u, device=device,
            )
            Tc_f = Ts_f if (Tb_f is None or abs(hb_use) <= 1e-8) else (Ts_f + hb_use * Tb_f)
            es2: dict[int, torch.Tensor] = {}
            eb2: dict[int, torch.Tensor] | None = {} if (free_hb and Tb_f is not None) else None

            def _ensure_slices(lo_i: int, hi_i: int) -> None:
                for jj in range(lo_i, hi_i + 1):
                    if jj in es2:
                        continue
                    Kj = _get_K_flat_slice(K_bank, jj, ch_cpu, device)
                    if eb2 is not None:
                        es2[jj] = _sample_E_active_gpu(_convolve_active_chunked_gpu(Ts_f, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch), domain, pk)
                        eb2[jj] = _sample_E_active_gpu(_convolve_active_chunked_gpu(Tb_f, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch), domain, pk)
                    else:
                        es2[jj] = _sample_E_active_gpu(_convolve_active_chunked_gpu(Tc_f, Kj, h_ml, w_ml, pad_h, pad_w, k_rad=kr_u, os_factor=os_u, chunk_ch=chunk_ch), domain, pk)
                    del Kj

            for _expand in range(3):
                _ensure_slices(j2_lo, j2_hi)
                D_hat, lv_fin, info_fin = _opt_D_from_sampled(pk, es2, eb2, j2_lo, j2_hi, loss_mode, free_hb)
                if D_hat <= float(D_DENSE_GRID[j2_lo]) + 4e-3 and j2_lo > 0:
                    j2_lo = max(0, j2_lo - 3)
                elif D_hat >= float(D_DENSE_GRID[j2_hi]) - 4e-3 and j2_hi < D_DENSE_N - 1:
                    j2_hi = min(D_DENSE_N - 1, j2_hi + 3)
                else:
                    break
            del es2, eb2, Ts_f, Tb_f, Tc_f

        ref_ms = (time.time() - t_s) * 1000.0
        msr_v = info_fin.get("mean_std_resid_sq", info_fin.get("chi2_red"))
        out_group[k_sp] = {
            "D_hat": round(D_hat, 6),
            "dr_hat": round(dr_hat, 4),
            "dcx_hat": round(dcx_hat, 4),
            "dcy_hat": round(dcy_hat, 4),
            "hb_fixed_used": round(float(hb_use), 4),
            "hb_hat": round(float(info_fin["hb"]), 4) if free_hb else None,
            "loss": round(float(lv_fin), 5),
            "mean_std_resid_sq": round(float(msr_v), 3) if msr_v is not None else None,
            "rmse_adu": round(float(info_fin["rmse_adu"]), 3) if info_fin.get("rmse_adu") is not None else None,
            "rmse_ff_ratio": round(float(info_fin["rmse_ff_ratio"]), 5) if info_fin.get("rmse_ff_ratio") is not None else None,
            "n_pix": pk["n_pix"],
            "hit_boundary": bool((D_hat <= d_min_b + 2e-3) or (D_hat >= d_max_b - 2e-3)),
            "elapsed_ms_refine": round(ref_ms, 1),
            "elapsed_ms_total_est": round(ref_ms + coarse_ms, 1),
        }
    return out_group


METHOD_SPECS = [
    {"key": "R2D_P_chrome_pg",       "model": "R2D_P_chrome",      "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_step_pg",        "model": "R2D_P1_step_only",  "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P0_gap_pg",         "model": "R2D_P0_gap",        "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_gap_sa_pg",      "model": "R2D_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_gap_sa_ff",      "model": "R2D_P1_gap_sa",     "region": "circ",  "loss_mode": "ff_l2",         "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_gap_sa_pg_fhb",  "model": "R2D_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": True,  "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_gap_sa_huber",   "model": "R2D_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_huber",      "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_gap_sa_pg_r6",   "model": "R2D_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 6.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "R2D_P1_fulltarget_r5",  "model": "R2D_P1_gap_sa",     "region": "full",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},

    {"key": "RAW_P_chrome_pg_r5",    "model": "RAW_P_chrome",      "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_step_pg_r5",     "model": "RAW_P1_step_only",  "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P0_gap_pg_r5",      "model": "RAW_P0_gap",        "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_pg_r5",   "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_pg_r6",   "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 6.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_pg_all",  "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_huber_r5","model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_huber",      "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_huber_r6","model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_huber",      "max_r": 6.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_unw_r5",  "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "unweighted_l2", "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_pg_fhb",  "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": True,  "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_gap_sa_pg_ang",  "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "ang_shading": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P2_gap_rim_pg_r5",  "model": "RAW_P2_gap_rim_sa", "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_static_wall_r5", "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "static",       "tau_wall": 0.02},
    {"key": "RAW_P1_tau005_r5",      "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.005},
    {"key": "RAW_P1_tau050_r5",      "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.05},
    {"key": "RAW_P1_drxy_r5",        "model": "RAW_P1_gap_sa",     "region": "circ",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02, "refine_mode": "D_dr_xy"},

    {"key": "RAW_P1_crosshair_r5",   "model": "RAW_P1_cross30",    "region": "cross", "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "none"},
    {"key": "RAW_P1_crosshair_r6",   "model": "RAW_P1_cross30",    "region": "cross", "loss_mode": "pg_nll",        "max_r": 6.05, "free_hb": False, "wall_mode": "none"},
    {"key": "RAW_P1_fulltarget_r5",  "model": "RAW_P1_gap_sa",     "region": "full",  "loss_mode": "pg_nll",        "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_fulltarget_r6",  "model": "RAW_P1_gap_sa",     "region": "full",  "loss_mode": "pg_nll",        "max_r": 6.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    {"key": "RAW_P1_fulltarget_all", "model": "RAW_P1_gap_sa",     "region": "full",  "loss_mode": "pg_nll",        "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
]

PF_SPEC_KEYS = [
    "R2D_P1_gap_sa_ff",
    "R2D_P1_gap_sa_pg",
    "R2D_P1_fulltarget_r5",
    "RAW_P1_step_pg_r5",
    "RAW_P1_gap_sa_pg_r5",
    "RAW_P1_gap_sa_pg_r6",
    "RAW_P1_gap_sa_pg_all",
    "RAW_P1_gap_sa_huber_r5",
    "RAW_P1_crosshair_r5",
    "RAW_P1_fulltarget_r5",
    "RAW_P1_fulltarget_r6",
]


def _make_figures(work_dir: pathlib.Path, cal30: dict, summary: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    f31 = np.array(cal30["focus_steps_u31"], dtype=np.float64)
    ax0, ax1, ax2 = axes
    for mk, col, ls, lbl in [
        ("RAW_P_chrome", "#7f7f7f", "--", "RAW P_chrome (t_gap=0)"),
        ("RAW_P0_gap", "#1f77b4", "-", "RAW P0_gap"),
        ("RAW_P1_gap_sa", "#d62728", "-", "RAW P1_gap_sa"),
        ("RAW_P1_cross30", "#2ca02c", "-", "RAW P1_cross30 (crosshair)"),
        ("R2D_P1_gap_sa", "#ff7f0e", "-.", "2D-remap P1_gap_sa"),
    ]:
        if mk not in cal30["self_consistency_30m"]:
            continue
        dh = np.array(cal30["self_consistency_30m"][mk]["D_hat_u31"], dtype=np.float64)
        ax0.plot(f31, dh, color=col, ls=ls, lw=1.6, label=lbl)
        df_mid = 0.5 * (f31[:-1] + f31[1:])
        sl = np.diff(dh) / np.diff(f31) * (-1e3)
        ax1.plot(df_mid, sl, color=col, ls=ls, lw=1.4, label=lbl)
    ax0.axvspan(32525, 32585, color="#ffd966", alpha=0.25, label="Low-slope band")
    ax1.axvspan(32525, 32585, color="#ffd966", alpha=0.25)
    ax0.set_xlabel("Focus motor step"); ax0.set_ylabel("Inverted D_hat (px/step)")
    ax0.set_title("A. 30.60 m Self-Consistency D_hat(f)"); ax0.legend(fontsize=7.5)
    ax1.set_xlabel("Focus motor step"); ax1.set_ylabel("-dD/df (1e-3 px/step/motor step)")
    ax1.set_title("B. 30.60 m Local Slope Profile")

    names_p = [n for n in ["RAW_P_chrome", "RAW_P0_gap", "RAW_P1_gap_sa", "RAW_P1_step_only", "RAW_P1_cross30", "R2D_P1_gap_sa"] if n in cal30["models"]]
    rmses = [cal30["models"][n]["fit_31_rmse_adu"] for n in names_p]
    ypos = np.arange(len(names_p))
    bars = ax2.barh(ypos, rmses, color=["#7f7f7f" if "chrome" in n else ("#ff7f0e" if "R2D" in n else ("#2ca02c" if "cross" in n else "#d62728")) for n in names_p], alpha=0.85)
    ax2.set_yticks(ypos); ax2.set_yticklabels(names_p, fontsize=8)
    ax2.set_xlabel("30.60 m Mean Pixel RMSE (ADU)")
    ax2.set_title("C. 30.60 m Residual (Distinct Domains)")
    for b, n in zip(bars, names_p):
        p = cal30["models"][n]["params"]
        ax2.text(b.get_width() + 1.0, b.get_y() + b.get_height() / 2, f"g={p['g_um']:.1f}, N={p['N_img']:.2f}", va="center", fontsize=7.5)
    ax2.set_xlim(0, max(rmses) * 1.48)
    fig.suptitle("30.60 m Calibration of 65MP RAW-Domain and 2D cv2.remap-Only 4D Forward Models (Gain Weight From 100 m Bursts)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(work_dir / "fig1_30m_raw_vs_2d_calibration.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160)
    rows45 = summary["per_station_32344_full45"]
    zs = np.array([r["z"] for r in rows45], dtype=np.float64)
    iz = 1.0 / zs
    m_far = zs >= 89.5
    for ek, col, ls, mk, lbl in [
        ("EP_disk5_81v", "#7f7f7f", "--", "o", "EP_disk5_81v (archived)"),
        ("1D_P1_gap_sa_lsf", "#9467bd", ":", "s", "1D B-spline P1_lsf"),
        ("1D_E_linf_lsf", "#17becf", "-.", "^", "1D E_linf_lsf (30m emp)"),
        ("R2D_P1_gap_sa_pg", "#ff7f0e", "-", "D", "2D-remap P1_pg (r<=5)"),
        ("RAW_P1_gap_sa_pg_r5", "#d62728", "-", "o", "RAW P1_pg (r<=5)"),
        ("RAW_P1_fulltarget_r5", "#2ca02c", "-", "v", "RAW P1_fulltarget (r<=5)"),
    ]:
        if ek not in rows45[0] or rows45[0][ek] is None:
            continue
        ds = np.array([r[ek] for r in rows45], dtype=np.float64)
        axes[0].plot(iz, ds, color=col, ls=ls, marker=mk, ms=3.2, lw=1.3, label=lbl)
        A_f, C_f, *_ = ev1d.fit_lin(zs[m_far], ds[m_far])
        d_sub = ds[m_far] - (A_f * 0.01 + C_f)
        axes[1].plot(iz[m_far] * 1e3, d_sub, color=col, ls=ls, marker=mk, ms=4.0, lw=1.4, label=f"{lbl} (A={A_f:.1f})")
    axes[0].set_xlabel("1 / Z_APD2 (1/m)"); axes[0].set_ylabel("Estimated D_hat (px/step)")
    axes[0].set_title("A. 32344 Full Range (15.7–117.5 m, n=45)"); axes[0].legend(fontsize=7.2)
    axes[1].set_xlabel("1000 / Z_APD2 (1/km)"); axes[1].set_ylabel("D_hat - D_fit(100 m) (px/step)")
    axes[1].set_title("B. 32344 90–118 m Local Slope"); axes[1].legend(fontsize=7.0)

    ext_keys = [k for k in ["EP_disk5_81v", "1D_P1_gap_sa_lsf", "1D_P1_gap_sa_esf", "1D_E_linf_lsf", "R2D_P1_gap_sa_ff", "R2D_P1_gap_sa_pg", "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_r6", "RAW_P1_crosshair_r5", "RAW_P1_fulltarget_r5"] if k in summary["fullrange_32344"]]
    ext_maes = [summary["fullrange_32344"][k]["train_25_75m_test_90_118m"]["test_mae_m"] for k in ext_keys]
    y_e = np.arange(len(ext_keys))
    axes[2].barh(y_e, ext_maes, color=["#7f7f7f" if "EP_" in k else ("#9467bd" if k.startswith("1D_") else ("#ff7f0e" if k.startswith("R2D_") else "#d62728")) for k in ext_keys], alpha=0.85)
    axes[2].set_yticks(y_e); axes[2].set_yticklabels(ext_keys, fontsize=7.5)
    axes[2].set_xlabel("Same-Batch Holdout MAE (m)")
    axes[2].set_title("C. 32344 Same-Batch 25–75 m -> 90–118 m MAE")
    for y_i, v in enumerate(ext_maes):
        axes[2].text(v + 0.25, y_i, f"{v:.2f} m", va="center", fontsize=7.5)
    axes[2].set_xlim(0, max(ext_maes) * 1.25)
    fig.suptitle("32344 Full-Range D_hat(1/Z) & 90–118 m Local Slope: Same-Batch Replay (RAW vs 2D-Remap vs 1D)", fontsize=10.8)
    fig.tight_layout()
    fig.savefig(work_dir / "fig2_100m_32344_fullrange_raw_vs_2d.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    bar_keys = [k for k in [
        "aa0_81", "aa080_81_hp", "1D_P1_gap_sa_lsf", "1D_E_linf_lsf",
        "R2D_P1_gap_sa_ff", "R2D_P1_gap_sa_pg", "R2D_P1_fulltarget_r5",
        "RAW_P1_step_pg_r5", "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_r6",
        "RAW_P1_gap_sa_pg_all", "RAW_P1_crosshair_r5", "RAW_P1_fulltarget_r5",
    ] if k in summary["cross_focus_summary"]]
    x = np.arange(len(bar_keys))
    w = 0.26
    axes[0].bar(x - w, [summary["cross_focus_summary"][k]["A_32220"] for k in bar_keys], w, label="32220", color="#1f77b4")
    axes[0].bar(x,     [summary["cross_focus_summary"][k]["A_32344"] for k in bar_keys], w, label="32344", color="#d62728")
    axes[0].bar(x + w, [summary["cross_focus_summary"][k]["A_32560"] for k in bar_keys], w, label="32560", color="#2ca02c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(bar_keys, rotation=42, ha="right", fontsize=7.2)
    axes[0].set_ylabel("100 m Local Slope A (px*m)"); axes[0].set_title("A. Cross-Focus 90–118 m Slope A"); axes[0].legend(fontsize=8)

    axes[1].bar(x - w, [summary["cross_focus_summary"][k]["mae_32220"] for k in bar_keys], w, label="32220 (n=15)", color="#1f77b4")
    axes[1].bar(x,     [summary["cross_focus_summary"][k]["mae_32344"] for k in bar_keys], w, label="32344 (n=22)", color="#d62728")
    axes[1].bar(x + w, [summary["cross_focus_summary"][k]["mae_32560"] for k in bar_keys], w, label="32560 (n=14)", color="#2ca02c")
    axes[1].set_xticks(x); axes[1].set_xticklabels(bar_keys, rotation=42, ha="right", fontsize=7.2)
    axes[1].set_ylabel("LODO MAE (m)"); axes[1].set_title("B. 90–118 m LODO MAE"); axes[1].legend(fontsize=8)

    pf322 = summary["single_frame_vs_burst"].get("32220_vis(n=15)", {})
    pf_keys = list(pf322.keys())
    yp = np.arange(len(pf_keys))
    axes[2].barh(yp - 0.18, [pf322[k]["1f_Zstd100_m"] for k in pf_keys], 0.34, label="5x1f Z_std scaled to 100 m", color="#d62728", alpha=0.85)
    axes[2].barh(yp + 0.18, [pf322[k]["1f_lodo_mae_mean_m"] for k in pf_keys], 0.34, label="5x1f LODO MAE (full far set)", color="#1f77b4", alpha=0.80)
    axes[2].axvline(0.81, color="#2ca02c", ls="--", lw=1.5, label="aa0_81 Z_std @100m (0.81 m)")
    axes[2].set_yticks(yp); axes[2].set_yticklabels(pf_keys, fontsize=7.2)
    axes[2].set_xlabel("Depth spread / LODO MAE (m)")
    axes[2].set_title("C. 32220 5x1f Single-Frame Spread & LODO")
    axes[2].legend(fontsize=6.8)

    fig.suptitle("2026-11-27 Three-Focus 100 m Replay: 65MP RAW Direct vs 2D cv2.remap vs 1D & Archived Baselines", fontsize=10.8)
    fig.tight_layout()
    fig.savefig(work_dir / "fig3_100m_3focus_and_1f_noise.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Same-batch 100 m replay of RAW-domain vs 2D-remap forward models.")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--cache-dir", default=None, help="Override raw_roi_cache path (e.g. on P16Gen2)")
    ap.add_argument("--ev100-dir", default=str(EV100_DIR_DEFAULT))
    ap.add_argument("--prev1d-dir", default=str(PREV1D_DIR_DEFAULT))
    ap.add_argument("--models", default=None, help="Comma-separated optical model names to run (worker mode)")
    ap.add_argument("--merge-only", action="store_true", help="Aggregate all model_ckpts/*.json and render figures")
    ap.add_argument("--skip-existing", action="store_true", help="Skip models that already have a checkpoint json")
    ap.add_argument("--n-rays-hi", type=int, default=4_000_000)
    ap.add_argument("--vram-fraction", type=float, default=0.85, help="Hard PyTorch per-process CUDA memory cap (0-1)")
    ap.add_argument("--chunk-ch", type=int, default=48, help="FFT angular channel chunk size")
    ap.add_argument("--max-kfft-elems", type=int, default=28_000_000, help="Max complex elements for cached K1_fft")
    ap.add_argument("--yield-ms", type=float, default=0.0, help="Sleep ms per station to yield GPU to desktop WDDM")
    args = ap.parse_args()

    t_all = time.time()
    work_dir = pathlib.Path(args.work_dir)
    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else (work_dir / "raw_roi_cache")
    ev100_dir = pathlib.Path(args.ev100_dir)
    prev1d_dir = pathlib.Path(args.prev1d_dir)
    ckpt_dir = work_dir / "model_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cal30 = json.loads((work_dir / "calibration_30m_raw_and_2d.json").read_text(encoding="utf-8"))
    d344_full = json.loads((ev100_dir / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
    d344_aa = json.loads((ev100_dir / "aa_ablation_4f_20261127.json").read_text(encoding="utf-8"))
    d322_eval = json.loads((ev100_dir / "focus_32220_eval.json").read_text(encoding="utf-8"))
    d356_eval = json.loads((ev100_dir / "focus_32560_eval.json").read_text(encoding="utf-8"))

    aa_map = {r["pos"]: r for r in d344_aa}
    r344_map = {r["pos"]: r for r in d344_full["records"]}
    r322_map = {r["pos"]: r for r in d322_eval["records"]}
    r356_map = {r["pos"]: r for r in d356_eval["records"]}

    pos_344_full45 = [r["pos"] for r in d344_full["records"] if r["is_clean"]]
    pos_344_cln22 = [r["pos"] for r in d344_full["records"] if r["is_clean"] and r["lidar"]["z_apd2_med_m"] >= 89.5]
    pos_344_edge0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0]
    pos_344_both0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0 and r344_map[p]["sat"]["disc_sat_pct"] == 0]
    pos_344_sat27 = [ar["pos"] for ar in d344_aa if ar["z"] >= 89.5]
    pos_344_needed = sorted(set(pos_344_full45) | set(pos_344_sat27))

    pos_322_vis = [r["pos"] for r in d322_eval["records"] if r["pos"] not in ev1d.EXCL_32220 and r["est"].get("aa0_81") is not None]
    pos_322_auto = [r["pos"] for r in d322_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_322_no003 = [p for p in pos_322_vis if p != "pos_003"]
    pos_322_no019 = [p for p in pos_322_vis if p != "pos_019"]
    pos_322_needed = sorted(set(pos_322_vis) | set(pos_322_auto))

    pos_356_vis = [r["pos"] for r in d356_eval["records"] if r["pos"] not in ev1d.EXCL_32560 and r["est"].get("aa0_81") is not None]
    pos_356_auto = [r["pos"] for r in d356_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_356_no14 = [p for p in pos_356_vis if p != "pos_014"]
    pos_356_no14_15 = [p for p in pos_356_vis if p not in ("pos_014", "pos_015")]
    pos_356_needed = sorted(set(pos_356_vis) | set(pos_356_auto))

    all_station_list: list[tuple[str, str]] = (
        [("focus_32344", p) for p in pos_344_needed]
        + [("focus_32220", p) for p in pos_322_needed]
        + [("focus_32560", p) for p in pos_356_needed]
    )

    specs_by_model: dict[str, list[dict]] = {}
    for sp in METHOD_SPECS:
        specs_by_model.setdefault(sp["model"], []).append(sp)
    pf_key_set = set(PF_SPEC_KEYS)

    if not args.merge_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda" and 0.0 < args.vram_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=0)

        target_models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(specs_by_model.keys())
        for tm in target_models:
            if tm not in specs_by_model:
                raise ValueError(f"Unknown model {tm}; available: {list(specs_by_model.keys())}")
        if args.skip_existing:
            target_models = [m for m in target_models if not (ckpt_dir / f"{m}.json").exists()]
        if not target_models:
            print("[eval_100m_raw_vs_2d] All target model checkpoints already exist.", flush=True)
            if args.models:
                return

        need_any_r2d = any(cal30["models"][m]["domain"] != "raw" for m in target_models)
        need_any_pf = any(any(sp["key"] in pf_key_set for sp in specs_by_model[m]) for m in target_models)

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
        st_meta_map: dict[tuple[str, str], dict] = {(s["dataset"], s["pos"]): s for s in meta["stations"]}

        print(f"[worker] GPU={torch.cuda.get_device_name(0) if dev.type=='cuda' else 'cpu'} | vram_frac={args.vram_fraction} | chunk_ch={args.chunk_ch} | yield_ms={args.yield_ms} | models={target_models}", flush=True)
        print(f"[worker] Preparing {len(all_station_list)} main stations (need_remap2d={need_any_r2d})...", flush=True)
        t_prep = time.time()
        prepared_main: dict[tuple[str, str], dict] = {}
        station_hdr: dict[str, dict[str, dict]] = {"focus_32344": {}, "focus_32220": {}, "focus_32560": {}}
        for ds_name, pos in all_station_list:
            st_m = st_meta_map[(ds_name, pos)]
            npz = np.load(cache_dir / st_m["rel_file"])
            if "raw_frames" in npz:
                frames = npz["raw_frames"]
                raw_img = frames.mean(axis=0, dtype=np.float32)
                sat_m = (frames >= 4095).any(axis=0)
                nf = int(frames.shape[0])
            elif "raw_frame" in npz:
                rf = npz["raw_frame"]
                raw_img = rf.astype(np.float32)
                sat_m = rf >= 4095
                nf = 1
            else:
                raw_img = npz["raw_mean"].astype(np.float32)
                sat_m = npz["sat_mask"] > 0 if "sat_mask" in npz else (raw_img >= 4094.5)
                nf = int(st_m.get("n_frames", 1))
            st_d = _prepare_station_data(st_m, raw_img, sat_m, nf, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=need_any_r2d)
            prepared_main[(ds_name, pos)] = st_d
            station_hdr[ds_name][pos] = {
                "pos": pos, "z": st_d["z"], "u": st_d["u"], "v": st_d["v"],
                "r_in": st_d["r_in"], "r_out": st_d["r_out"], "exp_ms": st_d["exp_ms"],
                "os_used": st_d["os_use"],
                "contour_rms_px": st_d["contour_info"].get("contour_rms_px"),
                "cross_angle_deg": round(math.degrees(st_d["cross_pose"]["angle_rad"]), 2),
            }
        print(f"  prepared {len(prepared_main)} main stations in {time.time() - t_prep:.1f}s", flush=True)

        prepared_pf: dict[tuple[str, str, int], dict] = {}
        if need_any_pf:
            print("[worker] Preparing 145 single-frame burst slices...", flush=True)
            t_pfp = time.time()
            for ds_name, plist in [("focus_32220", pos_322_vis), ("focus_32560", pos_356_vis)]:
                for pos in plist:
                    st_m = st_meta_map[(ds_name, pos)]
                    frames = np.load(cache_dir / st_m["rel_file"])["raw_frames"]
                    for fk in range(5):
                        fr_k = frames[fk]
                        prepared_pf[(ds_name, pos, fk)] = _prepare_station_data(
                            st_m, fr_k.astype(np.float32), fr_k >= 4095, 1, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=need_any_r2d
                        )
            print(f"  prepared {len(prepared_pf)} single frames in {time.time() - t_pfp:.1f}s", flush=True)

        crn_hi = core.GPUCommonRandomRays(args.n_rays_hi, geom.pix_um, dev, seed=1234)
        kr2 = int(round(core.K_HALF_VPX * 2))

        for m_idx, mname in enumerate(target_models, 1):
            t_m = time.time()
            m_specs = specs_by_model[mname]
            minfo = cal30["models"][mname]
            pr = core.OpticalParams(**minfo["params"])
            psf_mode = "raw" if minfo["domain"] == "raw" else "remap2d"
            tr_hi = core.trace_rays_gpu(crn_hi, pr)

            # Build dense PSF banks on GPU slice-by-slice and offload immediately to CPU fp16 -> zero permanent VRAM!
            k4_list, k2_list = [], []
            for Dv in D_DENSE_GRID:
                k4 = core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode, k_rad=core.K_RAD, os_factor=4)
                k4_list.append(k4.reshape(-1, k4.shape[-2], k4.shape[-1]).to(dtype=torch.float16).cpu())
                k2 = core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode, k_rad=kr2, os_factor=2)
                k2_list.append(k2.reshape(-1, k2.shape[-2], k2.shape[-1]).to(dtype=torch.float16).cpu())
                del k4, k2
            K_os4_cpu = torch.stack(k4_list, dim=0)
            K_os2_cpu = torch.stack(k2_list, dim=0)
            del k4_list, k2_list, tr_hi
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_bank = time.time() - t_m

            by_reg: dict[str, list[dict]] = {}
            for sp in m_specs:
                by_reg.setdefault(sp["region"], []).append(sp)

            main_out: dict[str, dict[str, dict]] = {"focus_32344": {}, "focus_32220": {}, "focus_32560": {}}
            for ds_name, pos in all_station_list:
                st_d = prepared_main[(ds_name, pos)]
                rec_m: dict = {}
                for _reg, reg_specs in by_reg.items():
                    out_g = invert_station_model_region(
                        st_d, minfo, K_os4_cpu, K_os2_cpu, reg_specs, alpha_border, dev,
                        chunk_ch=args.chunk_ch, max_kfft_elems=args.max_kfft_elems,
                    )
                    rec_m.update(out_g)
                main_out[ds_name][pos] = rec_m
                if args.yield_ms > 0.0:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    time.sleep(args.yield_ms / 1000.0)

            pf_by_reg: dict[str, list[dict]] = {}
            for sp in m_specs:
                if sp["key"] in pf_key_set:
                    pf_by_reg.setdefault(sp["region"], []).append(sp)
            pf_out: dict[str, dict] = {
                "focus_32220": {sp["key"]: {p: [None] * 5 for p in pos_322_vis} for sp in m_specs if sp["key"] in pf_key_set},
                "focus_32560": {sp["key"]: {p: [None] * 5 for p in pos_356_vis} for sp in m_specs if sp["key"] in pf_key_set},
            }
            if pf_by_reg:
                for (ds_name, pos, fk), st_dk in prepared_pf.items():
                    for _reg, reg_specs in pf_by_reg.items():
                        out_g = invert_station_model_region(
                            st_dk, minfo, K_os4_cpu, None, reg_specs, alpha_border, dev,
                            chunk_ch=args.chunk_ch, max_kfft_elems=args.max_kfft_elems,
                        )
                        for k_sp, v_sp in out_g.items():
                            pf_out[ds_name][k_sp][pos][fk] = v_sp["D_hat"]
                    if args.yield_ms > 0.0:
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        time.sleep(args.yield_ms / 1000.0)

            ckpt_payload = {
                "model": mname,
                "elapsed_s": round(time.time() - t_m, 2),
                "bank_s": round(t_bank, 2),
                "env": {"cv2": cv2.__version__, "numpy": np.__version__, "torch": torch.__version__},
                "station_hdr": station_hdr,
                "main_results": main_out,
                "pf_results": pf_out,
            }
            (ckpt_dir / f"{mname}.json").write_text(json.dumps(ckpt_payload, indent=2), encoding="utf-8")
            del K_os4_cpu, K_os2_cpu
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            peak_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
            print(
                f"  [Model {m_idx:2d}/{len(target_models)}] {mname:18s} ({len(m_specs):2d} specs, {sum(len(v) for v in pf_by_reg.values())} pf): "
                f"bank={t_bank:.1f}s, total={time.time() - t_m:.1f}s, peak_alloc={peak_mb:.0f}MB -> saved ckpt",
                flush=True,
            )

        if args.models:
            print(f"[worker] Finished requested models in {time.time() - t_all:.1f}s.", flush=True)
            return

    # --- MERGE & SUMMARY MODE ---
    missing = [m for m in specs_by_model if not (ckpt_dir / f"{m}.json").exists()]
    if missing:
        raise FileNotFoundError(f"Missing model checkpoints in {ckpt_dir}: {missing}")

    prev1d = json.loads((prev1d_dir / "eval_100m_forward_mle_summary.json").read_text(encoding="utf-8"))
    p1d_344 = {r["pos"]: r for r in prev1d["per_station_32344_full45"]}
    p1d_322 = {r["pos"]: r for r in prev1d["per_station_32220_vis"]}
    p1d_356 = {r["pos"]: r for r in prev1d["per_station_32560_vis"]}

    per_ds_results: dict[str, dict[str, dict]] = {"focus_32344": {}, "focus_32220": {}, "focus_32560": {}}
    pf_eval: dict[str, dict] = {
        "focus_32220": {k: {p: [None] * 5 for p in pos_322_vis} for k in PF_SPEC_KEYS},
        "focus_32560": {k: {p: [None] * 5 for p in pos_356_vis} for k in PF_SPEC_KEYS},
    }
    model_timings: dict[str, dict] = {}
    hdr_loaded = False
    hdr_ref: dict | None = None
    hdr_mismatches = 0
    for mname in specs_by_model:
        ck = json.loads((ckpt_dir / f"{mname}.json").read_text(encoding="utf-8"))
        model_timings[mname] = {"elapsed_s": ck["elapsed_s"], "bank_s": ck["bank_s"]}
        if not hdr_loaded:
            hdr_ref = ck["station_hdr"]
            for ds_name, pos_dict in ck["station_hdr"].items():
                for pos, hdr in pos_dict.items():
                    per_ds_results[ds_name][pos] = dict(hdr, models={})
            hdr_loaded = True
        else:
            ck_hdr = ck["station_hdr"]
            all_ds = set(hdr_ref.keys()) | set(ck_hdr.keys())
            for ds_name in all_ds:
                ref_pos = hdr_ref.get(ds_name, {})
                ck_pos = ck_hdr.get(ds_name, {})
                for pos in set(ref_pos.keys()) | set(ck_pos.keys()):
                    if pos not in ref_pos or pos not in ck_pos or ck_pos[pos] != ref_pos[pos]:
                        hdr_mismatches += 1
        for ds_name, pos_dict in ck["main_results"].items():
            for pos, spec_dict in pos_dict.items():
                per_ds_results[ds_name][pos]["models"].update(spec_dict)
        for ds_name, sp_dict in ck["pf_results"].items():
            for k_sp, p_dict in sp_dict.items():
                pf_eval[ds_name][k_sp] = p_dict
    print(f"[merge] Cross-checkpoint station_hdr mismatches: {hdr_mismatches}", flush=True)
    if hdr_mismatches > 0:
        raise RuntimeError(f"Detected {hdr_mismatches} cross-checkpoint station_hdr pose/contour mismatches!")

    def _get_series(ds_name: str, pos_list: list[str], est_name: str):
        zs, ds, us, vs = [], [], [], []
        n_bnd, rmses, rmffs, chi2s, npixs, ms_ref, ms_tot = 0, [], [], [], [], [], []
        for p in pos_list:
            rec = per_ds_results[ds_name][p]
            zs.append(rec["z"]); us.append(rec["u"]); vs.append(rec["v"])
            if est_name == "aa0_81":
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
            elif est_name.startswith("1D_"):
                orig_k = est_name[3:]
                mp1 = p1d_344 if ds_name == "focus_32344" else (p1d_322 if ds_name == "focus_32220" else p1d_356)
                ds.append(float(mp1[p][orig_k]) if p in mp1 else float("nan"))
            else:
                mo = rec["models"][est_name]
                ds.append(float(mo["D_hat"]))
                if mo["hit_boundary"]:
                    n_bnd += 1
                if mo.get("rmse_adu") is not None:
                    rmses.append(float(mo["rmse_adu"]))
                if mo.get("rmse_ff_ratio") is not None:
                    rmffs.append(float(mo["rmse_ff_ratio"]))
                msr_v = mo.get("mean_std_resid_sq", mo.get("chi2_red"))
                if msr_v is not None:
                    chi2s.append(float(msr_v))
                npixs.append(int(mo["n_pix"]))
                ms_ref.append(float(mo["elapsed_ms_refine"]))
                ms_tot.append(float(mo["elapsed_ms_total_est"]))
        return (
            np.array(zs), np.array(ds), np.array(us), np.array(vs), n_bnd,
            (float(np.mean(rmses)) if rmses else float("nan")),
            (float(np.mean(rmffs)) if rmffs else float("nan")),
            (float(np.mean(chi2s)) if chi2s else float("nan")),
            (float(np.mean(npixs)) if npixs else float("nan")),
            (float(np.mean(ms_ref)) if ms_ref else float("nan")),
            (float(np.mean(ms_tot)) if ms_tot else float("nan")),
        )

    est_list_100m = [
        "aa0_81", "aa080_81_hp", "IndepCtr_mean",
        "1D_P1_gap_sa_lsf", "1D_P1_gap_sa_esf", "1D_E_linf_lsf",
    ] + [sp["key"] for sp in METHOD_SPECS]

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
        "protocol_note": (
            "65MP RAW-domain vs 2D cv2.remap-only 2D forward heteroscedastic Gaussian (2-step IRLS) replay. "
            "Optical parameters, alpha_border, and crosshair ratios are fitted on 2026-11-27 30.60 m 31-step scan images; "
            "shot-noise gain weight gain_single=0.3726 ADU/e- originates from a preliminary 100 m burst PTC estimate "
            "(sensitivity audited in sol62_blocking_controls.json). All 10 main model checkpoints share identical saved 81-station summaries (hdr_mismatches=0)."
        ),
        "hdr_mismatches": hdr_mismatches,
        "model_timings": model_timings,
        "models_100m": {},
        "fullrange_32344": {},
        "single_frame_vs_burst": {},
        "repeatability": {},
        "uv_confound": {},
        "cross_focus_summary": {},
        "compute_profile": {},
        "per_station_32344_full45": [],
        "per_station_32220_vis": [],
        "per_station_32560_vis": [],
    }

    for dlabel, ds_name, plist in datasets_100m:
        summary["models_100m"][dlabel] = {}
        for ek in est_list_100m:
            zs, ds, us, vs, nb, rm, rmff, c2, npx, msr, mst = _get_series(ds_name, plist, ek)
            if not np.all(np.isfinite(ds)):
                continue
            res_e = ev1d.eval_lodo_and_split(zs, ds, plist)
            res_e["n_boundary_hits"] = nb
            if math.isfinite(rm):
                res_e["mean_rmse_adu"] = round(rm, 4)
            if math.isfinite(rmff):
                res_e["mean_rmse_ff_ratio"] = round(rmff, 5)
            if math.isfinite(c2):
                res_e["mean_std_resid_sq"] = round(c2, 2)
            if math.isfinite(npx):
                res_e["mean_n_pix"] = int(round(npx))
                res_e["mean_elapsed_ms_refine"] = round(msr, 1)
                res_e["mean_elapsed_ms_total_est"] = round(mst, 1)
            summary["models_100m"][dlabel][ek] = res_e

        if dlabel in ("32220_vis(n=15)", "32344_clean(n=22)", "32560_vis(n=14)"):
            summary["uv_confound"][dlabel] = {}
            for ek in ("aa0_81", "R2D_P1_gap_sa_pg", "R2D_P1_gap_sa_ff", "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_r6", "RAW_P1_crosshair_r5", "RAW_P1_fulltarget_r5"):
                zs, ds, us, vs, *_ = _get_series(ds_name, plist, ek)
                summary["uv_confound"][dlabel][ek] = ev1d.check_uv_confound(zs, ds, us, vs)

    pos_344_ge25 = [p for p in pos_344_full45 if per_ds_results["focus_32344"][p]["z"] >= 25.0]
    full_est = [
        "EP_disk5_81v", "aa080_81_hp", "IndepCtr_mean",
        "1D_P1_gap_sa_lsf", "1D_P1_gap_sa_esf", "1D_E_linf_lsf",
    ] + [sp["key"] for sp in METHOD_SPECS]
    for ek in full_est:
        zs45, ds45, _, _, nb45, *_ = _get_series("focus_32344", pos_344_full45, ek)
        if not np.all(np.isfinite(ds45)):
            continue
        zs25, ds25, _, _, nb25, *_ = _get_series("focus_32344", pos_344_ge25, ek)

        def _seg(zv, dv, lo, hi):
            m = (zv >= lo) & (zv < hi)
            if int(m.sum()) < 3:
                return None
            A, C0, seA, rmsd, r2 = ev1d.fit_lin(zv[m], dv[m])
            return {"n": int(m.sum()), "A": round(A, 3), "se_A": round(seA, 3), "R2": round(r2, 4), "rmsD": round(rmsd, 5)}

        ev45 = ev1d.eval_lodo_and_split(zs45, ds45, pos_344_full45)
        ev25 = ev1d.eval_lodo_and_split(zs25, ds25, pos_344_ge25)
        A_g25, C_g25, *_ = ev1d.fit_lin(zs25, ds25)
        m_far25 = zs25 >= 89.5
        e_far_g25 = A_g25 / (ds25[m_far25] - C_g25) - zs25[m_far25]
        A_g45, C_g45, *_ = ev1d.fit_lin(zs45, ds45)
        m_far45 = zs45 >= 89.5
        e_far_g45 = A_g45 / (ds45[m_far45] - C_g45) - zs45[m_far45]

        m_tr25 = (zs25 >= 25.0) & (zs25 < 75.0)
        A_m25, C_m25, *_ = ev1d.fit_lin(zs25[m_tr25], ds25[m_tr25])
        e_mid25 = A_m25 / (ds25[m_far25] - C_m25) - zs25[m_far25]

        m_tr15 = (zs45 >= 15.0) & (zs45 < 75.0)
        A_m15, C_m15, *_ = ev1d.fit_lin(zs45[m_tr15], ds45[m_tr15])
        e_mid15 = A_m15 / (ds45[m_far45] - C_m15) - zs45[m_far45]

        s_mid = _seg(zs45, ds45, 35.0, 72.0)
        s_far = _seg(zs45, ds45, 89.5, 120.0)
        summary["fullrange_32344"][ek] = {
            "n_45_boundary_hits": nb45,
            "n_ge25_boundary_hits": nb25,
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
            "seg_all_89p5_120m": s_far,
            "far_over_mid_slope_ratio": round(s_far["A"] / s_mid["A"], 4) if (s_mid and s_far) else None,
        }

    for dlabel, ds_name, plist in [("32220_vis(n=15)", "focus_32220", pos_322_vis), ("32560_vis(n=14)", "focus_32560", pos_356_vis)]:
        zz = np.array([per_ds_results[ds_name][p]["z"] for p in plist])
        summary["single_frame_vs_burst"][dlabel] = {}
        for mname in PF_SPEC_KEYS:
            a1s, r1s, l1s, le1s = [], [], [], []
            for fk in range(5):
                dk = np.array([pf_eval[ds_name][mname][p][fk] for p in plist])
                Ak, _, _, rmsk, _ = ev1d.fit_lin(zz, dk)
                ek = ev1d.lodo_vec(zz, dk)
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

    rep_groups = {
        "32220_vis(n=15)": ("focus_32220", [["pos_005", "pos_006"], ["pos_010", "pos_011"], ["pos_022", "pos_024"]]),
        "32344_clean(n=22)": ("focus_32344", [["pos_074", "pos_075"], ["pos_064", "pos_065"], ["pos_057", "pos_059", "pos_060"], ["pos_053", "pos_054"]]),
        "32560_vis(n=14)": ("focus_32560", [["pos_006", "pos_007"], ["pos_012", "pos_013"]]),
    }
    for dlabel, (ds_name, grps) in rep_groups.items():
        summary["repeatability"][dlabel] = {}
        dof = sum(len(g) - 1 for g in grps)
        for mname in ("aa0_81", "aa080_81_hp", "R2D_P1_gap_sa_ff", "R2D_P1_gap_sa_pg", "R2D_P1_fulltarget_r5", "RAW_P1_step_pg_r5", "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_r6", "RAW_P1_gap_sa_pg_all", "RAW_P1_crosshair_r5", "RAW_P1_fulltarget_r5"):
            A_ref = summary["models_100m"][dlabel][mname]["A"]
            ss = 0.0
            for g in grps:
                _, vals, *_ = _get_series(ds_name, g, mname)
                ss += (len(g) - 1) * float(np.var(vals, ddof=1))
            dstd = math.sqrt(ss / dof)
            summary["repeatability"][dlabel][mname] = {
                "dof": dof,
                "D_std": round(dstd, 6),
                "Z_std100_m": round(dstd * 10000.0 / abs(A_ref), 3) if abs(A_ref) > 1e-6 else None,
            }

    for mname in est_list_100m:
        if mname not in summary["models_100m"]["32220_vis(n=15)"]:
            continue
        m322 = summary["models_100m"]["32220_vis(n=15)"][mname]
        m344 = summary["models_100m"]["32344_clean(n=22)"][mname]
        m356 = summary["models_100m"]["32560_vis(n=14)"][mname]
        a322, a344, a356 = m322["A"], m344["A"], m356["A"]
        summary["cross_focus_summary"][mname] = {
            "A_32220": a322, "A_32344": a344, "A_32560": a356,
            "ratio_322_over_356": round(a322 / a356, 3) if abs(a356) > 1e-6 else None,
            "ratio_max_over_min": round(max(a322, a344, a356) / max(min(a322, a344, a356), 1e-6), 3),
            "mae_32220": m322["lodo_mae_m"], "mae_32344": m344["lodo_mae_m"], "mae_32560": m356["lodo_mae_m"],
            "max_32220": m322["lodo_max_m"], "max_32344": m344["lodo_max_m"], "max_32560": m356["lodo_max_m"],
            "mae95_32220": m322["lodo_95_105_mae_m"], "mae95_32344": m344["lodo_95_105_mae_m"], "mae95_32560": m356["lodo_95_105_mae_m"],
        }
        if "mean_n_pix" in m322:
            summary["compute_profile"][mname] = {
                "mean_n_pix_32220": m322["mean_n_pix"],
                "mean_n_pix_32344": m344["mean_n_pix"],
                "mean_elapsed_ms_refine_32220": m322["mean_elapsed_ms_refine"],
                "mean_elapsed_ms_total_32220": m322["mean_elapsed_ms_total_est"],
            }

    dump_keys = [sp["key"] for sp in METHOD_SPECS]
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
                "os_used": r["os_used"], "contour_rms_px": r["contour_rms_px"], "cross_angle_deg": r["cross_angle_deg"],
            }
            if ds_name == "focus_32344":
                row["leg"] = r344_map[p]["leg"]
                row["aa0_81"] = round(float(aa_map[p]["aa0_81_full"]), 5) if p in aa_map else None
                row["EP_disk5_81v"] = round(float(r344_map[p]["est"]["EP_disk5_81v"]), 5)
                row["aa080_81_hp"] = round(float(r344_map[p]["est"]["EP_disk5_81v_hp"]), 5)
                if p in p1d_344:
                    for k1 in ("P1_gap_sa_lsf", "P1_gap_sa_esf", "E_linf_lsf"):
                        row[f"1D_{k1}"] = p1d_344[p].get(k1)
            elif ds_name == "focus_32220":
                row["aa0_81"] = round(float(r322_map[p]["est"]["aa0_81"]), 5)
                row["aa080_81_hp"] = round(float(r322_map[p]["est"]["aa080_81_hp"]), 5)
                if p in p1d_322:
                    for k1 in ("P1_gap_sa_lsf", "P1_gap_sa_esf", "E_linf_lsf"):
                        row[f"1D_{k1}"] = p1d_322[p].get(k1)
            else:
                row["aa0_81"] = round(float(r356_map[p]["est"]["aa0_81"]), 5)
                row["aa080_81_hp"] = round(float(r356_map[p]["est"]["aa080_81_hp"]), 5)
                if p in p1d_356:
                    for k1 in ("P1_gap_sa_lsf", "P1_gap_sa_esf", "E_linf_lsf"):
                        row[f"1D_{k1}"] = p1d_356[p].get(k1)
            for mk in dump_keys:
                row[mk] = r["models"][mk]["D_hat"]
            rows.append(row)
        summary[key_out] = rows

    summary["per_frame_5x1f_D_hat"] = pf_eval
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    out_json = work_dir / "eval_100m_raw_vs_2d_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CROSS-FOCUS 100 m SUMMARY (32220 n=15 / 32344 n=22 / 32560 n=14) ===")
    print(f"{'Estimator':24s} | {'A_322':>6s} {'A_344':>6s} {'A_356':>6s} {'max/min':>7s} | {'MAE_322':>7s} {'MAE_344':>7s} {'MAE_356':>7s} | {'95-105m (322/344/356)':>22s}")
    for ek, v in summary["cross_focus_summary"].items():
        print(
            f"{ek:24s} | {v['A_32220']:6.2f} {v['A_32344']:6.2f} {v['A_32560']:6.2f} {v['ratio_max_over_min']:7.2f} | "
            f"{v['mae_32220']:7.3f} {v['mae_32344']:7.3f} {v['mae_32560']:7.3f} | "
            f"{v['mae95_32220']:6.3f} / {v['mae95_32344']:6.3f} / {v['mae95_32560']:6.3f}"
        )

    print("\n=== 32220 5x1f SINGLE-FRAME NOISE & LODO (aa0_81 1f_Zstd100 = 0.81 m) ===")
    for mk, v in summary["single_frame_vs_burst"]["32220_vis(n=15)"].items():
        print(f"  {mk:24s} | 1f_Zstd100={v['1f_Zstd100_m']:6.3f} m | 1f_LODO={v['1f_lodo_mae_mean_m']:6.3f} m {v['1f_lodo_mae_minmax_m']} | 5f_LODO={v['5f_lodo_mae_m']:6.3f} m")

    print("\n=== 32344 FULL-RANGE LINEARITY (n=45, Z>=25 m n=38) ===")
    print(f"{'Estimator':24s} | {'A(15-35)':>8s} {'A(35-72)':>8s} {'A(90-118)':>9s} {'far/mid':>7s} | {'R2_38':>7s} {'25-75->far':>10s} {'15-75->far':>10s}")
    for ek, v in summary["fullrange_32344"].items():
        a1 = v["seg_all_15_35m"]["A"]
        a2 = v["seg_all_35_72m"]["A"]
        a3 = v["seg_all_89p5_120m"]["A"]
        fr = v["far_over_mid_slope_ratio"]
        print(
            f"{ek:24s} | {a1:8.2f} {a2:8.2f} {a3:9.2f} {fr:7.3f} | "
            f"{v['global_ge25']['R2']:7.4f} {v['train_25_75m_test_90_118m']['test_mae_m']:10.3f} {v['train_15_75m_test_90_118m']['test_mae_m']:10.3f}"
        )

    _make_figures(work_dir, cal30, summary)
    print(f"\n[DONE] Saved {out_json} and 3 figures in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
