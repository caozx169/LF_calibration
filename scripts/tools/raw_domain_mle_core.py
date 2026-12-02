"""GPU-accelerated 65MP RAW-domain & 2D sub-aperture forward optical model and Poisson-Gaussian MLE core.

Implements:
  1. Exact affine + lookup coordinate mapping between physical 65MP CMOS RAW pixels (X, Y) and
     upright microlens lattice indices (ix, iy) + continuous sub-pixel angular offset (du, dv).
  2. Common-Random-Numbers (CRN) 4D ray-optics tracer on CUDA (matching
     archive/scripts_202611_13x13_mle_precursors/calibrate_13x13_forward_model.py
     physics and sign conventions) with exact 8-fold D4 square-MLA symmetrization for two sensor kernels:
       - "raw":     physical 1x1 CMOS pixel boxcar + CMOS Gaussian blur on 0.5 raw-px angular grid (29x29)
       - "remap2d": cv2.remap INTER_LINEAR effective kernel (boxcar * tent = quadratic B-spline) on 13x13 grid
  3. Exact 2D circular-target (+ scaled white inner border, + optional black '+' crosshair) analytical
     renderer on 4x oversampled microlens grid, convolved via batched GPU 2D FFT.
  4. Physics-based outer-corridor-wall contamination fraction C_wall(X, Y; D) and static safe masks.
  5. Exact Poisson-Gaussian Variable-Projection MLE (pure PG-NLL and PG-standardized Huber IRLS), plus
     flat-fielded 2D sub-aperture MLE for apples-to-apples domain comparison.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

P_UM = 41.6
A_R_UM = 19.8
F_DESIGN_UM = 116.48  # Derived design focal length (41.6 um pitch / F2.8 nominal)
DEFAULT_GAIN_ADU_PER_E = 0.3726  # Preliminary 100 m burst PTC estimate (sensitivity audited; replace with independent dark/white PTC)

# Angular grid for RAW domain: [-7.0, +7.0] step 0.5 raw px -> 29x29 nodes
RAW_U_MIN = -7.0
RAW_U_STEP = 0.5
RAW_N_U = 29

# Angular grid for 2D cv2.remap domain: [-6, +6] step 1.0 raw px -> 13x13 views
REMAP_U_MIN = -6.0
REMAP_U_STEP = 1.0
REMAP_N_U = 13

# Spatial oversampling & PSF kernel support (view-pixel units)
OS = 4  # 0.25 view-px grid
K_HALF_VPX = 11.0  # covers [-11, +11] view px (supports |D| up to ~1.5 across r<=6.5)
K_RAD = int(round(K_HALF_VPX * OS))  # 44
K_SIZE = 2 * K_RAD + 1  # 89


@dataclass
class OpticalParams:
    g_um: float = 143.9
    N_img: float = 3.22
    t_gap: float = 1.0
    rim_width_um: float = 0.0
    rim_power_frac: float = 1.0
    blur_px: float = 0.85
    sigma_edge_px: float = 0.35
    c_sa: float = 0.0


class LatticeGeometry:
    """Exact upright microlens lattice geometry from mla_centers_ideal.npy."""

    def __init__(self, centers_yx: np.ndarray):
        self.centers_yx = centers_yx.astype(np.float64)
        self.nr, self.nc = int(centers_yx.shape[0]), int(centers_yx.shape[1])
        self.cy_up = self.centers_yx[..., 0][::-1, ::-1].copy()
        self.cx_up = self.centers_yx[..., 1][::-1, ::-1].copy()

        # Unit raw-pixel basis vectors (cu, ru) matching lf_wide_angle_estimator.get_lattice_unit_vectors
        rows, cols = np.indices((self.nr, self.nc))
        des = np.column_stack([np.ones(rows.size), cols.ravel(), rows.ravel()])
        bx = np.linalg.lstsq(des, self.centers_yx[..., 1].ravel(), rcond=None)[0]
        by = np.linalg.lstsq(des, self.centers_yx[..., 0].ravel(), rcond=None)[0]
        cu = np.array([bx[1], by[1]], dtype=np.float64)
        ru = np.array([bx[2], by[2]], dtype=np.float64)
        self.pitch_x = float(np.linalg.norm(cu))
        self.pitch_y = float(np.linalg.norm(ru))
        self.n_ang_mean = 0.5 * (self.pitch_x + self.pitch_y)
        self.pix_um = P_UM / self.n_ang_mean
        self.cu = cu / self.pitch_x
        self.ru = ru / self.pitch_y

        # Exact affine map from upright (x_ml, y_ml) -> raw (X, Y)
        bx_u = np.linalg.lstsq(des, self.cx_up.ravel(), rcond=None)[0]
        by_u = np.linalg.lstsq(des, self.cy_up.ravel(), rcond=None)[0]
        self.raw0 = np.array([bx_u[0], by_u[0]], dtype=np.float64)
        self.M_ml2raw = np.array([[bx_u[1], bx_u[2]], [by_u[1], by_u[2]]], dtype=np.float64)
        self.M_raw2ml = np.linalg.inv(self.M_ml2raw)
        rx = self.cx_up - (des @ bx_u).reshape(self.nr, self.nc)
        ry = self.cy_up - (des @ by_u).reshape(self.nr, self.nc)
        self.max_affine_resid_px = float(max(np.abs(rx).max(), np.abs(ry).max()))

    def map_raw_box_pixels(self, raw_box_yx: list[int], ml_box_yx: list[int]) -> dict[str, np.ndarray]:
        """Map every integer RAW pixel inside raw_box_yx to local upright (ly, lx) and continuous (du, dv)."""
        ry0, ry1, rx0, rx1 = [int(v) for v in raw_box_yx]
        mly0, mly1, mlx0, mlx1 = [int(v) for v in ml_box_yx]
        H_r, W_r = ry1 - ry0, rx1 - rx0
        yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float64)

        dx0 = xx - self.raw0[0]
        dy0 = yy - self.raw0[1]
        x_cont = self.M_raw2ml[0, 0] * dx0 + self.M_raw2ml[0, 1] * dy0
        y_cont = self.M_raw2ml[1, 0] * dx0 + self.M_raw2ml[1, 1] * dy0

        ix = np.rint(x_cont).astype(np.int32)
        iy = np.rint(y_cont).astype(np.int32)
        in_ml = (ix >= mlx0) & (ix < mlx1) & (iy >= mly0) & (iy < mly1)

        ix_c = np.clip(ix, 0, self.nc - 1)
        iy_c = np.clip(iy, 0, self.nr - 1)
        dX = xx - self.cx_up[iy_c, ix_c]
        dY = yy - self.cy_up[iy_c, ix_c]

        # Upright angular offset convention: X = cx_up - du * cu_x - dv * ru_x
        du = -(dX * self.cu[0] + dY * self.cu[1])
        dv = -(dX * self.ru[0] + dY * self.ru[1])

        return {
            "in_ml": in_ml,
            "lx": (ix - mlx0).astype(np.int32),
            "ly": (iy - mly0).astype(np.int32),
            "du": du.astype(np.float32),
            "dv": dv.astype(np.float32),
            "ix": ix,
            "iy": iy,
        }

    def decode_remap2d_views(
        self,
        raw_sub_crop: np.ndarray,
        white_crop: np.ndarray,
        dark_var_crop: np.ndarray,
        sat_mask_crop: np.ndarray,
        raw_box_yx: list[int],
        ml_box_yx: list[int],
        max_r_view: float = 6.05,
    ) -> dict[str, np.ndarray]:
        """Decode exact cv2.remap INTER_LINEAR 2D sub-aperture crops (zero B-spline) + white & validity."""
        ry0, ry1, rx0, rx1 = [int(v) for v in raw_box_yx]
        mly0, mly1, mlx0, mlx1 = [int(v) for v in ml_box_yx]
        cx_c = self.cx_up[mly0:mly1, mlx0:mlx1] - float(rx0)
        cy_c = self.cy_up[mly0:mly1, mlx0:mlx1] - float(ry0)

        views = [(dv, du) for dv in range(-6, 7) for du in range(-6, 7) if math.hypot(du, dv) <= max_r_view]
        nv = len(views)
        h_ml, w_ml = mly1 - mly0, mlx1 - mlx0
        rv_all = np.empty((nv, h_ml, w_ml), dtype=np.float32)
        wv_all = np.empty((nv, h_ml, w_ml), dtype=np.float32)
        dv_all = np.empty((nv, h_ml, w_ml), dtype=np.float32)
        sat_all = np.empty((nv, h_ml, w_ml), dtype=np.float32)

        raw_f = np.ascontiguousarray(raw_sub_crop, dtype=np.float32)
        wh_f = np.ascontiguousarray(white_crop, dtype=np.float32)
        dkv_f = np.ascontiguousarray(dark_var_crop, dtype=np.float32)
        sat_f = np.ascontiguousarray(sat_mask_crop, dtype=np.float32)

        for k, (dv, du) in enumerate(views):
            du_e, dv_e = -du, -dv
            sx = np.ascontiguousarray(cx_c + du_e * self.cu[0] + dv_e * self.ru[0], dtype=np.float32)
            sy = np.ascontiguousarray(cy_c + du_e * self.cu[1] + dv_e * self.ru[1], dtype=np.float32)
            rv_all[k] = cv2.remap(raw_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wv_all[k] = cv2.remap(wh_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dv_all[k] = cv2.remap(dkv_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sat_all[k] = cv2.remap(sat_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        return {
            "views": views,
            "rv": rv_all,
            "wv": wv_all,
            "dvar": dv_all,
            "sat": sat_all > 0.01,
        }


class GPUCommonRandomRays:
    """Common-Random-Numbers 4D ray ensemble resident on CUDA for low-noise optical modeling."""

    def __init__(self, n_rays: int, pix_um: float, device: torch.device, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.n_rays = int(n_rays)
        self.pix_um = float(pix_um)
        self.device = device

        x_um = rng.uniform(-1.5 * P_UM, 1.5 * P_UM, size=(n_rays, 2)).astype(np.float32)
        c_um = np.round(x_um / P_UM) * P_UM
        dx_c = x_um - c_um
        rad_c = np.hypot(dx_c[:, 0], dx_c[:, 1]).astype(np.float32)
        b_view = (-x_um / P_UM).astype(np.float32)
        in_center_cell = (np.abs(c_um[:, 0]) < 1e-3) & (np.abs(c_um[:, 1]) < 1e-3)

        u_r = rng.uniform(0.0, 1.0, size=n_rays).astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_rays).astype(np.float32)
        r = np.sqrt(u_r)
        rho = np.column_stack([r * np.cos(ang), r * np.sin(ang)]).astype(np.float32)
        z_blur = rng.standard_normal(size=(n_rays, 2)).astype(np.float32)

        self.c_um = torch.from_numpy(c_um).to(device)
        self.dx_c = torch.from_numpy(dx_c).to(device)
        self.rad_c = torch.from_numpy(rad_c).to(device)
        self.b_view = torch.from_numpy(b_view).to(device)
        self.in_center_cell = torch.from_numpy(in_center_cell).to(device)
        self.rho = torch.from_numpy(rho).to(device)
        self.rho_r2 = torch.from_numpy(u_r).to(device)
        self.z_blur = torch.from_numpy(z_blur).to(device)


def _bspline2_torch(t: torch.Tensor) -> torch.Tensor:
    at = torch.abs(t)
    return torch.where(at <= 0.5, 0.75 - at * at, torch.where(at <= 1.5, 0.5 * (1.5 - at) ** 2, torch.zeros_like(at)))


def trace_rays_gpu(crn: GPUCommonRandomRays, pr: OpticalParams) -> dict[str, torch.Tensor | float]:
    """Trace CRN rays through un-chromed 13x13 MLA onto CMOS plane on CUDA."""
    th = 1.0 / (2.0 * float(pr.N_img))
    in_lens = crn.rad_c <= A_R_UM
    power = torch.zeros(crn.n_rays, dtype=torch.float32, device=crn.device)
    if pr.rim_width_um > 1e-4:
        r_inner = max(0.0, A_R_UM - float(pr.rim_width_um))
        in_core = crn.rad_c <= r_inner
        in_rim = in_lens & (~in_core)
        power[in_core] = 1.0
        frac = (crn.rad_c[in_rim] - r_inner) / max(float(pr.rim_width_um), 1e-6)
        power[in_rim] = 1.0 - (1.0 - float(pr.rim_power_frac)) * frac
    else:
        power[in_lens] = 1.0

    w = torch.where(in_lens, torch.ones_like(power), torch.full_like(power, float(pr.t_gap)))
    theta = -th * crn.rho
    s_um = crn.c_um + crn.dx_c * (1.0 - power[:, None] * (float(pr.g_um) / F_DESIGN_UM)) + float(pr.g_um) * theta
    if pr.blur_px > 0.0:
        s_um = s_um + (float(pr.blur_px) * crn.pix_um) * crn.z_blur
    s_px = s_um / crn.pix_um

    keep = (torch.abs(s_px[:, 0]) < 8.6) & (torch.abs(s_px[:, 1]) < 8.6) & (w > 0.0)
    s_k = s_px[keep]
    b_k = crn.b_view[keep]
    rho_k = crn.rho[keep]
    r2_k = crn.rho_r2[keep]
    w_k = w[keep]
    is_core = in_lens[keep] & crn.in_center_cell[keep]

    r_img_px = float(pr.g_um) / (2.0 * float(pr.N_img) * crn.pix_um)
    p_raw = -r_img_px * rho_k

    # Normalize p_view so core lenslet mean at du=+1 equals +1.0 (matches calibrate_13x13_forward_model.py)
    k_u1 = _bspline2_torch(s_k[:, 0] - 1.0) * _bspline2_torch(s_k[:, 1]) * w_k
    m_core = is_core & (k_u1 > 0.0)
    if torch.any(m_core):
        core_p1 = float((torch.sum(k_u1[m_core] * p_raw[m_core, 0]) / torch.sum(k_u1[m_core])).item())
    else:
        core_p1 = 1.0
    p_norm_scale = 1.0 / max(abs(core_p1), 1e-6)
    p_k = p_raw * p_norm_scale

    # Precompute base object-plane shift at D=0: delta_x0 = -b_view + c_sa * (r2 - 0.5) * p_view
    # (Ray landing at microlens (ix, iy) reads target at (ix + delta_x, iy + delta_y).)
    sa_term = (float(pr.c_sa) * (r2_k - 0.5))[:, None] * p_k
    dx0_k = -b_k + sa_term

    return {
        "s_px": s_k,
        "dx0": dx0_k,
        "p_view": p_k,
        "w": w_k,
        "r_img_px": r_img_px,
        "p_norm_scale": p_norm_scale,
    }


def _d4_symmetrize_psf(K: torch.Tensor) -> torch.Tensor:
    """Apply exact 8-fold D4 square symmetry to K of shape (Nv, Nu, Ky, Kx)."""
    # Mirrors: (u, x) flip, (v, y) flip, both, plus transpose (u<->v, x<->y) and its 3 mirrors
    K_sum = (
        K
        + torch.flip(K, dims=[1, 3])
        + torch.flip(K, dims=[0, 2])
        + torch.flip(K, dims=[0, 1, 2, 3])
    )
    Kt = K.permute(1, 0, 3, 2)
    K_sum = K_sum + (
        Kt
        + torch.flip(Kt, dims=[1, 3])
        + torch.flip(Kt, dims=[0, 2])
        + torch.flip(Kt, dims=[0, 1, 2, 3])
    )
    return K_sum * 0.125


def build_2d_psf_grid_gpu(
    traced: dict,
    D_val: float,
    mode: str = "raw",
    k_rad: int = K_RAD,
    os_factor: int = OS,
    return_white_sim: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Build D4-symmetrized normalized 2D spatial PSF tensor K(Nv, Nu, Ky, Kx) for FFT convolution.

    Note on convolution sign:
      Ray pullback reads T(x + dx_obj, y + dy_obj). Standard convolution computes
      sum_{ky, kx} K(ky, kx) * T(x - kx, y - ky), so we splat at (-dx_obj, -dy_obj).
    """
    s_px: torch.Tensor = traced["s_px"]
    dx0: torch.Tensor = traced["dx0"]
    p_v: torch.Tensor = traced["p_view"]
    w_v: torch.Tensor = traced["w"]
    dev = s_px.device

    k_size = 2 * k_rad + 1
    # Splat coordinates for convolution kernel: u_conv = -dx_obj, v_conv = -dy_obj
    u_conv = -(dx0[:, 0] + float(D_val) * p_v[:, 0]) * float(os_factor) + float(k_rad)
    v_conv = -(dx0[:, 1] + float(D_val) * p_v[:, 1]) * float(os_factor) + float(k_rad)

    # Bilinear spatial splatting onto (k_size, k_size)
    ix0 = torch.floor(u_conv).to(torch.int64)
    iy0 = torch.floor(v_conv).to(torch.int64)
    fx = u_conv - ix0.to(torch.float32)
    fy = v_conv - iy0.to(torch.float32)
    in_k = (ix0 >= 0) & (ix0 < k_size - 1) & (iy0 >= 0) & (iy0 < k_size - 1)

    su = s_px[:, 0]
    sv = s_px[:, 1]

    if mode == "raw":
        u_min, u_step, n_u = RAW_U_MIN, RAW_U_STEP, RAW_N_U
        # Physical 1x1 CMOS pixel boxcar: |su - u_g| <= 0.5 on 0.5 px grid hits exactly 2 nodes per axis
        # Node k has coordinate u_min + 0.5*k. |su - (u_min + 0.5*k)| <= 0.5 <=> 2*(su - u_min) - 1 <= k <= 2*(su - u_min) + 1
        # Wait: let's check exact half-open interval!
        # Let q = (su - u_min) / 0.5. Nodes within +-1.0 of q are floor(q) and floor(q)+1 (exact distance <= 1.0 in 0.5-px units = <= 0.5 raw px!).
        qu = (su - u_min) / u_step
        qv = (sv - u_min) / u_step
        ku0 = torch.floor(qu).to(torch.int64)
        kv0 = torch.floor(qv).to(torch.int64)
        # Keep rays whose hit nodes are inside [0, n_u - 1]
        in_ang = in_k & (ku0 >= 0) & (ku0 < n_u - 1) & (kv0 >= 0) & (kv0 < n_u - 1)
        ku0 = ku0[in_ang]
        kv0 = kv0[in_ang]
        ix0 = ix0[in_ang]
        iy0 = iy0[in_ang]
        fx = fx[in_ang]
        fy = fy[in_ang]
        wv = w_v[in_ang]

        K_flat = torch.zeros(n_u * n_u * k_size * k_size, dtype=torch.float32, device=dev)
        stride_v = n_u * k_size * k_size
        stride_u = k_size * k_size

        # 4 spatial bilinear corners
        sp_idx = [
            iy0 * k_size + ix0,
            iy0 * k_size + (ix0 + 1),
            (iy0 + 1) * k_size + ix0,
            (iy0 + 1) * k_size + (ix0 + 1),
        ]
        sp_w = [
            wv * (1.0 - fy) * (1.0 - fx),
            wv * (1.0 - fy) * fx,
            wv * fy * (1.0 - fx),
            wv * fy * fx,
        ]
        # Each ray hits 2x2 angular nodes (kv0+{0,1}, ku0+{0,1}) with uniform boxcar weight 1.0
        for dv_i in (0, 1):
            base_v = (kv0 + dv_i) * stride_v
            for du_i in (0, 1):
                base_vu = base_v + (ku0 + du_i) * stride_u
                for s_i, s_w in zip(sp_idx, sp_w):
                    K_flat.index_add_(0, base_vu + s_i, s_w)

        K = K_flat.view(n_u, n_u, k_size, k_size)
    elif mode == "remap2d":
        u_min, u_step, n_u = REMAP_U_MIN, REMAP_U_STEP, REMAP_N_U
        # Quadratic B-spline support is |su - du| <= 1.5 -> nearest integer round(su) plus {-1, 0, +1}
        qu = (su - u_min) / u_step
        qv = (sv - u_min) / u_step
        ku_c = torch.round(qu).to(torch.int64)
        kv_c = torch.round(qv).to(torch.int64)
        in_ang = in_k & (ku_c >= 1) & (ku_c <= n_u - 2) & (kv_c >= 1) & (kv_c <= n_u - 2)
        # Allow boundary views ku_c in [0, n_u-1] by clamping offset loop
        in_ang = in_k & (ku_c >= -1) & (ku_c <= n_u) & (kv_c >= -1) & (kv_c <= n_u)
        qu = qu[in_ang]
        qv = qv[in_ang]
        ku_c = ku_c[in_ang]
        kv_c = kv_c[in_ang]
        ix0 = ix0[in_ang]
        iy0 = iy0[in_ang]
        fx = fx[in_ang]
        fy = fy[in_ang]
        wv = w_v[in_ang]

        K_flat = torch.zeros(n_u * n_u * k_size * k_size, dtype=torch.float32, device=dev)
        stride_v = n_u * k_size * k_size
        stride_u = k_size * k_size

        sp_idx = [
            iy0 * k_size + ix0,
            iy0 * k_size + (ix0 + 1),
            (iy0 + 1) * k_size + ix0,
            (iy0 + 1) * k_size + (ix0 + 1),
        ]
        sp_wf = [
            (1.0 - fy) * (1.0 - fx),
            (1.0 - fy) * fx,
            fy * (1.0 - fx),
            fy * fx,
        ]
        for dv_off in (-1, 0, 1):
            kv = kv_c + dv_off
            ok_v = (kv >= 0) & (kv < n_u)
            wt_v = _bspline2_torch(qv - kv.to(torch.float32))
            for du_off in (-1, 0, 1):
                ku = ku_c + du_off
                ok = ok_v & (ku >= 0) & (ku < n_u)
                if not torch.any(ok):
                    continue
                wt_a = wt_v[ok] * _bspline2_torch(qu[ok] - ku[ok].to(torch.float32)) * wv[ok]
                base_vu = kv[ok] * stride_v + ku[ok] * stride_u
                for s_i, s_wf in zip(sp_idx, sp_wf):
                    K_flat.index_add_(0, base_vu + s_i[ok], wt_a * s_wf[ok])

        K = K_flat.view(n_u, n_u, k_size, k_size)
    else:
        raise ValueError(f"Unknown PSF mode: {mode}")

    K = _d4_symmetrize_psf(K)
    w_sum = torch.sum(K, dim=(-2, -1), keepdim=True)
    K_norm = K / torch.clamp(w_sum, min=1e-12)
    if return_white_sim:
        return K_norm, w_sum.squeeze(-1).squeeze(-1)
    return K_norm


def psf_to_fft_gpu(K: torch.Tensor, pad_h: int, pad_w: int, k_rad: int = K_RAD) -> torch.Tensor:
    """Zero-pad and circularly shift PSF K(..., Ky, Kx) so origin (k_rad, k_rad) is at (0, 0), then rfft2."""
    shape_prefix = K.shape[:-2]
    k_size = K.shape[-1]
    buf = torch.zeros((*shape_prefix, pad_h, pad_w), dtype=torch.float32, device=K.device)
    buf[..., :k_size, :k_size] = K
    buf = torch.roll(buf, shifts=(-k_rad, -k_rad), dims=(-2, -1))
    return torch.fft.rfft2(buf)


def next_fast_fft_size(n: int) -> int:
    """Return smallest 2^a * 3^b * 5^c >= n (even) for fast cuFFT."""
    cand = n if n % 2 == 0 else n + 1
    while True:
        x = cand
        for p in (2, 3, 5):
            while x % p == 0:
                x //= p
        if x == 1:
            return cand
        cand += 2


def render_2d_target_gpu(
    h_ml: int,
    w_ml: int,
    cxl: float,
    cyl: float,
    r_in: float,
    sigma_edge_px: float,
    alpha_border: float = 0.0,
    contour_fourier: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
    cross_spec: dict | None = None,
    os_factor: int = OS,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Render analytical erf-antialiased 2D target T_step (and optional T_border) on OS-oversampled grid.

    Integer microlens coordinate (ly, lx) sits at exact pixel index (os_factor * ly, os_factor * lx).
    """
    H = h_ml * os_factor
    W = w_ml * os_factor
    ys = torch.arange(H, dtype=torch.float32, device=device) / float(os_factor)
    xs = torch.arange(W, dtype=torch.float32, device=device) / float(os_factor)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    dx = xx - float(cxl)
    dy = yy - float(cyl)
    rr = torch.hypot(dx, dy)
    th = torch.atan2(dy, dx)

    a0, a1, b1, a2, b2 = [float(v) for v in contour_fourier]
    r_c = (
        float(r_in)
        + a0
        + a1 * torch.cos(th)
        + b1 * torch.sin(th)
        + a2 * torch.cos(2.0 * th)
        + b2 * torch.sin(2.0 * th)
    )
    d_circ = rr - r_c  # < 0 inside white disc, > 0 outside in black ring
    inv_sq2s = 1.0 / (math.sqrt(2.0) * max(float(sigma_edge_px), 0.03))
    T_step = 0.5 * torch.erfc(d_circ * inv_sq2s)

    T_border = None
    if alpha_border > 1e-6:
        wb = float(alpha_border) * float(r_in)
        T_border = 0.5 * (torch.erf((d_circ + wb) * inv_sq2s) - torch.erf(d_circ * inv_sq2s))

    if cross_spec is not None:
        ang = float(cross_spec.get("angle_rad", 0.0))
        cdx = float(cross_spec.get("dx", 0.0))
        cdy = float(cross_spec.get("dy", 0.0))
        hw = float(cross_spec["half_w_ratio"]) * float(r_in)
        hl = float(cross_spec["half_len_ratio"]) * float(r_in)
        ca, sa = math.cos(ang), math.sin(ang)
        dxc = dx - cdx
        dyc = dy - cdy
        uc = dxc * ca + dyc * sa
        vc = -dxc * sa + dyc * ca
        # Exact signed distance to vertical bar (|uc|<=hw, |vc|<=hl) and horizontal bar (|vc|<=hw, |uc|<=hl)
        qu_v = torch.abs(uc) - hw
        qv_v = torch.abs(vc) - hl
        sd_v = torch.hypot(torch.clamp(qu_v, min=0.0), torch.clamp(qv_v, min=0.0)) + torch.clamp(torch.maximum(qu_v, qv_v), max=0.0)
        qu_h = torch.abs(uc) - hl
        qv_h = torch.abs(vc) - hw
        sd_h = torch.hypot(torch.clamp(qu_h, min=0.0), torch.clamp(qv_h, min=0.0)) + torch.clamp(torch.maximum(qu_h, qv_h), max=0.0)
        sd_cross = torch.minimum(sd_v, sd_h)  # < 0 inside black cross, > 0 outside
        M_cross = 0.5 * torch.erfc((-sd_cross) * inv_sq2s)  # 0 inside black cross, 1 outside
        T_step = T_step * M_cross

    return T_step, T_border


def convolve_target_with_psf_fft_gpu(
    T_os: torch.Tensor,
    K_fft: torch.Tensor,
    h_ml: int,
    w_ml: int,
    pad_h: int,
    pad_w: int,
    os_factor: int = OS,
) -> torch.Tensor:
    """Convolve OS-oversampled 2D target T_os(H_os, W_os) with K_fft(Nv, Nu, pad_h, pad_w//2+1) -> (Nv, Nu, h_ml, w_ml)."""
    H_os, W_os = T_os.shape
    # Pad target with edge replication on right/bottom to avoid circular wraparound artifacts
    pad_b = pad_h - H_os
    pad_r = pad_w - W_os
    T_pad = F.pad(T_os[None, None, :, :], (0, pad_r, 0, pad_b), mode="replicate")[0, 0]
    T_fft = torch.fft.rfft2(T_pad)
    conv = torch.fft.irfft2(T_fft[None, None, :, :] * K_fft, s=(pad_h, pad_w))
    return conv[:, :, : H_os : os_factor, : W_os : os_factor][:, :, :h_ml, :w_ml]


def sample_raw_from_grid_gpu(
    E_grid: torch.Tensor,
    ly: torch.Tensor,
    lx: torch.Tensor,
    iv0: torch.Tensor,
    iu0: torch.Tensor,
    w00: torch.Tensor,
    w01: torch.Tensor,
    w10: torch.Tensor,
    w11: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly interpolate E_grid(Nv, Nu, H_ml, W_ml) in (dv, du) at exact integer microlenses (ly, lx)."""
    iv1 = iv0 + 1
    iu1 = iu0 + 1
    return (
        w00 * E_grid[iv0, iu0, ly, lx]
        + w01 * E_grid[iv0, iu1, ly, lx]
        + w10 * E_grid[iv1, iu0, ly, lx]
        + w11 * E_grid[iv1, iu1, ly, lx]
    )


def precompute_raw_interp_indices_gpu(
    ly_np: np.ndarray,
    lx_np: np.ndarray,
    du_np: np.ndarray,
    dv_np: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Precompute exact bilinear angular interpolation weights on the 29x29 RAW angular grid."""
    gu = np.clip((du_np.astype(np.float64) - RAW_U_MIN) / RAW_U_STEP, 0.0, float(RAW_N_U - 1) - 1e-6)
    gv = np.clip((dv_np.astype(np.float64) - RAW_U_MIN) / RAW_U_STEP, 0.0, float(RAW_N_U - 1) - 1e-6)
    iu0 = np.floor(gu).astype(np.int64)
    iv0 = np.floor(gv).astype(np.int64)
    fu = (gu - iu0).astype(np.float32)
    fv = (gv - iv0).astype(np.float32)
    return {
        "ly": torch.from_numpy(ly_np.astype(np.int64)).to(device),
        "lx": torch.from_numpy(lx_np.astype(np.int64)).to(device),
        "iv0": torch.from_numpy(iv0).to(device),
        "iu0": torch.from_numpy(iu0).to(device),
        "w00": torch.from_numpy((1.0 - fv) * (1.0 - fu)).to(device),
        "w01": torch.from_numpy((1.0 - fv) * fu).to(device),
        "w10": torch.from_numpy(fv * (1.0 - fu)).to(device),
        "w11": torch.from_numpy(fv * fu).to(device),
    }


def solve_pg_varproj_gpu(
    y: torch.Tensor,
    W: torch.Tensor,
    var_read: torch.Tensor,
    E_step: torch.Tensor,
    E_border: torch.Tensor | None = None,
    h_border_fixed: float = 0.0,
    free_hb: bool = False,
    ang_basis: torch.Tensor | None = None,
    gain_eff: float = DEFAULT_GAIN_ADU_PER_E,
    loss_mode: str = "pg_nll",
    huber_delta: float = 3.0,
    n_irls: int = 2,
) -> tuple[float, dict[str, float]]:
    """Variable-Projection Poisson-Gaussian MLE for linear photometric params at a fixed candidate D.

    Model:
      mu = W * [a * E_step + (a * h_b) * E_border + b]  (or with smooth angular shading basis on E_step)
      var(mu) = var_read + gain_eff * max(mu, 0)

    loss_mode:
      - "pg_nll":   Exact Poisson-Gaussian negative log-likelihood: mean(0.5*(r^2/v + log(v)))
      - "pg_huber": PG-standardized Huber M-estimator: mean(huber_delta(r/sqrt(v)) + 0.5*log(v))
      - "unweighted_l2": Unweighted mean squared error on raw ADU (ablation control)
      - "ff_l2":    Flat-field divided unweighted MSE on y/W (for 2D-FF comparison)
    """
    if loss_mode == "ff_l2":
        # Flat-field divided regression: y_ff = y / W ~ a * E + b
        y_ff = y / torch.clamp(W, min=1.0)
        cols = [E_step]
        if free_hb and E_border is not None:
            cols.append(E_border)
        elif abs(h_border_fixed) > 1e-8 and E_border is not None:
            cols[0] = E_step + float(h_border_fixed) * E_border
        if ang_basis is not None:
            for k in range(ang_basis.shape[1]):
                cols.append(cols[0] * ang_basis[:, k])
        cols.append(torch.ones_like(E_step))
        X = torch.stack(cols, dim=1)
        XtX = X.T @ X + 1e-9 * torch.eye(X.shape[1], device=X.device, dtype=torch.float32)
        Xty = X.T @ y_ff
        beta = torch.linalg.solve(XtX, Xty)
        a_val = float(max(beta[0].item(), 1e-6))
        if free_hb and E_border is not None:
            hb_val = float(np.clip(beta[1].item() / a_val, 0.0, 0.85))
            # Refit with clamped hb
            E_comb = E_step + hb_val * E_border
            cols2 = [E_comb]
            if ang_basis is not None:
                for k in range(ang_basis.shape[1]):
                    cols2.append(E_comb * ang_basis[:, k])
            cols2.append(torch.ones_like(E_step))
            X2 = torch.stack(cols2, dim=1)
            beta2 = torch.linalg.solve(X2.T @ X2 + 1e-9 * torch.eye(X2.shape[1], device=X2.device), X2.T @ y_ff)
            beta2[0] = torch.clamp(beta2[0], min=1e-6)
            pred = X2 @ beta2
            a_val = float(beta2[0].item())
            b_val = float(beta2[-1].item())
        else:
            hb_val = float(h_border_fixed) if E_border is not None else 0.0
            beta[0] = torch.clamp(beta[0], min=1e-6)
            pred = X @ beta
            b_val = float(beta[-1].item())
        res = y_ff - pred
        mse = float(torch.mean(res * res).item())
        return mse, {"a": a_val, "b": b_val, "hb": hb_val, "rmse_ff_ratio": math.sqrt(max(mse, 0.0)), "rmse_adu": None}

    # Forward white-multiplied design matrix X
    if free_hb and E_border is not None:
        base_cols = [W * E_step, W * E_border]
    elif abs(h_border_fixed) > 1e-8 and E_border is not None:
        base_cols = [W * (E_step + float(h_border_fixed) * E_border)]
    else:
        base_cols = [W * E_step]

    if ang_basis is not None:
        e0_col = base_cols[0]
        for k in range(ang_basis.shape[1]):
            base_cols.append(e0_col * ang_basis[:, k])
    base_cols.append(W)
    X = torch.stack(base_cols, dim=1)  # (N, P)
    P = X.shape[1]
    eye_p = 1e-7 * torch.eye(P, device=X.device, dtype=torch.float32)

    if loss_mode == "unweighted_l2":
        inv_v = torch.ones_like(y)
    else:
        v = torch.clamp(var_read + float(gain_eff) * torch.clamp(y, min=0.0), min=1.0)
        inv_v = 1.0 / v

    def _fit_beta(w_vec: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
        Xw = X * w_vec[:, None]
        G = Xw.T @ X + eye_p
        rhs = Xw.T @ y
        beta = torch.linalg.solve(G, rhs)
        a_v = float(max(beta[0].item(), 1e-6))
        if free_hb and E_border is not None:
            hb_v = float(np.clip(beta[1].item() / a_v, 0.0, 0.85))
            if abs(beta[1].item() / a_v - hb_v) > 1e-5 or beta[0].item() <= 1e-6:
                # Re-solve constrained linear system with clamped hb_v
                e_comb = W * (E_step + hb_v * E_border)
                c2 = [e_comb]
                if ang_basis is not None:
                    for k in range(ang_basis.shape[1]):
                        c2.append(e_comb * ang_basis[:, k])
                c2.append(W)
                X2 = torch.stack(c2, dim=1)
                Xw2 = X2 * w_vec[:, None]
                b2 = torch.linalg.solve(Xw2.T @ X2 + 1e-7 * torch.eye(X2.shape[1], device=X.device), Xw2.T @ y)
                b2[0] = torch.clamp(b2[0], min=1e-6)
                mu_out = X2 @ b2
                return mu_out, float(b2[0].item()), float(b2[-1].item()), hb_v
            mu_out = X @ beta
            return mu_out, a_v, float(beta[-1].item()), hb_v
        else:
            if beta[0].item() <= 1e-6:
                beta = beta.clone()
                beta[0] = 1e-6
            mu_out = X @ beta
            return mu_out, float(beta[0].item()), float(beta[-1].item()), (float(h_border_fixed) if E_border is not None else 0.0)

    mu, a_val, b_val, hb_val = _fit_beta(inv_v)
    if loss_mode == "unweighted_l2":
        res = y - mu
        mse = float(torch.mean(res * res).item())
        return mse, {"a": a_val, "b": b_val, "hb": hb_val, "rmse_adu": math.sqrt(max(mse, 0.0))}

    # IRLS updates using model-predicted variance v(mu) (unbiased MLE variance)
    for _ in range(max(1, n_irls)):
        v = torch.clamp(var_read + float(gain_eff) * torch.clamp(mu, min=0.0), min=1.0)
        if loss_mode == "pg_huber":
            z = torch.abs(y - mu) * torch.rsqrt(v)
            h_w = torch.where(z <= huber_delta, torch.ones_like(z), huber_delta / torch.clamp(z, min=1e-6))
            inv_v = h_w / v
        else:
            inv_v = 1.0 / v
        mu, a_val, b_val, hb_val = _fit_beta(inv_v)

    v_fin = torch.clamp(var_read + float(gain_eff) * torch.clamp(mu, min=0.0), min=1.0)
    r = y - mu
    z2 = (r * r) / v_fin
    if loss_mode == "pg_huber":
        az = torch.sqrt(torch.clamp(z2, min=0.0))
        huber_val = torch.where(az <= huber_delta, 0.5 * z2, huber_delta * (az - 0.5 * huber_delta))
        loss = float(torch.mean(huber_val + 0.5 * torch.log(v_fin)).item())
    else:
        loss = float(torch.mean(0.5 * (z2 + torch.log(v_fin))).item())

    mean_std_resid_sq = float(torch.mean(z2).item())
    rmse_adu = float(torch.sqrt(torch.mean(r * r)).item())
    return loss, {"a": a_val, "b": b_val, "hb": hb_val, "mean_std_resid_sq": mean_std_resid_sq, "rmse_adu": rmse_adu}


def fit_center_contour_no_bspline(
    c_img: np.ndarray,
    cxl: float,
    cyl: float,
    rin: float,
) -> tuple[tuple[float, float, float, float, float], dict]:
    """Fit smooth 5-term Fourier circle contour from center view using ONLY bilinear sampling (no 5th-order B-spline)."""
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    nx, ny = np.cos(thetas), np.sin(thetas)
    ang_mod = np.abs(((thetas * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    clean_ring = ang_mod >= 14.0

    # Smooth lightly with Gaussian sigma=0.45 px for derivative peak finding only
    c_sm = cv2.GaussianBlur(c_img.astype(np.float32), (0, 0), sigmaX=0.45, sigmaY=0.45)
    s_ref = np.arange(-2.5, 2.501, 0.10, dtype=np.float32)
    xs = (cxl + rin * nx[:, None] + nx[:, None] * s_ref[None, :]).astype(np.float32)
    ys = (cyl + rin * ny[:, None] + ny[:, None] * s_ref[None, :]).astype(np.float32)
    p0 = cv2.remap(c_sm, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    d0 = -np.gradient(p0, 0.10, axis=1)
    km = np.argmax(d0, axis=1)
    s_raw = np.full(len(thetas), np.nan, dtype=np.float64)
    for i in range(len(thetas)):
        k = int(km[i])
        if 1 <= k <= len(s_ref) - 2 and d0[i, k] > 0:
            y0, y1, y2 = d0[i, k - 1], d0[i, k], d0[i, k + 1]
            den = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1e-12 else 0.0
            s_raw[i] = float(s_ref[k]) + delta * 0.10

    ok = clean_ring & np.isfinite(s_raw) & (np.abs(s_raw) <= 1.8)
    if int(ok.sum()) < 30:
        return (0.0, 0.0, 0.0, 0.0, 0.0), {"contour_rms_px": None, "n_used": int(ok.sum())}

    X_all = np.column_stack([
        np.ones_like(thetas),
        np.cos(thetas),
        np.sin(thetas),
        np.cos(2.0 * thetas),
        np.sin(2.0 * thetas),
    ])
    idx = ok.copy()
    coef = np.zeros(5)
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(X_all[idx], s_raw[idx], rcond=None)
        res = s_raw - X_all @ coef
        med_abs = float(np.median(np.abs(res[idx])))
        thr = max(0.35, 3.0 * 1.4826 * med_abs)
        idx_new = ok & (np.abs(res) <= thr)
        if int(idx_new.sum()) >= 30:
            idx = idx_new
    rms = float(np.sqrt(np.mean((s_raw[idx] - (X_all @ coef)[idx]) ** 2)))
    return tuple(float(v) for v in coef), {"contour_rms_px": round(rms, 4), "n_used": int(idx.sum())}


def convolve_target_with_psf_chunked_gpu(
    T_os: torch.Tensor,
    K: torch.Tensor,
    h_ml: int,
    w_ml: int,
    pad_h: int,
    pad_w: int,
    k_rad: int = K_RAD,
    os_factor: int = OS,
    max_elems: int = 120_000_000,
) -> torch.Tensor:
    """Memory-safe exact 2D FFT convolution of T_os(H_os, W_os) with K(Nv, Nu, Ky, Kx) -> (Nv, Nu, h_ml, w_ml)."""
    nv, nu, k_size, _ = K.shape
    H_os, W_os = T_os.shape
    pad_b = pad_h - H_os
    pad_r = pad_w - W_os
    T_pad = F.pad(T_os[None, None, :, :], (0, pad_r, 0, pad_b), mode="replicate")[0, 0]
    T_fft = torch.fft.rfft2(T_pad)

    total_elems = nv * nu * pad_h * pad_w
    if total_elems <= max_elems:
        Kf = psf_to_fft_gpu(K, pad_h, pad_w, k_rad=k_rad)
        conv = torch.fft.irfft2(T_fft[None, None, :, :] * Kf, s=(pad_h, pad_w))
        return conv[:, :, : H_os : os_factor, : W_os : os_factor][:, :, :h_ml, :w_ml]

    chunk_v = max(1, int(max_elems // max(nu * pad_h * pad_w, 1)))
    out = torch.empty((nv, nu, h_ml, w_ml), dtype=torch.float32, device=K.device)
    for v0 in range(0, nv, chunk_v):
        v1 = min(nv, v0 + chunk_v)
        Kf_c = psf_to_fft_gpu(K[v0:v1], pad_h, pad_w, k_rad=k_rad)
        conv_c = torch.fft.irfft2(T_fft[None, None, :, :] * Kf_c, s=(pad_h, pad_w))
        out[v0:v1] = conv_c[:, :, : H_os : os_factor, : W_os : os_factor][:, :, :h_ml, :w_ml]
    return out


def fit_crosshair_pose_center(
    c_ff: np.ndarray,
    cxl: float,
    cyl: float,
    rin: float,
    half_w_ratio: float,
    half_len_ratio: float,
) -> dict:
    """Fit per-station black '+' crosshair pose (angle_rad, dx, dy) strictly from center view using frozen 30 m ratios."""
    from scipy.optimize import least_squares
    from scipy.special import erf as sp_erf

    h, w = c_ff.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - float(cxl), yy - float(cyl)
    rr = np.hypot(dx, dy)
    m_fit = rr < 0.84 * float(rin)
    if int(m_fit.sum()) < 25:
        return {"half_w_ratio": half_w_ratio, "half_len_ratio": half_len_ratio, "angle_rad": 0.0, "dx": 0.0, "dy": 0.0, "rmse": None}

    y_f = c_ff[m_fit].astype(np.float64)
    lo, hi = float(np.percentile(y_f, 5)), float(np.percentile(y_f, 95))
    yn = (y_f - lo) / max(hi - lo, 1e-6)
    dxf, dyf = dx[m_fit], dy[m_fit]
    hw = float(half_w_ratio) * float(rin)
    hl = float(half_len_ratio) * float(rin)

    def _mod(p):
        ang, cdx, cdy, sig, a, b = p
        ca, sa = math.cos(ang), math.sin(ang)
        uc = (dxf - cdx) * ca + (dyf - cdy) * sa
        vc = -(dxf - cdx) * sa + (dyf - cdy) * ca
        qu_v, qv_v = np.abs(uc) - hw, np.abs(vc) - hl
        sd_v = np.hypot(np.maximum(qu_v, 0.0), np.maximum(qv_v, 0.0)) + np.minimum(np.maximum(qu_v, qv_v), 0.0)
        qu_h, qv_h = np.abs(uc) - hl, np.abs(vc) - hw
        sd_h = np.hypot(np.maximum(qu_h, 0.0), np.maximum(qv_h, 0.0)) + np.minimum(np.maximum(qu_h, qv_h), 0.0)
        sd = np.minimum(sd_v, sd_h)
        m_val = 0.5 * (1.0 + sp_erf(sd / (math.sqrt(2.0) * sig)))
        return a * m_val + b

    sol = least_squares(
        lambda p: _mod(p) - yn,
        [0.0, 0.0, 0.0, 0.60, 1.0, 0.0],
        bounds=([-0.25, -1.5, -1.5, 0.15, 0.4, -0.3], [0.25, 1.5, 1.5, 2.5, 1.6, 0.3]),
    )
    ang, cdx, cdy, sig, _, _ = [float(v) for v in sol.x]
    rmse = float(np.sqrt(np.mean((_mod(sol.x) - yn) ** 2)))
    return {
        "half_w_ratio": float(half_w_ratio),
        "half_len_ratio": float(half_len_ratio),
        "angle_rad": round(ang, 5),
        "dx": round(cdx, 4),
        "dy": round(cdy, 4),
        "sigma_fit_px": round(sig, 4),
        "rmse": round(rmse, 5),
    }

