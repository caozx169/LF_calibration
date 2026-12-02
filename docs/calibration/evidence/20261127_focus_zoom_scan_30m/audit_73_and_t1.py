"""Full 73-station quality/occlusion audit + pure T1 forward check on full-aperture sharpness peak."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import pathlib
import sys
import numpy as np

OUT_ROOT = pathlib.Path(r"D:\BBNC\LF_calibration_v2\runs\20261127_focus_zoom_scan_30m")

P_UM = 41.6
A_R_UM = 19.8
F_DESIGN_UM = 116.48
PIX_UM = P_UM / 13.0114


def _bspline2(t: np.ndarray) -> np.ndarray:
    t = np.abs(t)
    return np.where(t <= 0.5, 0.75 - t * t, np.where(t <= 1.5, 0.5 * (1.5 - t) ** 2, 0.0))


@dataclass
class MLA13OpticalParams:
    g_um: float = 140.0
    N_img: float = 3.0
    t_gap: float = 1.0
    f_um: float = F_DESIGN_UM
    blur_px: float = 1.2


def sample_mla13_rays(params: MLA13OpticalParams, n_rays: int = 2_000_000, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    th = 1.0 / (2.0 * params.N_img)
    x_um = rng.uniform(-1.5 * P_UM, 1.5 * P_UM, size=(n_rays, 2))
    r = np.sqrt(rng.uniform(0.0, 1.0, size=n_rays))
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_rays)
    rho = np.column_stack([r * np.sin(ang), r * np.cos(ang)])
    c_um = np.round(x_um / P_UM) * P_UM
    dx_c = x_um - c_um
    rad_c = np.hypot(dx_c[:, 0], dx_c[:, 1])
    in_lens = rad_c <= A_R_UM
    theta = -th * rho
    power = np.where(in_lens, 1.0, 0.0)
    s_um = c_um + dx_c * (1.0 - power[:, None] * (params.g_um / params.f_um)) + params.g_um * theta
    w = np.where(in_lens, 1.0, float(params.t_gap))
    if params.blur_px > 0.0:
        s_um = s_um + rng.normal(0.0, params.blur_px * PIX_UM, size=s_um.shape)
    s_px = s_um / PIX_UM
    keep = (np.abs(s_px[:, 0]) < 8.5) & (np.abs(s_px[:, 1]) < 8.5) & (w > 0.0)
    s_px = s_px[keep]
    x_cell = x_um[keep] / P_UM
    rho_k = rho[keep]
    w_k = w[keep]
    c_k = c_um[keep]
    is_core = in_lens[keep] & (np.abs(c_k[:, 0]) < 1e-3) & (np.abs(c_k[:, 1]) < 1e-3)
    b_view = -x_cell
    r_img_px = params.g_um / (2.0 * params.N_img * PIX_UM)
    p_raw = -r_img_px * rho_k
    k_u1 = _bspline2(s_px[:, 0]) * _bspline2(s_px[:, 1] - 1.0) * w_k
    m_core_u1 = is_core & (k_u1 > 0.0)
    core_p1 = float(np.sum(k_u1[m_core_u1] * p_raw[m_core_u1, 1]) / np.sum(k_u1[m_core_u1]))
    p_norm_scale = 1.0 / max(abs(core_p1), 1e-6)
    return {"s_px": s_px, "b_view": b_view, "p_view": p_raw * p_norm_scale, "w": w_k, "is_core": is_core, "r_img_px": r_img_px, "p_norm_scale": p_norm_scale}


def audit_dataset(fname: str) -> None:
    d = json.loads((OUT_ROOT / fname).read_text(encoding="utf-8"))
    rows = d["results"]
    print(f"\n==================== {fname} (n={len(rows)}) ====================")
    # Group by zoom for median comparisons
    by_z: dict[int, list[dict]] = {}
    for r in rows:
        zt = int(r["rec"].get("zoom_target", 35150))
        by_z.setdefault(zt, []).append(r)

    for zt, zrows in sorted(by_z.items()):
        r_ins = np.array([r["lf2d"]["r_in"] for r in zrows if r.get("ok")], dtype=float)
        cxs = np.array([r["lf2d"]["cx"] for r in zrows if r.get("ok")], dtype=float)
        cys = np.array([r["lf2d"]["cy"] for r in zrows if r.get("ok")], dtype=float)
        zms = np.array([r["z_apd2_m"] for r in zrows if r.get("ok") and r.get("z_apd2_m")], dtype=float)
        med_rin, med_cx, med_cy, med_z = np.median(r_ins), np.median(cxs), np.median(cys), np.median(zms)
        print(f"--- zoom={zt} (n={len(zrows)}, med r_in={med_rin:.2f}, med c=({med_cx:.1f},{med_cy:.1f}), med Z={med_z:.3f}m) ---")
        for i, r in enumerate(zrows):
            rec = r["rec"]
            fpos = int(rec["focus_pos"])
            tag = rec.get("tag", r["folder"])
            rin = r["lf2d"]["r_in"]
            cx = r["lf2d"]["cx"]
            cy = r["lf2d"]["cy"]
            zm = r["z_apd2_m"]
            lpts = rec.get("lidar_n_pts", rec.get("probe_n_pts", -1))
            sat = r.get("roi_sat_pct", 0.0)
            aa = r["est"]["aa0_81"]
            esf = r["est"]["D_esf_cent_r1_4"]
            ic = r["est"].get("IndepCtr_mean", float("nan"))
            wf = r["w10_90_full_px"]
            pkf = r["lsf_pk_full"]
            temp = rec.get("focus_temp_c", float("nan"))
            el = rec.get("elapsed_s", float("nan"))
            flags = []
            if abs(rin - med_rin) > max(1.0, 0.025 * med_rin):
                flags.append(f"r_in_dev={rin-med_rin:+.2f}")
            if abs(cx - med_cx) > 2.5 or abs(cy - med_cy) > 2.5:
                flags.append(f"c_dev=({cx-med_cx:+.1f},{cy-med_cy:+.1f})")
            if zm is None or abs(zm - med_z) > 0.05:
                flags.append(f"Z_dev={zm}")
            if sat and sat > 0.05:
                flags.append(f"sat={sat:.3f}%")
            fl_s = "  <-- " + ", ".join(flags) if flags else ""
            print(
                f"  {i:02d} {r['folder']:30s} f={fpos:5d} t={el:5.1f}s T={temp:4.1f} "
                f"r_in={rin:5.2f} c=({cx:5.1f},{cy:5.1f}) Z={zm:6.3f} sat={sat:.4f}% "
                f"aa={aa:+.4f} ic={ic:+.4f} esf={esf:+.4f} wF={wf:4.2f} pkF={pkf:.3f}{fl_s}"
            )

        # Also check 1st-difference monotonicity/smoothness along unique focus steps
        by_f: dict[int, list[dict]] = {}
        for r in zrows:
            if not r.get("ok"):
                continue
            by_f.setdefault(int(r["rec"]["focus_pos"]), []).append(r)
        # Check repeated stations at same zoom & focus
        for fp, reps in sorted(by_f.items()):
            if len(reps) > 1:
                print(f"  [REPEAT z={zt} f={fp}]")
                for rr in reps:
                    print(
                        f"    {rr['folder']:30s} t={rr['rec'].get('elapsed_s'):5.1f}s T={rr['rec'].get('focus_temp_c')} "
                        f"r_in={rr['lf2d']['r_in']:.3f} c=({rr['lf2d']['cx']:.2f},{rr['lf2d']['cy']:.2f}) "
                        f"aa={rr['est']['aa0_81']:+.5f} ic={rr['est'].get('IndepCtr_mean', float('nan')):+.5f} "
                        f"esf={rr['est']['D_esf_cent_r1_4']:+.5f} d2={rr['est']['D_2d_cent_r1_4']:+.5f} wF={rr['w10_90_full_px']:.3f}"
                    )


def check_t1_full_aperture() -> None:
    """Check where pure T1 (no lens spherical aberration) places full-aperture sharpest edge & peak/cent zero crossings."""
    print("\n==================== T1 FULL-APERTURE & RING ZERO-CROSSING CHECK ====================")
    for name, pr in [
        ("T1_g140_N3p0_b1p2 (unchromed)", MLA13OpticalParams(g_um=140.0, N_img=3.0, t_gap=1.0, blur_px=1.2)),
        ("T0_g116_N2p8_b0p9 (unchromed, g=f)", MLA13OpticalParams(g_um=116.48, N_img=2.8, t_gap=1.0, blur_px=0.9)),
        ("Chrome_g140_N3p0_b1p2 (t_gap=0)", MLA13OpticalParams(g_um=140.0, N_img=3.0, t_gap=0.0, blur_px=1.2)),
    ]:
        rays = sample_mla13_rays(pr, n_rays=2_000_000, seed=7)
        s_px = rays["s_px"]
        b = rays["b_view"]   # (N, 2)
        p = rays["p_view"]   # (N, 2)
        w = rays["w"]

        # Full-aperture sum over 13x13 views (or equivalently all rays landing in central microimage |s_px|<=6.5)
        # In LF decode, full-aperture refocused at D=0 is simply the sum over all (du, dv) in [-6..6]x[-6..6]
        # Note: sum_{du=-6..6} _bspline2(s - du) ~ 1 inside [-5.5, 5.5]
        # Let's compute exact 81-view (|du|<=4,|dv|<=4) AND 169-view (|du|<=6,|dv|<=6) full-aperture LSF!
        s_grid = np.arange(-8.0, 8.001, 0.05)
        edges = np.arange(-8.025, 8.05, 0.05)
        sigma_e = 0.35
        tk = np.arange(-int(4 * sigma_e / 0.05), int(4 * sigma_e / 0.05) + 1) * 0.05
        gk = np.exp(-0.5 * (tk / sigma_e) ** 2)
        gk /= gk.sum()

        # Precompute total view weight for 169-view (dv=-6..6, du=-6..6) and 81-view (dv=-4..4, du=-4..4)
        # Wait: in our real analyzer, full-aperture image = mean over all 13x13 views (or central 9x9?)
        # Let's check both 13x13 (all) and 9x9 (inner)
        w_sum_u13 = np.zeros_like(w)
        w_sum_v13 = np.zeros_like(w)
        for d in range(-6, 7):
            w_sum_u13 += _bspline2(s_px[:, 1] - d)
            w_sum_v13 += _bspline2(s_px[:, 0] - d)
        w_full13 = w * w_sum_u13 * w_sum_v13

        w_sum_u9 = np.zeros_like(w)
        w_sum_v9 = np.zeros_like(w)
        for d in range(-4, 5):
            w_sum_u9 += _bspline2(s_px[:, 1] - d)
            w_sum_v9 += _bspline2(s_px[:, 0] - d)
        w_full9 = w * w_sum_u9 * w_sum_v9

        # Also precompute per-ring views du = 1..6 (dv=0)
        vdata = {}
        for du in range(1, 7):
            kv = _bspline2(s_px[:, 0]) * _bspline2(s_px[:, 1] - du) * w
            sel = kv > 0
            vdata[du] = (kv[sel], b[sel, 1], p[sel, 1])

        D_grid = np.linspace(-0.20, 0.30, 51)  # step 0.01
        pk13, w13, pk9, w9 = [], [], [], []
        dpk_r = {r: [] for r in range(1, 7)}
        dct_r = {r: [] for r in range(1, 7)}
        for D in D_grid:
            for wf_arr, pk_l, w_l in [(w_full13, pk13, w13), (w_full9, pk9, w9)]:
                x_ray = b[:, 1] - D * p[:, 1]
                hist, _ = np.histogram(x_ray, bins=edges, weights=wf_arr)
                lsf = np.convolve(hist / max(hist.sum() * 0.05, 1e-12), gk, mode="same")
                esf = np.cumsum(lsf) * 0.05
                x10 = np.interp(0.10, esf, s_grid)
                x90 = np.interp(0.90, esf, s_grid)
                pk_l.append(float(np.max(lsf)))
                w_l.append(float(x90 - x10))
            for du in range(1, 7):
                wv, bv, pv = vdata[du]
                x_ray = bv - D * pv
                hist, _ = np.histogram(x_ray, bins=edges, weights=wv)
                lsf = np.convolve(hist / max(hist.sum() * 0.05, 1e-12), gk, mode="same")
                kp = int(np.argmax(lsf))
                if 1 <= kp <= len(lsf) - 2:
                    y0, y1, y2 = lsf[kp - 1], lsf[kp], lsf[kp + 1]
                    den = y0 - 2 * y1 + y2
                    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1e-12 else 0.0
                    spk = float(s_grid[kp] + delta * 0.05)
                else:
                    spk = float(s_grid[kp])
                sct = float(np.sum(s_grid * lsf) / np.sum(lsf))
                dpk_r[du].append(-spk / du)
                dct_r[du].append(-sct / du)

        pk13, w13, pk9, w9 = map(np.array, (pk13, w13, pk9, w9))
        print(f"\n--- {name} ---")
        print(f"  Full-ap 13x13: max(pk) at D_true = {D_grid[np.argmax(pk13)]:+.3f} (pk={pk13.max():.3f}), min(w10_90) at D_true = {D_grid[np.argmin(w13)]:+.3f} (w={w13.min():.3f})")
        print(f"  Full-ap  9x9 : max(pk) at D_true = {D_grid[np.argmax(pk9)]:+.3f} (pk={pk9.max():.3f}), min(w10_90) at D_true = {D_grid[np.argmin(w9)]:+.3f} (w={w9.min():.3f})")
        print(f"  Full-ap 13x13 w10_90 at D=-0.20 / 0.00 / +0.08 / +0.20: {w13[0]:.3f} / {w13[20]:.3f} / {w13[28]:.3f} / {w13[40]:.3f}")
        for du in range(1, 7):
            dp = np.array(dpk_r[du])
            dc = np.array(dct_r[du])
            # zero crossing of dp and dc in D_true
            z_pk = float(np.interp(0.0, dp, D_grid))
            z_ct = float(np.interp(0.0, dc, D_grid))
            print(f"  du=+{du}: D_peak=0 at D_true={z_pk:+.4f}, D_cent=0 at D_true={z_ct:+.4f}, D_peak(D_true=0)={dp[20]:+.4f}, D_cent(D_true=0)={dc[20]:+.4f}")


if __name__ == "__main__":
    audit_dataset("analysis_focus_scan_200mm.json")
    audit_dataset("analysis_zoom_scan.json")
    check_t1_full_aperture()
