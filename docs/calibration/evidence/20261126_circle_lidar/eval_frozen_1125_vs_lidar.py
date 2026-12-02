"""Evaluate FROZEN 2026-11-25 checkerboard depth models directly against Titan M1-R LiDAR truth.

Strict protocol per user intent:
  - ALL camera intrinsics (K, D), disparity-to-depth curves (A, C), and spatial field offsets
    are FROZEN from the 2026-11-25 checkerboard calibration (ZERO fitting of A/C/field on circles).
  - The outbound circular-target sequence (#00..#23) is used ONLY for LiDAR <-> LF coordinate
    alignment:
      (T0) Pure 4-DOF 2D-3D extrinsic (roll=0, tz=0): Z_gt = (R_4dof @ P_lidar_rh + t_4dof)_z
      (T1) Extrinsic + 1-DOF rigid scalar axial offset tz = median(Z_LF - Z_gt_T0) on outbound
           (checked for physical plausibility |tz| vs actual ~0-0.3 m breadboard separation).
  - Direct MAE / Bias / RMSE / Max / Rel-MAE evaluation on:
      - Held-out inbound 7 stations (#24..#30, 41.96-44.51 m)
      - Full outbound 24 stations (#00..#23, 16.42-44.70 m) and depth bins (16-25, 25-35, 35-45 m).
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = pathlib.Path(r"C:\Users\Admin\.gemini\antigravity\brain\b2c3c483-83f7-474c-b858-60c828afc0ad\scratch\session_analysis")
CALIB_1125 = pathlib.Path(r"D:\BBNC\LF_calibration_v2\runs\20261125_200mm_calib\calib")

ex = json.loads((BASE / "extracted_31stations.json").read_text(encoding="utf-8"))["records"]
dd = json.loads((BASE / "deep_diag.json").read_text(encoding="utf-8"))["geom_rows"]
ext4 = json.loads((BASE / "extrinsic_4dof_rh_20261126.json").read_text(encoding="utf-8"))
v6_1125 = json.loads((CALIB_1125 / "v6_probe_20261125.json").read_text(encoding="utf-8"))
f75_1125 = json.loads((CALIB_1125 / "final75_report.json").read_text(encoding="utf-8"))

N = len(ex)
tr = np.arange(0, 24)
te = np.arange(24, 31)

# 1. Transform LiDAR 3D target centers (and APD2 depth) into LF camera frame via 4-DOF extrinsic (tz=0)
R4 = np.array(ext4["R_rh_to_cam"], dtype=np.float64)
t4 = np.array(ext4["t_m"], dtype=np.float64)
P_sdk = np.array([r["lidar"]["center_rim_m"] for r in ex], dtype=np.float64)
P_rh = P_sdk.copy()
P_rh[:, 0] = -P_rh[:, 0]  # verified diag(-1, +1, +1)
P_cam_t0 = (P_rh @ R4.T) + t4[None, :]
# Use pure APD2 Z with the tiny 4-DOF rotation projection correction (Z_cam_rim - Z_rh_rim)
Z_apd2 = np.array([r["lidar"]["z_apd2_med_m"] for r in ex], dtype=np.float64)
dZ_rot = P_cam_t0[:, 2] - P_rh[:, 2]
Z_gt_t0 = Z_apd2 + dZ_rot  # LiDAR APD2 target depth expressed in LF camera frame (tz=0)

print(f"4-DOF rotation Z correction (P_cam_z - P_rh_z): min={dZ_rot.min()*1000:+.2f}mm, max={dZ_rot.max()*1000:+.2f}mm, mean={dZ_rot.mean()*1000:+.2f}mm")

u_lf = np.array([r["lf2d"]["center_inner_px"][0] for r in ex], dtype=np.float64)
v_lf = np.array([r["lf2d"]["center_inner_px"][1] for r in ex], dtype=np.float64)
xn_lf = (u_lf - 357.5) / 357.5
yn_lf = (v_lf - 268.0) / 268.0

# 2. Extract frozen 2026-11-25 checkerboard models (ZERO refit on circles!)
def fit_1125_quad(cfg_key: str):
    rows = v6_1125["configs"][cfg_key]["rows"]
    z = np.array([r["Z_mean_m"] for r in rows], dtype=np.float64)
    dc = np.array([r["D_v6_corners_mean"] for r in rows], dtype=np.float64)
    xm = (np.array([r["x_mean_px"] for r in rows]) - 357.5) / 357.5
    ym = (np.array([r["y_mean_px"] for r in rows]) - 268.0) / 268.0
    X = np.c_[1.0 / z, np.ones_like(z), xm, xm**2, ym]
    b = np.linalg.lstsq(X, dc, rcond=None)[0]
    return b  # [A, C0, Bx, Bx2, By]


def fit_1125_ge21(cfg_key: str, field: str = "D_v6_corners_mean"):
    rows = v6_1125["configs"][cfg_key]["rows"]
    z = np.array([r["Z_mean_m"] for r in rows], dtype=np.float64)
    d = np.array([r[field] for r in rows], dtype=np.float64)
    m = z >= 21.0  # 11 stable corridor frames per 2026-11-25 report §5
    a, c = np.linalg.lstsq(np.c_[1.0 / z[m], np.ones(m.sum())], d[m], rcond=None)[0]
    return float(a), float(c)


# Disparity observations on the 31 circular target frames
D_v6_pre3200 = np.array([r["v6"]["prefield_div3200"]["final"]["disc_inner"]["med"] for r in ex], dtype=np.float64)
D_v6_pre3200_full = np.array([r["v6"]["prefield_div3200"]["final"]["disc_full"]["med"] for r in ex], dtype=np.float64)
D_v6_pre5120 = np.array([r["v6"]["prefield_div5120"]["final"]["disc_inner"]["med"] for r in ex], dtype=np.float64)
D_v6_fw3200 = np.array([r["v6"]["field_warped_div3200"]["final"]["disc_inner"]["med"] for r in ex], dtype=np.float64)
D_v6_fw3200_full = np.array([r["v6"]["field_warped_div3200"]["final"]["disc_full"]["med"] for r in ex], dtype=np.float64)
D_lk_pre = np.array([r["lk_prefield"]["D_lk_median"] for r in ex], dtype=np.float64)
D_lk_warp = np.array([r["lk_warped"]["D_lk_median"] for r in ex], dtype=np.float64)
D_geom = np.array([g["D_geom_all"] for g in dd], dtype=np.float64)

# Build list of frozen 2026-11-25 models -> direct Z_LF predictions (meters)
models = {}

# (A) V6 prefield_div3200: 15-frame plain (direct from v6_probe_20261125.json)
c_pre32 = v6_1125["configs"]["prefield_div3200"]["corners_stats"]
models["V6_prefield_div3200 (11/25 plain15)"] = {
    "source": "v6_probe_20261125.json prefield_div3200 corners_stats plain",
    "params": f"A={c_pre32['plain_A']:.3f}, C={c_pre32['plain_C']:+.5f}",
    "Z_pred": c_pre32["plain_A"] / (D_v6_pre3200 - c_pre32["plain_C"]),
}

# (B) V6 prefield_div3200: 15-frame quad(x,y) spatial correction from 11/25 checkerboard
bq_pre = fit_1125_quad("prefield_div3200")
D_eff_pre_q = D_v6_pre3200 - (bq_pre[2]*xn_lf + bq_pre[3]*(xn_lf**2) + bq_pre[4]*yn_lf)
models["V6_prefield_div3200 (11/25 quad15)"] = {
    "source": "v6_probe_20261125.json prefield_div3200 corners quad(x,x^2,y)",
    "params": f"A={bq_pre[0]:.3f}, C0={bq_pre[1]:+.5f}, Bx={bq_pre[2]:+.4f}, Bx2={bq_pre[3]:+.4f}, By={bq_pre[4]:+.4f}",
    "Z_pred": bq_pre[0] / (D_eff_pre_q - bq_pre[1]),
}

# (C) V6 prefield_div3200: 11-frame stable >=21m (corners & hull)
a_pre21c, c_pre21c = fit_1125_ge21("prefield_div3200", "D_v6_corners_mean")
models["V6_prefield_div3200 (11/25 stable>=21m)"] = {
    "source": "v6_probe_20261125.json prefield_div3200 11 stable corridor frames (>=21m corners)",
    "params": f"A={a_pre21c:.3f}, C={c_pre21c:+.5f}",
    "Z_pred": a_pre21c / (D_v6_pre3200 - c_pre21c),
}

# (D) V6 field_warped_div3200 (WITH Stage4 bilinear_5x3_band image-domain field warp): 15-frame plain
c_fw32 = v6_1125["configs"]["field_warped_div3200"]["corners_stats"]
models["V6_field_warped_div3200 (11/25 plain15)"] = {
    "source": "v6_probe_20261125.json field_warped_div3200 corners_stats plain (Stage4 5x3 warp)",
    "params": f"A={c_fw32['plain_A']:.3f}, C={c_fw32['plain_C']:+.5f}",
    "Z_pred": c_fw32["plain_A"] / (D_v6_fw3200 - c_fw32["plain_C"]),
}

# (E) V6 field_warped_div3200: 11-frame stable >=21m corners
a_fw21c, c_fw21c = fit_1125_ge21("field_warped_div3200", "D_v6_corners_mean")
models["V6_field_warped_div3200 (11/25 stable>=21m)"] = {
    "source": "v6_probe_20261125.json field_warped_div3200 11 stable frames (>=21m corners)",
    "params": f"A={a_fw21c:.3f}, C={c_fw21c:+.5f}",
    "Z_pred": a_fw21c / (D_v6_fw3200 - c_fw21c),
}

# (F) V6 field_warped_div3200: 15-frame quad(x,y)
bq_fw = fit_1125_quad("field_warped_div3200")
D_eff_fw_q = D_v6_fw3200 - (bq_fw[2]*xn_lf + bq_fw[3]*(xn_lf**2) + bq_fw[4]*yn_lf)
models["V6_field_warped_div3200 (11/25 quad15)"] = {
    "source": "v6_probe_20261125.json field_warped_div3200 corners quad(x,x^2,y)",
    "params": f"A={bq_fw[0]:.3f}, C0={bq_fw[1]:+.5f}, Bx={bq_fw[2]:+.4f}, Bx2={bq_fw[3]:+.4f}, By={bq_fw[4]:+.4f}",
    "Z_pred": bq_fw[0] / (D_eff_fw_q - bq_fw[1]),
}

# (G) V6 prefield_div5120: 15-frame plain
c_pre51 = v6_1125["configs"]["prefield_div5120"]["corners_stats"]
models["V6_prefield_div5120 (11/25 plain15)"] = {
    "source": "v6_probe_20261125.json prefield_div5120 corners_stats plain",
    "params": f"A={c_pre51['plain_A']:.3f}, C={c_pre51['plain_C']:+.5f}",
    "Z_pred": c_pre51["plain_A"] / (D_v6_pre5120 - c_pre51["plain_C"]),
}

# (H) Stage4 checkerboard LK curve applied directly to LK_prefield, LK_warped, and D_geom (ZERO refit!)
mc_curv = f75_1125["field_suite_75"]["curve_only"]["model_D_eq_minus_d_coef"]
mc_5x3 = f75_1125["field_suite_75"]["bilinear_5x3_band"]["model_D_eq_minus_d_coef"]
A_curv, C_curv = mc_curv["a_mm"] / 1000.0, mc_curv["c"]
A_5x3, C_5x3 = mc_5x3["a_mm"] / 1000.0, mc_5x3["c"]

models["LK_prefield (11/25 Stage4 curve_only)"] = {
    "source": "final75_report.json curve_only applied directly to LK_prefield",
    "params": f"A={A_curv:.3f}, C={C_curv:+.5f}",
    "Z_pred": A_curv / (D_lk_pre - C_curv),
}
models["LK_warped (11/25 Stage4 bilinear_5x3)"] = {
    "source": "final75_report.json bilinear_5x3_band applied directly to LK_warped",
    "params": f"A={A_5x3:.3f}, C={C_5x3:+.5f}",
    "Z_pred": A_5x3 / (D_lk_warp - C_5x3),
}
models["D_geom (11/25 Stage4 curve_only)"] = {
    "source": "final75_report.json curve_only applied directly to D_geom (prefield)",
    "params": f"A={A_curv:.3f}, C={C_curv:+.5f}",
    "Z_pred": A_curv / (D_geom - C_curv),
}


def summarize_errors(z_pred: np.ndarray, z_gt: np.ndarray, idxs: np.ndarray) -> dict:
    zp, zg = z_pred[idxs], z_gt[idxs]
    e = zp - zg
    ae = np.abs(e)
    re = ae / zg * 100.0
    dz_t = np.diff(zg)
    dz_p = np.diff(zp)
    rho = float(spearmanr(zg, zp).statistic) if len(idxs) >= 3 else float("nan")
    return {
        "n": int(len(idxs)),
        "mae_m": round(float(np.mean(ae)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(e**2))), 4),
        "bias_m": round(float(np.mean(e)), 4),
        "med_err_m": round(float(np.median(e)), 4),
        "max_abs_m": round(float(np.max(ae)), 4),
        "rel_mae_pct": round(float(np.mean(re)), 3),
        "step_mae_m": round(float(np.mean(np.abs(dz_p - dz_t))), 4) if len(dz_t) else None,
        "rho": round(rho, 4) if math.isfinite(rho) else None,
    }


print("\n" + "=" * 120)
print("DIRECT ZERO-REFIT EVALUATION: FROZEN 2026-11-25 CHECKERBOARD MODELS vs LIDAR TRUTH IN LF FRAME")
print("=" * 120)

report = {"extrinsic_t0_rot_dz_mm": [round(float(dZ_rot.min()*1000), 2), round(float(dZ_rot.max()*1000), 2)], "models": {}}

for name, info in models.items():
    zp = info["Z_pred"]
    # T0: Pure 4-DOF extrinsic (tz = 0)
    s_all_t0 = summarize_errors(zp, Z_gt_t0, np.arange(N))
    s_tr_t0 = summarize_errors(zp, Z_gt_t0, tr)
    s_te_t0 = summarize_errors(zp, Z_gt_t0, te)
    b1 = summarize_errors(zp, Z_gt_t0, tr[Z_gt_t0[tr] < 25.0])
    b2 = summarize_errors(zp, Z_gt_t0, tr[(Z_gt_t0[tr] >= 25.0) & (Z_gt_t0[tr] < 35.0)])
    b3 = summarize_errors(zp, Z_gt_t0, tr[Z_gt_t0[tr] >= 35.0])

    # T1: Add ONLY a single rigid 1-DOF axial offset tz = median(Z_LF - Z_gt_t0) fitted on outbound 24 stations
    tz_med_all = float(np.median(zp[tr] - Z_gt_t0[tr]))
    tz_med_ge20 = float(np.median(zp[tr[Z_gt_t0[tr] >= 20.0]] - Z_gt_t0[tr[Z_gt_t0[tr] >= 20.0]]))
    Z_gt_t1 = Z_gt_t0 + tz_med_all
    s_te_t1 = summarize_errors(zp, Z_gt_t1, te)
    s_tr_t1 = summarize_errors(zp, Z_gt_t1, tr)

    report["models"][name] = {
        "source": info["source"],
        "params": info["params"],
        "T0_pure_extrinsic_tz0": {
            "all31": s_all_t0, "outbound24": s_tr_t0, "heldout7": s_te_t0,
            "bins_outbound": {"16_25m": b1, "25_35m": b2, "35_45m": b3},
            "heldout7_Z_pred": [round(float(v), 3) for v in zp[te]],
            "heldout7_err_m": [round(float(v), 3) for v in (zp[te] - Z_gt_t0[te])],
        },
        "T1_extrinsic_plus_1dof_tz": {
            "tz_outbound_median_m": round(tz_med_all, 4),
            "tz_outbound_ge20_median_m": round(tz_med_ge20, 4),
            "outbound24": s_tr_t1, "heldout7": s_te_t1,
        },
    }
    print(
        f"[{name:44s}]\n"
        f"  T0 (tz=0)     | ALL31 MAE={s_all_t0['mae_m']:5.2f}m ({s_all_t0['rel_mae_pct']:5.2f}%) | "
        f"OUT24 bins(16-25 / 25-35 / 35-45m) bias=({b1['bias_m']:+5.2f} / {b2['bias_m']:+5.2f} / {b3['bias_m']:+5.2f}m) MAE=({b1['mae_m']:.2f}/{b2['mae_m']:.2f}/{b3['mae_m']:.2f}m) | "
        f"HELDOUT7 MAE={s_te_t0['mae_m']:5.2f}m ({s_te_t0['rel_mae_pct']:5.2f}%) bias={s_te_t0['bias_m']:+5.2f}m max={s_te_t0['max_abs_m']:.2f}m\n"
        f"  T1 (+1dof tz) | tz_out={tz_med_all:+5.2f}m | OUT24 MAE={s_tr_t1['mae_m']:5.2f}m ({s_tr_t1['rel_mae_pct']:5.2f}%) | "
        f"HELDOUT7 MAE={s_te_t1['mae_m']:5.2f}m ({s_te_t1['rel_mae_pct']:5.2f}%) bias={s_te_t1['bias_m']:+5.2f}m max={s_te_t1['max_abs_m']:.2f}m"
    )

# Print per-station comparison across ALL 31 stations for the top 4 frozen V6 models!
print("\n=== PER-STATION FROZEN CHECKERBOARD PREDICTIONS (T0: tz=0, pure 4-DOF extrinsic) ===")
k1 = "V6_prefield_div3200 (11/25 plain15)"
k2 = "V6_field_warped_div3200 (11/25 plain15)"
k3 = "V6_prefield_div3200 (11/25 stable>=21m)"
k4 = "V6_field_warped_div3200 (11/25 quad15)"
for i in range(N):
    sp = "TE" if i >= 24 else "TR"
    zg = Z_gt_t0[i]
    e1 = models[k1]["Z_pred"][i] - zg
    e2 = models[k2]["Z_pred"][i] - zg
    e3 = models[k3]["Z_pred"][i] - zg
    e4 = models[k4]["Z_pred"][i] - zg
    print(
        f"  [{sp} #{i:02d}] Z_gt={zg:6.3f}m | "
        f"pre_p15={models[k1]['Z_pred'][i]:6.2f}m ({e1:+6.2f}m) | "
        f"fw_p15={models[k2]['Z_pred'][i]:6.2f}m ({e2:+6.2f}m) | "
        f"pre_s11={models[k3]['Z_pred'][i]:6.2f}m ({e3:+6.2f}m) | "
        f"fw_q15={models[k4]['Z_pred'][i]:6.2f}m ({e4:+6.2f}m)"
    )

# Render clean 2-panel visualization of zero-refit frozen checkerboard models vs LiDAR!
fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), layout="constrained")

# Panel 1: Full-corridor Z_LF(frozen 11/25) - Z_LiDAR(in LF frame, tz=0) across 16.4 - 44.7 m
ax = axes[0]
ax.axhline(0, color="k", lw=1.0)
plot_specs = [
    (k1, "V6 prefield (11/25 plain15)", "#dc2626", "o-"),
    (k2, "V6 + Stage4 field warp (11/25 plain15)", "#2563eb", "s-"),
    (k3, "V6 prefield (11/25 stable>=21m)", "#059669", "^--"),
    (k4, "V6 + Stage4 warp (11/25 quad15)", "#7c3aed", "d:"),
]
for k, lbl, col, sty in plot_specs:
    zp = models[k]["Z_pred"]
    ax.plot(Z_gt_t0[tr], zp[tr] - Z_gt_t0[tr], sty, c=col, ms=4.5, lw=1.3, alpha=0.85, label=lbl)
    ax.scatter(Z_gt_t0[te], zp[te] - Z_gt_t0[te], c=col, s=55, marker="s", edgecolor="k", lw=0.6, zorder=5)
ax.axvspan(41.5, 45.0, color="#fef3c7", alpha=0.5, label="Held-out return band (42–44.5 m)")
ax.set(xlabel="Z_LiDAR in LF frame (m, 4-DOF tz=0)", ylabel="Z_LF(frozen 11/25) - Z_LiDAR (m)",
       title="Zero-Refit Error of Frozen 11/25 Checkerboard V6 Models\n(Circles used ONLY for 4-DOF LiDAR->LF Extrinsic)")
ax.grid(alpha=0.25); ax.legend(fontsize=7.8, loc="upper left")

# Panel 2: Held-out 7 return stations (41.96 - 44.51 m) direct Z_LF vs Z_LiDAR
ax = axes[1]
k_ord = np.arange(len(te))
ax.plot(k_ord, Z_gt_t0[te], "ko-", lw=2.0, ms=7, label="LiDAR APD2 in LF frame (tz=0)")
for k, lbl, col, sty in plot_specs:
    zp = models[k]["Z_pred"][te]
    mae = float(np.mean(np.abs(zp - Z_gt_t0[te])))
    rel = float(np.mean(np.abs(zp - Z_gt_t0[te]) / Z_gt_t0[te]) * 100.0)
    ax.plot(k_ord, zp, sty, c=col, lw=1.4, ms=5.5, label=f"{lbl}: MAE={mae:.2f}m ({rel:.2f}%)")
ax.set_xticks(k_ord)
ax.set_xticklabels([f"#{i}\n{Z_gt_t0[i]:.2f}m" for i in te], fontsize=8.5)
ax.set(xlabel="Held-out return station", ylabel="Depth Z (m)",
       title="Held-Out 7 Stations (42–44.5 m): Frozen 11/25 Models vs LiDAR")
ax.grid(alpha=0.25); ax.legend(fontsize=7.6)

fig.savefig(BASE / "frozen_1125_vs_lidar_qa.png", dpi=150)
plt.close(fig)
(BASE / "frozen_1125_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nSaved {BASE / 'frozen_1125_eval.json'} and {BASE / 'frozen_1125_vs_lidar_qa.png'}")
