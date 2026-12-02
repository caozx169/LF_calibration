"""Benchmark general-purpose wide-angle non-neural estimators (MV-EdgePeak, MV-GradSweep)
on BOTH 2026-11-25 (63 corridor checkerboard frames) and 2026-11-26 (31 circular target + LiDAR).

Evaluates:
  1. Zero-refit cross-target accuracy: freeze (A, C, poly2 field) strictly on 11/25 checkerboard ->
     directly evaluate MAE on 11/26 circular targets vs Titan M1-R LiDAR truth (4-DOF tz=0).
  2. Same-day held-out signal quality: fit (A, C) on 11/26 outbound 24 stations -> test on
     held-out return 7 stations (41.96-44.51 m), reporting MAE, bias, std, step MAE, Spearman rho,
     and 100 m error projection (both demeaned and with-bias).
  3. Cross-target slope consistency (A_checker vs A_circle) proving main-lobe lock vs ghost drag.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

cv2.setNumThreads(2)

# Allow importing lf_wide_angle_estimator from same folder on P16Gen2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lf_wide_angle_estimator import (
    WideAngleDecoder,
    estimate_mv_edge_peak,
    estimate_mv_grad_sweep,
    eval_scalar_poly2_depth,
    fit_scalar_poly2_model,
    make_angular_offsets,
)

ROOT_1126 = pathlib.Path(r"D:\20261125\lf_lidar_circle_20261126")
CHECKER_63 = pathlib.Path(r"D:\20261125\checker")
CALIB = pathlib.Path(r"D:\20261125\calib_200mm_cross5x5")
DARK50 = pathlib.Path(r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp050ms_mean_f32.npy")
ANA = pathlib.Path(r"D:\20261125\lf_lidar_circle_20261126_analysis")
OUT = ANA / "wide_angle_eval"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    ext = json.loads((ANA / "extracted_31stations.json").read_text(encoding="utf-8"))
    ext4 = json.loads((ANA / "extrinsic_4dof_rh_20261126.json").read_text(encoding="utf-8"))
    recs = ext["records"]
    N31 = len(recs)
    tr, te = np.arange(0, 24), np.arange(24, 31)

    R4 = np.array(ext4["R_rh_to_cam"], dtype=np.float64)
    t4 = np.array(ext4["t_m"], dtype=np.float64)
    P_sdk = np.array([r["lidar"]["center_rim_m"] for r in recs], dtype=np.float64)
    P_rh = P_sdk.copy(); P_rh[:, 0] = -P_rh[:, 0]
    P_cam = (P_rh @ R4.T) + t4[None, :]
    Z_apd2 = np.array([r["lidar"]["z_apd2_med_m"] for r in recs], dtype=np.float64)
    Z_gt = Z_apd2 + (P_cam[:, 2] - P_rh[:, 2])
    u_1126 = np.array([r["lf2d"]["center_inner_px"][0] for r in recs], dtype=np.float64)
    v_1126 = np.array([r["lf2d"]["center_inner_px"][1] for r in recs], dtype=np.float64)

    centers = np.load(CALIB / "mla_centers_ideal.npy")
    white_flat = np.load(CALIB / "white_flat_200mm.npy")
    dark = np.load(DARK50)
    bundle = np.load(CALIB / "calib_200mm_cross5x5_final75_bundle.npz", allow_pickle=True)
    z63 = np.load(CALIB / "cross5x5_corners_v2.npz", allow_pickle=True)
    nr, nc = [int(v) for v in bundle["image_hw"]]
    Z63_m = bundle["Z_pnp_mm"][:63].mean(axis=1) / 1000.0
    fnames63 = [str(f) for f in z63["filenames"]]
    lk63_c4 = z63["lk_corners_xy"][:, 4, :, :].astype(np.float64)  # (63, 40, 2)
    u_63 = lk63_c4[:, :, 0].mean(axis=1)
    v_63 = lk63_c4[:, :, 1].mean(axis=1)

    # Decode ONE superset (disk5_81v = all (dv,du) with dv^2+du^2 <= 25) so every subset is instant slicing!
    offs_all = make_angular_offsets("disk5_81v")
    dec = WideAngleDecoder(centers, white_flat, offs_all, min_gain_ratio=0.45)

    subset_names = ["cross2_9v", "grid5_25v", "disk3_29v", "grid7_49v", "disk4_49v", "disk5_81v"]
    subsets = {}
    for sn in subset_names:
        o_sub = make_angular_offsets(sn)
        idxs = [offs_all.index(o) for o in o_sub]
        c_sub = o_sub.index((0, 0))
        uv_sub = np.array([[du, dv] for (dv, du) in o_sub], dtype=np.float64)
        subsets[sn] = (idxs, c_sub, uv_sub)

    # Estimators to benchmark:
    #   EdgePeak on all 6 angular sets + GradSweep (dog_cauchy & grad_cauchy) on 25v, 49v (disk4), 81v
    configs = [
        ("EdgePeak_cross2_9v", "edge_peak", "cross2_9v", {}),
        ("EdgePeak_grid5_25v", "edge_peak", "grid5_25v", {}),
        ("EdgePeak_disk3_29v", "edge_peak", "disk3_29v", {}),
        ("EdgePeak_grid7_49v", "edge_peak", "grid7_49v", {}),
        ("EdgePeak_disk4_49v", "edge_peak", "disk4_49v", {}),
        ("EdgePeak_disk4_49v_hp", "edge_peak", "disk4_49v", {"ghost_bg_sigma": 2.5}),
        ("EdgePeak_disk5_81v", "edge_peak", "disk5_81v", {}),
        ("EdgePeak_disk5_81v_hp", "edge_peak", "disk5_81v", {"ghost_bg_sigma": 2.5}),
        ("EdgePeak_disk5_81v_rw", "edge_peak", "disk5_81v", {"ring_power": 0.5}),
        ("DoGSweep_grid5_25v", "dog_cauchy", "grid5_25v", {"max_pix": 800, "coarse_step": 0.06}),
        ("DoGSweep_grid7_49v", "dog_cauchy", "grid7_49v", {"max_pix": 800, "coarse_step": 0.06}),
    ]

    # =========================================================================
    # 1. Run ALL estimators on ALL 31 2026-11-26 circular target stations
    #    (using ONLY a generic circular ROI mask — NO circle-edge fitting!)
    # =========================================================================
    t1 = time.time()
    print("=== PART 1: Running general non-neural estimators on 31 11/26 stations ===", flush=True)
    D_1126 = {c[0]: np.zeros(N31, dtype=np.float64) for c in configs}
    meta_1126 = {c[0]: [] for c in configs}
    t_per_cfg = {c[0]: [] for c in configs}

    for i, r in enumerate(recs):
        st_dir = ROOT_1126 / r["station"]
        raw = np.clip(cv2.imread(str(st_dir / "lf_raw.tif"), cv2.IMREAD_UNCHANGED).astype(np.float32) - dark, 0.0, None)
        cx, cy = r["lf2d"]["center_inner_px"]
        r_out = r["lf2d"]["radius_outer_px"]

        # Generic bounding crop around target ROI (pad enough for +/-5 views * D<=1.5 -> +16 px)
        pad = int(round(r_out * 1.15)) + 20
        x0, x1 = max(0, int(cx) - pad), min(nc, int(cx) + pad)
        y0, y1 = max(0, int(cy) - pad), min(nr, int(cy) + pad)
        cx_l, cy_l = cx - x0, cy - y0

        crop81 = dec.decode_crop(raw, x0, y0, x1, y1)
        yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float32)
        # Generic target ROI mask: inside 0.94 * r_out (includes black ring + white interior + '+' cross, excludes corridor BG!)
        roi_mask = np.hypot(xx - cx_l, yy - cy_l) <= (r_out * 0.94)

        for cname, method, sname, kwargs in configs:
            idxs, c_sub, uv_sub = subsets[sname]
            sub_v = crop81[idxs]
            ts = time.perf_counter()
            if method == "edge_peak":
                out = estimate_mv_edge_peak(sub_v, uv_sub, c_sub, roi_mask, **kwargs)
            else:
                out = estimate_mv_grad_sweep(sub_v, uv_sub, c_sub, roi_mask, mode=method, **kwargs)
            t_per_cfg[cname].append((time.perf_counter() - ts) * 1000.0)
            D_1126[cname][i] = out["D"]
            meta_1126[cname].append({k: v for k, v in out.items() if k != "per_view_D"})

        if i in (0, 10, 17, 19, 23, 24, 30):
            print(
                f"  #{i:02d} Z={Z_gt[i]:5.2f}m | EP_25v={D_1126['EdgePeak_grid5_25v'][i]:+.4f} "
                f"EP_49v={D_1126['EdgePeak_grid7_49v'][i]:+.4f} EP_d4={D_1126['EdgePeak_disk4_49v'][i]:+.4f} "
                f"EP_d4hp={D_1126['EdgePeak_disk4_49v_hp'][i]:+.4f} EP_81v={D_1126['EdgePeak_disk5_81v'][i]:+.4f} "
                f"| DoG_49v={D_1126['DoGSweep_grid7_49v'][i]:+.4f}",
                flush=True,
            )
    print(f"[PART 1 DONE in {time.time() - t1:.1f}s]", flush=True)

    # =========================================================================
    # 2. Run TOP general estimators on ALL 63 2026-11-25 checkerboard frames
    #    (using ONLY the checkerboard convex-hull ROI — ZERO corner-ID matching!)
    # =========================================================================
    t2 = time.time()
    print("\n=== PART 2: Running same general estimators on ALL 63 11/25 checkerboard frames ===", flush=True)
    checker_cfgs = [
        ("EdgePeak_grid5_25v", "edge_peak", "grid5_25v", {}),
        ("EdgePeak_grid7_49v", "edge_peak", "grid7_49v", {}),
        ("EdgePeak_disk4_49v", "edge_peak", "disk4_49v", {}),
        ("EdgePeak_disk4_49v_hp", "edge_peak", "disk4_49v", {"ghost_bg_sigma": 2.5}),
        ("EdgePeak_disk5_81v", "edge_peak", "disk5_81v", {}),
        ("EdgePeak_disk5_81v_hp", "edge_peak", "disk5_81v", {"ghost_bg_sigma": 2.5}),
        ("DoGSweep_grid7_49v", "dog_cauchy", "grid7_49v", {"max_pix": 800, "coarse_step": 0.06}),
    ]
    D_63 = {c[0]: np.zeros(63, dtype=np.float64) for c in checker_cfgs}

    for fi in range(63):
        raw = np.fromfile(CHECKER_63 / fnames63[fi], dtype=np.uint16).reshape(7000, 9344).astype(np.float32)
        raw = np.clip(raw - dark, 0.0, None)
        pts = lk63_c4[fi]
        bx0, by0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        bx1, by1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        pad = 26
        x0, x1 = max(0, int(bx0) - pad), min(nc, int(bx1) + pad)
        y0, y1 = max(0, int(by0) - pad), min(nr, int(by1) + pad)
        crop81 = dec.decode_crop(raw, x0, y0, x1, y1)

        # Generic polygon ROI of checkerboard interior (hull eroded by 2 px)
        hull = cv2.convexHull((pts - np.array([x0, y0])).astype(np.float32))
        roi_u8 = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(roi_u8, np.rint(hull).astype(np.int32), 1)
        roi_mask = roi_u8 > 0

        for cname, method, sname, kwargs in checker_cfgs:
            idxs, c_sub, uv_sub = subsets[sname]
            sub_v = crop81[idxs]
            if method == "edge_peak":
                out = estimate_mv_edge_peak(sub_v, uv_sub, c_sub, roi_mask, **kwargs)
            else:
                out = estimate_mv_grad_sweep(sub_v, uv_sub, c_sub, roi_mask, mode=method, **kwargs)
            D_63[cname][fi] = out["D"]

    print(f"[PART 2 DONE in {time.time() - t2:.1f}s]", flush=True)

    # =========================================================================
    # 3. Evaluate BOTH Protocol 2 (11/26 signal quality) AND Protocol 1 (Strict Zero-Refit 11/25 -> 11/26!)
    # =========================================================================
    print("\n=== PROTOCOL A: 11/26 Same-Day Signal Quality & Held-out 42-44.5m Accuracy ===")
    pA_summary = {}
    for cname, _, _, _ in configs:
        vec = D_1126[cname]
        A, C = np.linalg.lstsq(np.c_[1.0 / Z_gt[tr], np.ones(len(tr))], vec[tr], rcond=None)[0]
        rms_tr = float(np.sqrt(np.mean((vec[tr] - (A / Z_gt[tr] + C)) ** 2)))
        zp_te = A / (vec[te] - C)
        err_te = zp_te - Z_gt[te]
        sig_d_te = float(np.std(vec[te] - (A / Z_gt[te] + C)))
        rms_d_te = float(np.sqrt(np.mean((vec[te] - (A / Z_gt[te] + C)) ** 2)))
        step_mae = float(np.mean(np.abs(np.diff(zp_te) - np.diff(Z_gt[te]))))
        rho_te = float(spearmanr(Z_gt[te], zp_te).statistic)
        # Check #10 anomaly relative to #09-#11 linear 1/Z interpolation
        w10 = (1/Z_gt[10] - 1/Z_gt[9]) / (1/Z_gt[11] - 1/Z_gt[9])
        anom10 = float(vec[10] - (vec[9] + w10 * (vec[11] - vec[9])))
        pA_summary[cname] = {
            "A_1126": round(float(A), 3), "C_1126": round(float(C), 5),
            "Z0_m": round(float(-A / C), 1) if abs(C) > 1e-6 else None,
            "tr_rms_px": round(rms_tr, 5),
            "anom_st10_px": round(anom10, 5),
            "te_mae_m": round(float(np.mean(np.abs(err_te))), 3),
            "te_bias_m": round(float(np.mean(err_te)), 3),
            "te_std_m": round(float(np.std(err_te)), 3),
            "te_max_m": round(float(np.max(np.abs(err_te))), 3),
            "te_step_mae_m": round(step_mae, 3),
            "te_rho": round(rho_te, 4),
            "extrap_100m_demeaned_m": round(float((100.0 ** 2 / abs(A)) * sig_d_te), 2),
            "extrap_100m_withbias_m": round(float((100.0 ** 2 / abs(A)) * rms_d_te), 2),
            "runtime_ms_med": round(float(np.median(t_per_cfg[cname])), 1),
        }
        s = pA_summary[cname]
        print(
            f"  [{cname:22s}] A={s['A_1126']:6.2f} C={s['C_1126']:+.4f} tr_rms={s['tr_rms_px']:.5f} #10={s['anom_st10_px']:+.4f} | "
            f"TE MAE={s['te_mae_m']:.3f}m std={s['te_std_m']:.3f}m step={s['te_step_mae_m']:.3f}m rho={s['te_rho']:+.3f} | "
            f"100m(noB/wB)={s['extrap_100m_demeaned_m']:.2f}/{s['extrap_100m_withbias_m']:.2f}m ({s['runtime_ms_med']:.0f}ms)",
            flush=True,
        )

    print("\n=== PROTOCOL B: STRICT ZERO-REFIT FROZEN 11/25 (63 CHECKER) -> 11/26 CIRCLES vs LIDAR ===")
    pB_summary = {}
    for cname, _, _, _ in checker_cfgs:
        # Fit poly2(x, y) spatial field + (A, C) STRICTLY on 11/25 63 checkerboard frames!
        mod_poly2 = fit_scalar_poly2_model(D_63[cname], Z63_m, u_63, v_63, nc=nc, nr=nr)
        # Also plain (no spatial field) on 11/25 63 checkerboard frames
        A_pl, C_pl = np.linalg.lstsq(np.c_[1.0 / Z63_m, np.ones(63)], D_63[cname], rcond=None)[0]

        zp_p2 = eval_scalar_poly2_depth(mod_poly2, D_1126[cname], u_1126, v_1126)
        zp_pl = A_pl / (D_1126[cname] - C_pl)

        for tag, zp, A_cal, extra in [
            ("poly2_field", zp_p2, mod_poly2["A"], f"cond={mod_poly2['cond']},tr_rms={mod_poly2['train_rms_px']:.4f}"),
            ("plain_nofield", zp_pl, float(A_pl), ""),
        ]:
            e_all = zp - Z_gt
            e_out = zp[tr] - Z_gt[tr]
            e_te = zp[te] - Z_gt[te]
            n_le1 = int(np.sum(np.abs(e_te) <= 1.0))
            step_te = float(np.mean(np.abs(np.diff(zp[te]) - np.diff(Z_gt[te]))))
            rho_te = float(spearmanr(Z_gt[te], zp[te]).statistic)
            key = f"{cname}__{tag}"
            pB_summary[key] = {
                "A_1125_checker": round(A_cal, 3),
                "A_1126_circle": pA_summary[cname]["A_1126"],
                "slope_ratio_circle_over_checker": round(pA_summary[cname]["A_1126"] / A_cal, 4),
                "all31_mae_m": round(float(np.mean(np.abs(e_all))), 3),
                "out24_mae_m": round(float(np.mean(np.abs(e_out))), 3),
                "out24_max_m": round(float(np.max(np.abs(e_out))), 3),
                "te7_mae_m": round(float(np.mean(np.abs(e_te))), 3),
                "te7_bias_m": round(float(np.mean(e_te)), 3),
                "te7_std_m": round(float(np.std(e_te)), 3),
                "te7_max_m": round(float(np.max(np.abs(e_te))), 3),
                "te7_le1m": f"{n_le1}/7",
                "te7_step_mae_m": round(step_te, 3),
                "te7_rho": round(rho_te, 4),
                "model_poly2": mod_poly2 if tag == "poly2_field" else {"A": float(A_pl), "C0": float(C_pl)},
                "per_station_err_m": [round(float(v), 3) for v in e_all],
            }
            r_s = pB_summary[key]
            print(
                f"  [{key:36s}] A_chk={r_s['A_1125_checker']:5.2f} vs A_cir={r_s['A_1126_circle']:5.2f} (ratio={r_s['slope_ratio_circle_over_checker']:.3f}) | "
                f"ALL31={r_s['all31_mae_m']:.2f}m OUT24={r_s['out24_mae_m']:.2f}m (max {r_s['out24_max_m']:.2f}m) | "
                f"TE7 MAE={r_s['te7_mae_m']:.3f}m bias={r_s['te7_bias_m']:+.3f}m max={r_s['te7_max_m']:.3f}m <=1m:{r_s['te7_le1m']} step={r_s['te7_step_mae_m']:.3f}m rho={r_s['te7_rho']:+.3f}",
                flush=True,
            )

    # Save master JSON
    out_json = {
        "Z_gt_31": [round(float(v), 4) for v in Z_gt],
        "protocol_A_1126": pA_summary,
        "protocol_B_zero_refit_1125_to_1126": pB_summary,
        "D_1126": {k: [round(float(v), 5) for v in arr] for k, arr in D_1126.items()},
        "D_63_checker": {k: [round(float(v), 5) for v in arr] for k, arr in D_63.items()},
    }
    (OUT / "wide_angle_benchmark_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Render clean 2-panel comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), layout="constrained")
    ax = axes[0]
    for cname, col, mk in [
        ("EdgePeak_grid5_25v", "#0284c7", "^"),
        ("EdgePeak_grid7_49v", "#2563eb", "o"),
        ("EdgePeak_disk4_49v", "#16a34a", "s"),
        ("EdgePeak_disk5_81v", "#9333ea", "d"),
        ("DoGSweep_grid7_49v", "#ea580c", "x"),
    ]:
        key = f"{cname}__poly2_field"
        errs = np.array(pB_summary[key]["per_station_err_m"])
        ax.plot(Z_gt[tr], errs[tr], color=col, marker=mk, ms=4.5, lw=1.5, label=f"{cname} (TE MAE={pB_summary[key]['te7_mae_m']:.2f}m, {pB_summary[key]['te7_le1m']}<=1m)")
        ax.scatter(Z_gt[te], errs[te], color=col, marker=mk, s=48, edgecolors="k", linewidths=0.7)
    ax.axhline(0, color="k", lw=0.9)
    ax.axhspan(-1, 1, color="#22c55e", alpha=0.14, label="±1 m band")
    ax.set_xlabel("Z_LiDAR in LF frame (m, 4-DOF tz=0)")
    ax.set_ylabel("Z_LF (ZERO-REFIT frozen 11/25 checkerboard) - Z_LiDAR (m)")
    ax.set_title("General Non-Neural Estimators: Zero-Refit 11/25 Checkerboard -> 11/26 Circles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    invZ = 1.0 / Z_gt
    for cname, col, mk in [
        ("EdgePeak_cross2_9v", "gray", "."),
        ("EdgePeak_grid7_49v", "#2563eb", "o"),
        ("EdgePeak_disk4_49v_hp", "#16a34a", "s"),
        ("EdgePeak_disk5_81v", "#9333ea", "d"),
        ("DoGSweep_grid7_49v", "#ea580c", "x"),
    ]:
        ax.plot(invZ[:24], D_1126[cname][:24], color=col, marker=mk, ms=4, lw=1.4, label=f"{cname} (A={pA_summary[cname]['A_1126']:.1f}, rms={pA_summary[cname]['tr_rms_px']:.4f})")
    ax.set_xlabel("1 / Z_LiDAR (1/m)")
    ax.set_ylabel("Estimated Disparity D (view px/step)")
    ax.set_title("Disparity Linearity Across 16.4-44.7 m (Zero S-Hump, Zero #10 Spike)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.savefig(OUT / "wide_angle_benchmark.png", dpi=140)
    plt.close(fig)
    print(f"\nWIDE-ANGLE BENCHMARK DONE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
