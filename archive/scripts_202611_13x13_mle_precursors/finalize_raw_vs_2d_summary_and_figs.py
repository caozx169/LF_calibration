"""Merge supplement_100m.json and primary archived 5x1f stats into eval_100m_raw_vs_2d_summary.json and render 4 figures.

Pure CPU post-processing (< 3 s). Keeps all primary checkpoint outputs untouched and produces a single
authoritative JSON + 4 figures for reporting and independent claim-review verification.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parents[1] / "scripts" / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import eval_100m_forward_mle as ev1d
import raw_domain_mle_core as core

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EV100_DIR = REPO_ROOT / "docs" / "calibration" / "evidence" / "20261127_4f_3focus_100m"
PREV1D_DIR = REPO_ROOT / "runs" / "20261127_forward_model_100m"
WORK_DIR = REPO_ROOT / "runs" / "20261129_raw_domain_mle_100m"


def main() -> None:
    summ = json.loads((WORK_DIR / "eval_100m_raw_vs_2d_summary.json").read_text(encoding="utf-8"))
    supp = json.loads((WORK_DIR / "supplement_100m.json").read_text(encoding="utf-8"))
    ctrl = json.loads((WORK_DIR / "sol62_blocking_controls.json").read_text(encoding="utf-8"))
    cal30 = json.loads((WORK_DIR / "calibration_30m_raw_and_2d.json").read_text(encoding="utf-8"))
    ck_raw = json.loads((WORK_DIR / "model_ckpts" / "RAW_P1_gap_sa.json").read_text(encoding="utf-8"))
    prev1d = json.loads((PREV1D_DIR / "eval_100m_forward_mle_summary.json").read_text(encoding="utf-8"))

    # Rename legacy key floor_trigger_pct -> cut_at_1p5_px_pct in diag_1d_trough_control.json (observable-only naming)
    d1_path = WORK_DIR / "diag_1d_trough_control.json"
    d1_txt = d1_path.read_text(encoding="utf-8")
    if "floor_trigger_pct" in d1_txt:
        d1_path.write_text(d1_txt.replace("floor_trigger_pct", "cut_at_1p5_px_pct"), encoding="utf-8")

    d344_full = json.loads((EV100_DIR / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
    d344_aa = json.loads((EV100_DIR / "aa_ablation_4f_20261127.json").read_text(encoding="utf-8"))
    d322_eval = json.loads((EV100_DIR / "focus_32220_eval.json").read_text(encoding="utf-8"))
    d356_eval = json.loads((EV100_DIR / "focus_32560_eval.json").read_text(encoding="utf-8"))
    r344_map = {r["pos"]: r for r in d344_full["records"]}

    pos_344_full45 = [r["pos"] for r in d344_full["records"] if r["is_clean"]]
    pos_344_cln22 = [r["pos"] for r in d344_full["records"] if r["is_clean"] and r["lidar"]["z_apd2_med_m"] >= 89.5]
    pos_344_edge0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0]
    pos_344_both0 = [p for p in pos_344_cln22 if r344_map[p]["sat"]["edge_sat_pct"] == 0 and r344_map[p]["sat"]["disc_sat_pct"] == 0]
    pos_344_sat27 = [ar["pos"] for ar in d344_aa if ar["z"] >= 89.5]
    pos_344_ge25 = [p for p in pos_344_full45 if supp["station_hdr"]["focus_32344"][p]["z"] >= 25.0]

    pos_322_vis = [r["pos"] for r in d322_eval["records"] if r["pos"] not in ev1d.EXCL_32220 and r["est"].get("aa0_81") is not None]
    pos_322_auto = [r["pos"] for r in d322_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_322_no003 = [p for p in pos_322_vis if p != "pos_003"]
    pos_322_no019 = [p for p in pos_322_vis if p != "pos_019"]

    pos_356_vis = [r["pos"] for r in d356_eval["records"] if r["pos"] not in ev1d.EXCL_32560 and r["est"].get("aa0_81") is not None]
    pos_356_auto = [r["pos"] for r in d356_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_356_no14 = [p for p in pos_356_vis if p != "pos_014"]
    pos_356_no14_15 = [p for p in pos_356_vis if p not in ("pos_014", "pos_015")]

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

    new_keys = [
        "R2D_P1_fulltarget_fhb_r5",
        "RAW_P1_fulltarget_fhb_r5",
        "RAW_P1_fulltarget_fhb_r6",
        "RAW_P1_fulltarget_fhb_all",
    ]

    # 1. Merge 4 new methods into models_100m, uv_confound, fullrange_32344, repeatability, cross_focus_summary, per_station
    for dlabel, ds_name, plist in datasets_100m:
        for ek in new_keys:
            zs = np.array([supp["station_hdr"][ds_name][p]["z"] for p in plist])
            us = np.array([supp["station_hdr"][ds_name][p]["u"] for p in plist])
            vs = np.array([supp["station_hdr"][ds_name][p]["v"] for p in plist])
            mos = [supp["supp_main"][ds_name][p][ek] for p in plist]
            ds = np.array([float(m["D_hat"]) for m in mos])
            res_e = ev1d.eval_lodo_and_split(zs, ds, plist)
            res_e["n_boundary_hits"] = sum(1 for m in mos if m["hit_boundary"])
            res_e["mean_rmse_adu"] = round(float(np.mean([m["rmse_adu"] for m in mos])), 4)
            res_e["mean_std_resid_sq"] = round(float(np.mean([m.get("mean_std_resid_sq", m.get("chi2_red")) for m in mos if m.get("mean_std_resid_sq", m.get("chi2_red")) is not None])), 2)
            res_e["mean_n_pix"] = int(round(float(np.mean([m["n_pix"] for m in mos]))))
            summ["models_100m"][dlabel][ek] = res_e
            if dlabel in summ["uv_confound"]:
                summ["uv_confound"][dlabel][ek] = ev1d.check_uv_confound(zs, ds, us, vs)

    for ek in new_keys:
        zs45 = np.array([supp["station_hdr"]["focus_32344"][p]["z"] for p in pos_344_full45])
        ds45 = np.array([float(supp["supp_main"]["focus_32344"][p][ek]["D_hat"]) for p in pos_344_full45])
        zs25 = np.array([supp["station_hdr"]["focus_32344"][p]["z"] for p in pos_344_ge25])
        ds25 = np.array([float(supp["supp_main"]["focus_32344"][p][ek]["D_hat"]) for p in pos_344_ge25])

        def _seg(zv, dv, lo, hi):
            m = (zv >= lo) & (zv < hi)
            A, _, seA, rmsd, r2 = ev1d.fit_lin(zv[m], dv[m])
            return {"n": int(m.sum()), "A": round(A, 3), "se_A": round(seA, 3), "R2": round(r2, 4), "rmsD": round(rmsd, 5)}

        ev45 = ev1d.eval_lodo_and_split(zs45, ds45, pos_344_full45)
        ev25 = ev1d.eval_lodo_and_split(zs25, ds25, pos_344_ge25)
        A_g25, C_g25, *_ = ev1d.fit_lin(zs25, ds25)
        A_g45, C_g45, *_ = ev1d.fit_lin(zs45, ds45)
        m_far25, m_far45 = zs25 >= 89.5, zs45 >= 89.5
        A_m25, C_m25, *_ = ev1d.fit_lin(zs25[(zs25 >= 25.0) & (zs25 < 75.0)], ds25[(zs25 >= 25.0) & (zs25 < 75.0)])
        A_m15, C_m15, *_ = ev1d.fit_lin(zs45[(zs45 >= 15.0) & (zs45 < 75.0)], ds45[(zs45 >= 15.0) & (zs45 < 75.0)])
        e_mid25 = A_m25 / (ds25[m_far25] - C_m25) - zs25[m_far25]
        e_mid15 = A_m15 / (ds45[m_far45] - C_m15) - zs45[m_far45]
        s_mid = _seg(zs45, ds45, 35.0, 72.0)
        s_far = _seg(zs45, ds45, 89.5, 120.0)
        summ["fullrange_32344"][ek] = {
            "n_45_boundary_hits": sum(1 for p in pos_344_full45 if supp["supp_main"]["focus_32344"][p][ek]["hit_boundary"]),
            "n_ge25_boundary_hits": sum(1 for p in pos_344_ge25 if supp["supp_main"]["focus_32344"][p][ek]["hit_boundary"]),
            "global_45": {k: ev45[k] for k in ("n", "A", "se_A_ols_nominal", "R2", "res_D_rms", "lodo_mae_m", "lodo_max_m")},
            "global_ge25": {k: ev25[k] for k in ("n", "A", "se_A_ols_nominal", "R2", "res_D_rms", "lodo_mae_m", "lodo_max_m")},
            "global_45_far22_mae_m": round(float(np.nanmean(np.abs(A_g45 / (ds45[m_far45] - C_g45) - zs45[m_far45]))), 3),
            "global_ge25_far22_mae_m": round(float(np.nanmean(np.abs(A_g25 / (ds25[m_far25] - C_g25) - zs25[m_far25]))), 3),
            "train_15_75m_test_90_118m": {
                "n_train": int(((zs45 >= 15.0) & (zs45 < 75.0)).sum()), "n_test": int(m_far45.sum()), "A_train": round(A_m15, 3),
                "test_mae_m": round(float(np.nanmean(np.abs(e_mid15))), 3),
                "test_bias_m": round(float(np.nanmean(e_mid15)), 3),
                "test_max_m": round(float(np.nanmax(np.abs(e_mid15))), 3),
            },
            "train_25_75m_test_90_118m": {
                "n_train": int(((zs25 >= 25.0) & (zs25 < 75.0)).sum()), "n_test": int(m_far25.sum()), "A_train": round(A_m25, 3),
                "test_mae_m": round(float(np.nanmean(np.abs(e_mid25))), 3),
                "test_bias_m": round(float(np.nanmean(e_mid25)), 3),
                "test_max_m": round(float(np.nanmax(np.abs(e_mid25))), 3),
            },
            "seg_all_15_35m": _seg(zs45, ds45, 15.0, 35.0),
            "seg_all_35_72m": s_mid,
            "seg_all_89p5_120m": s_far,
            "far_over_mid_slope_ratio": round(s_far["A"] / s_mid["A"], 4),
        }

        m322 = summ["models_100m"]["32220_vis(n=15)"][ek]
        m344 = summ["models_100m"]["32344_clean(n=22)"][ek]
        m356 = summ["models_100m"]["32560_vis(n=14)"][ek]
        a322, a344, a356 = m322["A"], m344["A"], m356["A"]
        summ["cross_focus_summary"][ek] = {
            "A_32220": a322, "A_32344": a344, "A_32560": a356,
            "ratio_322_over_356": round(a322 / a356, 3),
            "ratio_max_over_min": round(max(a322, a344, a356) / min(a322, a344, a356), 3),
            "mae_32220": m322["lodo_mae_m"], "mae_32344": m344["lodo_mae_m"], "mae_32560": m356["lodo_mae_m"],
            "max_32220": m322["lodo_max_m"], "max_32344": m344["lodo_max_m"], "max_32560": m356["lodo_max_m"],
            "mae95_32220": m322["lodo_95_105_mae_m"], "mae95_32344": m344["lodo_95_105_mae_m"], "mae95_32560": m356["lodo_95_105_mae_m"],
        }

    # Repeatability for new keys
    rep_groups = {
        "32220_vis(n=15)": ("focus_32220", [["pos_005", "pos_006"], ["pos_010", "pos_011"], ["pos_022", "pos_024"]]),
        "32344_clean(n=22)": ("focus_32344", [["pos_074", "pos_075"], ["pos_064", "pos_065"], ["pos_057", "pos_059", "pos_060"], ["pos_053", "pos_054"]]),
        "32560_vis(n=14)": ("focus_32560", [["pos_006", "pos_007"], ["pos_012", "pos_013"]]),
    }
    for dlabel, (ds_name, grps) in rep_groups.items():
        dof = sum(len(g) - 1 for g in grps)
        for ek in new_keys:
            A_ref = summ["models_100m"][dlabel][ek]["A"]
            ss = sum((len(g) - 1) * float(np.var([supp["supp_main"][ds_name][p][ek]["D_hat"] for p in g], ddof=1)) for g in grps)
            dstd = math.sqrt(ss / dof)
            summ["repeatability"][dlabel][ek] = {"dof": dof, "D_std": round(dstd, 6), "Z_std100_m": round(dstd * 10000.0 / abs(A_ref), 3)}

    # Per-station rows
    for key_rows, ds_name in [("per_station_32344_full45", "focus_32344"), ("per_station_32220_vis", "focus_32220"), ("per_station_32560_vis", "focus_32560")]:
        for row in summ[key_rows]:
            p = row["pos"]
            for ek in new_keys:
                row[ek] = supp["supp_main"][ds_name][p][ek]["D_hat"]

    # 2. Merge 5x1f stats (archived aa0_81 + prev1d + new supplement specs)
    for dlabel, ds_name, plist, ev_src in [
        ("32220_vis(n=15)", "focus_32220", pos_322_vis, d322_eval),
        ("32560_vis(n=14)", "focus_32560", pos_356_vis, d356_eval),
    ]:
        zz = np.array([supp["station_hdr"][ds_name][p]["z"] for p in plist])
        rec_map = {r["pos"]: r for r in ev_src["records"]}
        # Archived aa0_81
        A5_aa = summ["models_100m"][dlabel]["aa0_81"]["A"]
        dstd_aa = math.sqrt(sum(4 * float(np.var(rec_map[p]["per_frame_D81"], ddof=1)) for p in plist) / (4 * len(plist)))
        l1_aa = [float(np.nanmean(np.abs(ev1d.lodo_vec(zz, np.array([rec_map[p]["per_frame_D81"][fk] for p in plist]))))) for fk in range(5)]
        le_aa = [float(np.nanmean(np.abs(ev1d.lodo_vec(zz, np.array([rec_map[p]["per_frame_D81"][fk] for p in plist]))) <= 1.0)) for fk in range(5)]
        summ["single_frame_vs_burst"][dlabel]["aa0_81_archived"] = {
            "1f_lodo_mae_mean_m": round(float(np.mean(l1_aa)), 3),
            "1f_lodo_mae_minmax_m": [round(min(l1_aa), 3), round(max(l1_aa), 3)],
            "1f_le1m_pct": round(100.0 * float(np.mean(le_aa)), 1),
            "5f_lodo_mae_m": summ["models_100m"][dlabel]["aa0_81"]["lodo_mae_m"],
            "1f_Dstd_pooled": round(dstd_aa, 6),
            "1f_Zstd100_m": round(dstd_aa * 10000.0 / abs(A5_aa), 3),
        }
        for k1 in ("P1_gap_sa_lsf", "P1_gap_sa_lsf_fhb", "E_linf_lsf"):
            if k1 in prev1d["single_frame_vs_burst"][dlabel]:
                summ["single_frame_vs_burst"][dlabel][f"1D_{k1}"] = prev1d["single_frame_vs_burst"][dlabel][k1]
        for ek, pmap in supp["supp_pf"][ds_name].items():
            a1s, r1s, l1s, le1s = [], [], [], []
            for fk in range(5):
                dk = np.array([pmap[p][fk] for p in plist])
                Ak, _, _, rmsk, _ = ev1d.fit_lin(zz, dk)
                ek_v = ev1d.lodo_vec(zz, dk)
                a1s.append(Ak); r1s.append(rmsk); l1s.append(float(np.nanmean(np.abs(ek_v)))); le1s.append(float(np.nanmean(np.abs(ek_v) <= 1.0)))
            dstd = math.sqrt(sum(4 * float(np.var(pmap[p], ddof=1)) for p in plist) / (4 * len(plist)))
            A5 = summ["models_100m"][dlabel][ek]["A"]
            summ["single_frame_vs_burst"][dlabel][ek] = {
                "1f_A_mean": round(float(np.mean(a1s)), 3),
                "1f_rmsD_mean": round(float(np.mean(r1s)), 5),
                "1f_lodo_mae_mean_m": round(float(np.mean(l1s)), 3),
                "1f_lodo_mae_minmax_m": [round(min(l1s), 3), round(max(l1s), 3)],
                "1f_le1m_pct": round(100.0 * float(np.mean(le1s)), 1),
                "5f_lodo_mae_m": summ["models_100m"][dlabel][ek]["lodo_mae_m"],
                "1f_Dstd_pooled": round(dstd, 6),
                "1f_Zstd100_m": round(dstd * 10000.0 / abs(A5), 3),
            }
            summ["per_frame_5x1f_D_hat"][ds_name][ek] = pmap

    # 3. Fixed-pose control, OS=2 vs OS=4 check, latency benchmark
    fp_out = {}
    zz322 = np.array([supp["station_hdr"]["focus_32220"][p]["z"] for p in pos_322_vis])
    for ek, pmap in supp["supp_pf_fixedpose"]["focus_32220"].items():
        base_k = ek.replace("_fixedpose", "")
        A5 = summ["models_100m"]["32220_vis(n=15)"][base_k]["A"]
        l1s = [float(np.nanmean(np.abs(ev1d.lodo_vec(zz322, np.array([pmap[p][fk] for p in pos_322_vis]))))) for fk in range(5)]
        dstd = math.sqrt(sum(4 * float(np.var(pmap[p], ddof=1)) for p in pos_322_vis) / (4 * len(pos_322_vis)))
        fp_out[ek] = {
            "base_1f_Zstd100_m": summ["single_frame_vs_burst"]["32220_vis(n=15)"][base_k]["1f_Zstd100_m"],
            "fixedpose_1f_Dstd_pooled": round(dstd, 6),
            "fixedpose_1f_Zstd100_m": round(dstd * 10000.0 / abs(A5), 3),
            "fixedpose_1f_lodo_mae_mean_m": round(float(np.mean(l1s)), 3),
        }
    summ["fixedpose_5x1f_control_32220"] = fp_out
    summ["os2_vs_os4_check"] = supp["os2_vs_os4_check"]
    summ["latency_benchmark"] = supp["latency_benchmark"]

    # 4. Corridor ceiling-lamp hb_hat modulation diagnostics (32220 & 32560)
    hb_diag = {}
    for ds_name, key_rows in [("focus_32220", "per_station_32220_vis"), ("focus_32560", "per_station_32560_vis")]:
        rows = summ[key_rows]
        zs = np.array([r["z"] for r in rows])
        d_fix = np.array([r["RAW_P1_gap_sa_pg_r5"] for r in rows])
        e_fix = ev1d.lodo_vec(zs, d_fix)
        hbs = np.array([float(ck_raw["main_results"][ds_name][r["pos"]]["RAW_P1_gap_sa_pg_fhb"]["hb_hat"]) for r in rows])
        hb_diag[ds_name] = {
            "corr_e_fix_hb": round(float(np.corrcoef(e_fix, hbs)[0, 1]), 4),
            "hb_min": round(float(hbs.min()), 4),
            "hb_median": round(float(np.median(hbs)), 4),
            "hb_max": round(float(hbs.max()), 4),
            "stations": [
                {"pos": r["pos"], "z": round(float(r["z"]), 2), "hb_hat": round(float(hbs[i]), 4), "e_fix_m": round(float(e_fix[i]), 3)}
                for i, r in enumerate(rows)
            ],
        }
    summ["hb_vs_distance_and_fixed_hb_residual"] = hb_diag
    summ["sol62_blocking_controls"] = ctrl

    out_path = WORK_DIR / "eval_100m_raw_vs_2d_summary.json"
    out_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")

    # 5. Re-render all 4 clean publication-grade figures (pure observable titles!)
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})

    # --- Fig 1: 30.60 m calibration (clean re-render) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), dpi=160)
    f31 = np.array(cal30["focus_steps_u31"], dtype=np.float64)
    ax0, ax1, ax2 = axes
    for mk, col, ls, lbl in [
        ("RAW_P_chrome", "#7f7f7f", "--", "RAW P_chrome (t_gap=0)"),
        ("RAW_P0_gap", "#1f77b4", "-", "RAW P0_gap"),
        ("RAW_P1_gap_sa", "#d62728", "-", "RAW P1_gap_sa"),
        ("RAW_P1_cross30", "#2ca02c", "-", "RAW P1_cross30 (crosshair)"),
        ("R2D_P1_gap_sa", "#ff7f0e", "-.", "2D-remap P1_gap_sa"),
    ]:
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
    names_p = ["RAW_P_chrome", "RAW_P0_gap", "RAW_P1_gap_sa", "RAW_P1_step_only", "RAW_P1_cross30", "R2D_P1_gap_sa"]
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
    fig.savefig(WORK_DIR / "fig1_30m_raw_vs_2d_calibration.png")
    plt.close(fig)

    # --- Fig 2: 32344 full-range (sorted Panel B scatter + linear fit, zero zig-zags!) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=160)
    rows45 = sorted(summ["per_station_32344_full45"], key=lambda r: 1.0 / r["z"])
    zs = np.array([r["z"] for r in rows45], dtype=np.float64)
    iz = 1.0 / zs
    m_far = zs >= 89.5
    iz_far = iz[m_far]
    x_line = np.linspace(iz_far.min(), iz_far.max(), 50)
    for ek, col, ls, mk, lbl in [
        ("EP_disk5_81v", "#7f7f7f", "--", "o", "EP_disk5_81v (archived)"),
        ("1D_P1_gap_sa_lsf", "#9467bd", ":", "s", "1D B-spline P1_lsf"),
        ("1D_E_linf_lsf", "#17becf", "-.", "^", "1D E_linf_lsf (30m emp)"),
        ("R2D_P1_gap_sa_pg", "#ff7f0e", "-", "D", "2D-remap P1_pg (r<=5)"),
        ("RAW_P1_gap_sa_pg_fhb", "#d62728", "-", "o", "RAW P1_pg_fhb (circ r<=5)"),
        ("RAW_P1_fulltarget_fhb_r6", "#2ca02c", "-", "v", "RAW P1_fulltarget_fhb (r<=6)"),
    ]:
        ds = np.array([r[ek] for r in rows45], dtype=np.float64)
        axes[0].plot(iz, ds, color=col, ls=ls, marker=mk, ms=3.0, lw=1.3, label=lbl)
        A_f, C_f, *_ = ev1d.fit_lin(zs[m_far], ds[m_far])
        d_sub = ds[m_far] - (A_f * 0.01 + C_f)
        y_fit = A_f * (x_line - 0.01)
        axes[1].scatter(iz_far * 1e3, d_sub, color=col, marker=mk, s=16, alpha=0.65)
        axes[1].plot(x_line * 1e3, y_fit, color=col, ls=ls, lw=1.7, label=f"{lbl} (A={A_f:.1f})")
    axes[0].set_xlabel("1 / Z_APD2 (1/m)"); axes[0].set_ylabel("Estimated D_hat (px/step)")
    axes[0].set_title("A. 32344 Full Range (15.7–117.5 m, n=45)"); axes[0].legend(fontsize=7.0)
    axes[1].set_xlabel("1000 / Z_APD2 (1/km)"); axes[1].set_ylabel("D_hat - D_fit(100 m) (px/step)")
    axes[1].set_title("B. 32344 90–118 m Local Linear Fits"); axes[1].legend(fontsize=6.9, loc="upper left")

    ext_keys = [
        "EP_disk5_81v", "1D_P1_gap_sa_lsf", "1D_E_linf_lsf",
        "R2D_P1_gap_sa_pg", "R2D_P1_gap_sa_pg_fhb", "R2D_P1_fulltarget_fhb_r5",
        "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_fhb",
        "RAW_P1_fulltarget_r5", "RAW_P1_fulltarget_fhb_r5", "RAW_P1_fulltarget_fhb_r6",
    ]
    ext_maes = [summ["fullrange_32344"][k]["train_25_75m_test_90_118m"]["test_mae_m"] for k in ext_keys]
    y_e = np.arange(len(ext_keys))
    cols_e = ["#7f7f7f" if "EP_" in k else ("#9467bd" if k.startswith("1D_") else ("#ff7f0e" if k.startswith("R2D_") else ("#2ca02c" if "fulltarget" in k else "#d62728"))) for k in ext_keys]
    axes[2].barh(y_e, ext_maes, color=cols_e, alpha=0.86)
    axes[2].set_yticks(y_e); axes[2].set_yticklabels(ext_keys, fontsize=7.2)
    axes[2].set_xlabel("Same-Batch Holdout MAE (m)")
    axes[2].set_title("C. 32344 Same-Batch 25–75 m -> 90–118 m MAE")
    for y_i, v in enumerate(ext_maes):
        axes[2].text(v + 0.3, y_i, f"{v:.2f} m", va="center", fontsize=7.2)
    axes[2].set_xlim(0, max(ext_maes) * 1.24)
    fig.suptitle("32344 Full-Range D_hat(1/Z) & 90–118 m Local Slope: Same-Batch Replay (RAW vs 2D-Remap vs 1D)", fontsize=10.8)
    fig.tight_layout()
    fig.savefig(WORK_DIR / "fig2_100m_32344_fullrange_raw_vs_2d.png")
    plt.close(fig)

    # --- Fig 3: Cross-focus slopes, LODO MAE, and 32220 5x1f ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=160)
    bar_keys = [
        "aa0_81", "1D_P1_gap_sa_lsf", "1D_E_linf_lsf",
        "R2D_P1_gap_sa_ff", "R2D_P1_gap_sa_pg", "R2D_P1_gap_sa_pg_fhb", "R2D_P1_fulltarget_fhb_r5",
        "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_fhb", "RAW_P1_crosshair_r5",
        "RAW_P1_fulltarget_r5", "RAW_P1_fulltarget_all", "RAW_P1_fulltarget_fhb_r6", "RAW_P1_fulltarget_fhb_all",
    ]
    x = np.arange(len(bar_keys))
    w = 0.26
    axes[0].bar(x - w, [summ["cross_focus_summary"][k]["A_32220"] for k in bar_keys], w, label="32220", color="#1f77b4")
    axes[0].bar(x,     [summ["cross_focus_summary"][k]["A_32344"] for k in bar_keys], w, label="32344", color="#d62728")
    axes[0].bar(x + w, [summ["cross_focus_summary"][k]["A_32560"] for k in bar_keys], w, label="32560", color="#2ca02c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(bar_keys, rotation=44, ha="right", fontsize=6.8)
    axes[0].set_ylabel("100 m Local Slope A (px*m)"); axes[0].set_title("A. Cross-Focus 90–118 m Slope A"); axes[0].legend(fontsize=8)

    axes[1].bar(x - w, [summ["cross_focus_summary"][k]["mae_32220"] for k in bar_keys], w, label="32220 (n=15)", color="#1f77b4")
    axes[1].bar(x,     [summ["cross_focus_summary"][k]["mae_32344"] for k in bar_keys], w, label="32344 (n=22)", color="#d62728")
    axes[1].bar(x + w, [summ["cross_focus_summary"][k]["mae_32560"] for k in bar_keys], w, label="32560 (n=14)", color="#2ca02c")
    axes[1].set_xticks(x); axes[1].set_xticklabels(bar_keys, rotation=44, ha="right", fontsize=6.8)
    axes[1].set_ylabel("LODO MAE (m)"); axes[1].set_title("B. 90–118 m LODO MAE"); axes[1].legend(fontsize=8)

    pf322 = summ["single_frame_vs_burst"]["32220_vis(n=15)"]
    pf_keys = [
        "1D_E_linf_lsf", "1D_P1_gap_sa_lsf",
        "R2D_P1_gap_sa_ff", "R2D_P1_gap_sa_pg",
        "RAW_P1_gap_sa_pg_r5", "RAW_P1_gap_sa_pg_fhb", "RAW_P1_gap_sa_pg_r6", "RAW_P1_gap_sa_pg_all",
        "R2D_P1_fulltarget_r5", "RAW_P1_fulltarget_r5", "RAW_P1_fulltarget_r6", "RAW_P1_fulltarget_all",
        "RAW_P1_fulltarget_fhb_all", "aa0_81_archived",
    ]
    yp = np.arange(len(pf_keys))
    axes[2].barh(yp - 0.18, [pf322[k]["1f_Zstd100_m"] for k in pf_keys], 0.34, label="5x1f Z_std scaled to 100 m", color="#d62728", alpha=0.85)
    axes[2].barh(yp + 0.18, [pf322[k]["1f_lodo_mae_mean_m"] for k in pf_keys], 0.34, label="5x1f LODO MAE (full far set)", color="#1f77b4", alpha=0.80)
    axes[2].axvline(pf322["aa0_81_archived"]["1f_Zstd100_m"], color="#2ca02c", ls="--", lw=1.4, label=f"aa0_81 Z_std @100m ({pf322['aa0_81_archived']['1f_Zstd100_m']:.3f} m)")
    axes[2].set_yticks(yp); axes[2].set_yticklabels(pf_keys, fontsize=6.8)
    axes[2].set_xlabel("Depth spread / LODO MAE (m)")
    axes[2].set_title("C. 32220 5x1f Single-Frame Spread & LODO")
    axes[2].set_xlim(0, 2.75)
    axes[2].legend(fontsize=6.4, loc="upper right")

    fig.suptitle("2026-11-27 Three-Focus 100 m Replay: 65MP RAW Direct vs 2D cv2.remap vs 1D & Archived Baselines", fontsize=10.8)
    fig.tight_layout()
    fig.savefig(WORK_DIR / "fig3_100m_3focus_and_1f_noise.png")
    plt.close(fig)

    # --- Fig 4: Per-station hb_hat spatial profile & opposite-sign residual coupling + step-by-step noise waterfall ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5), dpi=160)
    d322_h = hb_diag["focus_32220"]["stations"]
    d356_h = hb_diag["focus_32560"]["stations"]
    z322 = np.array([s["z"] for s in d322_h]); h322 = np.array([s["hb_hat"] for s in d322_h]); e322 = np.array([s["e_fix_m"] for s in d322_h])
    z356 = np.array([s["z"] for s in d356_h]); h356 = np.array([s["hb_hat"] for s in d356_h]); e356 = np.array([s["e_fix_m"] for s in d356_h])
    o322 = np.argsort(z322); o356 = np.argsort(z356)
    axes[0].plot(z322[o322], h322[o322], "-o", color="#1f77b4", ms=4.5, lw=1.5, label="32220 (D > 0)")
    axes[0].plot(z356[o356], h356[o356], "-s", color="#2ca02c", ms=4.5, lw=1.5, label="32560 (D < 0)")
    axes[0].axhline(cal30["models"]["RAW_P1_gap_sa"]["h_border_fit_30m"], color="#d62728", ls="--", lw=1.3, label=f"30.60 m frozen hb ({cal30['models']['RAW_P1_gap_sa']['h_border_fit_30m']:.3f})")
    axes[0].set_xlabel("LiDAR Distance Z_APD2 (m)"); axes[0].set_ylabel("Fitted Per-Station hb_hat")
    axes[0].set_title("A. Fitted Rim Ratio hb_hat vs Corridor Distance"); axes[0].legend(fontsize=7.5)

    axes[1].scatter(h322, e322, color="#1f77b4", marker="o", s=36, label=f"32220 D>0 (r={hb_diag['focus_32220']['corr_e_fix_hb']:+.2f})")
    axes[1].scatter(h356, e356, color="#2ca02c", marker="s", s=36, label=f"32560 D<0 (r={hb_diag['focus_32560']['corr_e_fix_hb']:+.2f})")
    p322 = np.polyfit(h322, e322, 1); p356 = np.polyfit(h356, e356, 1)
    xh = np.linspace(0.05, 0.43, 40)
    axes[1].plot(xh, np.polyval(p322, xh), color="#1f77b4", ls="--", lw=1.3)
    axes[1].plot(xh, np.polyval(p356, xh), color="#2ca02c", ls="--", lw=1.3)
    axes[1].axhline(0.0, color="#444444", lw=0.8)
    axes[1].axvline(cal30["models"]["RAW_P1_gap_sa"]["h_border_fit_30m"], color="#d62728", ls=":", lw=1.2)
    axes[1].set_xlabel("Per-Station Free hb_hat"); axes[1].set_ylabel("Frozen-hb Circle LODO Error e_fix (m)")
    axes[1].set_title("B. Frozen-hb Depth Error vs Free hb_hat"); axes[1].legend(fontsize=7.5)

    wf_items = [
        ("1D B-spline\n(circ r<=5)", pf322["1D_P1_gap_sa_lsf"]["1f_Zstd100_m"], "#9467bd"),
        ("2D-remap FF\n(circ r<=5)", pf322["R2D_P1_gap_sa_ff"]["1f_Zstd100_m"], "#ff9896"),
        ("2D-remap PG\n(circ r<=5)", pf322["R2D_P1_gap_sa_pg"]["1f_Zstd100_m"], "#ff7f0e"),
        ("RAW PG\n(circ r<=5)", pf322["RAW_P1_gap_sa_pg_r5"]["1f_Zstd100_m"], "#d62728"),
        ("RAW PG\n(circ r<=6)", pf322["RAW_P1_gap_sa_pg_r6"]["1f_Zstd100_m"], "#c44e52"),
        ("RAW PG\n(circ all)", pf322["RAW_P1_gap_sa_pg_all"]["1f_Zstd100_m"], "#8c1515"),
        ("RAW full\n(r<=5)", pf322["RAW_P1_fulltarget_r5"]["1f_Zstd100_m"], "#55a868"),
        ("RAW full\n(r<=6)", pf322["RAW_P1_fulltarget_r6"]["1f_Zstd100_m"], "#2ca02c"),
        ("RAW full\n(all RAW)", pf322["RAW_P1_fulltarget_all"]["1f_Zstd100_m"], "#1b7837"),
    ]
    xw = np.arange(len(wf_items))
    bw = axes[2].bar(xw, [it[1] for it in wf_items], color=[it[2] for it in wf_items], alpha=0.88)
    axes[2].axhline(pf322["aa0_81_archived"]["1f_Zstd100_m"], color="#1f77b4", ls="--", lw=1.4, label=f"aa0_81 ({pf322['aa0_81_archived']['1f_Zstd100_m']:.3f} m)")
    axes[2].set_xticks(xw); axes[2].set_xticklabels([it[0] for it in wf_items], rotation=35, ha="right", fontsize=6.8)
    axes[2].set_ylabel("32220 1f_Zstd100 (m)"); axes[2].set_title("C. 32220 Per-Method Single-Frame Spread")
    for b, it in zip(bw, wf_items):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{it[1]:.2f}", ha="center", va="bottom", fontsize=6.8)
    axes[2].set_ylim(0, 1.52); axes[2].legend(fontsize=7.5)

    fig.suptitle("Fitted Circle-Rim Ratio hb_hat vs Distance & 32220 Per-Method Single-Frame Spread", fontsize=11)
    fig.tight_layout()
    fig.savefig(WORK_DIR / "fig4_hb_corridor_modulation_and_noise_waterfall.png")
    plt.close(fig)
    print("[finalize] Updated eval_100m_raw_vs_2d_summary.json and rendered 4 figures cleanly.")


if __name__ == "__main__":
    main()
