"""Reproducible 3-focus comparative analysis & 6-panel figure generator
for the 2026-11-27 4th-floor 90-118 m campaign (focus = 32220 / 32344 / 32560, zoom = 35150).

Command:
    C:\\Users\\Admin\\.conda\\envs\\soap\\python.exe -s runs/20261127_4f_100m/reproduce_3focus_analysis.py

Reads frozen per-station evaluation JSONs in runs/20261127_4f_100m/:
  - full_eval_4f_20261127.json (focus=32344, 1f/station)
  - aa_ablation_4f_20261127.json (focus=32344 aa0_81_full join)
  - focus_32220_eval.json (focus=32220, 5f burst mean & per_frame_D81)
  - focus_32560_eval.json (focus=32560, 5f burst mean & per_frame_D81/_hp)
  - sat_and_meta_audit_32220_32560.json (raw TIF p0.1 / ROI ==4095 counts / meta)
Writes:
  - three_focus_summary_20261127.json (observable-only output keys)
  - three_focus_100m_analysis.png (revised post gpt-6.2-sol xhigh review)
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, t as t_dist

RUN = pathlib.Path(__file__).resolve().parent
D344_FULL = json.loads((RUN / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
D344_AA = json.loads((RUN / "aa_ablation_4f_20261127.json").read_text(encoding="utf-8"))
D322 = json.loads((RUN / "focus_32220_eval.json").read_text(encoding="utf-8"))
D356 = json.loads((RUN / "focus_32560_eval.json").read_text(encoding="utf-8"))

# Visual exclusions verified against sheet_focus_32220.jpg and sheet_focus_32560.jpg
EXCL_32220 = {
    "pos_001": "pedestrian_rgb_and_lidar_drop(pf=[60,60,0],fg=219)",
    "pos_002": "person_right_desk_and_lid_occ(42)",
    "pos_004": "visual_person_next_to_target_and_lf_burst_motion(bdiff=0.233)",
    "pos_007": "person_next_to_target_and_lid_occ(45)",
    "pos_008": "pedestrian_lf_fg_29.97m",
    "pos_012": "pedestrian_corridor_27.58m",
    "pos_013": "pedestrian_lf_fg_29.97m",
    "pos_016": "visual_pedestrian_corridor_center_rgb(clean_backup_pos_017)",
    "pos_023": "pedestrian_lf_fg_no_lid",
}
EXCL_32560 = {
    "pos_011": "pedestrian_lf_fg_and_lidar_drop(pf=[63,36,25],bdiff=0.793)",
    "pos_016": "pedestrian_next_to_target_lf_motion(bdiff=0.586,pf=[58,47,55])",
}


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
    """Strict Leave-One-Distance-Out CV: drop all stations with |Z - Z_i| <= 0.05 m."""
    out = []
    for i in range(len(z)):
        tr = np.abs(z - z[i]) > 0.05
        Ai, Ci, *_ = fit_lin(z[tr], d[tr])
        out.append(float(Ai / (d[i] - Ci) - z[i]))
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

    # Distance-group equal-weighted LODO & merged-distance OLS
    groups = cluster_distance_groups(z, tol=0.05)
    gz = np.array([float(np.mean(z[g])) for g in groups])
    gd = np.array([float(np.mean(d[g])) for g in groups])
    Ag, Cg, se_Ag, _, _ = fit_lin(gz, gd)
    grp_lodo_mae = float(np.mean([float(np.mean(np.abs(lodo_e[g]))) for g in groups]))

    m95 = (z >= 95.0) & (z <= 105.0)
    e95 = lodo_e[m95]

    # Alternating unique-distance group split (sorted near->far): odd->even AND even->odd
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
        "in_mae_m": round(float(np.mean(np.abs(e_in))), 3),
        "lodo_mae_m": round(float(np.mean(np.abs(lodo_e))), 3),
        "lodo_group_weighted_mae_m": round(grp_lodo_mae, 3),
        "lodo_rmse_m": round(float(np.sqrt(np.mean(lodo_e ** 2))), 3),
        "lodo_max_m": round(float(np.max(np.abs(lodo_e))), 3),
        "lodo_le1m": f"{int(np.sum(np.abs(lodo_e) <= 1.0))}/{len(z)}",
        "lodo_95_105_n": int(m95.sum()),
        "lodo_95_105_mae_m": round(float(np.mean(np.abs(e95))), 3) if m95.sum() else None,
        "lodo_95_105_max_m": round(float(np.max(np.abs(e95))), 3) if m95.sum() else None,
        "lodo_95_105_le1m": f"{int(np.sum(np.abs(e95) <= 1.0))}/{int(m95.sum())}" if m95.sum() else None,
        "alt_split_odd_to_even_n": f"{len(odd_idx)}/{len(even_idx)}",
        "alt_split_odd_to_even_mae_m": round(float(np.mean(np.abs(e_oe))), 3),
        "alt_split_even_to_odd_n": f"{len(even_idx)}/{len(odd_idx)}",
        "alt_split_even_to_odd_mae_m": round(float(np.mean(np.abs(e_eo))), 3),
        "alt_split_odd_stations": [pos_ids[i] for i in odd_idx],
        "alt_split_even_stations": [pos_ids[i] for i in even_idx],
        "all_rho": round(float(spearmanr(z, zp_in).statistic), 4) if len(z) >= 3 else None,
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
        "u_range": [round(float(u.min()), 2), round(float(u.max()), 2)],
        "v_range": [round(float(v.min()), 2), round(float(v.max()), 2)],
        "corr_u_invz": round(float(np.corrcoef(u, iz)[0, 1]), 4),
        "corr_v_invz": round(float(np.corrcoef(v, iz)[0, 1]), 4),
        "du_dinvz": round(float(np.polyfit(iz, u, 1)[0]), 1),
        "dv_dinvz": round(float(np.polyfit(iz, v, 1)[0]), 1),
        "corr_resD_u": round(float(np.corrcoef(res0, u)[0, 1]), 4),
        "A_plain": round(A0, 3),
        "A_ctrl_u": round(float(cu[0]), 3),
        "k_u_fit": round(float(cu[1]), 6),
        "A_ctrl_v_collinear": round(float(cv[0]), 3),
        "rms_plain": round(rms0, 5),
        "rms_ctrl_u": round(float(np.sqrt(np.mean((d - Mu @ cu) ** 2))), 5),
    }


def welch(a1, s1, df1, a2, s2, df2):
    se = math.hypot(s1, s2)
    tv = (a1 - a2) / se
    df = (s1**2 + s2**2)**2 / ((s1**4 / df1) + (s2**4 / df2))
    pv = 2 * float(t_dist.sf(abs(tv), df))
    return {"dA": round(a1 - a2, 3), "se_nominal": round(se, 3), "t_nominal": round(tv, 2), "df": round(df, 1), "p_nominal": float(f"{pv:.3e}")}


def extract_lsf_ring_table(xt: dict) -> list[dict]:
    """Re-key frozen source LSF fields to observable-only names and compute valid counts per ring."""
    opp_mat = xt.get("opp_side_tail_13x13")
    rows = []
    for r in xt["ring_summary"]:
        rb = r["ring_r"]
        n_valid_opp = None
        if opp_mat is not None:
            idxs = [(iv, iu) for iv, dv in enumerate(range(-6, 7)) for iu, du in enumerate(range(-6, 7)) if int(round(math.hypot(du, dv))) == rb]
            n_valid_opp = sum(1 for iv, iu in idxs if opp_mat[iv][iu] is not None)
        rows.append({
            "ring_r": rb,
            "n_views": r["n_views"],
            "n_valid_opposite_area": n_valid_opp,
            "D_peak_med": r["D_peak_med"],
            "D_cent_med": r["D_cent_med"],
            "cent_over_peak_med_ratio": r["cent_over_peak_ratio"],
            "fwhm_main_px_med": r["fwhm_main_px_med"],
            "opposite_of_peak_area_frac_med": r["opp_side_tail_med"],
            "broad_weight_2g_med": r["broad_weight_2g_med"],
        })
    return rows


def main():
    r344_map = {r["pos"]: r for r in D344_FULL["records"]}
    aa_map = {r["pos"]: r for r in D344_AA}

    # Primary 32344 >= 89.5 m (n=22 passing manual screen & edge_sat<=1%)
    c344_cln = []
    for r in D344_FULL["records"]:
        if r["is_clean"] and r["lidar"]["z_apd2_med_m"] >= 89.5:
            ar = aa_map[r["pos"]]
            c344_cln.append({
                "pos": r["pos"], "leg": r["leg"], "z": r["lidar"]["z_apd2_med_m"],
                "u": r["lf2d"]["cx"], "v": r["lf2d"]["cy"], "prod": r["scale_prod"],
                "edge_sat": r["sat"]["edge_sat_pct"], "disc_sat": r["sat"]["disc_sat_pct"],
                "aa0_81": ar["aa0_81_full"], "aa080_81": r["est"]["EP_disk5_81v"],
                "aa080_81_hp": r["est"]["EP_disk5_81v_hp"], "aa0_49": ar["aa0_49_full"],
                "IndepCtr_mean": r["est"]["IndepCtr_mean"],
            })

    c344_27 = []
    for ar in D344_AA:
        if ar["z"] >= 89.5:
            r = r344_map[ar["pos"]]
            c344_27.append({
                "pos": ar["pos"], "leg": ar["leg"], "z": ar["z"],
                "u": ar["u"], "v": ar["v"], "prod": r["scale_prod"],
                "aa0_81": ar["aa0_81_full"], "aa080_81": r["est"]["EP_disk5_81v"],
                "aa080_81_hp": r["est"]["EP_disk5_81v_hp"], "aa0_49": ar["aa0_49_full"],
                "IndepCtr_mean": r["est"]["IndepCtr_mean"],
            })

    c322_vis = [r for r in D322["records"] if r["pos"] not in EXCL_32220 and r["est"].get("aa0_81") is not None]
    c322_auto = [r for r in D322["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    c322_no003 = [r for r in c322_vis if r["pos"] != "pos_003"]
    c322_no019 = [r for r in c322_vis if r["pos"] != "pos_019"]

    c356_vis = [r for r in D356["records"] if r["pos"] not in EXCL_32560 and r["est"].get("aa0_81") is not None]
    c356_auto = [r for r in D356["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    c356_no14 = [r for r in c356_vis if r["pos"] != "pos_014"]
    c356_no14_15 = [r for r in c356_vis if r["pos"] not in ("pos_014", "pos_015")]

    def _pack_burst(recs):
        return (
            np.array([r["z_apd2"] for r in recs]),
            {k: np.array([r["est"][k] for r in recs]) for k in ("aa0_81", "aa080_81_hp", "aa0_49", "IndepCtr_mean")},
            np.array([r["lf2d"]["cx"] for r in recs]),
            np.array([r["lf2d"]["cy"] for r in recs]),
            [r["pos"] for r in recs],
        )

    def _pack_344(recs):
        return (
            np.array([r["z"] for r in recs]),
            {k: np.array([r[k] for r in recs]) for k in ("aa0_81", "aa080_81_hp", "aa0_49", "IndepCtr_mean")},
            np.array([r["u"] for r in recs]),
            np.array([r["v"] for r in recs]),
            [r["pos"] for r in recs],
        )

    datasets = [
        ("32220_vis(n=15)", *_pack_burst(c322_vis)),
        ("32220_auto(n=17)", *_pack_burst(c322_auto)),
        ("32220_no003(n=14)", *_pack_burst(c322_no003)),
        ("32220_no019(n=14)", *_pack_burst(c322_no019)),
        ("32344_clean(n=22)", *_pack_344(c344_cln)),
        ("32344_edge0(n=19)", *_pack_344([r for r in c344_cln if r["edge_sat"] == 0])),
        ("32344_both0(n=11)", *_pack_344([r for r in c344_cln if r["edge_sat"] == 0 and r["disc_sat"] == 0])),
        ("32344_incl_sat(n=27)", *_pack_344(c344_27)),
        ("32560_vis(n=14)", *_pack_burst(c356_vis)),
        ("32560_auto(n=13)", *_pack_burst(c356_auto)),
        ("32560_no14(n=13)", *_pack_burst(c356_no14)),
        ("32560_no14_15(n=12)", *_pack_burst(c356_no14_15)),
    ]

    xt322 = D322["crosstalk_100m"]
    xt344 = next(x for x in D344_FULL["crosstalk_13x13"] if x["station"].startswith("pos_066"))
    xt356 = D356["crosstalk_100m"]

    summary = {
        "schema_note": "Observable-only output keys; frozen input JSON fields crosstalk_100m/opp_side_tail_med mapped to edge_lsf_near_100m/opposite_of_peak_area_frac_med.",
        "scale_prod": {
            "32220": round(float(np.mean([r["scale_prod"] for r in c322_vis])), 2),
            "32344_clean22": round(float(np.mean([r["prod"] for r in c344_cln])), 2),
            "32560": round(float(np.mean([r["scale_prod"] for r in c356_vis])), 2),
        },
        "models": {},
        "uv_confound": {},
        "single_frame_vs_burst": {},
        "repeatability": {},
        "welch_nominal_tests": {},
        "edge_lsf_near_100m": {
            "32220_pos_018": {"station": xt322["station"], "z_apd2_m": xt322["z_apd2_m"], "ring_summary": extract_lsf_ring_table(xt322)},
            "32344_pos_066": {"station": xt344["station"], "z_apd2_m": xt344["z_apd2_m"], "ring_summary": extract_lsf_ring_table(xt344)},
            "32560_pos_006": {"station": xt356["station"], "z_apd2_m": xt356["z_apd2_m"], "ring_summary": extract_lsf_ring_table(xt356)},
        },
    }

    for dname, zs, dmap, us, vs, pids in datasets:
        summary["models"][dname] = {}
        for ek in ("aa0_81", "aa080_81_hp", "aa0_49", "IndepCtr_mean"):
            summary["models"][dname][ek] = eval_lodo_and_split(zs, dmap[ek], pids)
        if dname in ("32220_vis(n=15)", "32344_clean(n=22)", "32344_incl_sat(n=27)", "32560_vis(n=14)"):
            summary["uv_confound"][dname] = {
                "aa0_81": check_uv_confound(zs, dmap["aa0_81"], us, vs),
                "aa080_81_hp": check_uv_confound(zs, dmap["aa080_81_hp"], us, vs),
            }

    for nm, recs in [("32220_vis(n=15)", c322_vis), ("32560_vis(n=14)", c356_vis), ("32560_no14(n=13)", c356_no14)]:
        zz = np.array([r["z_apd2"] for r in recs])
        a1s, r1s, l1s, le1s = [], [], [], []
        for k in range(5):
            dk = np.array([r["per_frame_D81"][k] for r in recs])
            Ak, _, _, rmsk, _ = fit_lin(zz, dk)
            ek = lodo_vec(zz, dk)
            a1s.append(Ak); r1s.append(rmsk); l1s.append(float(np.mean(np.abs(ek)))); le1s.append(float(np.mean(np.abs(ek) <= 1.0)))
        summary["single_frame_vs_burst"][nm] = {
            "1f_A_mean": round(float(np.mean(a1s)), 3),
            "1f_rmsD_mean": round(float(np.mean(r1s)), 5),
            "1f_lodo_mae_mean_m": round(float(np.mean(l1s)), 3),
            "1f_lodo_mae_minmax_m": [round(min(l1s), 3), round(max(l1s), 3)],
            "1f_le1m_pct": round(100.0 * float(np.mean(le1s)), 1),
            "5f_lodo_mae_m": summary["models"][nm]["aa0_81"]["lodo_mae_m"],
        }

    m322 = summary["models"]["32220_vis(n=15)"]
    m344 = summary["models"]["32344_clean(n=22)"]
    m356 = summary["models"]["32560_vis(n=14)"]
    A322, A322_hp = m322["aa0_81"]["A"], m322["aa080_81_hp"]["A"]
    A344, A344_hp = m344["aa0_81"]["A"], m344["aa080_81_hp"]["A"]
    A356, A356_hp = m356["aa0_81"]["A"], m356["aa080_81_hp"]["A"]

    dstd_322_1f = math.sqrt(sum(4 * r["per_frame_D81_std"]**2 for r in c322_vis) / (4 * len(c322_vis)))
    rm322 = {r["pos"]: r for r in c322_vis}
    pairs322 = [("pos_005", "pos_006"), ("pos_010", "pos_011"), ("pos_022", "pos_024")]
    dstd_322_5f_0 = math.sqrt(sum(np.var([rm322[a]["est"]["aa0_81"], rm322[b]["est"]["aa0_81"]], ddof=1) for a, b in pairs322) / len(pairs322))
    dstd_322_5f_hp = math.sqrt(sum(np.var([rm322[a]["est"]["aa080_81_hp"], rm322[b]["est"]["aa080_81_hp"]], ddof=1) for a, b in pairs322) / len(pairs322))

    rm344 = {r["pos"]: r for r in c344_cln}
    grps344 = [["pos_074", "pos_075"], ["pos_064", "pos_065"], ["pos_057", "pos_059", "pos_060"], ["pos_053", "pos_054"]]
    dof344 = sum(len(g) - 1 for g in grps344)
    dstd_344_0 = math.sqrt(sum((len(g) - 1) * np.var([rm344[p]["aa0_81"] for p in g], ddof=1) for g in grps344) / dof344)
    dstd_344_hp = math.sqrt(sum((len(g) - 1) * np.var([rm344[p]["aa080_81_hp"] for p in g], ddof=1) for g in grps344) / dof344)

    dstd_356_1f = math.sqrt(sum(4 * r["per_frame_D81_std"]**2 for r in c356_vis) / (4 * len(c356_vis)))
    dstd_356_1f_hp = math.sqrt(sum(4 * r["per_frame_D81_hp_std"]**2 for r in c356_vis) / (4 * len(c356_vis)))
    rm356 = {r["pos"]: r for r in c356_vis}
    pairs356 = [("pos_006", "pos_007"), ("pos_012", "pos_013")]
    dstd_356_5f_0 = math.sqrt(sum(np.var([rm356[a]["est"]["aa0_81"], rm356[b]["est"]["aa0_81"]], ddof=1) for a, b in pairs356) / len(pairs356))
    dstd_356_5f_hp = math.sqrt(sum(np.var([rm356[a]["est"]["aa080_81_hp"], rm356[b]["est"]["aa080_81_hp"]], ddof=1) for a, b in pairs356) / len(pairs356))

    summary["repeatability"] = {
        "32220_1f_dof": 4 * len(c322_vis), "32220_1f_Dstd_aa0": round(dstd_322_1f, 6), "32220_1f_Zstd100_aa0": round(dstd_322_1f * 10000 / A322, 3),
        "32220_5f_dof": len(pairs322), "32220_5f_Dstd_aa0": round(dstd_322_5f_0, 6), "32220_5f_Zstd100_aa0": round(dstd_322_5f_0 * 10000 / A322, 3),
        "32220_5f_Dstd_hp": round(dstd_322_5f_hp, 6), "32220_5f_Zstd100_hp": round(dstd_322_5f_hp * 10000 / A322_hp, 3),
        "32344_clean_1f_dof": dof344, "32344_clean_1f_Dstd_aa0": round(dstd_344_0, 6), "32344_clean_1f_Zstd100_aa0": round(dstd_344_0 * 10000 / A344, 3),
        "32344_clean_1f_Dstd_hp": round(dstd_344_hp, 6), "32344_clean_1f_Zstd100_hp": round(dstd_344_hp * 10000 / A344_hp, 3),
        "32560_1f_dof": 4 * len(c356_vis), "32560_1f_Dstd_aa0": round(dstd_356_1f, 6), "32560_1f_Zstd100_aa0": round(dstd_356_1f * 10000 / A356, 3),
        "32560_1f_Dstd_hp": round(dstd_356_1f_hp, 6), "32560_1f_Zstd100_hp": round(dstd_356_1f_hp * 10000 / A356_hp, 3),
        "32560_5f_dof": len(pairs356), "32560_5f_Dstd_aa0": round(dstd_356_5f_0, 6), "32560_5f_Zstd100_aa0": round(dstd_356_5f_0 * 10000 / A356, 3),
        "32560_5f_Dstd_hp": round(dstd_356_5f_hp, 6), "32560_5f_Zstd100_hp": round(dstd_356_5f_hp * 10000 / A356_hp, 3),
    }

    summary["welch_nominal_tests"] = {
        "32220_vs_32344_clean_aa0_81": welch(m322["aa0_81"]["A"], m322["aa0_81"]["se_A_ols_nominal"], 13, m344["aa0_81"]["A"], m344["aa0_81"]["se_A_ols_nominal"], 20),
        "32560_vs_32344_clean_aa0_81": welch(m356["aa0_81"]["A"], m356["aa0_81"]["se_A_ols_nominal"], 12, m344["aa0_81"]["A"], m344["aa0_81"]["se_A_ols_nominal"], 20),
        "32220_vs_32560_aa0_81": welch(m322["aa0_81"]["A"], m322["aa0_81"]["se_A_ols_nominal"], 13, m356["aa0_81"]["A"], m356["aa0_81"]["se_A_ols_nominal"], 12),
        "32220_vs_32560_IndepCtr": welch(m322["IndepCtr_mean"]["A"], m322["IndepCtr_mean"]["se_A_ols_nominal"], 13, m356["IndepCtr_mean"]["A"], m356["IndepCtr_mean"]["se_A_ols_nominal"], 12),
        "32220_vs_32560_no14_aa0_81": welch(m322["aa0_81"]["A"], m322["aa0_81"]["se_A_ols_nominal"], 13, summary["models"]["32560_no14(n=13)"]["aa0_81"]["A"], summary["models"]["32560_no14(n=13)"]["aa0_81"]["se_A_ols_nominal"], 11),
    }

    (RUN / "three_focus_summary_20261127.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # REVISED 6-PANEL FIGURE (addressing every gpt-6.2-sol xhigh critique)
    # =========================================================================
    plt.rcParams.update({"font.size": 8.8, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.0), dpi=160)

    # Row 1 (A1-A3): Shared y-axis [0, 0.94], exact station ID & frame aggregation, window note
    for idx_p, (xt, ttl) in enumerate([
        (xt322, f"A1. Focus=32220 (pos_018, 5f mean)\nZ={xt322['z_apd2_m']:.2f} m, dv=0 (5 views), A={A322:.1f} px*m"),
        (xt344, f"A2. Focus=32344 (pos_066, 1f)\nZ={xt344['z_apd2_m']:.2f} m, dv=0 (5 views), A={A344:.1f} px*m"),
        (xt356, f"A3. Focus=32560 (pos_006, 5f mean)\nZ={xt356['z_apd2_m']:.2f} m, dv=0 (5 views), A={A356:.1f} px*m"),
    ]):
        ax = axes[0, idx_p]
        s = np.array(xt["s_grid_px"])
        for key, col in [("dv0_du+0", "#1f77b4"), ("dv0_du-2", "#ff7f0e"), ("dv0_du-4", "#2ca02c"), ("dv0_du-5", "#d62728"), ("dv0_du-6", "#9467bd")]:
            if key in xt["sample_lsfs_dv0"]:
                ax.plot(s, xt["sample_lsfs_dv0"][key], lw=1.55, color=col, label=key.replace("dv0_", ""))
        ax.axvline(0.0, color="k", ls=":", lw=1.0)
        ax.set_xlim(-5.5, 5.5)
        ax.set_ylim(0.0, 0.94)
        ax.set_xlabel("Oriented Edge Coord s (px) [shown +/-5.5, norm +/-9 px]")
        ax.set_ylabel("Normalized Circular-Edge Derivative LSF(s)")
        ax.set_title(ttl)
        ax.legend(fontsize=7.6, loc="upper right" if idx_p != 2 else "upper left")

    # Row 2 Left (B1): Centered D(Z) - D(100 m) vs 1/Z with exact Z spans in legend
    ax = axes[1, 0]
    z322 = np.array([r["z_apd2"] for r in c322_vis])
    d322_0 = np.array([r["est"]["aa0_81"] for r in c322_vis])
    d322_hp = np.array([r["est"]["aa080_81_hp"] for r in c322_vis])
    z344 = np.array([r["z"] for r in c344_cln])
    d344_0 = np.array([r["aa0_81"] for r in c344_cln])
    z356 = np.array([r["z_apd2"] for r in c356_vis])
    d356_0 = np.array([r["est"]["aa0_81"] for r in c356_vis])
    iz_ref = 0.010

    for lbl, zz, dd, col, mk in [
        (f"F=32220 aa0_81 (n=15, 91.6-117.6m, A={A322:.1f})", z322, d322_0, "#1b7837", "^"),
        (f"F=32220 aa080_hp (n=15, 91.6-117.6m, A={A322_hp:.1f})", z322, d322_hp, "#4daf4a", "o"),
        (f"F=32560 aa0_81 (n=14, 91.6-117.8m, A={A356:.1f})", z356, d356_0, "#d62728", "s"),
        (f"F=32344 aa0_81 (n=22, 89.6-117.5m, A={A344:.1f})", z344, d344_0, "#1f77b4", "D"),
    ]:
        A_i, C_i, *_ = fit_lin(zz, dd)
        d100 = A_i * iz_ref + C_i
        ax.scatter(1/zz, dd - d100, s=26, c=col, marker=mk, alpha=0.85, label=lbl)
        ig = np.linspace(1/119.0, 1/89.0, 50)
        ax.plot(ig, A_i * (ig - iz_ref), "-", color=col, lw=1.35, alpha=0.85)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.axvline(0.010, color="k", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("Inverse Depth 1 / Z_APD2 (1/m)")
    ax.set_ylabel("Centered Disparity D(Z) - D(100 m) (px/step)")
    ax.set_title("B1. Local Slope A = dD / d(1/Z) (Primary Samples)")
    ax.legend(fontsize=6.9, loc="upper left")
    axt = ax.twiny(); axt.set_xlim(ax.get_xlim()); zt = [115, 105, 100, 95, 90]
    axt.set_xticks([1/z for z in zt]); axt.set_xticklabels([f"{z}m" for z in zt]); axt.grid(False)

    # Row 2 Center (B2): LODO-CV Error (Z_pred - Z_APD2), scatter per station + group-mean guides, ample y headroom
    ax = axes[1, 1]
    ax.axvspan(95.0, 105.0, color="#e8f5e9", alpha=0.85, label="95-105 m Eval Band")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhline(1.0, color="#666666", ls="--", lw=1.0, label="+/- 1.0 m Ref")
    ax.axhline(-1.0, color="#666666", ls="--", lw=1.0)

    def _plot_lodo_grouped(ax_i, zz, ee, col, mk, ls, lbl, alpha=0.85, lw=1.25):
        ax_i.scatter(zz, ee, s=26, c=col, marker=mk, alpha=alpha, zorder=4)
        grps = cluster_distance_groups(zz, tol=0.05)
        gz = np.array([np.mean(zz[g]) for g in grps])
        ge = np.array([np.mean(ee[g]) for g in grps])
        ax_i.plot(gz, ge, ls=ls, color=col, lw=lw, alpha=alpha, marker=mk, ms=4.0, label=lbl, zorder=3)

    e344 = lodo_vec(z344, d344_0)
    e356 = lodo_vec(z356, d356_0)
    e322_0 = lodo_vec(z322, d322_0)
    e322_hp = lodo_vec(z322, d322_hp)

    _plot_lodo_grouped(ax, z344, e344, "#1f77b4", "D", ":", f"F=32344 1f aa0_81 (n=22, MAE={np.mean(np.abs(e344)):.2f}m)", alpha=0.75, lw=1.0)
    _plot_lodo_grouped(ax, z356, e356, "#d62728", "s", "--", f"F=32560 5f aa0_81 (n=14, MAE={np.mean(np.abs(e356)):.2f}m)", alpha=0.85, lw=1.15)
    _plot_lodo_grouped(ax, z322, e322_0, "#1b7837", "^", "-", f"F=32220 5f aa0_81 (n=15, MAE={np.mean(np.abs(e322_0)):.2f}m)", alpha=0.85, lw=1.25)
    _plot_lodo_grouped(ax, z322, e322_hp, "#4daf4a", "o", "-", f"F=32220 5f aa080_hp (n=15, MAE={np.mean(np.abs(e322_hp)):.2f}m)", alpha=0.92, lw=1.55)
    ax.set_xlabel("LiDAR APD2 Depth Z (m) [markers=stations, lines=group means]")
    ax.set_ylabel("Strict LODO-CV Error Z_pred - Z_APD2 (m)")
    ax.set_title("B2. Strict LODO-CV Error (Primary Samples, 89.6-117.8 m)")
    ax.set_ylim(-5.8, 8.6)
    ax.legend(fontsize=6.8, loc="upper left")

    # Row 2 Right (B3): Split dual y-axes (Left: opposite_of_peak_area_frac; Right: D_cent_med / D_peak_med)
    ax = axes[1, 2]
    ax_r = ax.twinx()
    ax_r.grid(False)
    lines_all, labels_all = [], []
    for k_lsf, lbl, col in [
        ("32220_pos_018", "F=32220 (+0.37)", "#2ca02c"),
        ("32344_pos_066", "F=32344 (+0.10)", "#1f77b4"),
        ("32560_pos_006", "F=32560 (-0.40)", "#d62728"),
    ]:
        rs = [x for x in summary["edge_lsf_near_100m"][k_lsf]["ring_summary"] if x["ring_r"] >= 1]
        rb = [x["ring_r"] for x in rs]
        ot = [x["opposite_of_peak_area_frac_med"] if x["opposite_of_peak_area_frac_med"] is not None else np.nan for x in rs]
        cp = [x["cent_over_peak_med_ratio"] if x["cent_over_peak_med_ratio"] is not None else np.nan for x in rs]
        l1, = ax.plot(rb, ot, "o-", color=col, lw=1.7, label=f"{lbl} opp_area (L)")
        l2, = ax_r.plot(rb, cp, "x--", color=col, lw=1.2, alpha=0.85, label=f"{lbl} Dc/Dp med-ratio (R)")
        lines_all.extend([l1, l2]); labels_all.extend([l1.get_label(), l2.get_label()])

    # Annotate valid denominator for F=32344 r=1 right on the true plotted point (1, 1.59) and (1, 0.298)
    r1_344 = next(x for x in summary["edge_lsf_near_100m"]["32344_pos_066"]["ring_summary"] if x["ring_r"] == 1)
    ax_r.annotate(f"F=32344 r=1\nDc/Dp={r1_344['cent_over_peak_med_ratio']:.2f}\n(opp valid {r1_344['n_valid_opposite_area']}/{r1_344['n_views']})",
                  xy=(1.0, r1_344["cent_over_peak_med_ratio"]), xytext=(1.55, 1.43),
                  fontsize=7.0, color="#1f77b4", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))

    ax.set_xlabel("Angular Ring r = round(hypot(du, dv)) [137/169 views, r<=6]")
    ax.set_ylabel("Opposite-of-Peak Area Fraction (solid, L)")
    ax_r.set_ylabel("Median Ratio D_cent_med / D_peak_med (dashed, R)")
    ax.set_title("B3. Opposite-of-Peak Area & Median Ratio (~100 m)")
    ax.set_ylim(0.0, 0.56)
    ax_r.set_ylim(0.0, 1.75)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.legend(lines_all, labels_all, fontsize=6.5, ncol=1, loc="upper right", framealpha=0.9)

    fig.suptitle("Three Labeled Focus Steps (90-118 m): Selected Circular-Edge LSF Profiles, Local Slopes & Same-Run LODO-CV Errors", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = RUN / "three_focus_100m_analysis.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[OK] Saved {out_png} and three_focus_summary_20261127.json")
    print("32344 r=1 valid opp_area:", r1_344["n_valid_opposite_area"], "/", r1_344["n_views"])
    print("32220 odd/even stations:", summary["models"]["32220_vis(n=15)"]["aa0_81"]["alt_split_odd_stations"], "|", summary["models"]["32220_vis(n=15)"]["aa0_81"]["alt_split_even_stations"])
    print("32560 odd/even stations:", summary["models"]["32560_vis(n=14)"]["aa0_81"]["alt_split_odd_stations"], "|", summary["models"]["32560_vis(n=14)"]["aa0_81"]["alt_split_even_stations"])
    print("32344 odd/even stations:", summary["models"]["32344_clean(n=22)"]["aa0_81"]["alt_split_odd_stations"], "|", summary["models"]["32344_clean(n=22)"]["aa0_81"]["alt_split_even_stations"])


if __name__ == "__main__":
    main()
