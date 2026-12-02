"""Collect the numbers of a 13x13 degradation-operator calibration run into one summary JSON.

Reads every fit / bank-eval / validate / describe JSON and the export spec written by
calibrate_13x13_degradation_operator.py in the given run directory and writes summary.json next to them.
Aggregates are recomputed from the per-station values (not from already rounded aggregates).
Keys state measured quantities: prof_rms = rms of (measured - model) azimuth-binned edge profile relative to
the fitted target contrast.

Usage:
    python scripts/tools/summarize_13x13_degradation_operator.py runs/20261129_degradation_operator/v4
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


F_DESIGN_UM = 116.48  # MLA design focal length used by raw_domain_mle_core (g_over_f in the fit JSONs is g / this)


def rms_over(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if key in r and r[key] is not None]
    return float(np.sqrt(np.mean(np.square(v)))) if v else None


def eval_block(J: dict, name: str) -> dict | None:
    if name not in J:
        return None
    rows = J[name]["stations"]
    out = {"n_stations": len(rows)}
    for k in ("circ_prof_rms_r0_4p5", "circ_prof_rms_r0_2p5", "circ_prof_rms_r2p5_4p5", "circ_prof_rms_r4p5_6", "circ_pix_rel_rmse_r0_4p5",
              "cross_prof_rms_r0_4p5", "cross_prof_rms_circ_photometry_r0_4p5"):
        out[k] = rms_over(rows, k)
    out["circ_prof_maxabs_r0_4p5"] = float(max(r["circ_prof_maxabs_r0_4p5"] for r in rows))
    out["circ_bin_pixel_fraction_used_min_max"] = [min(r["circ_bin_pixel_fraction_used"] for r in rows), max(r["circ_bin_pixel_fraction_used"] for r in rows)] if "circ_bin_pixel_fraction_used" in rows[0] else None
    out["by_station_D_and_circ_prof_rms"] = [[r["D"], r["circ_prof_rms_r0_4p5"]] for r in rows]
    return out


def main() -> None:
    out_dir = pathlib.Path(sys.argv[1])
    S: dict = {"source_dir": out_dir.as_posix(), "fits": {}, "describe": {}, "bank_representation": {}, "frozen_operator_100m": {}, "export": None}

    gauge_file = out_dir / "gauge_reference.json"
    gauge = json.loads(gauge_file.read_text(encoding="utf-8"))["fits"] if gauge_file.exists() else {}
    for f in sorted(out_dir.glob("fit_*.json")):
        J = json.loads(f.read_text(encoding="utf-8"))
        name = f.stem[len("fit_"):]
        wc = J.get("white_check", {})
        entry = {
            "model": J.get("model"), "split": J.get("split"), "free_params": J.get("free_params"), "n_rays": J.get("n_rays"), "core_sha256": J.get("core_sha256"),
            "white_weight_in_fit": wc.get("white_weight_in_fit"), "white_max_ring_in_fit": wc.get("white_max_ring_in_fit"),
            "params": J.get("params"), "derived": J.get("derived"),
            "optimizer_log": [{k: l.get(k) for k in ("outer", "cost", "nfev", "status", "optimality", "message")} for l in J.get("log", [])],
            "train": eval_block(J, "eval_train_freeD"), "test": eval_block(J, "eval_test_freeD"), "test_mapD": eval_block(J, "eval_test_mapD"), "repeats": eval_block(J, "eval_repeats_freeD"),
            "white_model_over_meas_minus1_rms_by_ring": [wc.get("white_model_over_meas_minus1_rms_r0_3.5"), wc.get("white_model_over_meas_minus1_rms_r3.5_4.5"), wc.get("white_model_over_meas_minus1_rms_r4.5_6.05")],
            "white_meas_mean_by_ring": [wc.get("white_meas_mean_r0_3.5"), wc.get("white_meas_mean_r3.5_4.5"), wc.get("white_meas_mean_r4.5_6.05")],
            "white_model_mean_by_ring": [wc.get("white_model_mean_r0_3.5"), wc.get("white_model_mean_r3.5_4.5"), wc.get("white_model_mean_r4.5_6.05")],
            "target_profile": [[k, c] for k, c in zip(J.get("knots_px", []), J.get("target_profile_coef", []))],
            "cuda_max_memory_gb": J.get("cuda_max_memory_gb"),
        }
        rows = [r for blk in ("eval_train_freeD", "eval_test_freeD") if blk in J for r in J[blk]["stations"]]
        if rows and "gain_rel_by_ring" in rows[0]:
            g = np.array([r["gain_rel_by_ring"] for r in rows])
            entry["scene_over_white_gain_by_ring_mean"] = g.mean(0).tolist()
            entry["scene_over_white_gain_by_ring_std_over_steps"] = g.std(0).tolist()
            entry["gain_std_across_views_r0_4p5_mean"] = float(np.mean([r["gain_rel_std_r0_4p5"] for r in rows]))
            entry["offset_b_mean"] = float(np.mean([r["b"] for r in rows]))
        if "eval_test_mapD" in J and "eval_test_freeD" in J:
            dd = np.array([a["D"] - b["D"] for a, b in zip(J["eval_test_freeD"]["stations"], J["eval_test_mapD"]["stations"])])
            entry["test_freeD_minus_mapD_rms_px"] = float(np.sqrt(np.mean(dd ** 2)))
        syn = J.get("synthetic")
        if syn:
            T, P = syn["truth_params"], J["params"]
            entry["synthetic"] = {
                "texture_rms": syn.get("texture_rms"), "texture_corr_px": syn.get("texture_corr_px"), "seed": syn.get("seed"), "gen_rays": syn.get("gen_rays"),
                "truth_vs_fitted": {k: [float(T.get(k, T["blur_px"] if k == "blur_gap_px" else float("nan"))), float(P[k])] for k in J["free_params"]},
                "test_at_truth": eval_block(syn, "eval_test_at_truth"),
            }
        if name in gauge:
            gr = gauge[name]
            entry["pupil_scale"] = {"reference": gr["reference"]["p_norm_scale"], "reference_rel_se": gr["reference"]["p_norm_scale_rel_se"], "reference_n_rays": gr["reference"]["n_rays_total"],
                                    "by_ray_set": gr["p_norm_scale_by_ray_set"], "D_scale_to_reference": gr["D_scale_to_reference"], "fit_values_in_reference_scale": gr["fit_values_in_reference_scale"]}
        S["fits"][name] = entry

    old22_file = pathlib.Path("docs/calibration/evidence/20261022_13x13_mla_reanalysis/angular169_summary.json")
    old22 = json.loads(old22_file.read_text(encoding="utf-8")) if old22_file.exists() else None
    for f in sorted(out_dir.glob("describe_*.json")):
        D = json.loads(f.read_text(encoding="utf-8"))
        e = {k: D.get(k) for k in ("n_rays", "r_img_px", "p_norm_scale", "pupil_radius_in_view_steps", "views_along_axis")}
        if old22 is not None:
            # mean pupil coordinate of all light of view u, as a fraction of the nominal one (g = f geometry):
            # all_mean_p_over_u is in the describe ray set's own scale, so that scale is divided out again.
            f_over_g = F_DESIGN_UM / float(D["params"]["g_um"])
            model = [r["all_mean_p_over_u"] / D["p_norm_scale"] * f_over_g for r in D["views_along_axis"][1:6]]
            cmp = {"model_mean_p_over_nominal_u1_to_u5": model, "f_over_g": f_over_g}
            for method in ("flatcorr", "rawcorr"):
                meas = [float(np.mean(old22["fits"][method]["cross"][str(i)]["A_by_direction"]) / old22["nominal_A_px_m"]) for i in range(1, 6)]
                cmp[f"measured_20261022_{method}_slope_over_nominal_u1_to_u5"] = meas
                cmp[f"model_minus_measured_{method}"] = [m - x for m, x in zip(model, meas)]
            e["comparison_20261022_slope_over_nominal"] = cmp
        S["describe"][f.stem[len("describe_"):]] = e

    for f in sorted(out_dir.glob("bank_eval_*.json")):
        J = json.loads(f.read_text(encoding="utf-8"))
        cands = {n: c["aggregate"] for n, c in J["candidates"].items()}
        files = {n: a for n, a in cands.items() if n.startswith("bank_file")}
        entry = {k: J.get(k) for k in ("bank_file", "bank_file_sha256", "bank_views", "fit_json", "fit_trained_on", "station_ids", "n_pupil_nodes_file", "n_pupil_nodes_new", "n_rays")}
        entry["candidates"] = {n: a for n, a in cands.items() if not n.startswith("bank_file")}
        if files:
            entry["bank_file_presets"] = {"n": len(files), "per_preset": files}
            for k in ("circ_prof_rms", "cross_prof_rms", "pred_profile_diff_vs_fine_rms"):
                v = np.array([a[k] for a in files.values()])
                entry["bank_file_presets"][f"{k}_min_median_max"] = [float(v.min()), float(np.median(v)), float(v.max())]
        S["bank_representation"][f.stem[len("bank_eval_"):]] = entry

    for f in sorted(out_dir.glob("validate_*.json")):
        J = json.loads(f.read_text(encoding="utf-8"))
        if "datasets" not in J:  # station-subset recomputation written by a helper script
            S.setdefault("frozen_operator_100m_station_subsets", {})[f.stem[len("validate_"):]] = J
            continue
        for ds, d in J["datasets"].items():
            for n, sm in d.get("summary", {}).items():
                rows = d["stations"][n]
                z, dh = np.array([r["z_m"] for r in rows]), np.array([r["D_hat"] for r in rows])
                X = np.stack([1.0 / z, np.ones_like(z)], axis=1)
                beta = np.linalg.lstsq(X, dh, rcond=None)[0]
                e = dh - X @ beta
                sm["A_formal_se_px_m"] = float(np.sqrt((e @ e) / max(len(z) - 2, 1) * np.linalg.inv(X.T @ X)[0, 0]))
                sm["D_hat_min_max_px"] = [float(dh.min()), float(dh.max())]
                sm["raw_max_dn_over_stations"] = int(max(r["raw_max"] for r in rows))
                sm["s_band_px_min_max"] = [float(min(r["s_range"][0] for r in rows)), float(max(r["s_range"][1] for r in rows))]
                key = pathlib.Path(J["fit_jsons"][n]).stem[len("fit_"):] if isinstance(J.get("fit_jsons"), dict) and n in J["fit_jsons"] else None
                k = gauge.get(key, {}).get("D_scale_to_reference", {}).get("validate") if key else None
                if k is not None:
                    sm["D_scale_to_reference"] = k
                    sm["A_px_m_reference_scale"] = sm["A_px_m"] * k
                    sm["C_px_reference_scale"] = sm["C_px"] * k
                    sm["A_formal_se_px_m_reference_scale"] = sm["A_formal_se_px_m"] * k
                    sm["D_linear_rms_px_reference_scale"] = sm["D_linear_rms_px"] * k
                    sm["D_hat_min_max_px_reference_scale"] = [v * k for v in sm["D_hat_min_max_px"]]
        S["frozen_operator_100m"][f.stem[len("validate_"):]] = {
            "saturation": J.get("saturation"), "outer_field_max": J.get("outer_field_max"),
            "datasets": {ds: {k: d.get(k) for k in ("n_pool_after_exclusions", "n_stations", "z_range_m", "rin_range_px", "summary")} | {"dropped_for_saturation_ids": [x["id"] for x in d.get("dropped_for_saturation", [])],
                                                                                                                                      "station_ids": [r["id"] for r in next(iter(d["stations"].values()))] if d.get("stations") else []}
                         for ds, d in J["datasets"].items()},
        }

    for f in sorted((out_dir / "export").glob("bank_cal30m_*_spec.json")) if (out_dir / "export").exists() else []:
        E = json.loads(f.read_text(encoding="utf-8"))
        S["export"] = {k: E.get(k) for k in ("fit_json", "files", "jitter_half_range", "actual_param_range_over_presets", "n_rays", "seed", "script_sha256", "bank_module_sha256")}
        S["export"]["preset_names"] = [p["name"] for p in E["presets"]]

    (out_dir / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}: {len(S['fits'])} fits, {len(S['bank_representation'])} bank comparisons, {len(S['frozen_operator_100m'])} frozen-operator checks")


if __name__ == "__main__":
    main()
