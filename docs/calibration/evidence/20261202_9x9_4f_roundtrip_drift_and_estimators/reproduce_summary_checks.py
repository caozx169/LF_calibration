"""One-click verification of archived 2026-12-02 4F round-trip, drift, turbulence, and estimator results.

Reads strictly from local RFC-8259 JSON files in this evidence directory (no runs/ dependency)
and recomputes key headline tables including the zero-tuning 50/50 depth blend.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EVID_DIR = Path(__file__).resolve().parent


def load_strict_json(name: str) -> dict:
    path = EVID_DIR / name
    text = path.read_text(encoding="utf-8")

    def _reject_const(c: str):
        raise ValueError(f"Non-RFC8259 JSON constant {c!r} in {name}")

    return json.loads(text, parse_constant=_reject_const)


def _stats_from_err_dict(err_dict: dict[str, float]) -> dict[str, float]:
    vals = np.array(list(err_dict.values()), dtype=float)
    return {
        "n": int(vals.size),
        "rmse": float(np.sqrt(np.mean(vals ** 2))),
        "mae": float(np.mean(np.abs(vals))),
        "max": float(np.max(np.abs(vals))),
        "bias": float(np.mean(vals)),
        "pct_within_1m": float(100.0 * np.mean(np.abs(vals) <= 1.0)),
    }


def _blend_50_50(errors_all: dict, key_a: str, key_b: str, split: str) -> dict[str, float]:
    ea = errors_all[key_a][split]
    eb = errors_all[key_b][split]
    assert set(ea.keys()) == set(eb.keys()), f"Key mismatch on {split}"
    blended = {k: 0.5 * (ea[k] + eb[k]) for k in sorted(ea.keys())}
    out = _stats_from_err_dict(blended)
    va = np.array([ea[k] for k in sorted(ea.keys())], dtype=float)
    vb = np.array([eb[k] for k in sorted(eb.keys())], dtype=float)
    out["corr_ab"] = float(np.corrcoef(va, vb)[0, 1]) if va.size > 2 else float("nan")
    return out


def main() -> None:
    r1 = load_strict_json("astra_round1_audit_summary.json")
    r2 = load_strict_json("astra_round2_estimator_bakeoff.json")
    sub = load_strict_json("sub_new_estimators_summary.json")
    mla = load_strict_json("mla_microimage_73min.json")
    st = load_strict_json("all_stations_summary.json")

    print("=== 1. Round 1 Audit Checks (Astra 2026-12-02 4F Round-Trip, Drift & Bursts) ===")
    assert r1["camera_sn"] == "CFR24070002"
    print(f"Camera SN: {r1['camera_sn']} | Clean stations in summary: {len(st.get('stations', st))}")
    print("Verdicts:", r1["verdicts"])
    print("Drift summary:", json.dumps(r1["drift"], ensure_ascii=False))
    print("Retrospective / online highlights:")
    print("  retrospective:", json.dumps(r1["retrospective"], ensure_ascii=False))
    print("  matched45_old_holdout:", json.dumps(r1["matched45_old_holdout"], ensure_ascii=False))
    print("  ST18:", json.dumps(r1["ST18"], ensure_ascii=False))

    print("\n=== 2. MLA Micro-Image Width & Transfer Controls ===")
    sess = mla["sessions"]
    s0, s_end = sess[0], sess[-1]
    sx_pct = (s_end["wall_far"]["sx_sub"] / s0["wall_far"]["sx_sub"] - 1.0) * 100.0
    sy_pct = (s_end["wall_far"]["sy_sub"] / s0["wall_far"]["sy_sub"] - 1.0) * 100.0
    print(f"Wall 73-min width change ({s0['id']} -> {s_end['id']}): sx={sx_pct:.3f}%, sy={sy_pct:.3f}%")
    assert math.isclose(sx_pct, -0.630, abs_tol=0.005)
    assert math.isclose(sy_pct, -0.606, abs_tol=0.005)
    corr_ef = r2["drift"]["correlations"]["early_and_far"]
    corr_sw = r2["drift"]["correlations"].get("sweep_far", {})
    w0 = r2["drift"]["width_rows"]["d1202_early_run1"]
    w1 = r2["drift"]["width_rows"]["d1202_ST30"]
    astra_sx_pct = (w1["sx"] / w0["sx"] - 1.0) * 100.0
    astra_sy_pct = (w1["sy"] / w0["sy"] - 1.0) * 100.0
    print(
        f"Astra first-TIFF wall width change: sx={astra_sx_pct:.3f}%, sy={astra_sy_pct:.3f}% | "
        f"r_mean_all24={corr_ef['mean_vs_D']:+.3f} (partial_t={corr_ef['partial_time']:+.3f}), "
        f"shadow={r2['drift']['shadow_mean_sd'][0]:.2f}+/-{r2['drift']['shadow_mean_sd'][1]:.2f} ADU, "
        f"wall_valid_range={r2['drift']['accepted_wall_count_range']}"
    )
    assert math.isclose(astra_sx_pct, -0.630, abs_tol=0.002)
    assert math.isclose(astra_sy_pct, -0.606, abs_tol=0.002)

    print("\n=== 3. Astra 88-Station Estimator Bake-Off (Key Methods + 50/50 Blend) ===")
    methods = r2["methods"]
    errors = r2["errors"]
    key_list = [
        ("D_2d_ecc", "Baseline 2D ECC (45v)"),
        ("D_esf_cent", "Old ESF (45v)"),
        ("D_lsf_peak", "LSF Peak (45v)"),
        ("ESF_plateau_only", "Fixed-Bright-Band ESF (45v)"),
        ("joint_16", "Joint Fourier 4D (49v)"),
        ("joint_10", "Joint Fourier 4D (37v)"),
        ("joint_huber69", "Weighted Joint Fourier (69v)"),
    ]
    for mk, label in key_list:
        m = methods[mk]["metrics"]
        ms = methods[mk]["median_ms"]
        print(
            f"  {label:30s} | M1={m['M1_quad']['rmse']:.3f} | "
            f"M2(27/20)={m['M2_all_quad']['rmse']:.3f}/{m['M2_far_quad']['rmse']:.3f} | "
            f"M3={m['M3_quad']['rmse']:.3f} | "
            f"M4_raw(L/Q)={m['M4_far_lin']['rmse']:.3f}/{m['M4_far_quad']['rmse']:.3f} | "
            f"M4_dt(L/Q)={m['M4_dt_far_lin']['rmse']:.3f}/{m['M4_dt_far_quad']['rmse']:.3f} | "
            f"M5={m['M5_quad']['rmse']:.3f} | {ms:.1f} ms"
        )

    print("\n--- Zero-Tuning 50/50 Depth Blend (ESF_plateau_only + joint_16) ---")
    for sp in ["M1_quad", "M2_all_quad", "M2_far_quad", "M3_quad", "M4_far_quad", "M4_dt_far_quad", "M5_quad"]:
        b = _blend_50_50(errors, "ESF_plateau_only", "joint_16", sp)
        print(
            f"  {sp:15s}: n={b['n']:2d} RMSE={b['rmse']:.3f} m, Max={b['max']:.3f} m, "
            f"<=1m={b['pct_within_1m']:.1f}%, corr_ab={b['corr_ab']:+.3f}"
        )

    b_m2 = _blend_50_50(errors, "ESF_plateau_only", "joint_16", "M2_all_quad")
    b_dt = _blend_50_50(errors, "ESF_plateau_only", "joint_16", "M4_dt_far_quad")
    assert math.isclose(b_m2["rmse"], 0.578, abs_tol=0.002)
    assert math.isclose(b_m2["max"], 0.904, abs_tol=0.002)
    assert math.isclose(b_dt["rmse"], 0.275, abs_tol=0.002)
    assert math.isclose(b_dt["max"], 0.762, abs_tol=0.002)

    print("\n=== 4. Local Physics Benchmark (87-Station 7-Family Summary) ===")
    ests = sub["estimators"]
    for ek in [
        "D_2d_ecc_45v",
        "D_esf_cent_v2_45v",
        "D_fft_bp_global_45v",
        "D_fft_bp_global_37v",
        "D_unmix_4d_full_69v",
        "D_fft_unmix_61v",
    ]:
        e = ests[ek]
        m1_l = e["M1_1201_return_25"]["linear"]["rmse"]
        m1_q = e["M1_1201_return_25"]["quad"]["rmse"]
        m2_l = e["M2_cross_day"]["st01_anc_far19_lin"]["rmse"]
        m2_q = e["M2_cross_day"]["st01_anc_far19_quad"]["rmse"]
        m3_l = e["M3_w1_to_w2_10"]["linear"]["rmse"]
        m3_q = e["M3_w1_to_w2_10"]["quad"]["rmse"]
        m4d_l = e["M4_1202_lodo"]["det_far20_lin"]["rmse"]
        m4d_q = e["M4_1202_lodo"]["det_far20_quad"]["rmse"]
        m5_u = e["M5_combined_80"]["unified_raw_quad_all"]["rmse"]
        m5_a = e["M5_combined_80"]["day_aligned_quad_all"]["rmse"]
        q2 = e["params"]["q2_1202_det"]
        print(
            f"  {ek:24s} | M1(L/Q)={m1_l:.3f}/{m1_q:.3f} | M2_anc(L/Q)={m2_l:.3f}/{m2_q:.3f} | "
            f"M3(L/Q)={m3_l:.3f}/{m3_q:.3f} | M4_dt(L/Q)={m4d_l:.3f}/{m4d_q:.3f} | "
            f"M5(U/A)={m5_u:.3f}/{m5_a:.3f} | q2={q2:+.1f}"
        )

    assert math.isclose(ests["D_fft_bp_global_45v"]["M4_1202_lodo"]["det_far20_lin"]["rmse"], 0.315, abs_tol=0.002)
    assert math.isclose(ests["D_unmix_4d_full_69v"]["M1_1201_return_25"]["linear"]["rmse"], 1.484, abs_tol=0.002)
    assert math.isclose(ests["D_unmix_4d_full_69v"]["M5_combined_80"]["day_aligned_quad_all"]["rmse"], 1.087, abs_tol=0.002)

    print("\nALL SUMMARY CHECKS PASSED.")


if __name__ == "__main__":
    main()
