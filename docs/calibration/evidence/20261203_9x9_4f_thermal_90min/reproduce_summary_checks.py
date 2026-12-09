"""Standalone reproducible numerical verification for:
docs/calibration/experiments/20261203_9x9_4f_thermal_90min.md

Verifies all headline P0 numbers directly against the archived RFC-8259 JSON evidence
in the same directory (no external runs/ dependencies required).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p0 = json.loads((HERE / "p0_verified_summary.json").read_text(encoding="utf-8"))
    cb = json.loads((HERE / "p0_cb_ring_and_freq_check.json").read_text(encoding="utf-8"))
    tec = json.loads((HERE / "tec_readonly_probe.json").read_text(encoding="utf-8"))

    # 1. Hardware identity & RAW controls
    assert p0["camera_sn"] == "CFR24070002" and p0["chrome_mask"] is True
    assert p0["n_paired_slots"] == 29 and p0["n_scheduled_slots"] == 33
    rc = p0["raw_controls"]
    assert rc["far_sat4090_total_29slots"] == 0 and rc["far_max_adu_29slots"] == 3161
    assert rc["near_sat4090_total_29slots"] == 0 and rc["near_max_adu_29slots"] == 1475
    assert abs(rc["cb_flatfield_ablation_0_to_45_mpx"]["w1201"] - (-43.061)) < 0.01
    assert abs(rc["cb_flatfield_ablation_0_to_45_mpx"]["w1203"] - (-42.699)) < 0.01
    assert abs(rc["cb_flatfield_ablation_0_to_45_mpx"]["no_ff"] - (-42.362)) < 0.01
    assert abs(rc["cb_col8_minus_col1_px"]["s0"] - 0.03408) < 1e-4
    assert abs(rc["cb_col8_minus_col1_px"]["s2700"] - 0.03811) < 1e-4
    pw = rc["pairwise_white_centroid_diff_center_10k_raw_px"]["w_1203_1924_tail_minus_1201"]
    assert abs(pw["center"]["flt_dx_mean"] - (-0.0048)) < 0.0002
    assert abs(pw["center"]["flt_dy_mean"] - 0.0140) < 0.0002
    assert abs(pw["tr"]["flt_dy_mean"] - 0.0242) < 0.0002

    # 2. Spatial-frequency drift spectrum & sharp-core affine
    sf = p0["b1_117m_spatial_freq_drift_0_to_45"]
    assert abs(sf["D_esf_fixed"]["d_0_45_mpx"] - 22.42) < 0.05
    assert abs(sf["D_2d_ecc"]["d_0_45_mpx"] - 13.30) < 0.05
    assert abs(sf["D_jf49"]["d_0_45_mpx"] - 12.44) < 0.05
    assert abs(sf["D_fft_bp_45v"]["d_0_45_mpx"] - 4.06) < 0.05
    assert abs(sf["D_lsf_peak"]["s0"] - (-0.427043)) < 1e-5
    assert abs(sf["D_lsf_peak"]["s45"] - (-0.427712)) < 1e-5
    assert abs(sf["D_fft_l2_02_10"]["s0"] - (-0.355781)) < 1e-5
    assert abs(sf["D_fft_l2_02_10"]["s45"] - (-0.340737)) < 1e-5

    hf = p0["sharp_core_high_freq_affine_0_to_45"]
    assert abs(hf["two_target_span_change_pct"] - (-3.562)) < 0.01
    assert abs(hf["affine_offset_at_baseline_zero_mpx"] - (-11.199)) < 0.02
    assert abs((cb["slots"]["s2700"]["fft_grad_15_34"]["D"] - cb["slots"]["s0"]["fft_grad_15_34"]["D"]) * 1000 - (-35.79)) < 0.05
    assert abs((cb["slots"]["s2700"]["fft_l2_02_10"]["D"] - cb["slots"]["s0"]["fft_l2_02_10"]["D"]) * 1000 - (-42.65)) < 0.05

    # 3. Frozen 12/01 (54/53-shot) Day-3 errors at 117.16 m
    m54 = p0["frozen_1201_54shot_models_own_ku"]
    assert m54["D_esf_fixed"]["n_train"] == 54 and m54["D_fft_bp_45v"]["n_train"] == 53
    assert abs(m54["D_esf_fixed"]["p0_err_s0_s45_s90_m"][0] - 0.20) < 0.05
    assert abs(m54["D_esf_fixed"]["p0_err_s0_s45_s90_m"][1] - (-8.29)) < 0.05
    assert abs(m54["D_fft_bp_45v"]["p0_err_s0_s45_s90_m"][0] - (-6.34)) < 0.05
    assert abs(m54["D_fft_bp_45v"]["p0_err_s0_s45_s90_m"][1] - (-7.62)) < 0.05

    # 4. Background microimage med3 sx & read-only TEC node audit
    bg = p0["background_microimage_9x9_width_index"]
    assert abs(bg["transom_53m"]["pct_0_45"] - 3.269) < 0.01
    assert abs(bg["wall_far_117m"]["pct_0_45"] - 3.156) < 0.01
    assert tec["features"]["FLOAT_TEC_TARGET_TEMPERATURE"]["value"] == 0.0
    assert tec["features"]["INT_FAN_SPEED"]["value"] == 4680

    print("ALL 2026-12-03 P0 THERMAL 90-MIN ARCHIVE CHECKS PASSED.")


if __name__ == "__main__":
    main()
