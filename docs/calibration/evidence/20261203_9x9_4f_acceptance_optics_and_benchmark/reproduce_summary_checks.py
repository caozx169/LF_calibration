"""Standalone reproducible numerical verification for:
docs/calibration/experiments/20261203_9x9_4f_acceptance_optics_and_benchmark.md

Verifies all headline metrics directly against the archived RFC-8259 JSON evidence
in this directory. If local lossless 81-view tensors exist under runs/, also runs
a direct spot-replay check of production scripts/tools/b1_9x9_core.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def main() -> None:
    deep = json.loads((HERE / "accept_deep_analysis_summary.json").read_text(encoding="utf-8"))
    mech = json.loads((HERE / "optical_mechanisms_summary.json").read_text(encoding="utf-8"))
    fup = json.loads((HERE / "followup_physics_summary.json").read_text(encoding="utf-8"))
    horiz = json.loads((HERE / "horiz_fov_5pt_all_estimators.json").read_text(encoding="utf-8"))

    # 1. 7-hour segmented state curve
    sc = mech["state_curve_7hr"]
    assert abs(sc["tr53_r"] - 0.9903) < 0.001
    assert abs(sc["tr53_resid_rms_mpx"] - 0.606) < 0.01

    # 2. Within-shot fluctuation scaling & wave comparison
    vpl = deep["var_power_law"]["accept_calib_25to117m"]
    assert abs(vpl["D_jf49"]["gamma"] - 0.917) < 0.005
    assert abs(vpl["D_2d_ecc"]["gamma"] - 0.892) < 0.005
    assert abs(vpl["D_esf_fixed"]["gamma"] - 0.812) < 0.005
    tbw = mech["turbulence_by_wave"]
    ratio_w1_w4 = tbw["W1_2127_calib_far"]["jf49_var_med_mpx2"] / tbw["W4_2357_0016_T23"]["jf49_var_med_mpx2"]
    assert abs(ratio_w1_w4 - 10.05) < 0.1

    # 3. 48-view pupil forward decomposition
    p4 = fup["part4_pupil_model"]
    assert abs(p4["var_decomp"]["all_48v"]["var_explained_by_both_pct"] - 98.14) < 0.1
    assert abs(p4["parity"]["b_even_energy_pct"] - 72.52) < 0.1
    assert abs(p4["parity"]["c_odd_baseline_energy_pct"] - 99.07) < 0.1
    assert abs(p4["ring_eff"]["16"]["u_eff_ratio_mean"] - 0.5713) < 0.002

    # 4. Offline cross-day holdout (12/01 -> 12/03), white ablation, horizontal k_u & cx=554 group
    d3 = deep["prospective_day3"]["frozen_1201_to_1203"]["own_ku"]
    assert abs(d3["D_fft_bp_45v"]["cal14_25to117"]["anch1_lin"]["rmse_m"] - 0.556) < 0.01
    assert abs(d3["D_fft_bp_45v"]["t1_19_85to117"]["anch1_lin"]["rmse_m"] - 0.567) < 0.01
    assert abs(d3["D_fft_bp_45v"]["fin17_93to105"]["anch1_lin"]["rmse_m"] - 0.267) < 0.01
    assert abs(d3["D_fft_bp_45v"]["all88"]["anch1_quad"]["rmse_m"] - 0.854) < 0.01
    assert abs(d3["D_fft_bp_45v"]["all88"]["anch1_lin"]["rmse_m"] - 1.026) < 0.01
    assert abs(deep["white_ablation"]["D_fft_bp_45v"]["w1203_minus_w1201_rms_mpx"] - 0.056) < 0.005
    assert abs(deep["white_ablation"]["D_fft_bp_45v"]["noff_minus_w1201_rms_mpx"] - 0.301) < 0.005
    assert abs(deep["cx554_check"]["D_fft_bp_45v"]["resid_own_ku_mpx"] - 0.22) < 0.02
    assert abs(deep["cx554_check"]["D_esf_fixed"]["resid_own_ku_mpx"] - (-2.16)) < 0.02
    assert abs(horiz["estimators"]["D_fft_bp_45v"]["deg2_ku"] - 4.102e-4) < 2e-6

    # 5. Optional live tensor spot-replay when local runs/ tensors are available
    tdir = REPO / "runs/20261203_4f_accept_study/tensors_81v"
    cache_p = REPO / "runs/20261203_4f_accept_study/all_estimators_1203_cache.json"
    if tdir.is_dir() and cache_p.is_file():
        import numpy as np

        sys.path.insert(0, str(REPO / "scripts/tools"))
        import b1_9x9_core as core  # noqa: E402

        est_cache = json.loads(cache_p.read_text(encoding="utf-8"))
        for sid in ("cal_pos_001", "cal_pos_016", "vid_pos_001"):
            z = np.load(tdir / f"{sid}.npz")
            uv81 = z["uv81"].astype(np.float64)
            raw_v = z["raw_v81"]
            w3 = z["w3_v81"]
            cidx = int(np.where((uv81[:, 0] == 0) & (uv81[:, 1] == 0))[0][0])
            r2 = np.sum(uv81 ** 2, axis=1)
            w_ctr = np.maximum(w3[cidx], 1.0)
            wf_in = np.maximum(0.55 * w_ctr, 20.0)
            wf_out = np.maximum(0.15 * w_ctr, 20.0)
            v_ff = np.empty_like(raw_v, dtype=np.float32)
            for k in range(len(uv81)):
                v_ff[k] = raw_v[k] / np.maximum(w3[k], wf_in if r2[k] <= 13.0 else wf_out)
            vmask = w3 >= wf_in[None, :, :]
            m49 = r2 <= 16.0 + 1e-6
            cx_l, cy_l, r_in = [float(x) for x in z["circle_loc"]]
            d_core = core._measure_fft_bp_45v(v_ff[m49], uv81[m49], cx_l, cy_l, r_in, valid_mask=vmask[m49])
            d_ref = est_cache[sid]["w1203"]["D_fft_bp_45v"]
            assert abs(d_core - d_ref) < 1e-5, f"{sid}: core={d_core} vs cache={d_ref}"
        print("ALL 2026-12-03 ACCEPTANCE OPTICS ARCHIVE CHECKS + LIVE TENSOR SPOT-REPLAYS PASSED.")
    else:
        print("ALL 2026-12-03 ACCEPTANCE OPTICS ARCHIVE CHECKS PASSED (runs/ tensors not present, skipped spot-replay).")


if __name__ == "__main__":
    main()
