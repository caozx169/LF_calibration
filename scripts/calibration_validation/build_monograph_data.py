#!/usr/bin/env python3
"""Build, verify, and optionally single-file bundle the LF Calibration Monograph.

Usage (from repository root):
    python scripts/calibration_validation/build_monograph_data.py --build
    python scripts/calibration_validation/build_monograph_data.py --check
    python scripts/calibration_validation/build_monograph_data.py --bundle [out.html]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MONOGRAPH_DIR = REPO_ROOT / "docs" / "calibration" / "monograph"
DATA_JS_PATH = MONOGRAPH_DIR / "data" / "monograph_data.js"
MANIFEST_PATH = MONOGRAPH_DIR / "data" / "monograph_manifest.json"

REQUIRED_TRACKED_SOURCES: frozenset[str] = frozenset({
    "docs/calibration/registry/hardware.yaml",
    "docs/calibration/evidence/20261009_historical_synthesis/historical_measurement_table.csv",
    "docs/calibration/evidence/20261201_dual_camera_13x13_vs_9x9/chromed_9x9_w01_and_4d_verification.json",
    "docs/calibration/evidence/mer3_20261116_aperture_series/summary.json",
    "docs/calibration/evidence/20261022_13x13_mla_reanalysis/lsf_first_moments.txt",
    "docs/calibration/evidence/20261201_9x9_dark_pupil_unified/white_1130_6stop_dark_corrected.json",
    "docs/calibration/evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/accept_deep_analysis_summary.json",
    "docs/calibration/evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/optical_mechanisms_summary.json",
    "docs/calibration/errata.md",
    "docs/calibration/registry/errata.yaml",
})

EXPECTED_LOCAL_SOURCES: frozenset[str] = frozenset({
    "runs/20261209_estimator_deep_dive/track3_raw_aliasing/exp3a_nyquist_aliasing.json",
    "runs/20261209_estimator_deep_dive/track3_raw_aliasing/exp3c_real_68st_and_bursts.json",
    "runs/20261208_joint_mle_49v/otf_bank_9x9_S2_2tail_A.npz",
    "runs/20261209_estimator_deep_dive/track12_jf49_jmle/track2_jf49_fftbp_forensics.json",
    "runs/20261209_estimator_deep_dive/track12_jf49_jmle/track1_pwlin_vs_jmle49.json",
    "runs/20261209_estimator_deep_dive/track3_raw_aliasing/step5_exact_rawsp_vp_and_audit.json",
    "runs/20261207_tec15/overnight_full_summary.json",
    "runs/20261209_estimator_deep_dive/inputs/ov1209_fft_dense.json",
    "runs/20261209_estimator_deep_dive/track4_drift_monitor/track4_drift_monitor_results.json",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(rel_path: str, sources: list[dict[str, Any]]) -> Any:
    p = REPO_ROOT / rel_path
    sources.append({
        "path": rel_path.replace("\\", "/"),
        "tracked": not rel_path.startswith("runs/"),
        "sha256": sha256_file(p),
        "bytes": p.stat().st_size,
    })
    return json.loads(p.read_text(encoding="utf-8"))


def _load_text(rel_path: str, sources: list[dict[str, Any]]) -> str:
    p = REPO_ROOT / rel_path
    sources.append({
        "path": rel_path.replace("\\", "/"),
        "tracked": not rel_path.startswith("runs/"),
        "sha256": sha256_file(p),
        "bytes": p.stat().st_size,
    })
    return p.read_text(encoding="utf-8")


def _f(val: Any, digits: int = 4) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
        if not np.isfinite(x):
            return None
        return round(x, digits)
    except (TypeError, ValueError):
        return None


def _detrend_invz(z: list[float], y: list[float]) -> list[float]:
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    A = np.column_stack([1.0 / z_arr, np.ones_like(z_arr)])
    coef, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
    resid = (y_arr - A @ coef) * 1000.0  # mpx
    return [round(float(v), 3) for v in resid]


def extract_hardware(sources: list[dict[str, Any]]) -> dict[str, Any]:
    hw = yaml.safe_load(_load_text("docs/calibration/registry/hardware.yaml", sources))
    mlas = {m["id"]: m for m in hw["mlas"]}
    return {
        "cameras": [
            {
                "id": "MARS-6500 9x9",
                "sn": "CFR24070002",
                "sensor": "GMAX3265 Mono (9344×7000, 3.2 μm)",
                "nnum": 9,
                "pitch_um": float(mlas["MLA-65MP-9x9"]["design_pitch_um"]),
                "pitch_raw_px": 9.0085,
                "focal_um": float(mlas["MLA-65MP-9x9"]["focal_um"]),
                "f_number": float(mlas["MLA-65MP-9x9"]["f_number"]),
                "chrome": bool(mlas["MLA-65MP-9x9"]["chrome"]),
                "role": "现役百米测距主力机身（电动 70–200 mm F2.8E + Mono12 BL=80 + TEC 15 °C）",
                "status": "已确认已镀铬（ER-16，与 2026-10-15 W01 五档光圈同机身）",
            },
            {
                "id": "MARS-6500 13x13",
                "sn": "CFR24070004",
                "sensor": "GMAX3265 Mono (9344×7000, 3.2 μm)",
                "nnum": 13,
                "pitch_um": float(mlas["MLA-65MP-13x13"]["design_pitch_um"]),
                "aperture_um": 39.6,
                "pitch_raw_px": 13.013,
                "focal_um": float(mlas["MLA-65MP-13x13"]["focal_um"]),
                "f_number": float(mlas["MLA-65MP-13x13"]["f_number"]),
                "chrome": bool(mlas["MLA-65MP-13x13"]["chrome"]),
                "role": "户外宽基线对照机身（电动台架首轮 11/25–12/01 对照）",
                "status": "未镀铬（41.6 μm 周期上 39.6 μm 圆口径，透镜间隙透光）",
            },
            {
                "id": "MER3 7x7",
                "sn": "MAE26070011",
                "sensor": "IMX541 BayerRG8 (4504×4504, 2.74 μm)",
                "nnum": 7,
                "pitch_um": float(mlas["MLA-MER3-7x7"]["design_pitch_um"]),
                "pitch_raw_px": float(mlas["MLA-MER3-7x7"]["pitch_raw_px"]),
                "focal_um": float(mlas["MLA-MER3-7x7"]["focal_um"]),
                "f_number": float(mlas["MLA-MER3-7x7"]["f_number"]),
                "chrome": bool(mlas["MLA-MER3-7x7"]["chrome"]),
                "role": "近距机理验证机身（25 mm 标称 F1.4 / 系统等效 F1.6）",
                "status": "未镀铬方形满布（圆丘外谷底与四角焦度不足仍透光；间距上界 22–23 μm）",
            },
        ]
    }


def extract_ch1(sources: list[dict[str, Any]]) -> dict[str, Any]:
    csv_text = _load_text(
        "docs/calibration/evidence/20261009_historical_synthesis/historical_measurement_table.csv",
        sources,
    ).lstrip("\ufeff")
    rows = list(csv.DictReader(csv_text.splitlines()))
    selected = []
    wanted = [
        "20241013", "20241111", "20250802", "20250820",
        "20251031", "20251222", "20260526", "20260526_2",
        "20260524", "20260319", "20241025", "20241126",
    ]
    row_by_id = {r["dataset"]: r for r in rows}
    for ds in wanted:
        r = row_by_id.get(ds)
        if not r:
            continue
        selected.append({
            "dataset": ds,
            "conflict": r["nominal_conflict_or_duplicate_branch"] == "True",
            "ref_mae_mm": _f(r.get("reference_chain_mae_mm"), 2),
            "ref_slope_mm_per_m": _f(r.get("reference_chain_slope_mm_per_m"), 2),
            "lk13_raw_mm": _f(r.get("LK13_interleaved5_raw_mae_mm"), 2),
            "lk13_field_mm": _f(r.get("LK13_interleaved5_field_mae_mm"), 2),
            "v6_p999_raw_mm": _f(r.get("V6_stack_p999_raw_mae_mm"), 2),
            "v6_p999_field_mm": _f(r.get("V6_stack_p999_dspace_mae_mm"), 2),
            "v6_saved_raw_mm": _f(r.get("V6_loader_saved_raw_mae_mm"), 2),
            "v6_saved_field_mm": _f(r.get("V6_loader_saved_dspace_mae_mm"), 2),
        })

    # Also extract W01 5-stop 9x9 chrome evidence
    c9 = _load_json(
        "docs/calibration/evidence/20261201_dual_camera_13x13_vs_9x9/chromed_9x9_w01_and_4d_verification.json",
        sources,
    )
    w01_stops = []
    for stop_name in ["F2.8", "F4", "F5.6", "F8", "F16"]:
        sv = c9["w01_20261015_5stop_raw_profiles"]["stops"][stop_name]
        w01_stops.append({
            "stop": stop_name,
            "N": _f(sv["N_nom"], 2),
            "center_dn": _f(sv["center_dn"], 2),
            "edge_dn": _f(sv["edge_mid_dn"], 2),
            "corner_dn": _f(sv["corner_dn"], 2),
            "edge_over_center": _f(sv["edge_over_center"], 4),
            "corner_over_center": _f(sv["corner_over_center"], 4),
        })

    return {
        "historical_batches": selected,
        "e12_1222_progression": {
            "prefield_mm": 12.54,
            "output_dspace_mm": 7.25,
            "image_domain_mm": 5.75,
            "pointboard_independent": "E13 冻结棋盘参数在 36 帧独立 pointboard 继续保持收益，但距离趋势不被 field 消除",
        },
        "e14_e16_divergence": {
            "batch": "20251222",
            "frame_offset_rms_mm": 7.79,
            "signed_mean_mm": -6.90,
            "distance_slope_mm_per_m": -10.4,
            "degeneracy_note": "按 E16 增量定义，PnP - SL 斜率一阶变化约为 +9.9 Δf% + 9.9 Δs% - 9.8 ΔzSL% (mm/m)；焦距减 1%、名义板尺减 1%、SL-z 增 1% 均产生同方向约 -10 mm/m 趋势",
        },
        "w01_9x9_5stop": w01_stops,
    }


def extract_ch2(sources: list[dict[str, Any]]) -> dict[str, Any]:
    m17 = _load_json("docs/calibration/evidence/mer3_20261116_aperture_series/summary.json", sources)
    mer3_baselines = {}
    for key in ["n10", "a14", "a20", "a28"]:
        item = m17["remap_baseline_mm_per_step"][key]
        mer3_baselines[key] = {
            "pm1_h_mm": _f(item["horizontal_pm1"]["per_step_mm"], 3),
            "pm2_h_mm": _f(item["horizontal_pm2"]["per_step_mm"], 3),
            "pm3_h_mm": _f(item["horizontal_pm3"]["per_step_mm"], 3),
            "pm1_h_slope": _f(item["horizontal_pm1"]["slope_px_m"], 3),
            "pm2_h_slope": _f(item["horizontal_pm2"]["slope_px_m"], 3),
            "pm3_h_slope": _f(item["horizontal_pm3"]["slope_px_m"], 3),
            "pm1_v_mm": _f(item["vertical_pm1"]["per_step_mm"], 3),
            "pm2_v_mm": _f(item["vertical_pm2"]["per_step_mm"], 3),
            "pm3_v_mm": _f(item["vertical_pm3"]["per_step_mm"], 3),
        }

    # Parse 13x13 LSF first moments near Z=16.5m from evidence/20261022_13x13_mla_reanalysis/lsf_first_moments.txt
    lsf_txt = _load_text("docs/calibration/evidence/20261022_13x13_mla_reanalysis/lsf_first_moments.txt", sources)
    lsf_near_x: dict[str, float] = {}
    lsf_near_y: dict[str, float] = {}
    for line in lsf_txt.splitlines():
        if line.startswith("near ['11'] x Z 16.5"):
            m = re.search(r"\{(.+)\}", line)
            if m:
                for pair in m.group(1).split(","):
                    k, v = pair.split(":")
                    lsf_near_x[str(int(k.strip()))] = round(float(v.strip()), 3)
        elif line.startswith("near ['11'] y Z 16.5"):
            m = re.search(r"\{(.+)\}", line)
            if m:
                for pair in m.group(1).split(","):
                    k, v = pair.split(":")
                    lsf_near_y[str(int(k.strip()))] = round(float(v.strip()), 3)

    return {
        "mer3_baselines": mer3_baselines,
        "mer3_nominal_step_mm": 2.551,
        "mla13_lsf_near16p5_x": lsf_near_x,
        "mla13_lsf_near16p5_y": lsf_near_y,
    }


def extract_ch3(sources: list[dict[str, Any]]) -> dict[str, Any]:
    d1201 = _load_json(
        "docs/calibration/evidence/20261201_9x9_dark_pupil_unified/white_1130_6stop_dark_corrected.json",
        sources,
    )
    e3a = _load_json(
        "runs/20261209_estimator_deep_dive/track3_raw_aliasing/exp3a_nyquist_aliasing.json",
        sources,
    )
    e3c = _load_json(
        "runs/20261209_estimator_deep_dive/track3_raw_aliasing/exp3c_real_68st_and_bursts.json",
        sources,
    )

    nyq_cases = []
    for key, label in [
        ("sharp_0deg_sub00", "0° 锐边 (相位 0.00)"),
        ("sharp_0deg_sub25", "0° 锐边 (相位 0.25)"),
        ("sharp_0deg_sub31", "0° 锐边 (相位 0.31)"),
        ("sharp_0deg_sub50", "0° 锐边 (相位 0.50)"),
        ("sharp_5deg_sub31", "5° 倾角锐边 (相位 0.31)"),
        ("sharp_15deg_sub31", "15° 倾角锐边 (相位 0.31)"),
        ("bandlim_0deg_sub00", "理想带限边 (相位 0.00)"),
    ]:
        item = e3a["part1_nyquist_separation_dm005"][key]
        ali = float(item["err_aliased_full_mpx"])
        bb = float(item["err_baseband_full_mpx"])
        red = round((1.0 - abs(bb) / abs(ali)) * 100.0, 2) if abs(ali) >= 0.1 else None
        nyq_cases.append({
            "key": key,
            "label": label,
            "aliased_mpx": round(ali, 3),
            "baseband_mpx": round(bb, 3),
            "reduction_pct": red,
            "shells": [
                {
                    "band": s["band"],
                    "fisher_frac": _f(s["fisher_frac"], 4),
                    "bias_aliased_mpx": _f(s["bias_contrib_aliased_mpx"], 3),
                    "bias_bb_mpx": _f(s["bias_contrib_bb_mpx"], 3),
                    "fold_ratio": _f(s["fold_over_sig_ratio"], 4),
                }
                for s in item["spectral_decomp"]["shells"]
            ],
        })

    return {
        "moire_trap": {
            "true_pitch_px": 9.0085,
            "int_stride_px": 9,
            "n_cells_horiz": 1038,
            "full_frame_drift_px": round(1038 * (9.0085 - 9.0), 2),
            "fake_band_ratio": 1.48,
        },
        "dark_bias_er17": {
            "c13": d1201["input_bias_audit"]["13x13"],
            "c9": d1201["input_bias_audit"]["9x9"],
            "raw_1tail_sigma_legacy_px": 7.57,
            "dark_1tail_sigma_px": _f(d1201["9x9_dark1201_tile_models"]["chrome_wide_psf_1tail"]["params"]["tail_sigma_px"], 2),
            "same_recipe_ab_px": {"r1": [2.72, 2.68], "r2": [2.95, 2.64]},
        },
        "nyquist_cases": nyq_cases,
        "resampling_factorial": e3c["factorial_resampling_demo30m_decomposition"],
    }


def extract_ch4(sources: list[dict[str, Any]]) -> dict[str, Any]:
    # Compute exact apparent disparity curves directly from otf_bank_9x9_S2_2tail_A.npz
    npz_rel = "runs/20261208_joint_mle_49v/otf_bank_9x9_S2_2tail_A.npz"
    npz_path = REPO_ROOT / npz_rel
    sources.append({
        "path": npz_rel,
        "tracked": False,
        "sha256": sha256_file(npz_path),
        "bytes": npz_path.stat().st_size,
    })
    z = np.load(npz_path, allow_pickle=True)
    d_grid = z["d_grid"]
    idx = int(np.argmin(np.abs(d_grid - (-0.325))))
    H = z["H_49_demod"][idx]  # (49, 57, 57)
    uv = z["uv49"]
    df = float(z["df"][0])
    fmax = int(z["f_max_idx"][0])
    meta = json.loads(str(z["meta_json"][0]))
    r2 = uv[:, 0] ** 2 + uv[:, 1] ** 2

    dD_scan = np.linspace(-0.04, 0.14, 1801)
    freqs = [round(k * df, 4) for k in range(1, 23)]
    d49_curve = []
    d45_curve = []
    for k in range(1, 23):
        fk = k * df
        for mask, target in [(np.ones(49, bool), d49_curve), (r2 <= 13, d45_curve)]:
            u = uv[mask, 0]
            hk = H[mask, fmax, fmax + k]
            scores = np.abs(np.exp(-1j * 2.0 * np.pi * fk * np.outer(dD_scan, u)) @ hk)
            target.append(round(float(dD_scan[int(np.argmax(scores))] * 1000.0), 1))

    # Sanity check against known exact values
    assert abs(d49_curve[0] - 110.6) < 0.3, f"Unexpected D49[0]: {d49_curve[0]}"
    assert abs(d45_curve[0] - 72.9) < 0.3, f"Unexpected D45[0]: {d45_curve[0]}"

    # Extract 12/03 48-view ring slopes
    acc = _load_json(
        "docs/calibration/evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/accept_deep_analysis_summary.json",
        sources,
    )
    rings = []
    for rk in ["1", "2", "4", "5", "8", "9", "10", "13", "16"]:
        item = acc["ring_slopes_25to117m"]["ecc_by_ring"][rk]
        rings.append({
            "r2": int(rk),
            "A_all": _f(item["A_all"], 3),
            "A_near": _f(item["A_near_25_60"], 3),
            "A_far": _f(item["A_far_70_117"], 3),
            "Z0_m": _f(item["Z0_m"], 2),
        })

    # Extract Track 2 bridge, 41-pt ripple, and synthetic perturbation sensitivity
    t2 = _load_json(
        "runs/20261209_estimator_deep_dive/track12_jf49_jmle/track2_jf49_fftbp_forensics.json",
        sources,
    )
    ds = t2["part_2b_discrete_spectrum_mechanism"]
    sc = ds["synthetic_curve_96_106m"]
    z_arr = [round(float(v), 2) for v in sc["z"]]
    ripple = {
        "z": z_arr,
        "r_in": [round(float(v), 3) for v in sc["r_in"]],
        "h_roi": [int(v) for v in sc["h_roi"]],
        "fmean_jf49": [round(float(v), 5) for v in sc["fmean_jf49"]],
        "jf49_det": _detrend_invz(sc["z"], sc["jf49"]),
        "bp45_det": _detrend_invz(sc["z"], sc["bp45"]),
        "jf45_det": _detrend_invz(sc["z"], sc["jf45"]),
        "jf49_pad128_det": _detrend_invz(sc["z"], sc["jf49_pad128_only"]),
        "jf49_pad128_tap_all_det": _detrend_invz(sc["z"], sc["jf49_pad128_tap_all"]),
        "jm49_det": _detrend_invz(sc["z"], sc["jm49"]),
        "ptp_summary": ds["nonlin_ripple_summary"],
        "corr_fmean": _f(ds["corr_synth_diff_with_fmean_jf49"], 4),
    }

    p = meta["params"]
    return {
        "s2a_params": {
            "model": meta["model"],
            "g_um": _f(p["g_um"], 2),
            "a_r_um": _f(p["a_r_um"], 2),
            "blur_px": _f(p["blur_px"], 3),
            "tail1_frac_pct": round(float(p["tail_frac"]) * 100.0, 2),
            "tail1_sigma_px": _f(p["tail_sigma_px"], 2),
            "tail2_frac_pct": round(float(p["tail2_frac"]) * 100.0, 2),
            "tail2_sigma_px": _f(p["tail2_sigma_px"], 2),
        },
        "dispersion_100m": {
            "D0_px": round(float(d_grid[idx]), 4),
            "f_cyc_per_vpx": freqs,
            "D_app_49_mpx": d49_curve,
            "D_app_45_mpx": d45_curve,
        },
        "ring_slopes_1203": rings,
        "bridge_variance_far54": t2["part_2a_bridge_and_factorial"]["variance_decomposition"],
        "ripple_96_106m": ripple,
        "perturbations_100m": {
            "edge_blur_035_to_080_mpx": {"BP45": 8.81, "JF49": 14.52, "JMLE49": 0.07},
            "additive_bg_grad_20pct_jf_minus_bp_mpx": 2.43,
            "multiplicative_grad_max_mpx": 0.22,
            "pure_view_gain_mpx": 0.0,
        },
    }


def extract_ch5(sources: list[dict[str, Any]]) -> dict[str, Any]:
    t1 = _load_json(
        "runs/20261209_estimator_deep_dive/track12_jf49_jmle/track1_pwlin_vs_jmle49.json",
        sources,
    )
    s5 = _load_json(
        "runs/20261209_estimator_deep_dive/track3_raw_aliasing/step5_exact_rawsp_vp_and_audit.json",
        sources,
    )
    itp = t1["identical_training_protocol_summary"]
    models = []
    for key, short_name, family, n_params in [
        ("D_fft_bp_45v (pwlin)", "D_fft_bp_45v (分段线性)", "频域带通 (45v)", 4),
        ("D_jf49 (pwlin)", "D_jf49 (分段线性)", "频域联合 (49v)", 4),
        ("D_jf45 (pwlin)", "D_jf45 (分段线性)", "频域联合 (45v)", 4),
        ("blend_fftbp_jf49 (pwlin)", "50/50 混合 (分段线性)", "工程融合 (8p)", 8),
        ("D_esf_fixed (lin)", "D_esf_fixed (直线)", "空域径向边 (2p)", 2),
        ("JMLE49_S2A (lin)", "JMLE49_S2A (直线)", "物理前向 MLE (49v)", 2),
        ("JMLE49_S2A (pwlin)", "JMLE49_S2A (分段线性)", "物理前向 MLE (49v)", 4),
    ]:
        item = itp[key]
        models.append({
            "key": key,
            "name": short_name,
            "family": family,
            "params": n_params,
            "lodo24_mae_m": _f(item["demo30_24st_lodo_tol05_Z2"]["mae_m"], 3),
            "lodo24_rmse_m": _f(item["demo30_24st_lodo_tol05_Z2"]["rmse_m"], 3),
            "lodo24_max_m": _f(item["demo30_24st_lodo_tol05_Z2"]["max_m"], 3),
            "extrap_27p82_m": _f(item["extrap_27p82_apd2_cand_Z2_m"], 3),
            "e2e_mae_m": _f(item["single_demo30_Z2_e2e_all20"]["mae_m"], 3),
            "e2e_rmse_m": _f(item["single_demo30_Z2_e2e_all20"]["rmse_m"], 3),
            "e2e_max_m": _f(item["single_demo30_Z2_e2e_all20"]["max_m"], 3),
            "e2e_bias_m": _f(item["single_demo30_Z2_e2e_all20"]["bias_m"], 3),
            "d2100_mae_m": _f(item["single_demo30_Z2_demo_2100_13st"]["mae_m"], 3),
            "d2100_rmse_m": _f(item["single_demo30_Z2_demo_2100_13st"]["rmse_m"], 3),
            "d2100_max_m": _f(item["single_demo30_Z2_demo_2100_13st"]["max_m"], 3),
        })

    raw_b = s5["real_68st_rawsp_vp"]["RawSp_B0_os2_VP_nohub"]
    raw_u = s5["real_68st_rawsp_vp_unborrowed_no_h1201"]["RawSp_B0_os2_VP_nohub"]
    return {
        "identical_protocol_models": models,
        "rawsp_os2": {
            "borrowed_h1201": {
                "lodo24_mae_m": _f(raw_b["lodo24"]["mae_m"], 3),
                "lodo24_rmse_m": _f(raw_b["lodo24"]["rmse_m"], 3),
                "lodo24_max_m": _f(raw_b["lodo24"]["max_m"], 3),
                "extrap_27p82_m": _f(raw_b.get("extrap_27p82_err_m"), 3),
                "e2e_mae_m": _f(raw_b["e2e_all20_Z4"]["mae_m"], 3),
            },
            "unborrowed_no_h1201": {
                "lodo24_mae_m": _f(raw_u["lodo24"]["mae_m"], 3),
                "lodo24_rmse_m": _f(raw_u["lodo24"]["rmse_m"], 3),
                "lodo24_max_m": _f(raw_u["lodo24"]["max_m"], 3),
            },
            "burst_36f_std_mpx": {"RawSp_os2": 3.160, "JMLE49_S2A": 3.166, "corr_r": 0.9967},
        },
        "cross_day_1201_to_1203": [
            {"name": "D_fft_bp_45v", "cal14_lin_m": 0.56, "t1_lin_m": 0.57, "fin17_lin_m": 0.27, "all88_quad_m": 0.85, "same_night_no_anchor_m": 0.59},
            {"name": "D_fft_unmix_61v", "cal14_lin_m": 0.89, "t1_lin_m": 0.62, "fin17_lin_m": 0.28, "all88_quad_m": 0.87, "same_night_no_anchor_m": 0.39},
            {"name": "D_jf49", "cal14_lin_m": 1.35, "t1_lin_m": 2.27, "fin17_lin_m": 0.55, "all88_quad_m": 1.08, "same_night_no_anchor_m": 0.94},
            {"name": "D_2d_ecc", "cal14_lin_m": 0.90, "t1_lin_m": 1.29, "fin17_lin_m": 0.43, "all88_quad_m": 1.36, "same_night_no_anchor_m": 1.38},
            {"name": "D_esf_fixed", "cal14_lin_m": 0.79, "t1_lin_m": 0.51, "fin17_lin_m": 0.39, "all88_quad_m": 1.79, "same_night_no_anchor_m": 1.48},
        ],
        "blackbox_nn_properties": {
            "norm_sensitivity_0820_mm": {"raw_float": 25.75, "common_p999": 4.63, "lk9_same_cond": 4.58},
            "norm_sensitivity_1111_mm": {"raw_float": 15.75, "common_p999": 5.92},
            "field_transfer_1222_mm": {"prefield": 12.54, "dspace_field": 6.9, "image_domain_field": 5.75},
        },
    }


def extract_ch6(sources: list[dict[str, Any]]) -> dict[str, Any]:
    opt = _load_json(
        "docs/calibration/evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/optical_mechanisms_summary.json",
        sources,
    )
    acc = _load_json(
        "docs/calibration/evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/accept_deep_analysis_summary.json",
        sources,
    )
    ov8 = _load_json("runs/20261207_tec15/overnight_full_summary.json", sources)
    ov9 = _load_json("runs/20261209_estimator_deep_dive/inputs/ov1209_fft_dense.json", sources)
    t4 = _load_json(
        "runs/20261209_estimator_deep_dive/track4_drift_monitor/track4_drift_monitor_results.json",
        sources,
    )

    thermal90 = []
    t0_bp = opt["thermal_29slot_series"][0]["D_fft_bp_45v"]
    t0_jf = opt["thermal_29slot_series"][0]["D_jf49"]
    t0_ecc = opt["thermal_29slot_series"][0]["D_2d_ecc"]
    t0_esf = opt["thermal_29slot_series"][0]["D_esf_fixed"]
    for row in opt["thermal_29slot_series"]:
        thermal90.append({
            "t_min": round(float(row["t_min"]), 2),
            "d_bp_mpx": round((row["D_fft_bp_45v"] - t0_bp) * 1000.0, 2),
            "d_jf_mpx": round((row["D_jf49"] - t0_jf) * 1000.0, 2),
            "d_ecc_mpx": round((row["D_2d_ecc"] - t0_ecc) * 1000.0, 2),
            "d_esf_mpx": round((row["D_esf_fixed"] - t0_esf) * 1000.0, 2),
        })

    timeline7h = []
    for row in acc["timeline_7hr"]:
        if row.get("tr53_sx") is None:
            continue
        timeline7h.append({
            "t_hr": round(float(row["t_hr"]), 3),
            "T_sen": _f(row.get("T_sen"), 2),
            "tr53_sx": _f(row.get("tr53_sx"), 4),
            "phase": row.get("phase", ""),
            "b1_ecc_mpx": _f(row["b1_ecc"] * 1000.0, 2) if row.get("b1_ecc") is not None else None,
        })

    # 12/08 overnight half-hour bins (00:16 -> 09:18, TEC 15.0 C)
    hh_bp = ov8["series"]["far_fft_bp"]["halfhour_means"]
    hh_jf = ov8["series"]["far_jf49"]["halfhour_means"]
    hh_near = ov8["series"]["near_generic"]["halfhour_means"]
    ov1208 = [
        {
            "t_hr": round(i * 0.5 + 0.25, 2),
            "far_bp_rel_mpx": round(hh_bp[i] - hh_bp[0], 2),
            "far_jf_rel_mpx": round(hh_jf[i] - hh_jf[0], 2),
            "near_rel_mpx": round(hh_near[i] - hh_near[0], 2),
        }
        for i in range(len(hh_bp))
    ]

    # 12/09 overnight 5-min dense series (121 bursts, 01:05 -> 10:39, TEC 15.0 C)
    def _rel(val: Any, ref: float) -> float | None:
        return round(float(val) - ref, 2) if val is not None else None

    r0_dc = float(ov9["rows"][0]["DoorCross"]["d_fft"])
    r0_tr = float(ov9["rows"][0]["TransomT"]["d_fft"])
    r0_ft = float(ov9["rows"][0]["FarTop"]["d_fft"])
    ov1209 = []
    for row in ov9["rows"]:
        ov1209.append({
            "t_hr": round(float(row["t_rel_s"]) / 3600.0, 3),
            "temp_c": _f(row.get("temp_c"), 1),
            "dc_rel_mpx": _rel(row["DoorCross"].get("d_fft"), r0_dc),
            "tr_rel_mpx": _rel(row["TransomT"].get("d_fft"), r0_tr),
            "ft_rel_mpx": _rel(row["FarTop"].get("d_fft"), r0_ft),
            "dc_dy": _f(row["DoorCross"].get("dy"), 3),
            "ft_nsat": int(row["FarTop"].get("n_sat") or 0),
        })

    # pos_002 occlusion replay (20 real frames)
    pf = acc["outlier_forensics"]["pos_002_per_frame_summary"]
    pos002 = {
        "n_frames": int(pf["n_frames"]),
        "n_clean": int(pf["n_clean"]),
        "clean_indices": [5, 6, 13, 14, 15, 16, 17, 18, 19],
        "cc_pf": [round(float(x), 4) for x in pf["cc_pf"]],
        "mae_pf": [round(float(x), 1) for x in pf["mae_pf"]],
        "ecc_pf_mpx": [round(float(x) * 1000.0, 2) for x in pf["ecc_pf"]],
        "jf49_pf_mpx": [round(float(x) * 1000.0, 2) for x in pf["jf49_pf"]],
        "pos003_ref_ecc_mpx": round(float(acc["outlier_forensics"]["pos_003_meta_ecc"]) * 1000.0, 2),
        "old_meta_ecc_mpx": round(float(acc["outlier_forensics"]["pos_002_meta_ecc"]) * 1000.0, 2),
        "clean9_mean_img_ecc_mpx": round(float(acc["outlier_forensics"]["pos_002_irls_ecc"]) * 1000.0, 2),
        "mean19_ecc_mpx": -342.8,
    }

    return {
        "thermal_90min": thermal90,
        "timeline_7hr": timeline7h,
        "state_curve_7hr_r": _f(opt["state_curve_7hr"]["tr53_r"], 4),
        "state_curve_slope_mpx_per_C": _f(opt["state_curve_7hr"]["tr53_slope_mpx_per_C"], 2),
        "overnight_1208": ov1208,
        "overnight_1209": ov1209,
        "track4_summary": {
            "static_ku_dx_pct_bound": "< 2%",
            "lowfreq_r2_range": [0.40, 0.88],
            "highfreq_r2_max": 0.084,
            "afternoon_exceed_1m": {"exceed": 5, "total": 28},
            "retro_anchor_interp_mae_m": {"before": 0.594, "after": 0.333, "max_after": 1.117},
            "daytime_15min_candidate_cm": {"TP": 5, "FP": 10, "FN": 0, "TN": 54},
            "m_per_mpx_at_100m": _f(t4["hardware"]["m_per_mpx_at_100m"], 4),
        },
        "pos002_occlusion": pos002,
    }


def extract_errata(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    md = _load_text("docs/calibration/errata.md", sources)
    ey = yaml.safe_load(_load_text("docs/calibration/registry/errata.yaml", sources))
    titles = {e["id"]: e["title"] for e in ey.get("entries", [])}

    # Category and chapter mapping for interactive filtering
    meta_map = {
        "ER-01": ("白场与零阶矩", "ch2"),
        "ER-02": ("白场与零阶矩", "ch2"),
        "ER-03": ("白场与零阶矩", "ch2"),
        "ER-04": ("硬件与表征", "ch2"),
        "ER-05": ("RAW采样与代码", "ch1"),
        "ER-06": ("标定与参考链", "ch1"),
        "ER-07": ("标定与参考链", "ch1"),
        "ER-08": ("RAW采样与代码", "ch1"),
        "ER-09": ("标定与参考链", "ch1"),
        "ER-10": ("标定与参考链", "ch1"),
        "ER-11": ("硬件与表征", "ch2"),
        "ER-12": ("标定与参考链", "ch1"),
        "ER-13": ("RAW采样与代码", "ch1"),
        "ER-14": ("独立复核撤回", "ch2"),
        "ER-15": ("独立复核撤回", "ch4"),
        "ER-16": ("白场与零阶矩", "ch0"),
        "ER-17": ("RAW采样与代码", "ch3"),
    }

    entries = []
    blocks = re.split(r"^### (ER-\d\d)\s*$", md, flags=re.M)
    for i in range(1, len(blocks), 2):
        er_id = blocks[i].strip()
        body = blocks[i + 1]
        # Strip <details> archive block so we keep compact clean summaries
        body_clean = re.sub(r"<details>.*?</details>", "", body, flags=re.S).strip()
        raw_lines = [ln.rstrip() for ln in body_clean.splitlines() if ln.strip()]
        claim = raw_lines[0].strip("* ") if raw_lines else titles.get(er_id, "")
        wrong_parts: list[str] = []
        current_parts: list[str] = []
        mode = None
        for ln in raw_lines[1:]:
            s = ln.strip()
            if ln.startswith("- **"):
                if (
                    s.startswith("- **错在哪")
                    or s.startswith("- **原错因")
                    or s.startswith("- **错误")
                    or s.startswith("- **第 2 轮复核")
                ):
                    mode = "wrong"
                    rest = re.sub(r"^- \*\*[^*]+\*\*[：:]?\s*", "", s)
                    if rest:
                        prefix = "【第2轮补充撤回】" if s.startswith("- **第 2 轮复核") else ""
                        wrong_parts.append(prefix + rest)
                elif s.startswith("- **现行说法") or s.startswith("- **现行口径") or s.startswith("- **修正后") or s.startswith("- **真相"):
                    mode = "current"
                    rest = re.sub(r"^- \*\*[^*]+\*\*[：:]?\s*", "", s)
                    if rest:
                        current_parts.append(rest)
                else:
                    mode = None
            elif mode == "wrong":
                wrong_parts.append(re.sub(r"^-\s*", "", s))
            elif mode == "current":
                current_parts.append(re.sub(r"^-\s*", "", s))
        wrong = " ".join(wrong_parts)
        current = " ".join(current_parts)
        if er_id == "ER-15":
            current = "详见重写后的正式报告 docs/calibration/experiments/20261129_13x13_degradation_operator.md（原错题本 ER-15 指向该报告）。"
        if not wrong:
            bullets = [ln.strip() for ln in raw_lines[1:] if ln.startswith("- ")]
            wrong = re.sub(r"^- \*\*[^*]+\*\*[：:]?\s*", "", bullets[0]) if bullets else ""
        if not current:
            bullets = [ln.strip() for ln in raw_lines[1:] if ln.startswith("- ")]
            current = re.sub(r"^- \*\*[^*]+\*\*[：:]?\s*", "", bullets[1]) if len(bullets) > 1 else ""
        # Strip markdown link syntax to plain readable text
        def strip_md(s: str) -> str:
            s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
            s = s.replace("**", "")
            return s.strip()

        cat, chapter = meta_map.get(er_id, ("标定与参考链", "ch0"))
        entries.append({
            "id": er_id,
            "category": cat,
            "chapter": chapter,
            "title": titles.get(er_id, strip_md(claim)[:48]),
            "retired_claim": strip_md(claim),
            "why_wrong": strip_md(wrong),
            "current_view": strip_md(current),
        })

    assert len(entries) == 17, f"Expected 17 errata entries, got {len(entries)}"
    return entries


def build_all() -> None:
    sources: list[dict[str, Any]] = []
    data = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "schema": "lf-calibration-monograph-data/v1.0",
            "timeline": "2026-09-25 to 2026-12-09",
        },
        "hardware": extract_hardware(sources),
        "ch1": extract_ch1(sources),
        "ch2": extract_ch2(sources),
        "ch3": extract_ch3(sources),
        "ch4": extract_ch4(sources),
        "ch5": extract_ch5(sources),
        "ch6": extract_ch6(sources),
        "errata": extract_errata(sources),
    }

    DATA_JS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    js_content = (
        "// Auto-generated by scripts/calibration_validation/build_monograph_data.py\n"
        "// Source provenance and SHA-256 hashes: data/monograph_manifest.json\n"
        f"window.MONOGRAPH_DATA = {payload_json};\n"
    )
    DATA_JS_PATH.write_text(js_content, encoding="utf-8")

    # Deduplicate source records by path
    seen = set()
    uniq_sources = []
    for s in sources:
        if s["path"] not in seen:
            seen.add(s["path"])
            uniq_sources.append(s)

    manifest = {
        "schema": "lf-calibration-monograph-manifest/v1.0",
        "generated_at_utc": data["meta"]["generated_at_utc"],
        "output_js": {
            "path": "docs/calibration/monograph/data/monograph_data.js",
            "sha256": sha256_file(DATA_JS_PATH),
            "bytes": DATA_JS_PATH.stat().st_size,
        },
        "sources": uniq_sources,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Built {DATA_JS_PATH.relative_to(REPO_ROOT)} ({DATA_JS_PATH.stat().st_size:,} B) from {len(uniq_sources)} real source files.")


def check_integrity() -> int:
    if not DATA_JS_PATH.exists() or not MANIFEST_PATH.exists():
        print("FAIL: monograph_data.js or monograph_manifest.json missing.")
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual_sha = sha256_file(DATA_JS_PATH)
    expected_sha = manifest["output_js"]["sha256"]
    if actual_sha != expected_sha:
        print(f"FAIL: SHA-256 mismatch for monograph_data.js ({actual_sha} != {expected_sha})")
        return 1
    if DATA_JS_PATH.stat().st_size != manifest["output_js"]["bytes"]:
        print("FAIL: byte size mismatch for monograph_data.js")
        return 1

    # Verify required monograph assets exist
    required_assets = [
        MONOGRAPH_DIR / "index.html",
        MONOGRAPH_DIR / "styles.css",
        REPO_ROOT / "docs" / "calibration" / "lf_calibration_monograph.md",
        MONOGRAPH_DIR / "js" / "shell.js",
        MONOGRAPH_DIR / "js" / "anim_ch1_calib.js",
        MONOGRAPH_DIR / "js" / "anim_ch2_mla_rays.js",
        MONOGRAPH_DIR / "js" / "anim_ch3_sampling.js",
        MONOGRAPH_DIR / "js" / "anim_ch4_psf_dispersion.js",
        MONOGRAPH_DIR / "js" / "anim_ch5_estimators.js",
        MONOGRAPH_DIR / "js" / "anim_ch6_drift_occlusion.js",
        MONOGRAPH_DIR / "js" / "anim_appendix_errata.js",
    ]
    for asset in required_assets:
        if not asset.exists():
            print(f"FAIL: missing monograph asset {asset.relative_to(REPO_ROOT)}")
            return 1

    # Verify manifest source completeness, uniqueness, and hashes
    manifest_sources = manifest.get("sources")
    if not isinstance(manifest_sources, list) or not manifest_sources:
        print("FAIL: manifest sources list is missing or empty.")
        return 1
    seen_paths: set[str] = set()
    for src in manifest_sources:
        p = src.get("path")
        if not isinstance(p, str) or not p:
            print("FAIL: manifest source entry missing path.")
            return 1
        if p in seen_paths:
            print(f"FAIL: duplicate manifest source path {p}")
            return 1
        seen_paths.add(p)

    expected_all = REQUIRED_TRACKED_SOURCES | EXPECTED_LOCAL_SOURCES
    missing_from_manifest = sorted(expected_all - seen_paths)
    extra_in_manifest = sorted(seen_paths - expected_all)
    if missing_from_manifest:
        print(f"FAIL: manifest missing expected source(s): {missing_from_manifest}")
        return 1
    if extra_in_manifest:
        print(f"FAIL: manifest has unexpected source(s): {extra_in_manifest}")
        return 1

    tracked_ok = 0
    local_ok = 0
    local_absent = 0
    for src in manifest_sources:
        p = src["path"]
        is_tracked = p in REQUIRED_TRACKED_SOURCES
        if bool(src.get("tracked")) != is_tracked:
            print(f"FAIL: manifest tracked flag mismatch for {p}")
            return 1
        sp = REPO_ROOT / p
        if not sp.exists():
            if is_tracked:
                print(f"FAIL: missing tracked source {p}")
                return 1
            local_absent += 1
            continue
        if sp.stat().st_size != src["bytes"] or sha256_file(sp) != src["sha256"]:
            print(f"FAIL: source drift detected in {p} (re-run --build)")
            return 1
        if is_tracked:
            tracked_ok += 1
        else:
            local_ok += 1

    txt = DATA_JS_PATH.read_text(encoding="utf-8")
    m = re.search(r"window\.MONOGRAPH_DATA\s*=\s*(\{.*\});\s*$", txt, flags=re.S)
    if not m:
        print("FAIL: could not parse window.MONOGRAPH_DATA assignment.")
        return 1
    parsed = json.loads(m.group(1))
    assert len(parsed["errata"]) == 17
    assert "第2轮补充撤回" in next(e["why_wrong"] for e in parsed["errata"] if e["id"] == "ER-15")
    assert len(parsed["ch4"]["dispersion_100m"]["D_app_49_mpx"]) == 22
    assert len(parsed["ch4"]["ripple_96_106m"]["z"]) == 41
    assert len(parsed["ch6"]["pos002_occlusion"]["cc_pf"]) == 20
    print(
        f"OK: monograph_data.js verified (SHA-256 {actual_sha[:12]}..., "
        f"tracked sources {tracked_ok}/{tracked_ok}, local runs sources verified {local_ok}, absent {local_absent})."
    )
    return 0


def bundle_single_file(out_path: Path) -> None:
    index_path = MONOGRAPH_DIR / "index.html"
    html = index_path.read_text(encoding="utf-8")

    # Inline stylesheet links
    def repl_css(match: re.Match[str]) -> str:
        href = match.group(1)
        css_file = (MONOGRAPH_DIR / href).resolve()
        css = css_file.read_text(encoding="utf-8")
        return f"<style>\n/* Inlined from {href} */\n{css}\n</style>"

    html = re.sub(r'<link\s+rel="stylesheet"\s+href="([^"]+)"\s*/?>', repl_css, html)

    # Inline local script tags
    def repl_js(match: re.Match[str]) -> str:
        src = match.group(1)
        js_file = (MONOGRAPH_DIR / src).resolve()
        js = js_file.read_text(encoding="utf-8")
        js = js.replace("</script>", "<\\/script>")
        return f"<script>\n// Inlined from {src}\n{js}\n</script>"

    html = re.sub(r'<script\s+src="([^"]+)"></script>', repl_js, html)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Bundled portable single-file HTML -> {out_path} ({out_path.stat().st_size:,} B)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Extract real repo sources into monograph_data.js")
    parser.add_argument("--check", action="store_true", help="Verify frozen monograph_data.js against manifest")
    parser.add_argument("--bundle", nargs="?", const="scratch/lf_calibration_monograph_portable.html", default=None,
                        help="Export a single self-contained HTML file")
    args = parser.parse_args(argv)

    if not (args.build or args.check or args.bundle):
        args.build = True

    if args.build:
        build_all()
    if args.check:
        rc = check_integrity()
        if rc != 0:
            return rc
    if args.bundle:
        out = Path(args.bundle)
        if not out.is_absolute():
            out = REPO_ROOT / out
        bundle_single_file(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
