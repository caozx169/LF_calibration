"""Unit tests for JF49, Fixed-ESF, 50/50 blend, and B1 Viewer acceptance summary UI."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "scripts" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import b1_9x9_core as core  # noqa: E402
import b1_9x9_ranging_viewer as b1v  # noqa: E402


def _synthetic_b1_views(d_true: float = -0.35, h: int = 84, w: int = 84, rin: float = 18.0):
    """Render an analytical anti-aliased Board 1 (white disc + black cross on dark square) across 49 views."""
    uv = np.array(
        [[du, dv] for dv in range(-4, 5) for du in range(-4, 5) if du * du + dv * dv <= 16],
        dtype=np.float64,
    )
    ctr_idx = int(np.flatnonzero((uv[:, 0] == 0) & (uv[:, 1] == 0))[0])
    cx, cy = w * 0.5, h * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    views = np.empty((len(uv), h, w), dtype=np.float32)
    for k, (du, dv) in enumerate(uv):
        # Sign convention in b1_9x9_core: D = -slope(feature_shift vs view_coord),
        # so feature center in view (du, dv) is at (cx - du * d_true, cy - dv * d_true).
        x_s = xx - (cx - du * d_true)
        y_s = yy - (cy - dv * d_true)
        rr = np.hypot(x_s, y_s)
        # Smooth bright circle (edge width ~1.1 px)
        disc = 0.5 * (1.0 - np.tanh((rr - rin) / 1.1))
        # Smooth center black cross (anti-aliased so subpixel shift is continuous)
        bar_h = 0.5 * (1.0 - np.tanh((np.abs(y_s) - 1.4) / 0.8)) * 0.5 * (1.0 - np.tanh((np.abs(x_s) - 0.45 * rin) / 0.8))
        bar_v = 0.5 * (1.0 - np.tanh((np.abs(x_s) - 1.4) / 0.8)) * 0.5 * (1.0 - np.tanh((np.abs(y_s) - 0.45 * rin) / 0.8))
        cross = np.maximum(bar_h, bar_v)
        img = 0.08 + 0.85 * disc * (1.0 - 0.85 * cross)
        views[k] = img.astype(np.float32)
    valid = np.ones_like(views, dtype=bool)
    return views, uv, ctr_idx, cx, cy, rin, valid


def test_jf49_esf_fixed_and_ecc_recover_injected_disparity():
    d_true = -0.36
    views, uv, ctr_idx, cx, cy, rin, valid = _synthetic_b1_views(d_true=d_true)
    assert len(uv) == 49
    res = core.measure_b1_disparities(views, uv, ctr_idx, cx, cy, rin, valid_mask=valid)
    assert res["ecc_n_views"] == 44  # strictly inner r^2 <= 13 views
    assert abs(res["D_2d_ecc"] - d_true) < 0.008
    assert abs(res["D_jf49"] - d_true) < 0.006
    assert abs(res["D_esf_fixed"] - d_true) < 0.008
    assert abs(res["D_fft_bp_45v"] - d_true) < 0.004


def test_fft_bp_45v_gain_and_lateral_shading_immunity():
    """Verify D_fft_bp_45v rejects per-view gain mismatch and -10% right-to-left lateral shading."""
    d_true = -0.34
    views, uv, ctr_idx, cx, cy, rin, valid = _synthetic_b1_views(d_true=d_true)
    base = core.measure_b1_disparities(views, uv, ctr_idx, cx, cy, rin, valid_mask=valid)

    # 1. Multiplicative per-view flat-field gain errors (+-22%)
    rng = np.random.default_rng(42)
    gains = rng.uniform(0.78, 1.22, size=(len(uv), 1, 1)).astype(np.float32)
    res_gain = core.measure_b1_disparities(views * gains, uv, ctr_idx, cx, cy, rin, valid_mask=valid)
    assert abs(res_gain["D_fft_bp_45v"] - base["D_fft_bp_45v"]) < 1e-4

    # 2. Lateral -10% right-to-left illumination gradient across target disc (mimicking right-wall shading)
    h, w = views.shape[1:]
    xx = np.arange(w, dtype=np.float32)[None, None, :]
    shade = (1.0 - 0.10 * ((xx - cx) / (2.0 * rin))).astype(np.float32)
    res_shade = core.measure_b1_disparities(views * shade, uv, ctr_idx, cx, cy, rin, valid_mask=valid)
    assert abs(res_shade["D_fft_bp_45v"] - base["D_fft_bp_45v"]) < 0.002


def test_fft_bp_45v_rejects_constant_zero_texture_views():
    """Constant / zero-texture views must return NaN (None in disparities), never a spurious -0.7."""
    uv = np.array(
        [[du, dv] for dv in range(-4, 5) for du in range(-4, 5) if du * du + dv * dv <= 13],
        dtype=np.float64,
    )
    views_const = np.full((len(uv), 65, 65), 1.0, dtype=np.float32)
    valid = np.ones_like(views_const, dtype=bool)
    d_val = core._measure_fft_bp_45v(views_const, uv, 32.0, 32.0, 15.0, valid_mask=valid)
    assert not math.isfinite(d_val)


def test_temporal_all7_reps_veiled_and_all_occluded_guards():
    """Verify (1) 7 veiled rep frames + 13 clean non-rep frames upgrade cleanly, and (2) all-occluded fails explicitly."""
    nr, nc, pitch = 90, 90, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    d_true = -0.30
    rin = 14.0
    cx0, cy0 = 45.0, 45.0
    raw_clean = np.full((nr * pitch, nc * pitch), 220.0, dtype=np.float32)
    yy_ml, xx_ml = np.mgrid[0:nr, 0:nc].astype(np.float64)
    for dv in range(-4, 5):
        for du in range(-4, 5):
            xs = xx_ml - (cx0 - du * d_true)
            ys = yy_ml - (cy0 - dv * d_true)
            rr = np.hypot(xs, ys)
            disc = 0.5 * (1.0 - np.tanh((rr - rin) / 1.0))
            bar_h = 0.5 * (1.0 - np.tanh((np.abs(ys) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(xs) - 0.45 * rin) / 0.7))
            bar_v = 0.5 * (1.0 - np.tanh((np.abs(xs) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(ys) - 0.45 * rin) / 0.7))
            cross = np.maximum(bar_h, bar_v)
            board = (np.abs(xs) <= 1.65 * rin) & (np.abs(ys) <= 1.65 * rin)
            img = np.where(board, 200.0 + 1800.0 * disc * (1.0 - 0.85 * cross), 800.0)
            raw_clean[4 + dv :: pitch, 4 + du :: pitch] = img.astype(np.float32)

    raw_clean_u16 = np.clip(raw_clean, 0, 4095).astype(np.uint16)
    # Partially veiled frame (reduced contrast + biased half-occlusion that still passes circle detection)
    raw_veiled_u16 = np.clip(0.55 * raw_clean + 280.0, 0, 4095).astype(np.uint16)
    raw_veiled_u16[:, :405] = np.clip(0.35 * raw_clean[:, :405] + 320.0, 0, 4095).astype(np.uint16)

    # Case 1: All 7 evenly spaced reps [0, 3, 6, 10, 13, 16, 19] are veiled; remaining 13 are clean.
    rep7 = {0, 3, 6, 10, 13, 16, 19}
    frames = [raw_veiled_u16 if i in rep7 else raw_clean_u16 for i in range(20)]
    white = np.full_like(raw_clean, 1000.0, dtype=np.float32)
    dark = np.zeros_like(raw_clean, dtype=np.float32)

    res, _ = core.measure_b1_lf_temporal(frames, None, lat, dark, white, per_frame_ecc=False)
    assert res["ok"] is True
    assert res["temporal"]["n_clean_strict"] == 13
    assert res["temporal"]["degraded_gate"] is False
    assert set(res["temporal"]["keep_indices"]) == (set(range(20)) - rep7)
    assert abs(res["disparities"]["D_fft_bp_45v"] - d_true) < 0.015

    # Case 2: Majority partial occlusion (11/20 veiled occupying ALL 7 reps + 4 more) vs 9 clean non-rep frames!
    clean9 = {1, 2, 4, 5, 7, 8, 9, 11, 12}
    frames_11_9 = [raw_clean_u16 if i in clean9 else raw_veiled_u16 for i in range(20)]
    res_maj, _ = core.measure_b1_lf_temporal(frames_11_9, None, lat, dark, white, per_frame_ecc=False)
    assert res_maj["ok"] is True
    assert res_maj["temporal"]["n_clean_strict"] == 9
    assert set(res_maj["temporal"]["keep_indices"]) == clean9
    assert abs(res_maj["disparities"]["D_fft_bp_45v"] - d_true) < 0.015

    # Case 3: Slow path (per_frame_ecc=True) must mask occluded frames out of D_ecc_trace, D_ecc_std, D_ecc_se
    # while retaining full diagnostic trace in D_ecc_trace_raw.
    raw_occ_shift = np.full_like(raw_clean_u16, 350)
    raw_occ_shift[:, :300] = raw_veiled_u16[:, :300]
    frames_slow = [raw_clean_u16 if i in clean9 else raw_occ_shift for i in range(20)]
    res_slow, _ = core.measure_b1_lf_temporal(frames_slow, None, lat, dark, white, per_frame_ecc=True)
    assert res_slow["ok"] is True
    t_slow = res_slow["temporal"]
    assert set(t_slow["keep_indices"]) == clean9
    assert len(t_slow["D_ecc_trace"]) == 20 and len(t_slow["D_ecc_trace_raw"]) == 20
    for fi in range(20):
        if fi in clean9:
            assert t_slow["D_ecc_trace"][fi] is not None
        else:
            assert t_slow["D_ecc_trace"][fi] is None
    assert t_slow["D_ecc_std"] is not None and t_slow["D_ecc_std"] < 0.01

    # Case 4: All 20 frames completely occluded -> must fail cleanly, never report ok=True
    raw_blank = np.full_like(raw_clean_u16, 300)
    res_fail, _ = core.measure_b1_lf_temporal([raw_blank] * 10, None, lat, dark, white, per_frame_ecc=False)
    assert res_fail["ok"] is False


def test_temporal_7frame_median_rescues_heavy_pos002_occlusion():
    """Regression test for accept_calib/pos_002: 11/20 frames occluded (incl. f00 and f10)."""
    # Build tiny synthetic 9x9 lattice (90 x 90 lenslets, pitch = 9 px -> 810 x 810 raw)
    nr, nc, pitch = 90, 90, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    # Render clean synthetic raw frame containing Board 1 at (cx=45, cy=45, rin=14, D=-0.30)
    d_true = -0.30
    rin = 14.0
    cx0, cy0 = 45.0, 45.0
    raw_clean = np.full((nr * pitch, nc * pitch), 220.0, dtype=np.float32)
    yy_ml, xx_ml = np.mgrid[0:nr, 0:nc].astype(np.float64)
    for dv in range(-4, 5):
        for du in range(-4, 5):
            xs = xx_ml - (cx0 - du * d_true)
            ys = yy_ml - (cy0 - dv * d_true)
            rr = np.hypot(xs, ys)
            disc = 0.5 * (1.0 - np.tanh((rr - rin) / 1.0))
            bar_h = 0.5 * (1.0 - np.tanh((np.abs(ys) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(xs) - 0.45 * rin) / 0.7))
            bar_v = 0.5 * (1.0 - np.tanh((np.abs(xs) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(ys) - 0.45 * rin) / 0.7))
            cross = np.maximum(bar_h, bar_v)
            # Dark outer board square around bright circle (required by detect_board1_circle)
            board = (np.abs(xs) <= 1.65 * rin) & (np.abs(ys) <= 1.65 * rin)
            img = np.where(board, 200.0 + 1800.0 * disc * (1.0 - 0.85 * cross), 800.0)
            raw_clean[4 + dv :: pitch, 4 + du :: pitch] = img.astype(np.float32)

    raw_clean_u16 = np.clip(raw_clean, 0, 4095).astype(np.uint16)
    # Heavily occluded pedestrian frame covering target center
    raw_occ_u16 = raw_clean_u16.copy()
    raw_occ_u16[180:650, 200:600] = 350

    # Exact pos_002 occlusion pattern: f00..f04 and f07..f12 occluded (11/20, hitting legacy rep_idxs f00 & f10!)
    occluded_idx = {0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12}
    frames = [raw_occ_u16 if i in occluded_idx else raw_clean_u16 for i in range(20)]
    white = np.full_like(raw_clean, 1000.0, dtype=np.float32)
    dark = np.zeros_like(raw_clean, dtype=np.float32)

    res, _ = core.measure_b1_lf_temporal(frames, None, lat, dark, white, per_frame_ecc=False)
    assert res["ok"] is True
    assert abs(res["disparities"]["D_fft_bp_45v"] - d_true) < 0.015
    assert abs(res["disparities"]["D_2d_ecc"] - d_true) < 0.020


def test_predict_depth_m_blend_fftbp_jf49():
    calib = {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "linear_invz",
        "A_px_m": 39.0,
        "C_px": -0.78,
        "all_estimators_lodo": {
            "D_fft_bp_45v": {"model_type": "linear_invz", "A_px_m": 39.0, "C_px": -0.78, "k_u_per_px": 0.0, "k_u2_per_px2": 0.0, "u0_px": 512.0},
            "D_jf49": {"model_type": "linear_invz", "A_px_m": 35.0, "C_px": -0.70, "k_u_per_px": 0.0, "k_u2_per_px2": 0.0, "u0_px": 512.0},
        },
    }
    d_bp = 39.0 / 101.0 - 0.78
    d_jf = 35.0 / 99.0 - 0.70
    z_b, _ = core.predict_depth_m(calib, {"D_fft_bp_45v": d_bp, "D_jf49": d_jf}, 512.0)
    assert z_b is not None and abs(z_b - 100.0) < 1e-6
    # Missing one blend component must return None rather than silently changing blend semantics
    z_missing, _ = core.predict_depth_m(calib, {"D_fft_bp_45v": d_bp}, 512.0)
    assert z_missing is None


def test_fit_b1_calib_estimator_specific_ku_and_fftbp(tmp_path: pathlib.Path, monkeypatch):
    import fit_b1_9x9_calib as fit_mod

    # Synthetic 5-station session with different horizontal k_u for D_fft_bp_45v vs D_2d_ecc
    ku_bp, ku_ecc = 4.10e-4, 3.83e-4
    zs = [30.0, 50.0, 75.0, 100.0, 117.0]
    cxs = [490.0, 512.0, 540.0, 505.0, 530.0]
    recs = []
    for i, (z, cx) in enumerate(zip(zs, cxs), 1):
        du = cx - 512.0
        recs.append({
            "id": f"pos_{i:03d}",
            "lf_ok": True,
            "occluded": False,
            "roi_sat_px": 0,
            "z_ref_m": z,
            "circle": {"cx": cx, "cy": 365.0, "r_in": 20.0},
            "disparities": {
                "D_fft_bp_45v": 39.2 / z - 0.76 + ku_bp * du,
                "D_jf49": 36.8 / z - 0.70 + ku_ecc * du,
                "D_esf_fixed": 35.0 / z - 0.65 + ku_ecc * du,
                "D_2d_ecc": 36.5 / z - 0.70 + ku_ecc * du,
                "D_esf_cent": 35.0 / z - 0.65 + ku_ecc * du,
                "D_lsf_peak": 39.0 / z - 0.75 + ku_ecc * du,
                "D_disk_cent": 36.0 / z - 0.68 + ku_ecc * du,
            },
        })
    (tmp_path / "records.json").write_text(json.dumps(recs), encoding="utf-8")
    horiz_p = tmp_path / "horiz.json"
    horiz_p.write_text(json.dumps({
        "estimators": {
            "D_fft_bp_45v": {"deg1_ku": ku_bp, "deg2_ku": ku_bp, "deg2_ku2": 0.0},
            "D_2d_ecc": {"deg1_ku": ku_ecc, "deg2_ku": ku_ecc, "deg2_ku2": 0.0},
        }
    }), encoding="utf-8")
    out_p = tmp_path / "frozen.json"
    monkeypatch.setattr(sys, "argv", [
        "fit_b1_9x9_calib.py", str(tmp_path),
        "--horiz-json", str(horiz_p),
        "--horiz-deg", "2",
        "--estimator", "D_fft_bp_45v",
        "--out", str(out_p),
    ])
    fit_mod.main()
    cal = json.loads(out_p.read_text(encoding="utf-8"))
    assert cal["estimator"] == "D_fft_bp_45v"
    assert cal["all_estimators_lodo"]["D_fft_bp_45v"]["k_u_source"] == "own"
    assert cal["all_estimators_lodo"]["D_jf49"]["k_u_source"] == "fallback_D_2d_ecc"
    assert cal["all_estimators_lodo"]["D_fft_bp_45v"]["lodo_rmse_m"] < 1e-3
    assert "blend_fftbp_jf49" in cal["all_estimators_lodo"]

    # Incomplete deg=2 horiz entry for D_fft_bp_45v must NOT be marked 'own' with silent zero ku2
    horiz_inc = tmp_path / "horiz_inc.json"
    horiz_inc.write_text(json.dumps({
        "estimators": {
            "D_fft_bp_45v": {"deg1_ku": ku_bp},
            "D_2d_ecc": {"deg1_ku": ku_ecc, "deg2_ku": ku_ecc, "deg2_ku2": -2.5e-7},
        }
    }), encoding="utf-8")
    out_p2 = tmp_path / "frozen_inc.json"
    monkeypatch.setattr(sys, "argv", [
        "fit_b1_9x9_calib.py", str(tmp_path),
        "--horiz-json", str(horiz_inc),
        "--horiz-deg", "2",
        "--estimator", "D_fft_bp_45v",
        "--out", str(out_p2),
    ])
    fit_mod.main()
    cal2 = json.loads(out_p2.read_text(encoding="utf-8"))
    assert cal2["all_estimators_lodo"]["D_fft_bp_45v"]["k_u_source"] == "fallback_D_2d_ecc"
    assert abs(cal2["all_estimators_lodo"]["D_fft_bp_45v"]["k_u_per_px"] - ku_ecc) < 1e-7

    # Invalid LODO fold fixture must report INVALID cleanly without NoneType.__format__ crash
    bad_dir = tmp_path / "bad_lodo"
    bad_dir.mkdir()
    bad_zs = [25.0, 30.0, 55.0, 80.0, 110.0]
    bad_ds = [0.68171641, 0.02181598, 0.59831982, 0.52275278, -0.42280552]
    bad_recs = []
    for i, (z, d_bad) in enumerate(zip(bad_zs, bad_ds), 1):
        bad_recs.append({
            "id": f"pos_{i:03d}", "lf_ok": True, "occluded": False, "roi_sat_px": 0, "z_ref_m": z,
            "circle": {"cx": 512.0, "cy": 365.0, "r_in": 20.0},
            "disparities": {
                "D_fft_bp_45v": 39.2 / z - 0.76,
                "D_jf49": d_bad,
                "D_esf_fixed": 35.0 / z - 0.65,
                "D_2d_ecc": 36.5 / z - 0.70,
                "D_esf_cent": 35.0 / z - 0.65,
                "D_lsf_peak": 39.0 / z - 0.75,
                "D_disk_cent": 36.0 / z - 0.68,
            },
        })
    (bad_dir / "records.json").write_text(json.dumps(bad_recs), encoding="utf-8")
    out_bad = tmp_path / "frozen_bad.json"
    monkeypatch.setattr(sys, "argv", [
        "fit_b1_9x9_calib.py", str(bad_dir),
        "--model-type", "quad_invz",
        "--estimator", "auto",
        "--out", str(out_bad),
    ])
    fit_mod.main()
    cal_bad = json.loads(out_bad.read_text(encoding="utf-8"))
    assert cal_bad["all_estimators_lodo"]["D_jf49"]["lodo_rmse_m"] is None
    assert cal_bad["estimator"] != "D_jf49"

    # Repeat-depth stations within +/-0.5 m (e.g. 81.270 & 81.272 m) must be held out together by default
    rep_dir = tmp_path / "rep_lodo"
    rep_dir.mkdir()
    rep_zs = [30.0, 50.0, 81.270, 81.272, 110.0]
    rep_recs = []
    for i, z in enumerate(rep_zs, 1):
        bias = 0.015 if abs(z - 81.27) < 0.1 else 0.0
        d = 39.2 / z - 0.76 + bias
        rep_recs.append({
            "id": f"pos_{i:03d}", "lf_ok": True, "occluded": False, "roi_sat_px": 0, "z_ref_m": z,
            "circle": {"cx": 512.0, "cy": 365.0, "r_in": 20.0},
            "disparities": {
                "D_fft_bp_45v": d, "D_jf49": d, "D_esf_fixed": d, "D_2d_ecc": d,
                "D_esf_cent": d, "D_lsf_peak": d, "D_disk_cent": d,
            },
        })
    (rep_dir / "records.json").write_text(json.dumps(rep_recs), encoding="utf-8")
    out_grp = tmp_path / "rep_grp.json"
    out_row = tmp_path / "rep_row.json"
    monkeypatch.setattr(sys, "argv", ["fit_b1_9x9_calib.py", str(rep_dir), "--estimator", "D_fft_bp_45v", "--out", str(out_grp)])
    fit_mod.main()
    monkeypatch.setattr(sys, "argv", ["fit_b1_9x9_calib.py", str(rep_dir), "--lodo-group-tol", "0", "--estimator", "D_fft_bp_45v", "--out", str(out_row)])
    fit_mod.main()
    cal_grp = json.loads(out_grp.read_text(encoding="utf-8"))
    cal_row = json.loads(out_row.read_text(encoding="utf-8"))
    assert cal_grp["lodo_summary"]["lodo_group_tol_m"] == 0.5
    assert cal_row["lodo_summary"]["lodo_group_tol_m"] == 0.0
    assert cal_grp["lodo_summary"]["lodo_rmse_m"] > cal_row["lodo_summary"]["lodo_rmse_m"]
    assert abs(cal_grp["lodo_summary"]["lodo_errs_m"][2]) > abs(cal_row["lodo_summary"]["lodo_errs_m"][2]) * 1.3  # grouped holdout prevents repeat-depth leakage


def test_predict_depth_m_single_and_blend():
    calib = {
        "estimator": "blend_esf_jf49",
        "blend_components": ["D_jf49", "D_esf_fixed"],
        "model_type": "linear_invz",
        "A_px_m": 35.0,
        "C_px": -0.70,
        "all_estimators_lodo": {
            "D_jf49": {"model_type": "linear_invz", "A_px_m": 35.0, "C_px": -0.70, "k_u_per_px": 0.0, "k_u2_per_px2": 0.0, "u0_px": 512.0},
            "D_esf_fixed": {"model_type": "linear_invz", "A_px_m": 32.0, "C_px": -0.64, "k_u_per_px": 0.0, "k_u2_per_px2": 0.0, "u0_px": 512.0},
        },
    }
    # At Z = 100 m: D_jf49 = -0.35, D_esf_fixed = -0.32 -> exact 100.0 m; shift D_jf49 slightly so Z1=102, Z2=98 -> blend=100.0
    d_jf = 35.0 / 102.0 - 0.70
    d_esf = 32.0 / 98.0 - 0.64
    z_blend, _ = core.predict_depth_m(calib, {"D_jf49": d_jf, "D_esf_fixed": d_esf}, 512.0)
    assert z_blend is not None and abs(z_blend - 100.0) < 1e-6


def test_viewer_summary_clock_and_default_mode(tmp_path: pathlib.Path):
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "eval_out",
        exp_ms=30,
        lf_frames=1,
        lidar_frames=1,
        eval_mode=True,
        default_mode="steady10",
        mock=True,
    )
    app.records = [
        {"id": "pos_001", "time_local": "20:00:01", "z_lf_m": 100.4, "z_ref_m": 100.0, "error_m": 0.4, "occluded": False},
        {"id": "pos_002", "time_local": "20:00:15", "z_lf_m": 99.4, "z_ref_m": 100.0, "error_m": -0.6, "occluded": False},
        {"id": "pos_003", "time_local": "20:00:30", "z_lf_m": 95.0, "z_ref_m": 100.0, "error_m": -5.0, "occluded": True},
    ]
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
        for dom_id in ("clock", "metaPill", "summaryBar", "sumMae", "sumMax", "sumRmse"):
            assert f'id="{dom_id}"' in html
        st = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read().decode("utf-8"))
        assert st["default_mode"] == "steady10"
        assert st["eval_mode"] is True
        sm = st["summary"]
        assert sm["n"] == 2
        assert math.isclose(sm["mae_m"], 0.5, abs_tol=1e-3)
        assert math.isclose(sm["max_abs_m"], 0.6, abs_tol=1e-3)
        assert math.isclose(sm["rmse_m"], math.sqrt(0.26), abs_tol=2e-3)
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_selective_estimators_and_hint_circle_fallback():
    """Verify selective estimator parity, required_estimators_for_calib, and safe hint_circle fallback."""
    d_true = -0.35
    views, uv, ctr_idx, cx, cy, rin, valid = _synthetic_b1_views(d_true=d_true)
    full = core.measure_b1_disparities(views, uv, ctr_idx, cx, cy, rin, valid_mask=valid)
    sub = core.measure_b1_disparities(
        views, uv, ctr_idx, cx, cy, rin, valid_mask=valid, estimators={"D_fft_bp_45v", "D_jf49"}
    )
    assert sub["D_fft_bp_45v"] == full["D_fft_bp_45v"]
    assert sub["D_jf49"] == full["D_jf49"]
    assert sub["D_2d_ecc"] is None
    assert sub["D_esf_fixed"] is None
    assert sub["D_esf_cent"] is None

    assert core.required_estimators_for_calib(None) is None
    assert core.required_estimators_for_calib({"estimator": "D_fft_bp_45v"}) == {"D_fft_bp_45v"}
    assert core.required_estimators_for_calib({"estimator": "blend_fftbp_jf49"}) == {"D_fft_bp_45v", "D_jf49"}
    assert core.required_estimators_for_calib({"estimator": "blend_esf_jf49"}) == {"D_jf49", "D_esf_fixed"}

    # Full-frame 775x1035 circle detection: valid hint matches hintless, stale far-away hint falls back safely
    yy, xx = np.mgrid[0:775, 0:1035].astype(np.float64)
    rr = np.hypot(xx - 520.4, yy - 362.8)
    ax, ay = np.abs(xx - 520.4), np.abs(yy - 362.8)
    in_cross = ((ax <= 0.16 * 20.0) & (ay <= 0.56 * 20.0)) | ((ay <= 0.16 * 20.0) & (ax <= 0.56 * 20.0))
    img = np.full((775, 1035), 550.0, dtype=np.float32)
    img[rr <= 29.0] = 150.0
    img[(rr <= 20.0) & (~in_cross)] = 1750.0
    img[(rr <= 20.0) & in_cross] = 220.0

    ref_c = core.detect_board1_circle(img)
    near_c = core.detect_board1_circle(img, hint_circle=(514.0, 358.0, 19.5))
    stale_c = core.detect_board1_circle(img, hint_circle=(220.0, 180.0, 26.0))
    assert ref_c["ok"] and near_c["ok"] and stale_c["ok"]
    assert abs(near_c["cx"] - ref_c["cx"]) < 0.05 and abs(near_c["cy"] - ref_c["cy"]) < 0.05
    assert abs(stale_c["cx"] - ref_c["cx"]) < 0.05 and abs(stale_c["cy"] - ref_c["cy"]) < 0.05


def test_streaming_burst_parity_and_majority_occlusion_fallback():
    """Verify StreamingB1BurstSession matches batch on clean bursts and falls back cleanly on majority occlusion."""
    nr, nc, pitch = 90, 90, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    d_true = -0.31
    rin = 14.0
    cx0, cy0 = 45.0, 45.0
    raw_clean = np.full((nr * pitch, nc * pitch), 220.0, dtype=np.float32)
    yy_ml, xx_ml = np.mgrid[0:nr, 0:nc].astype(np.float64)
    for dv in range(-4, 5):
        for du in range(-4, 5):
            xs = xx_ml - (cx0 - du * d_true)
            ys = yy_ml - (cy0 - dv * d_true)
            rr = np.hypot(xs, ys)
            disc = 0.5 * (1.0 - np.tanh((rr - rin) / 1.0))
            bar_h = 0.5 * (1.0 - np.tanh((np.abs(ys) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(xs) - 0.45 * rin) / 0.7))
            bar_v = 0.5 * (1.0 - np.tanh((np.abs(xs) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(ys) - 0.45 * rin) / 0.7))
            cross = np.maximum(bar_h, bar_v)
            board = (np.abs(xs) <= 1.65 * rin) & (np.abs(ys) <= 1.65 * rin)
            img = np.where(board, 200.0 + 1800.0 * disc * (1.0 - 0.85 * cross), 800.0)
            raw_clean[4 + dv :: pitch, 4 + du :: pitch] = img.astype(np.float32)

    raw_clean_u16 = np.clip(raw_clean, 0, 4095).astype(np.uint16)
    white = np.full_like(raw_clean, 1000.0, dtype=np.float32)
    dark = np.zeros_like(raw_clean, dtype=np.float32)

    # 1. Clean 12-frame burst: takes streaming_fast_path and matches batch measure_b1_lf_temporal
    frames_clean = [raw_clean_u16 for _ in range(12)]
    ests = {"D_fft_bp_45v", "D_jf49"}
    batch_res, _ = core.measure_b1_lf_temporal(frames_clean, None, lat, dark, white, estimators=ests)
    sess = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for fi, fr in enumerate(frames_clean):
        sess.submit_frame(fi, fr, float(fi) * 0.2)
    stream_res, _ = sess.finalize(frames_clean, [float(fi) * 0.2 for fi in range(12)])
    assert stream_res["ok"] is True
    assert stream_res["temporal"].get("streaming_fast_path") is True
    assert abs(stream_res["disparities"]["D_fft_bp_45v"] - batch_res["disparities"]["D_fft_bp_45v"]) < 1e-4
    assert abs(stream_res["disparities"]["D_jf49"] - batch_res["disparities"]["D_jf49"]) < 1e-4

    # 2. Majority partial occlusion (11/20 veiled occupying ALL 7 reps): must fall back and rescue cleanly
    raw_veiled_u16 = np.clip(0.55 * raw_clean + 280.0, 0, 4095).astype(np.uint16)
    raw_veiled_u16[:, :405] = np.clip(0.35 * raw_clean[:, :405] + 320.0, 0, 4095).astype(np.uint16)
    clean9 = {1, 2, 4, 5, 7, 8, 9, 11, 12}
    frames_occ = [raw_clean_u16 if i in clean9 else raw_veiled_u16 for i in range(20)]
    sess_occ = core.StreamingB1BurstSession(20, lat, dark, white, estimators=ests)
    for fi, fr in enumerate(frames_occ):
        sess_occ.submit_frame(fi, fr, float(fi) * 0.2)
    res_occ, _ = sess_occ.finalize(frames_occ, [float(fi) * 0.2 for fi in range(20)])
    assert res_occ["ok"] is True
    assert res_occ["temporal"]["n_clean_strict"] == 9
    assert set(res_occ["temporal"]["keep_indices"]) == clean9
    assert abs(res_occ["disparities"]["D_fft_bp_45v"] - d_true) < 0.015


def test_camera_async_preview_and_on_frame_ordering():
    """Verify async_preview=True invokes all on_frame callbacks strictly BEFORE grab_raw_burst returns."""
    from lf_common.camera import CameraStreamWorker, MockCameraBackend

    seen: list[int] = []
    worker = CameraStreamWorker(
        backend_factory=lambda: MockCameraBackend(
            devices=[{"index": 1, "sn": "MOCK_ASYNC", "model_name": "MARS-6500 (MOCK)"}],
            pixel_format="Mono12",
            shape=(180, 240),
            frame_delay_s=0.01,
        ),
        serial="MOCK_ASYNC",
        mock=True,
        preview_builder=lambda arr, _w: b"fakejpg",
        async_preview=True,
        preview_min_interval_s=0.02,
        burst_preview_interval_s=0.05,
        poll_temps=False,
        auto_start=True,
    )
    try:
        assert worker.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=3.0)
        res = worker.grab_raw_burst(
            n_frames=6,
            timeout=5.0,
            min_interval_s=0.0,
            on_frame=lambda idx, arr, _ts: seen.append((idx, arr.shape)),
        )
        assert res["ok"] is True
        assert [i for i, _ in seen] == [0, 1, 2, 3, 4, 5]
        assert len(res["frames"]) == 6
    finally:
        worker.shutdown()


def test_async_station_writer_overlay_cache_and_undo(tmp_path: pathlib.Path):
    """Verify non-blocking disk archival serves cached overlay immediately, flushes atomically, and handles undo."""
    app = b1v.B1RangingApp(
        out_dir=tmp_path / "async_out",
        exp_ms=30,
        lf_frames=1,
        lidar_frames=1,
        mock=True,
    )
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        res = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert res["ok"] is True
        st_id = res["record"]["id"]
        assert "dt_post_ms" in res["record"]
        # Immediately fetch overlay via HTTP (must succeed via in-memory cache without 404 race)
        jpg = urllib.request.urlopen(f"{base}/shot/{st_id}.jpg", timeout=5).read()
        assert jpg[:2] == b"\xff\xd8"
        # Flush and verify atomic directory & records.json on disk
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""
        assert (app.out_dir / st_id / "meta.json").is_file()
        assert (app.out_dir / "records.json").is_file()
        assert (app.out_dir / "measurements.csv").is_file()
        assert any(r["id"] == st_id for r in app.records)
        # Undo must flush cleanly and relocate station folder to _undone
        u_res = app.undo_last()
        assert u_res["ok"] is True and u_res["removed"] == st_id
        assert not (app.out_dir / st_id).exists()
        assert list((app.out_dir / "_undone").glob(f"{st_id}_*"))
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def _make_synthetic_9x9_raw_frame(nr: int, nc: int, pitch: int, d_true: float, *, offset_adu: float = 0.0, rin: float = 14.0) -> np.ndarray:
    cx0, cy0 = nc * 0.5, nr * 0.5
    raw = np.full((nr * pitch, nc * pitch), 220.0 + offset_adu, dtype=np.float32)
    yy_ml, xx_ml = np.mgrid[0:nr, 0:nc].astype(np.float64)
    for dv in range(-4, 5):
        for du in range(-4, 5):
            xs = xx_ml - (cx0 - du * d_true)
            ys = yy_ml - (cy0 - dv * d_true)
            rr = np.hypot(xs, ys)
            disc = 0.5 * (1.0 - np.tanh((rr - rin) / 1.0))
            bar_h = 0.5 * (1.0 - np.tanh((np.abs(ys) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(xs) - 0.45 * rin) / 0.7))
            bar_v = 0.5 * (1.0 - np.tanh((np.abs(xs) - 1.2) / 0.7)) * 0.5 * (1.0 - np.tanh((np.abs(ys) - 0.45 * rin) / 0.7))
            cross = np.maximum(bar_h, bar_v)
            board = (np.abs(xs) <= 1.65 * rin) & (np.abs(ys) <= 1.65 * rin)
            img = np.where(board, 200.0 + 1800.0 * disc * (1.0 - 0.85 * cross), 800.0) + offset_adu
            raw[4 + dv :: pitch, 4 + du :: pitch] = img.astype(np.float32)
    return np.clip(raw, 0, 4095).astype(np.uint16)


def test_streaming_burst_order_invariance_and_offset_rejection():
    """P0-1 regression: +300 ADU shifted-disparity 4-frame block at start vs end must match batch identically."""
    nr, nc, pitch = 90, 90, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    clean_u16 = _make_synthetic_9x9_raw_frame(nr, nc, pitch, d_true=-0.46, offset_adu=0.0)
    bad_u16 = _make_synthetic_9x9_raw_frame(nr, nc, pitch, d_true=-0.10, offset_adu=300.0)
    white = np.full_like(clean_u16, 1000.0, dtype=np.float32)
    dark = np.zeros_like(clean_u16, dtype=np.float32)
    white.setflags(write=False)
    dark.setflags(write=False)

    ests = {"D_fft_bp_45v", "D_jf49"}
    perm_start = [bad_u16] * 4 + [clean_u16] * 8
    perm_end = [clean_u16] * 8 + [bad_u16] * 4
    ts = [float(i) * 0.2 for i in range(12)]

    b_start, _ = core.measure_b1_lf_temporal(perm_start, ts, lat, dark, white, estimators=ests)
    b_end, _ = core.measure_b1_lf_temporal(perm_end, ts, lat, dark, white, estimators=ests)

    s1 = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for fi, fr in enumerate(perm_start):
        s1.submit_frame(fi, fr, ts[fi])
    r_start, _ = s1.finalize(perm_start, ts)

    s2 = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for fi, fr in enumerate(perm_end):
        s2.submit_frame(fi, fr, ts[fi])
    r_end, _ = s2.finalize(perm_end, ts)

    assert r_start["ok"] and r_end["ok"]
    assert abs(r_start["disparities"]["D_fft_bp_45v"] - b_start["disparities"]["D_fft_bp_45v"]) < 1e-6
    assert abs(r_end["disparities"]["D_fft_bp_45v"] - b_end["disparities"]["D_fft_bp_45v"]) < 1e-6
    assert abs(r_start["disparities"]["D_fft_bp_45v"] - r_end["disparities"]["D_fft_bp_45v"]) < 1e-6
    assert r_start["temporal"]["n_clean_strict"] == 8
    assert r_end["temporal"]["n_clean_strict"] == 8
    assert r_start["temporal"]["keep_indices"] == list(range(4, 12))
    assert r_end["temporal"]["keep_indices"] == list(range(0, 8))

    # Frame count mismatch (11 submitted to a 12-frame session) must safely fall back to batch without crashing
    s_mis = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for fi in range(11):
        s_mis.submit_frame(fi, clean_u16, ts[fi])
    r_mis, _ = s_mis.finalize([clean_u16] * 11, ts[:11])
    assert r_mis["ok"] is True
    assert r_mis["temporal"]["n_frames"] == 11


def test_async_writer_failure_rollback_timeout_and_crash_recovery(tmp_path: pathlib.Path, monkeypatch):
    """P0-2 regression: failed TIFF write rolls back cleanly; undo/CSV guard flush timeout; startup recovers meta.json."""
    out_dir = tmp_path / "fail_out"
    app = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    real_write = b1v.llv.write_tiff_u16
    fail_once = {"flag": True}

    def _flaky_write(path, arr):
        if fail_once["flag"]:
            raise OSError("simulated disk full")
        return real_write(path, arr)

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        monkeypatch.setattr(b1v.llv, "write_tiff_u16", _flaky_write)

        # 1. Shot 1 fails during async TIFF write -> must roll back and NEVER enter records or summary
        r1 = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert r1["ok"] is True
        bad_id = r1["record"]["id"]
        ok_fl1, err_fl1 = app.flush_disk_writes(timeout=10.0)
        assert ok_fl1 is False
        assert bad_id in err_fl1
        assert all(r["id"] != bad_id for r in app.records)
        assert not (out_dir / bad_id).exists()
        assert app.status()["summary"]["n"] == 0
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/shot/{bad_id}.jpg", timeout=5)
        assert exc_info.value.code == 404

        # 2. Shot 2 succeeds -> records.json MUST NOT contain the failed shot!
        fail_once["flag"] = False
        r2 = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert r2["ok"] is True
        good_id = r2["record"]["id"]
        ok_fl2, err_fl2 = app.flush_disk_writes(timeout=10.0)
        assert ok_fl2 is True and err_fl2 == ""
        disk_recs = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
        assert [r["id"] for r in disk_recs] == [good_id]

        # 3. Simulated wait_idle timeout -> undo_last refuses and /measurements.csv returns HTTP 503
        monkeypatch.setattr(app._disk_writer, "wait_idle", lambda timeout=20.0: (False, "disk_flush_timeout(pending=1)"))
        u_refused = app.undo_last()
        assert u_refused["ok"] is False
        assert "timeout" in u_refused["error"]
        assert len(app.records) == 1
        with pytest.raises(urllib.error.HTTPError) as csv_exc:
            urllib.request.urlopen(f"{base}/measurements.csv", timeout=5)
        assert csv_exc.value.code == 503
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 4. Crash-recovery on startup: orphaned pos_009/meta.json missing from records.json is reconciled
    orphan_dir = out_dir / "pos_009"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    orphan_rec = {"id": "pos_009", "time_local": "12:00:00", "z_lf_m": 100.1, "z_ref_m": 100.0, "error_m": 0.1, "occluded": False, "roi_sat_px": 0}
    (orphan_dir / "meta.json").write_text(json.dumps(orphan_rec), encoding="utf-8")
    app2 = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        assert any(r["id"] == "pos_009" for r in app2.records)
        disk_recs2 = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
        assert any(r["id"] == "pos_009" for r in disk_recs2)
    finally:
        app2.shutdown()


def test_calib_hot_reload_lock_atomic_and_lattice_cache_immutability(tmp_path: pathlib.Path):
    """P1-1 regression: Lattice9x9 never caches writable arrays; load_calib_file serializes with cap_lock and swaps cleanly."""
    nr, nc, pitch = 20, 20, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    raw = np.full((nr * pitch, nc * pitch), 1000, dtype=np.uint16)
    dark_mut = np.full((nr * pitch, nc * pitch), 100.0, dtype=np.float32)
    white_mut = np.full((nr * pitch, nc * pitch), 1000.0, dtype=np.float32)

    v1 = lat.decode_center_view_full(raw, dark_mut, white_mut)
    assert lat._d0_cache_src is None and lat._gain_cache_src is None
    # Mutate middle pixels in place (leaving endpoints untouched!) -> must immediately change decoded output
    dark_mut[40:120, 40:120] = 300.0
    v2 = lat.decode_center_view_full(raw, dark_mut, white_mut)
    assert float(np.mean(v1[6:12, 6:12] - v2[6:12, 6:12])) > 180.0

    # Read-only arrays DO hit cache and invalidate_caches() clears them
    dark_ro = dark_mut.copy()
    white_ro = white_mut.copy()
    dark_ro.setflags(write=False)
    white_ro.setflags(write=False)
    v3 = lat.decode_center_view_full(raw, dark_ro, white_ro)
    assert lat._d0_cache_src is dark_ro and lat._gain_cache_src is white_ro
    assert np.allclose(v2, v3, atol=1e-4)
    lat.invalidate_caches()
    assert lat._d0_cache_src is None and lat._gain_cache_src is None

    # Hot-reload serialization & full asset replacement
    app = b1v.B1RangingApp(out_dir=tmp_path / "reload_out", exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        app._last_circle = (400.0, 350.0, 20.0)
        app._dark_cache[99] = (123.0, "stale")
        cpath = tmp_path / "c2.npy"
        wpath = tmp_path / "w2.npy"
        cal_path = tmp_path / "calib_new.json"
        np.save(cpath, centers.astype(np.float32))
        np.save(wpath, np.full((nr * pitch, nc * pitch), 1500.0, dtype=np.float32))
        cal_path.write_text(json.dumps({
            "estimator": "D_fft_bp_45v",
            "model_type": "linear_invz",
            "A_px_m": 37.5,
            "C_px": -0.75,
            "exp_ms": 30,
            "centers_path": str(cpath),
            "white_path": str(wpath),
        }), encoding="utf-8")

        # While cap_lock is held, reload MUST be rejected
        assert app.cap_lock.acquire(blocking=False)
        try:
            busy_res = app.load_calib_file(cal_path)
            assert busy_res["ok"] is False
        finally:
            app.cap_lock.release()

        ok_res = app.load_calib_file(cal_path)
        assert ok_res["ok"] is True
        assert app._last_circle is None
        assert 99 not in app._dark_cache
        assert app.white_net_f32 is not None and not app.white_net_f32.flags.writeable
        assert app.lat is not None and app.lat.nr == nr and app.lat.nc == nc
        assert app.cam._preview_maps is not None and app.cam._preview_maps[0].shape == (nr, nc)
    finally:
        app.shutdown()


def test_lidar_corrupt_packet_isolation_and_summary_quality_filter(tmp_path: pathlib.Path):
    """P1-2 + P0-1 summary regression: corrupt LiDAR packet never aborts LF; summary excludes sat/occluded/degraded."""
    app = b1v.B1RangingApp(out_dir=tmp_path / "lid_iso", exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        class _CorruptLidar:
            def status(self):
                return {"connected": True, "scanning": True}

            def collect_frames(self, n_frames=3, timeout=12.0):
                # Invalid buffer length (7 bytes != multiple of NEUV_DTYPE.itemsize) forces ValueError in unpack
                return {"ok": True, "frames": [b"\x01\x02\x03\x04\x05\x06\x07"], "t_frames_unix": [1.0], "frame_seqs": [1], "frame_ids": [1]}

            def shutdown(self):
                pass

        if app.lidar is not None:
            app.lidar.shutdown()
        app.lidar = _CorruptLidar()

        res = app.capture_and_measure(manual_ref_m=95.0, mode="fast")
        assert res["ok"] is True
        rec = res["record"]
        assert rec["ref_source"] == "manual" and rec["z_ref_m"] == 95.0
        assert rec["lidar"]["ok"] is False and "lidar_err" in rec["lidar"]["reason"]
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""

        # Summary must exclude occluded, saturated (roi_sat_px > 0), and LF degraded_gate records
        with app.lock:
            app.records = [
                {"id": "pos_001", "error_m": 0.2, "occluded": False, "roi_sat_px": 0, "temporal": {"degraded_gate": False}},
                {"id": "pos_002", "error_m": 5.0, "occluded": True, "roi_sat_px": 0, "temporal": {"degraded_gate": False}},
                {"id": "pos_003", "error_m": 6.0, "occluded": False, "roi_sat_px": 4, "temporal": {"degraded_gate": False}},
                {"id": "pos_004", "error_m": 7.0, "occluded": False, "roi_sat_px": 0, "temporal": {"degraded_gate": True}},
            ]
        sm = app.status()["summary"]
        assert sm["n"] == 1
        assert sm["mae_m"] == 0.2
        assert sm["max_abs_m"] == 0.2
    finally:
        app.shutdown()


def test_camera_on_frame_timeout_preview_error_and_detect_search_box_bounds():
    """P1-3 + P2-1 + P2-2 regression: slow final on_frame fails burst; preview exception does not wedge; search_box enforced post-refinement."""
    from lf_common.camera import CameraStreamWorker, MockCameraBackend

    # 1. Blocking final on_frame past timeout must return ok=False (not ok=True)
    release_cb = threading.Event()
    preview_calls = {"n": 0}

    def _flaky_preview(_arr, _w):
        preview_calls["n"] += 1
        if preview_calls["n"] == 1:
            raise RuntimeError("boom preview")
        return b"okjpg"

    worker = CameraStreamWorker(
        backend_factory=lambda: MockCameraBackend(
            devices=[{"index": 1, "sn": "MOCK_TO", "model_name": "MARS-6500 (MOCK)"}],
            pixel_format="Mono12",
            shape=(120, 160),
            frame_delay_s=0.01,
        ),
        serial="MOCK_TO",
        mock=True,
        preview_builder=_flaky_preview,
        async_preview=True,
        preview_min_interval_s=0.01,
        burst_preview_interval_s=0.02,
        poll_temps=False,
        auto_start=True,
    )
    try:
        assert worker.wait_fresh_frames(n_discard=2, min_delay_s=0.05, timeout_s=3.0)
        # Wait briefly so async preview ran >= 2 times and recovered cleanly after first exception
        t0 = time.monotonic()
        while preview_calls["n"] < 2 and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        assert preview_calls["n"] >= 2
        assert "boom preview" in worker._last_preview_error

        def _slow_last(idx, _arr, _ts):
            if idx == 1:
                release_cb.wait(timeout=1.5)

        res = worker.grab_raw_burst(n_frames=2, timeout=0.15, min_interval_s=0.0, on_frame=_slow_last)
        assert res["ok"] is False
        assert "callback" in res["error"] or "incomplete" in res["error"]
    finally:
        release_cb.set()
        worker.shutdown()

    # 2. Global detect_board1_circle must reject refined circle landing outside search_box (x=194 vs x0=200)
    yy, xx = np.mgrid[0:775, 0:1035].astype(np.float64)
    cx_out, cy_out, rin = 194.0, 360.0, 20.0
    rr = np.hypot(xx - cx_out, yy - cy_out)
    ax, ay = np.abs(xx - cx_out), np.abs(yy - cy_out)
    in_cross = ((ax <= 0.16 * rin) & (ay <= 0.56 * rin)) | ((ay <= 0.16 * rin) & (ax <= 0.56 * rin))
    img = np.full((775, 1035), 550.0, dtype=np.float32)
    img[rr <= 29.0] = 150.0
    img[(rr <= rin) & (~in_cross)] = 1750.0
    img[(rr <= rin) & in_cross] = 220.0
    c_out = core.detect_board1_circle(img, search_box=(150, 625, 200, 835))
    assert c_out["ok"] is False


def test_r2_outer_ring_order_invariance_and_memoryview_cache_guard():
    """R2 P0-1 & P1 regression: 11 identical + 1 outer-ring-altered frame gives identical template_ncc/degraded_gate in both orders; writable memoryview view never cached."""
    nr, nc, pitch = 90, 90, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1)
    lat = core.Lattice9x9(centers, flip180=False, max_r2=16)

    clean_u16 = _make_synthetic_9x9_raw_frame(nr, nc, pitch, d_true=-0.31, offset_adu=0.0, rin=14.0)
    # Perturb ONLY pixels outside r > 1.38 * 14 (19.3 ml) inside template surround (19.5..24 ml)
    altered_u16 = clean_u16.copy()
    yy_r, xx_r = np.mgrid[0 : nr * pitch, 0 : nc * pitch].astype(np.float64)
    rr_ml = np.hypot((xx_r - 45.0 * pitch) / pitch, (yy_r - 45.0 * pitch) / pitch)
    outer_band = (rr_ml > 1.40 * 14.0) & (rr_ml <= 1.68 * 14.0)
    altered_u16[outer_band] = 2400

    white = np.full_like(clean_u16, 1000.0, dtype=np.float32)
    dark = np.zeros_like(clean_u16, dtype=np.float32)
    white.setflags(write=False)
    dark.setflags(write=False)
    ests = {"D_fft_bp_45v"}
    ts = [float(i) * 0.2 for i in range(12)]

    p_head = [altered_u16] + [clean_u16] * 11
    p_tail = [clean_u16] * 11 + [altered_u16]
    b_head, _ = core.measure_b1_lf_temporal(p_head, ts, lat, dark, white, estimators=ests)
    b_tail, _ = core.measure_b1_lf_temporal(p_tail, ts, lat, dark, white, estimators=ests)

    s_head = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for i, fr in enumerate(p_head):
        s_head.submit_frame(i, fr, ts[i])
    r_head, _ = s_head.finalize(p_head, ts)

    s_tail = core.StreamingB1BurstSession(12, lat, dark, white, estimators=ests)
    for i, fr in enumerate(p_tail):
        s_tail.submit_frame(i, fr, ts[i])
    r_tail, _ = s_tail.finalize(p_tail, ts)

    assert r_head["ok"] and r_tail["ok"]
    assert r_head["temporal"]["template_ncc"] == b_head["temporal"]["template_ncc"]
    assert r_tail["temporal"]["template_ncc"] == b_tail["temporal"]["template_ncc"]
    assert r_head["temporal"]["template_ncc"] == r_tail["temporal"]["template_ncc"]
    assert r_head["temporal"]["degraded_gate"] == r_tail["temporal"]["degraded_gate"]
    assert r_head["disparities"]["D_fft_bp_45v"] == r_tail["disparities"]["D_fft_bp_45v"]

    # Read-only NumPy view over a writable memoryview/bytearray must NOT be cached
    lat.invalidate_caches()
    buf = bytearray(nr * pitch * nc * pitch * 4)
    mv = memoryview(buf)
    dark_mv = np.frombuffer(mv, dtype=np.float32).reshape(nr * pitch, nc * pitch)
    dark_mv[:] = 100.0
    dark_ro_view = dark_mv.view()
    dark_ro_view.setflags(write=False)
    v_before = lat.decode_center_view_full(clean_u16, dark_ro_view, white)
    assert lat._d0_cache_src is None
    dark_mv[:] = 200.0
    v_after = lat.decode_center_view_full(clean_u16, dark_ro_view, white)
    assert abs(float(np.mean(v_before - v_after)) - 100.0) < 1.0


def test_r2_csv_undo_shutdown_atomicity_and_missing_asset_rejection(tmp_path: pathlib.Path, monkeypatch):
    """R2 P0-2 & P1 regression: CSV replace failure rolls back folder+records; undo rename failure keeps state; /api/shutdown returns 500 on unreported write error; missing explicit dark_path rejects reload; lidar.status exception isolated."""
    out_dir = tmp_path / "r2_atom"
    app = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    real_replace = b1v.os.replace
    real_rename = pathlib.Path.rename

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # 1. Explicit missing dark_path in calib JSON must reject entire reload (no mixed assets)
        bad_cal = tmp_path / "bad_cal.json"
        wpath = tmp_path / "w_new.npy"
        np.save(wpath, np.full((180, 180), 1200.0, dtype=np.float32))
        bad_cal.write_text(json.dumps({
            "estimator": "D_fft_bp_45v",
            "model_type": "linear_invz",
            "A_px_m": 37.5,
            "C_px": -0.75,
            "dark_path": str(tmp_path / "does_not_exist_dark.npy"),
            "white_path": str(wpath),
        }), encoding="utf-8")
        old_sha = app.calib_sha256
        old_white = app.white_path
        r_bad = app.load_calib_file(bad_cal)
        assert r_bad["ok"] is False
        assert app.calib_sha256 == old_sha and app.white_path == old_white

        # 2. CSV os.replace failure during commit rolls back folder + records + overlay; /api/shutdown reports HTTP 500!
        fail_csv = {"on": True}
        def _fail_csv_replace(src, dst):
            if fail_csv["on"] and str(dst).endswith("measurements.csv"):
                raise PermissionError("simulated locked CSV")
            return real_replace(src, dst)
        monkeypatch.setattr(b1v.os, "replace", _fail_csv_replace)

        c1 = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert c1["ok"] is True
        bad_id = c1["record"]["id"]
        ok_w, _ = app._disk_writer.wait_idle(timeout=10.0)
        assert ok_w is True
        assert all(r["id"] != bad_id for r in app.records)
        assert not (out_dir / bad_id).exists()
        assert not (out_dir / "records.json").exists()

        # /api/shutdown MUST NOT return 200 {"ok": True} when an unreported disk write failure exists!
        req_sd = urllib.request.Request(f"{base}/api/shutdown", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as sd_exc:
            urllib.request.urlopen(req_sd, timeout=5)
        assert sd_exc.value.code == 500
        # Server must still be alive after 500!
        st_alive = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read().decode("utf-8"))
        assert st_alive["summary"]["n"] == 0

        # 3. Clean commit succeeds; then inject folder rename failure in undo_last -> zero state divergence!
        fail_csv["on"] = False
        c2 = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert c2["ok"] is True
        good_id = c2["record"]["id"]
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""
        assert (out_dir / good_id / "meta.json").is_file()
        assert [r["id"] for r in json.loads((out_dir / "records.json").read_text(encoding="utf-8"))] == [good_id]

        def _fail_undo_rename(self_p, target):
            if self_p == (out_dir / good_id):
                raise PermissionError("simulated locked station dir")
            return real_rename(self_p, target)
        monkeypatch.setattr(pathlib.Path, "rename", _fail_undo_rename)
        u_fail = app.undo_last()
        assert u_fail["ok"] is False
        assert [r["id"] for r in app.records] == [good_id]
        assert (out_dir / good_id / "meta.json").is_file()
        assert [r["id"] for r in json.loads((out_dir / "records.json").read_text(encoding="utf-8"))] == [good_id]

        # 4. LiDAR status() raising exception must NOT abort LF capture
        class _BrokenStatusLidar:
            def status(self):
                raise RuntimeError("lidar status crash")
            def shutdown(self):
                pass
        if app.lidar is not None:
            app.lidar.shutdown()
        app.lidar = _BrokenStatusLidar()
        c3 = app.capture_and_measure(manual_ref_m=99.0, mode="fast")
        assert c3["ok"] is True and c3["record"]["ref_source"] == "manual"
        ok_fl3, err_fl3 = app.flush_disk_writes(timeout=10.0)
        assert ok_fl3 is True and err_fl3 == ""
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r2_async_writer_shutdown_rejects_racing_enqueue(tmp_path: pathlib.Path):
    """R2 P0-2 regression: enqueue racing with shutdown never leaves an orphaned unprocessed job."""
    gate = threading.Event()
    committed: list[str] = []
    dw = b1v._AsyncStationWriter(
        tmp_path / "dw_race",
        on_commit=lambda sid, _r: committed.append(sid),
        on_fail=lambda _s, _e: None,
        max_pending=1,
    )
    (tmp_path / "dw_race").mkdir(parents=True, exist_ok=True)
    orig_write = b1v.llv.write_tiff_u16
    def _slow_write(p, arr):
        gate.wait(timeout=2.0)
        return orig_write(p, arr)
    b1v.llv.write_tiff_u16 = _slow_write
    try:
        job_base = lambda sid: {
            "st_id": sid,
            "rec": {"id": sid},
            "save_frames": [np.zeros((8, 8), dtype=np.uint16)],
            "roi_payload": None,
            "pts_dict": None,
            "overlay_jpg": b"\xff\xd8\xff\xd9",
        }
        dw.enqueue(job_base("pos_001"))  # picked up by worker and blocks on gate
        time.sleep(0.05)
        dw.enqueue(job_base("pos_002"))  # fills max_pending=1 deque
        enq_err: list[Exception] = []
        def _blocked_enq():
            try:
                dw.enqueue(job_base("pos_003"))  # blocks waiting for space
            except Exception as exc:
                enq_err.append(exc)
        t_enq = threading.Thread(target=_blocked_enq)
        t_enq.start()
        time.sleep(0.05)
        t_rel = threading.Timer(0.05, gate.set)
        t_rel.start()
        ok_sd, err_sd = dw.shutdown(timeout=5.0)
        t_enq.join(timeout=3.0)
        assert ok_sd is True and err_sd == ""
        assert len(enq_err) == 1 and isinstance(enq_err[0], RuntimeError)
        assert committed == ["pos_001", "pos_002"]
    finally:
        gate.set()
        b1v.llv.write_tiff_u16 = orig_write


def test_r3_interrupted_undo_recovery_migrated_undo_and_status_lidar_isolation(tmp_path: pathlib.Path, monkeypatch):
    """R3 P0/P1 regression: interrupted undo (folder moved to _undone + stale records.json) reconciles cleanly on restart; migrated station undo CSV failure does NOT invalidate CaptureStore; /api/status survives lidar.status() crash."""
    from lf_common.capture_store import CaptureStore

    # 1. Normal station undo interrupted after moving pos_001 -> _undone and writing empty CSV, BEFORE records.json update
    crash_dir = tmp_path / "r3_crash_undo"
    app = b1v.B1RangingApp(out_dir=crash_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        res = app.capture_and_measure(manual_ref_m=100.0, mode="fast")
        assert res["ok"] is True
        st_id = res["record"]["id"]
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""
    finally:
        app.shutdown()

    # Simulate exact hard crash mid-undo: move pos_001 -> _undone/pos_001_..., overwrite CSV empty, leave stale records.json!
    undone = crash_dir / "_undone"
    undone.mkdir(exist_ok=True)
    (crash_dir / st_id).rename(undone / f"{st_id}_123456")
    (crash_dir / "measurements.csv").write_text("id,time_local\n", encoding="utf-8-sig")
    assert len(json.loads((crash_dir / "records.json").read_text(encoding="utf-8"))) == 1

    # Restart MUST recognize durable _undone/<st_id>_*, drop st_id from memory, and rewrite both records.json & CSV!
    app_rec = b1v.B1RangingApp(out_dir=crash_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        assert app_rec.records == []
        assert json.loads((crash_dir / "records.json").read_text(encoding="utf-8")) == []
        assert st_id not in (crash_dir / "measurements.csv").read_text(encoding="utf-8-sig")
    finally:
        app_rec.shutdown()

    # 2. Migrated/archived station undo with CSV os.replace failure MUST NOT invalidate CaptureStore!
    mig_dir = tmp_path / "r3_mig_undo"
    store = CaptureStore(mig_dir)
    store.append_capture(
        role="data",
        files=["frame.tiff"],
        verify_files_exist=False,
        extra={
            "legacy_source": "old/b1",
            "legacy_bucket": "b1_campaign",
            "legacy_files": {"frame.tiff": {"legacy_rel_path": "pos_059/lf_00.tiff"}},
        },
    )
    folder = store.analysis_dir / "b1_campaign"
    folder.mkdir(parents=True)
    (folder / "records.json").write_text('[{"id":"pos_059","error_m":0.1}]', encoding="utf-8")

    app_m = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app_m.out_dir = store.experiment_dir
    app_m.records = []
    app_m.cap_lock, app_m.lock = threading.Lock(), threading.Lock()
    app_m._load_existing_records()
    assert [r["id"] for r in app_m.records] == ["pos_059"]

    real_replace = b1v.os.replace
    def _fail_csv(src, dst):
        if str(dst).endswith("measurements.csv"):
            raise PermissionError("locked csv")
        return real_replace(src, dst)
    monkeypatch.setattr(b1v.os, "replace", _fail_csv)

    u_res = app_m.undo_last()
    assert u_res["ok"] is False
    assert [r["id"] for r in app_m.records] == ["pos_059"]
    # Restart MUST still keep pos_059 valid in CaptureStore & memory!
    monkeypatch.setattr(b1v.os, "replace", real_replace)
    app_m2 = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app_m2.out_dir = store.experiment_dir
    app_m2.records = []
    app_m2.cap_lock, app_m2.lock = threading.Lock(), threading.Lock()
    app_m2._load_existing_records()
    assert [r["id"] for r in app_m2.records] == ["pos_059"]
    assert app_m2._archived_stations["pos_059"].record["valid"] is True

    # 3. /api/status must return HTTP 200 with camera/summary intact even when lidar.status() raises!
    st_dir = tmp_path / "r3_status_iso"
    app_s = b1v.B1RangingApp(out_dir=st_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    srv = b1v.create_http_server(app_s, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        class _CrashLidar:
            def status(self):
                raise RuntimeError("lidar status exploded")
            def shutdown(self):
                pass
        if app_s.lidar is not None:
            app_s.lidar.shutdown()
        app_s.lidar = _CrashLidar()
        st = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read().decode("utf-8"))
        assert st["lidar"]["connected"] is False
        assert st["lidar"]["scanning"] is False
        assert "lidar status exploded" in st["lidar"]["error"]
        assert "cam" in st and "summary" in st
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app_s.shutdown()
        srv.server_close()


def test_r4_migrated_undo_wal_recovery_post_write_err_and_turb_bench_lidar_isolation(tmp_path: pathlib.Path, monkeypatch):
    """R4 P0/P2 regression: archived undo crash before invalidate rolls forward cleanly via WAL; post-write invalidate exception finishes undo consistently; run_turb_bench isolates corrupt LiDAR buffer."""
    from lf_common.capture_store import CaptureStore

    # 1. Simulate crash AFTER writing records.json+CSV and BEFORE CaptureStore.invalidate() -> startup WAL rolls forward!
    d1 = tmp_path / "r4_wal_crash"
    store1 = CaptureStore(d1)
    cap1 = store1.append_capture(
        role="data",
        files=["frame.tiff"],
        verify_files_exist=False,
        extra={
            "legacy_source": "old/b1",
            "legacy_bucket": "b1_campaign",
            "legacy_files": {"frame.tiff": {"legacy_rel_path": "pos_059/lf_00.tiff"}},
        },
    )
    (d1 / "records.json").write_text("[]", encoding="utf-8")
    (d1 / "measurements.csv").write_text("id,time_local\n", encoding="utf-8-sig")
    (d1 / "_pending_undo.json").write_text(json.dumps({"id": "pos_059", "capture_id": cap1["capture_id"]}), encoding="utf-8")

    app1 = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app1.out_dir = store1.experiment_dir
    app1.records = []
    app1.cap_lock, app1.lock = threading.Lock(), threading.Lock()

    # 1a. Transient invalidate failure during startup WAL replay MUST preserve _pending_undo.json!
    orig_inv1 = CaptureStore.invalidate
    monkeypatch.setattr(CaptureStore, "invalidate", lambda self_s, cid, reason: (_ for _ in ()).throw(OSError("transient disk err")))
    app1._load_existing_records()
    assert (d1 / "_pending_undo.json").is_file()
    assert app1._archived_stations["pos_059"].record["valid"] is True

    # 1b. Subsequent healthy restart retries WAL replay and completes invalidation + unlinks WAL!
    monkeypatch.setattr(CaptureStore, "invalidate", orig_inv1)
    app1b = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app1b.out_dir = store1.experiment_dir
    app1b.records = []
    app1b.cap_lock, app1b.lock = threading.Lock(), threading.Lock()
    app1b._load_existing_records()
    assert app1b.records == []
    assert app1b._archived_stations["pos_059"].record["valid"] is False
    assert not (d1 / "_pending_undo.json").exists()

    # 1c. Runtime invalidate failure + rollback failure MUST preserve WAL and block subsequent overwriting undo!
    d1c = tmp_path / "r4_wal_double_fail"
    store1c = CaptureStore(d1c)
    store1c.append_capture(
        role="data",
        files=["frame.tiff"],
        verify_files_exist=False,
        extra={
            "legacy_source": "old/b1",
            "legacy_bucket": "b1_campaign",
            "legacy_files": {"frame.tiff": {"legacy_rel_path": "pos_061/lf_00.tiff"}},
        },
    )
    (d1c / "records.json").write_text('[{"id":"pos_061","error_m":0.1}]', encoding="utf-8")
    app1c = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app1c.out_dir = store1c.experiment_dir
    app1c.records = []
    app1c.cap_lock, app1c.lock = threading.Lock(), threading.Lock()
    app1c._load_existing_records()

    real_write_snap = app1c._write_records_and_csv_snapshot
    snap_calls = {"n": 0}
    def _fail_second_snap(sn, rollback_records=None):
        snap_calls["n"] += 1
        if snap_calls["n"] >= 2:
            raise OSError("rollback json failed")
        return real_write_snap(sn, rollback_records=rollback_records)
    monkeypatch.setattr(app1c, "_write_records_and_csv_snapshot", _fail_second_snap)
    monkeypatch.setattr(CaptureStore, "invalidate", lambda self_s, cid, reason: (_ for _ in ()).throw(OSError("inv failed")))
    u_df = app1c.undo_last()
    assert u_df["ok"] is False
    assert (d1c / "_pending_undo.json").is_file()
    # Second undo attempt must be blocked while unresolved WAL exists
    u_blk = app1c.undo_last()
    assert u_blk["ok"] is False and "未完成" in u_blk["error"]
    # Healthy restart resolves WAL cleanly
    monkeypatch.setattr(CaptureStore, "invalidate", orig_inv1)
    app1c_rec = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app1c_rec.out_dir = store1c.experiment_dir
    app1c_rec.records = []
    app1c_rec.cap_lock, app1c_rec.lock = threading.Lock(), threading.Lock()
    app1c_rec._load_existing_records()
    assert app1c_rec.records == []
    assert app1c_rec._archived_stations["pos_061"].record["valid"] is False
    assert not (d1c / "_pending_undo.json").exists()

    # 2. Exception raised AFTER CaptureStore.invalidate already wrote invalidation -> undo completes cleanly, no divergence!
    d2 = tmp_path / "r4_post_inv_err"
    store2 = CaptureStore(d2)
    store2.append_capture(
        role="data",
        files=["frame.tiff"],
        verify_files_exist=False,
        extra={
            "legacy_source": "old/b1",
            "legacy_bucket": "b1_campaign",
            "legacy_files": {"frame.tiff": {"legacy_rel_path": "pos_060/lf_00.tiff"}},
        },
    )
    (d2 / "records.json").write_text('[{"id":"pos_060","error_m":0.1}]', encoding="utf-8")
    app2 = b1v.B1RangingApp.__new__(b1v.B1RangingApp)
    app2.out_dir = store2.experiment_dir
    app2.records = []
    app2.cap_lock, app2.lock = threading.Lock(), threading.Lock()
    app2._load_existing_records()
    assert [r["id"] for r in app2.records] == ["pos_060"]

    orig_inv = CaptureStore.invalidate
    def _inv_then_boom(self_s, cid, reason):
        orig_inv(self_s, cid, reason)
        raise OSError("post-write flush glitch")
    monkeypatch.setattr(CaptureStore, "invalidate", _inv_then_boom)

    u2 = app2.undo_last()
    assert u2["ok"] is True and u2["removed"] == "pos_060"
    assert app2.records == []
    assert json.loads((d2 / "records.json").read_text(encoding="utf-8")) == []
    assert not (d2 / "_pending_undo.json").exists()
    monkeypatch.setattr(CaptureStore, "invalidate", orig_inv)

    # 3. run_turb_bench isolates 1-byte corrupt LiDAR buffer without losing LF results
    tb_dir = tmp_path / "r4_turb_iso"
    app_tb = b1v.B1RangingApp(out_dir=tb_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    try:
        assert app_tb.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        app_tb.white_net_f32 = np.full((180, 180), 1000.0, dtype=np.float32)
        app_tb.white_net_f32.setflags(write=False)

        class _OneByteLidar:
            def status(self):
                return {"connected": True, "scanning": True}
            def collect_frames(self, n_frames=3, timeout=10.0):
                return {"ok": True, "frames": [b"\x01"]}
            def shutdown(self):
                pass
        if app_tb.lidar is not None:
            app_tb.lidar.shutdown()
        app_tb.lidar = _OneByteLidar()
        tb_res = app_tb.run_turb_bench(n_frames=6, min_interval_s=0.01)
        assert tb_res["ok"] is True
        assert tb_res["z_ref_m"] is None
    finally:
        app_tb.shutdown()
