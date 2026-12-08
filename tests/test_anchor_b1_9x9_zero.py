"""Unit and mock-Viewer integration tests for scripts/tools/anchor_b1_9x9_zero.py."""

from __future__ import annotations

import json
import pathlib
import sys
import threading

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "scripts" / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anchor_b1_9x9_zero as anz  # noqa: E402
import b1_9x9_core as core  # noqa: E402
import b1_9x9_ranging_viewer as b1v  # noqa: E402


def _make_blend_base_calib() -> dict:
    return {
        "estimator": "blend_fftbp_jf49",
        "blend_components": ["D_fft_bp_45v", "D_jf49"],
        "model_type": "linear_invz",
        "A_px_m": 38.4247,
        "C_px": -0.7581,
        "k_u_per_px": 0.00041016,
        "k_u2_per_px2": -2.8898e-07,
        "u0_px": 512.0,
        "all_estimators_lodo": {
            "D_fft_bp_45v": {
                "model_type": "linear_invz",
                "A_px_m": 38.4247,
                "C_px": -0.7581,
                "k_u_per_px": 0.00041016,
                "k_u2_per_px2": -2.8898e-07,
                "u0_px": 512.0,
            },
            "D_jf49": {
                "model_type": "linear_invz",
                "A_px_m": 39.513,
                "C_px": -0.724382,
                "k_u_per_px": 0.00036755,
                "k_u2_per_px2": -2.1324e-07,
                "u0_px": 512.0,
            },
            "D_2d_ecc": {
                "model_type": "linear_invz",
                "A_px_m": 39.0138,
                "C_px": -0.723384,
                "k_u_per_px": 0.00037,
                "k_u2_per_px2": -2.2e-07,
                "u0_px": 512.0,
            },
        },
    }


def _make_shot(
    sid: str,
    z_m: float,
    shift_fft_mpx: float,
    shift_jf_mpx: float,
    *,
    cx: float = 514.0,
    temp_c: float = 15.0,
    occluded: bool = False,
    roi_sat_px: int = 0,
    degraded: bool = False,
    n_clean: int = 12,
    n_frames: int = 12,
    base_calib: dict | None = None,
    include_ecc: bool = False,
) -> dict:
    cal = base_calib or _make_blend_base_calib()
    m_f = cal["all_estimators_lodo"]["D_fft_bp_45v"]
    m_j = cal["all_estimators_lodo"]["D_jf49"]
    du = cx - 512.0
    d_fft = m_f["A_px_m"] / z_m + m_f["C_px"] + (m_f["k_u_per_px"] * du + m_f["k_u2_per_px2"] * du * du) + shift_fft_mpx * 1e-3
    d_jf = m_j["A_px_m"] / z_m + m_j["C_px"] + (m_j["k_u_per_px"] * du + m_j["k_u2_per_px2"] * du * du) + shift_jf_mpx * 1e-3
    disps: dict = {"D_fft_bp_45v": round(d_fft, 6), "D_jf49": round(d_jf, 6)}
    if include_ecc:
        m_e = cal["all_estimators_lodo"]["D_2d_ecc"]
        disps["D_2d_ecc"] = round(m_e["A_px_m"] / z_m + m_e["C_px"] + (m_e["k_u_per_px"] * du + m_e["k_u2_per_px2"] * du * du) + shift_fft_mpx * 1e-3, 6)
    return {
        "id": sid,
        "lf_ok": True,
        "z_ref_m": z_m,
        "ref_source": "lidar_apd2",
        "occluded": occluded,
        "roi_sat_px": roi_sat_px,
        "sensor_temp_c": temp_c,
        "circle": {"cx": cx, "cy": 370.0, "r_in": 22.0},
        "disparities": disps,
        "temporal": {"n_frames": n_frames, "n_clean_strict": n_clean, "degraded_gate": degraded},
        "lidar": {"ok": True, "plane_rms_mm": 4.2, "occluded": occluded},
    }


def test_blend_anchor_mad_outlier_rejection_and_stale_submodel_pruning():
    """Verify 5-shot 95m anchor drops 1 pedestrian-wake MAD outlier, hits exact 0m at 95m, and prunes un-anchored D_2d_ecc."""
    base = _make_blend_base_calib()
    # True shift: +6.5 mpx (FFT-BP), +7.2 mpx (JF49); shot 4 has +13.0 mpx pedestrian-wake spike
    shots = [
        _make_shot("pos_001", 95.01, 6.2, 7.0, cx=515.0),
        _make_shot("pos_002", 95.00, 6.8, 7.5, cx=514.5),
        _make_shot("pos_003", 95.02, 6.4, 7.1, cx=513.8),
        _make_shot("pos_004", 95.01, 13.0, 14.2, cx=514.0),  # MAD outlier!
        _make_shot("pos_005", 94.99, 6.6, 7.2, cx=514.2),
    ]
    res = anz.compute_anchored_calib(base, shots)
    assert res["ok"] is True
    assert res["report"]["mad_dropped_ids"] == ["pos_004"]
    assert res["report"]["kept_ids"] == ["pos_001", "pos_002", "pos_003", "pos_005"]
    cal = res["calib"]
    assert "D_2d_ecc" not in cal["all_estimators_lodo"]  # un-anchored sub-model pruned!
    assert abs(res["report"]["self_verify_mean_err_m"]) < 0.005

    # Blind check at 100 m and 105 m with exact same +6.5 / +7.2 mpx shift -> < 0.05 m error!
    for z_test in (97.5, 100.0, 102.5, 105.0):
        s_te = _make_shot("te", z_test, 6.5, 7.2, cx=518.0, base_calib=base)
        z_hat, _ = core.predict_depth_m(cal, s_te["disparities"], s_te["circle"]["cx"])
        assert z_hat is not None and abs(z_hat - z_test) < 0.06


def test_quad_invz_exact_disparity_shift():
    """Verify quad_invz zero-point shift algebraically inverts to exact reference depth at anchor and across range."""
    base_q = {
        "estimator": "D_jf49",
        "model_type": "quad_invz",
        "A_px_m": 37.1745,
        "C_px": -0.696172,
        "p2": 0.00684544,
        "p1": 0.02938778,
        "p0": 0.01877967,
        "k_u_per_px": 0.00040136,
        "k_u2_per_px2": -2.6478e-07,
        "u0_px": 512.0,
    }
    # Construct exact quad_invz disparity at 95 m, shifted by +8.0 mpx
    d_base_95 = anz._expected_d_corr(base_q, 95.0, -0.30)
    shift_px = 0.008
    shots = []
    for i, noise in enumerate((-0.0003, 0.0, 0.0003, 0.0001)):
        cx = 516.0
        du = cx - 512.0
        d_raw = d_base_95 + shift_px + noise + (base_q["k_u_per_px"] * du + base_q["k_u2_per_px2"] * du * du)
        shots.append({
            "id": f"pos_{i+1:03d}",
            "lf_ok": True,
            "z_ref_m": 95.0,
            "ref_source": "manual",
            "occluded": False,
            "roi_sat_px": 0,
            "sensor_temp_c": 15.0,
            "circle": {"cx": cx, "cy": 370.0, "r_in": 22.0},
            "disparities": {"D_jf49": d_raw},
            "temporal": {"n_frames": 12, "n_clean_strict": 12, "degraded_gate": False},
        })
    res = anz.compute_anchored_calib(base_q, shots)
    assert res["ok"] is True
    cal_q = res["calib"]
    # Evaluate at 105 m with exact +8.0 mpx shift
    d_base_105 = anz._expected_d_corr(base_q, 105.0, -0.34)
    z_105, _ = core.predict_depth_m(cal_q, {"D_jf49": d_base_105 + shift_px}, 512.0)
    assert z_105 is not None and abs(z_105 - 105.0) < 0.05


def test_anchor_gates_reject_turbulence_wrong_tec_moved_target_and_thermal_ramp():
    """Verify every safety gate fails cleanly without emitting an invalid calib."""
    base = _make_blend_base_calib()

    # 1. High turbulence / walking disturbance (std > 1.5 mpx)
    turb = [
        _make_shot("pos_001", 95.0, 2.0, 2.0),
        _make_shot("pos_002", 95.0, 6.0, 6.0),
        _make_shot("pos_003", 95.0, 9.5, 9.5),
        _make_shot("pos_004", 95.0, 4.0, 4.0),
    ]
    r_turb = anz.compute_anchored_calib(base, turb)
    assert r_turb["ok"] is False and "std=" in r_turb["reason"]

    # 2. Wrong TEC setpoint jump (+32 mpx > 20 mpx)
    wrong_tec = [_make_shot(f"pos_{i+1:03d}", 95.0, 32.0 + 0.1 * i, 35.0 + 0.1 * i) for i in range(4)]
    r_tec = anz.compute_anchored_calib(base, wrong_tec)
    assert r_tec["ok"] is False and "jump=" in r_tec["reason"]

    # 3. Target moved mid-anchor (z spread 0.5 m > 0.15 m)
    moved = [
        _make_shot("pos_001", 95.0, 5.0, 5.0),
        _make_shot("pos_002", 95.5, 5.0, 5.0),
        _make_shot("pos_003", 95.0, 5.0, 5.0),
    ]
    r_mov = anz.compute_anchored_calib(base, moved)
    assert r_mov["ok"] is False and "anchor_target_moved" in r_mov["reason"]

    # 4. Sensor temperature actively drifting (span 1.2 C > 0.5 C)
    ramp = [
        _make_shot("pos_001", 95.0, 5.0, 5.0, temp_c=14.0),
        _make_shot("pos_002", 95.0, 5.1, 5.1, temp_c=14.6),
        _make_shot("pos_003", 95.0, 5.2, 5.2, temp_c=15.2),
    ]
    r_tmp = anz.compute_anchored_calib(base, ramp)
    assert r_tmp["ok"] is False and "sensor_temp_drifting" in r_tmp["reason"]

    # 5. Occluded / saturated / degraded / low-clean-frac shots filtered out -> insufficient clean shots
    dirty = [
        _make_shot("pos_001", 95.0, 5.0, 5.0, occluded=True),
        _make_shot("pos_002", 95.0, 5.0, 5.0, roi_sat_px=12),
        _make_shot("pos_003", 95.0, 5.0, 5.0, degraded=True),
        _make_shot("pos_004", 95.0, 5.0, 5.0, n_clean=8, n_frames=12),
        _make_shot("pos_005", 95.0, 5.0, 5.0),
    ]
    r_dir = anz.compute_anchored_calib(base, dirty)
    assert r_dir["ok"] is False and "insufficient_clean_shots(1<3)" in r_dir["reason"]


def test_live_anchor_mock_viewer_e2e_reload_and_clean_lifo_undo(tmp_path: pathlib.Path, monkeypatch):
    """End-to-end live mock Viewer test: captures 4 shots, anchors calib, hot-reloads SHA256, undoes ONLY anchor shots."""
    out_dir = tmp_path / "formal_session"
    cpath = tmp_path / "centers.npy"
    wpath = tmp_path / "white.npy"
    base_cal_p = tmp_path / "base_calib.json"
    out_cal_p = tmp_path / "anchored_calib.json"
    rep_p = tmp_path / "anchor_report.json"

    nr, nc, pitch = 20, 20, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    np.save(cpath, np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1).astype(np.float32))
    np.save(wpath, np.full((nr * pitch, nc * pitch), 1000.0, dtype=np.float32))

    base_cal = _make_blend_base_calib()
    base_cal["centers_path"] = str(cpath)
    base_cal["white_path"] = str(wpath)
    base_cal["exp_ms"] = 30
    base_cal_p.write_text(json.dumps(base_cal, indent=2), encoding="utf-8")

    app = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, calib_path=base_cal_p, mock=True)
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    vurl = f"http://127.0.0.1:{srv.server_address[1]}"

    # Patch measure_b1_lf_station inside core so fast 1-frame mock captures emit synthetic 95 m +6 mpx shifted readings
    shot_no = {"k": 0}
    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        shot_no["k"] += 1
        k = shot_no["k"]
        s = _make_shot(f"f{k}", 95.0, 6.0 + 0.1 * k, 6.5 + 0.1 * k, cx=513.0, base_calib=base_cal)
        return {
            "ok": True,
            "reason": "",
            "circle": s["circle"],
            "disparities": s["disparities"],
            "roi_sat_px": 0,
            "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # Must refuse overwriting base_calib in place
        with pytest.raises(ValueError):
            anz.run_live_anchor(vurl, base_cal_p, base_cal_p, n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0)

        res = anz.run_live_anchor(
            vurl,
            base_cal_p,
            out_cal_p,
            report_path=rep_p,
            n_shots=4,
            mode="fast",
            interval_s=0.0,
            manual_ref_m=95.0,
            sleep_fn=lambda _s: None,
        )
        assert res["ok"] is True
        assert out_cal_p.is_file() and rep_p.is_file()
        assert app.calib_sha256 == res["out_calib_sha256"]
        assert app.calib_path == out_cal_p.resolve()
        # Formal Viewer must be completely clean (0 records) after LIFO cleanup of anchor shots!
        assert app.records == []
        assert app.status()["summary"]["n"] == 0
        assert res["report"]["cleanup_warnings"] == []
        # Next live formal shot at 95 m must now predict ~95.0 m (error < 0.1 m)!
        formal = app.capture_and_measure(manual_ref_m=95.0, mode="fast")
        assert formal["ok"] is True
        assert abs(formal["record"]["error_m"]) < 0.15
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""

        # Now that Viewer has 1 formal record, run_live_anchor without --allow-nonempty must refuse!
        refused = anz.run_live_anchor(vurl, base_cal_p, tmp_path / "a2.json", n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0)
        assert refused["ok"] is False and "existing_records" in refused["reason"]
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_live_anchor_preserves_fresh_white_fails_fast_without_lidar_and_cli_offline(tmp_path: pathlib.Path, monkeypatch):
    """Verify: (1) fails fast when LiDAR off & no manual_ref_m; (2) preserves fresh paired white on reload; (3) offline CLI exit codes."""
    out_dir = tmp_path / "white_keep"
    cpath = tmp_path / "centers_old.npy"
    wpath_old = tmp_path / "white_old.npy"
    base_cal_p = tmp_path / "base_calib.json"
    out_cal_p = tmp_path / "anchored_calib.json"

    nr, nc, pitch = 20, 20, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    centers_arr = np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1).astype(np.float32)
    np.save(cpath, centers_arr)
    np.save(wpath_old, np.full((nr * pitch, nc * pitch), 1000.0, dtype=np.float32))

    # Create a fresh paired white folder simulating user clicking "拍白场" after startup
    wdir_new = out_dir / "white_paired"
    wdir_new.mkdir(parents=True, exist_ok=True)
    wpath_new = wdir_new / "white_net_f32.npy"
    cpath_new = wdir_new / "mla_centers_refined.npy"
    np.save(wpath_new, np.full((nr * pitch, nc * pitch), 1400.0, dtype=np.float32))
    np.save(cpath_new, centers_arr)

    base_cal = _make_blend_base_calib()
    base_cal["centers_path"] = str(cpath)
    base_cal["white_path"] = str(wpath_old)
    base_cal["lodo_summary"] = {"C_px": -0.7581}
    base_cal_p.write_text(json.dumps(base_cal, indent=2), encoding="utf-8")

    # Start Viewer WITHOUT LiDAR
    app = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, calib_path=base_cal_p, use_lidar=False, mock=True)
    # Simulate fresh white captured after startup (matching real capture_white_field updating both white & centers)
    app.white_path = wpath_new
    app.white_src = str(wpath_new)
    app.centers_path = cpath_new
    w_arr = np.load(wpath_new).astype(np.float32)
    w_arr.setflags(write=False)
    app.white_net_f32 = w_arr

    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    vurl = f"http://127.0.0.1:{srv.server_address[1]}"

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)
    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        # 1. Fail fast when LiDAR is off and no manual_ref_m given
        r_nl = anz.run_live_anchor(vurl, base_cal_p, out_cal_p, n_shots=3, mode="fast", interval_s=0.0)
        assert r_nl["ok"] is False and "lidar_not_scanning" in r_nl["reason"]

        # 2. With manual_ref_m, fresh paired white & refined centers MUST be preserved in anchored calib & reloaded Viewer!
        r_ok = anz.run_live_anchor(vurl, base_cal_p, out_cal_p, n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None)
        assert r_ok["ok"] is True
        saved = json.loads(out_cal_p.read_text(encoding="utf-8"))
        assert saved["white_path"] == str(wpath_new)
        assert saved["centers_path"] == str(cpath_new)
        assert "lodo_summary" not in saved and "base_lodo_summary" in saved
        assert app.white_path == wpath_new
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 3. Offline CLI mode (--from-dir) returns 0 on valid records and 2 on failing gates
    off_dir = tmp_path / "offline_rec"
    off_dir.mkdir()
    good_shots = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_cal) for i in range(4)]
    (off_dir / "records.json").write_text(json.dumps(good_shots), encoding="utf-8")
    rc_ok = anz.main(["--base-calib", str(base_cal_p), "--from-dir", str(off_dir), "--out-calib", str(tmp_path / "off_out.json")])
    assert rc_ok == 0 and (tmp_path / "off_out.json").is_file()
    rc_bad = anz.main(["--base-calib", str(base_cal_p), "--from-dir", str(off_dir), "--out-calib", str(tmp_path / "off_bad.json"), "--max-jump-mpx", "2.0"])
    assert rc_bad == 2 and not (tmp_path / "off_bad.json").exists()


def _make_mock_viewer_env(tmp_path: pathlib.Path, *, exp_ms: int = 30, with_calib: bool = True, est_override: dict | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "session"
    cpath = tmp_path / "centers.npy"
    wpath = tmp_path / "white.npy"
    base_cal_p = tmp_path / "base_calib.json"
    nr, nc, pitch = 20, 20, 9
    cy_g, cx_g = np.mgrid[0:nr, 0:nc].astype(np.float64)
    np.save(cpath, np.stack([cy_g * pitch + 4.0, cx_g * pitch + 4.0], axis=-1).astype(np.float32))
    np.save(wpath, np.full((nr * pitch, nc * pitch), 1000.0, dtype=np.float32))

    base_cal = est_override if est_override is not None else _make_blend_base_calib()
    base_cal["centers_path"] = str(cpath)
    base_cal["white_path"] = str(wpath)
    base_cal["exp_ms"] = exp_ms
    base_cal_p.write_text(json.dumps(base_cal, indent=2), encoding="utf-8")

    app = b1v.B1RangingApp(
        out_dir=out_dir,
        exp_ms=exp_ms,
        lf_frames=1,
        lidar_frames=1,
        calib_path=base_cal_p if with_calib else None,
        centers_path=cpath,
        white_path=wpath,
        use_lidar=False,
        mock=True,
    )
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    vurl = f"http://127.0.0.1:{srv.server_address[1]}"
    return app, srv, th, vurl, base_cal, base_cal_p, cpath, wpath


def test_r1_p0_concurrent_formal_shot_protected_and_id_never_reused(tmp_path: pathlib.Path, monkeypatch):
    """P0 regression: UUID-guarded undo never deletes concurrent formal shot, undone IDs never repeat, reload blocked."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    out_cal_p = tmp_path / "out_cal.json"
    rep_p = tmp_path / "rep.json"

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # 1. Verify _next_station_id() never reuses an undone station ID
        c1 = app.capture_and_measure(manual_ref_m=95.0, mode="fast")
        assert c1["ok"] is True and c1["record"]["id"] == "pos_001"
        ok_fl, _ = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True
        # Wrong UUID must be rejected atomically without touching pos_001
        bad_u = app.undo_last(expected_id="pos_001", expected_capture_uuid="wrong-uuid")
        assert bad_u["ok"] is False and "undo_uuid_mismatch" in bad_u["error"]
        assert len(app.records) == 1
        # Correct UUID undoes pos_001
        ok_u = app.undo_last(expected_id="pos_001", expected_capture_uuid=c1["record"]["capture_uuid"])
        assert ok_u["ok"] is True and ok_u["removed"] == "pos_001"
        assert app._next_station_id() == "pos_002"

        # 2. Layer 1 (server-side anchor session): concurrent formal shot during anchor/cleanup MUST be rejected 409!
        formal_attempt: dict = {}
        orig_post = anz._http_post_json
        injected = {"done": False}

        def _post_with_concurrent_formal(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/seal") and not injected["done"]:
                injected["done"] = True
                # Formal UI shot (no anchor_token) attempted mid-anchor MUST be rejected with 409!
                formal_attempt["res"] = app.capture_and_measure(manual_ref_m=97.5, mode="fast")
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _post_with_concurrent_formal)
        res = anz.run_live_anchor(
            vurl,
            base_cal_p,
            out_cal_p,
            report_path=rep_p,
            n_shots=3,
            mode="fast",
            interval_s=0.0,
            manual_ref_m=95.0,
            sleep_fn=lambda _s: None,
        )
        assert formal_attempt["res"]["ok"] is False and "锚定会话" in formal_attempt["res"]["error"]
        assert res["ok"] is True
        assert app.records == []
        assert app.calib_sha256 == res["out_calib_sha256"]
        assert app.status()["anchor_session_active"] is False

        # 3. Layer 2 (defense-in-depth): if an unexpected record somehow exists before reload, reload is blocked & record intact
        out_cal_p2 = tmp_path / "out_cal_2.json"
        rep_p2 = tmp_path / "rep_2.json"
        sneaky_injected = {"done": False}

        def _post_inject_tail_directly(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/seal") and not sneaky_injected["done"]:
                sneaky_injected["done"] = True
                with app.lock:
                    app.records.append({"id": "pos_999", "capture_uuid": "formal-tail-uuid", "z_ref_m": 97.5})
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _post_inject_tail_directly)
        res2 = anz.run_live_anchor(
            vurl,
            base_cal_p,
            out_cal_p2,
            report_path=rep_p2,
            n_shots=3,
            mode="fast",
            interval_s=0.0,
            manual_ref_m=95.0,
            sleep_fn=lambda _s: None,
        )
        assert res2["ok"] is False and "unexpected_records_before_reload" in res2["reason"]
        assert not out_cal_p2.exists()
        assert app.records[-1]["capture_uuid"] == "formal-tail-uuid"
        assert app.status()["anchor_session_active"] is False
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r1_p1_keyboard_interrupt_and_timeout_cleanup_orphaned_shots(tmp_path: pathlib.Path, monkeypatch):
    """P1 regression: KeyboardInterrupt and client capture timeout still clean up orphaned anchor shots and write report."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    out_cal_p = tmp_path / "out_ki.json"
    rep_ki = tmp_path / "rep_ki.json"
    rep_to = tmp_path / "rep_to.json"

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # 1. KeyboardInterrupt after 2 shots -> cleans up BOTH shots via capture_uuid and writes report
        sleeps = {"n": 0}
        def _interrupt_on_2(_s: float):
            sleeps["n"] += 1
            if sleeps["n"] == 2:
                raise KeyboardInterrupt("user ctrl-c")

        with pytest.raises(KeyboardInterrupt):
            anz.run_live_anchor(
                vurl,
                base_cal_p,
                out_cal_p,
                report_path=rep_ki,
                n_shots=4,
                mode="fast",
                interval_s=1.0,
                manual_ref_m=95.0,
                sleep_fn=_interrupt_on_2,
            )
        assert app.records == []
        assert not out_cal_p.exists()
        assert rep_ki.is_file()
        rep_data = json.loads(rep_ki.read_text(encoding="utf-8"))
        assert "KeyboardInterrupt" in rep_data.get("aborted_by", "")
        assert rep_data.get("cleanup_warnings") == []

        # 2. Client timeout AFTER Viewer actually accepted shot 3 -> orphaned shot 3 still cleaned up by capture_uuid!
        orig_post = anz._http_post_json
        cap_count = {"n": 0}

        def _timeout_after_capture(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/capture"):
                cap_count["n"] += 1
                code, res = orig_post(url, payload, timeout=timeout)
                if cap_count["n"] == 3:
                    raise TimeoutError("simulated read timeout after viewer accepted capture")
                return code, res
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _timeout_after_capture)
        r_to = anz.run_live_anchor(
            vurl,
            base_cal_p,
            tmp_path / "out_to.json",
            report_path=rep_to,
            n_shots=3,
            min_valid_shots=3,
            mode="fast",
            interval_s=0.0,
            manual_ref_m=95.0,
            sleep_fn=lambda _s: None,
        )
        assert r_to["ok"] is False and "insufficient_clean_shots" in r_to["reason"]
        assert app.records == []  # shot 3 was NOT orphaned!
        assert r_to["report"]["cleanup_warnings"] == []
        assert rep_to.is_file()
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r1_p1_assets_consistency_preload_clobber_and_reload_sha_reconcile(tmp_path: pathlib.Path, monkeypatch):
    """P1 regressions: asset uniformity, no preload white clobber, single-read expected_sha256, lost-response reconcile."""
    base = _make_blend_base_calib()
    base["exp_ms"] = 30
    base["white_path"] = str(tmp_path / "white_a.npy")
    base["dark_path"] = str(tmp_path / "dark_30.npy")

    # 1. Mixed white_src / dark_src / uniform_fallback / exp_ms mismatch all rejected
    s_mix_w = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for i, s in enumerate(s_mix_w):
        s["white_src"] = str(tmp_path / ("white_a.npy" if i < 2 else "white_b.npy"))
    r_mw = anz.compute_anchored_calib(base, s_mix_w)
    assert r_mw["ok"] is False and "mixed_white_src" in r_mw["reason"]

    s_mix_d = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for i, s in enumerate(s_mix_d):
        s["dark_src"] = str(tmp_path / ("dark_30.npy" if i < 2 else "dark_50.npy"))
    r_md = anz.compute_anchored_calib(base, s_mix_d)
    assert r_md["ok"] is False and "mixed_dark_src" in r_md["reason"]

    s_uf = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for s in s_uf:
        s["white_src"] = "uniform_fallback"
    r_uf = anz.compute_anchored_calib(base, s_uf)
    assert r_uf["ok"] is False and "insufficient_clean_shots" in r_uf["reason"]

    s_exp = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for s in s_exp:
        s["exp_ms"] = 50
    r_exp = anz.compute_anchored_calib(base, s_exp)
    assert r_exp["ok"] is False and "insufficient_clean_shots" in r_exp["reason"]

    # 2. Live Viewer: single-read expected_sha256 mismatch refuses BEFORE mutating live state + no preload white clobber
    alt_cal = {
        "estimator": "D_jf49",
        "model_type": "linear_invz",
        "A_px_m": 39.513,
        "C_px": -0.724382,
        "k_u_per_px": 0.00036755,
        "k_u2_per_px2": -2.1324e-07,
        "u0_px": 512.0,
    }
    app, srv, th, vurl, _, alt_cal_p, cpath, wpath = _make_mock_viewer_env(tmp_path / "v1", est_override=alt_cal)
    blend_p = tmp_path / "v1" / "blend_base.json"
    blend_cal = _make_blend_base_calib()
    blend_cal["centers_path"] = str(cpath)
    blend_cal["white_path"] = str(wpath)
    blend_cal["exp_ms"] = 30
    blend_p.write_text(json.dumps(blend_cal, indent=2), encoding="utf-8")

    # Simulate a freshly captured white on live Viewer differing from blend_cal["white_path"]
    fresh_w = tmp_path / "v1" / "white_fresh.npy"
    fresh_arr = np.full((180, 180), 1200.0, dtype=np.float32)
    np.save(fresh_w, fresh_arr)
    fresh_arr.setflags(write=False)
    app.white_path = fresh_w
    app.white_src = str(fresh_w)
    app.white_net_f32 = fresh_arr
    orig_sha = app.calib_sha256

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # Direct reload_calib with wrong expected_sha256 must fail BEFORE swapping live state!
        code_bad, res_bad = anz._http_post_json(
            f"{vurl}/api/reload_calib",
            {"calib_path": str(blend_p), "expected_sha256": "0" * 64},
        )
        assert code_bad == 409 and res_bad["ok"] is False and "calib_sha256_mismatch" in res_bad["error"]
        assert app.calib_sha256 == orig_sha and app.white_path == fresh_w

        # Mismatched estimator refused by default
        r_mm = anz.run_live_anchor(vurl, blend_p, tmp_path / "v1" / "out.json", n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0)
        assert r_mm["ok"] is False and "viewer_calib_mismatch" in r_mm["reason"]
        assert app.white_path == fresh_w

        # Even with allow_preload_base=True, must REFUSE to clobber freshly captured white!
        r_clob = anz.run_live_anchor(
            vurl, blend_p, tmp_path / "v1" / "out2.json", n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, allow_preload_base=True,
        )
        assert r_clob["ok"] is False and "refuse_preload_would_clobber_live_white" in r_clob["reason"]
        assert app.white_path == fresh_w

        # 3. Lost HTTP reload response after Viewer already loaded out_sha -> reconciles via /api/status!
        def _fake_station(raw_stack, lat, dark, white, **kwargs):
            s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=blend_cal)
            return {
                "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
            }, np.zeros((20, 20), dtype=np.float32)

        monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
        # Switch Viewer to no-calib mode (so it runs all estimators while keeping fresh_w!)
        with app.lock:
            app.calib = None
            app.calib_sha256 = ""
            app.calib_path = None
        orig_post = anz._http_post_json

        def _drop_reload_reply(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/reload_calib"):
                raise TimeoutError("simulated lost HTTP response after server applied reload")
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _drop_reload_reply)
        out_rec = tmp_path / "v1" / "out_reconciled.json"
        rep_rec = tmp_path / "v1" / "rep_reconciled.json"
        r_rec = anz.run_live_anchor(
            vurl, blend_p, out_rec, report_path=rep_rec, n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_rec["ok"] is True
        assert r_rec["report"]["reload_status"] == "verified_via_status_after_http_error"
        assert app.calib_sha256 == r_rec["out_calib_sha256"]
        assert app.white_path == fresh_w
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r1_p1_path_collision_protection(tmp_path: pathlib.Path):
    """P1 regression: --report cannot overwrite --base-calib, --out-calib, or offline records.json."""
    base_cal_p = tmp_path / "base.json"
    base_cal = _make_blend_base_calib()
    orig_base_txt = json.dumps(base_cal, indent=2)
    base_cal_p.write_text(orig_base_txt, encoding="utf-8")

    off_dir = tmp_path / "off"
    off_dir.mkdir()
    rec_p = off_dir / "records.json"
    shots = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_cal) for i in range(4)]
    orig_rec_txt = json.dumps(shots)
    rec_p.write_text(orig_rec_txt, encoding="utf-8")

    # 1. --report == --base-calib (even when gate would fail!) must exit 2 and leave base.json intact
    rc1 = anz.main([
        "--base-calib", str(base_cal_p), "--from-dir", str(off_dir),
        "--out-calib", str(tmp_path / "o1.json"), "--report", str(base_cal_p), "--max-jump-mpx", "1.0",
    ])
    assert rc1 == 2 and base_cal_p.read_text(encoding="utf-8") == orig_base_txt

    # 2. --report == --out-calib must exit 2 and create neither
    o2 = tmp_path / "o2.json"
    rc2 = anz.main(["--base-calib", str(base_cal_p), "--from-dir", str(off_dir), "--out-calib", str(o2), "--report", str(o2)])
    assert rc2 == 2 and not o2.exists()

    # 3. --report == records.json must exit 2 and leave records.json untouched
    rc3 = anz.main(["--base-calib", str(base_cal_p), "--from-dir", str(off_dir), "--out-calib", str(tmp_path / "o3.json"), "--report", str(rec_p)])
    assert rc3 == 2 and rec_p.read_text(encoding="utf-8") == orig_rec_txt


def test_r1_p1_quad_invz_zero_disc_wrong_branch_and_foldover_rejected():
    """P1 regression: degenerate / wrong-branch / fold-over quad_invz calibrations are strictly rejected."""
    # 1. Zero discriminant exactly at z = 95 m (vertex touches 1/95)
    invz_95 = 1.0 / 95.0
    q_zero_disc = {
        "estimator": "D_jf49",
        "model_type": "quad_invz",
        "p2": 0.5,
        "p1": 0.0,
        "p0": invz_95,
        "u0_px": 512.0,
    }
    with pytest.raises(ValueError):
        anz._expected_d_corr(q_zero_disc, 95.0, 0.0)

    # 2. Tight fold-over parabola: vertex sits just 8 mpx from 95 m root, so 105 m falls past the vertex!
    # invz = p2 * (d - dv)^2 + invz_v with dv = -0.30, p2 = 20.0, invz_v = 1/95 - 20*(0.008)^2 = 0.009246
    # Wait: 1/105 = 0.009524 > 0.009246, vertex only 8 mpx away from 95 m -> vertex clearance & branch check reject!
    dv = -0.30
    p2 = 20.0
    invz_v = invz_95 - p2 * (0.008 ** 2)
    q_fold = {
        "estimator": "D_jf49",
        "model_type": "quad_invz",
        "p2": p2,
        "p1": -2.0 * p2 * dv,
        "p0": p2 * dv * dv + invz_v,
        "u0_px": 512.0,
    }
    # Shot near negative-slope branch (d = dv - 0.008 + 0.0062 = -0.3018) rejected at inversion
    with pytest.raises(ValueError, match="wrong_branch"):
        anz._expected_d_corr(q_fold, 95.0, dv - 0.008 + 0.0062)

    # Even on positive-slope branch at 95 m, vertex is only 8 mpx away (< 50 mpx margin) -> post-shift check rejects!
    shots_fold = [
        {
            "id": f"pos_{i+1:03d}", "lf_ok": True, "z_ref_m": 95.0, "ref_source": "manual",
            "occluded": False, "roi_sat_px": 0, "sensor_temp_c": 15.0,
            "circle": {"cx": 512.0, "cy": 370.0, "r_in": 22.0},
            "disparities": {"D_jf49": dv + 0.008 + 0.002 + 1e-4 * i},
            "temporal": {"n_frames": 12, "n_clean_strict": 12, "degraded_gate": False},
        }
        for i in range(4)
    ]
    r_fold = anz.compute_anchored_calib(q_fold, shots_fold)
    assert r_fold["ok"] is False and "shifted_model_invalid" in r_fold["reason"]


def test_r1_p1_qc_duplicates_missing_fields_manual_lidar_motion_and_pre_mad_temp():
    """P1 regression: duplicate IDs, missing n_clean_strict/lidar RMS, manual-ref LiDAR move, pre-MAD temp ramp."""
    base = _make_blend_base_calib()

    # 1. Duplicate station IDs rejected upfront
    dup = [_make_shot("pos_001", 95.0, 5.0, 5.5, base_calib=base) for _ in range(4)]
    r_dup = anz.compute_anchored_calib(base, dup)
    assert r_dup["ok"] is False and "duplicate_station_ids" in r_dup["reason"]

    # 2. Missing n_clean_strict when n_frames == 12 rejected
    miss_nc = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for s in miss_nc:
        s["temporal"].pop("n_clean_strict")
    r_nc = anz.compute_anchored_calib(base, miss_nc)
    assert r_nc["ok"] is False and "insufficient_clean_shots" in r_nc["reason"]
    assert "missing_n_clean_strict" in r_nc["report"]["per_shot"][0]["reject_reasons"]

    # 3. Missing lidar.plane_rms_mm when ref_source == lidar_apd2 rejected
    miss_rms = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for s in miss_rms:
        s["lidar"].pop("plane_rms_mm")
    r_rms = anz.compute_anchored_calib(base, miss_rms)
    assert r_rms["ok"] is False and "insufficient_clean_shots" in r_rms["reason"]
    assert "missing_lidar_plane_rms" in r_rms["report"]["per_shot"][0]["reject_reasons"]

    # 4. --manual-ref-m MUST NOT mask a 0.40 m target move recorded by LiDAR z_apd2_m
    moved_lid = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0, 5.5, base_calib=base) for i in range(4)]
    for i, s in enumerate(moved_lid):
        s["lidar"]["z_apd2_m"] = 95.0 + (0.40 if i == 2 else 0.0)
    r_ml = anz.compute_anchored_calib(base, moved_lid, manual_ref_m=95.0)
    assert r_ml["ok"] is False and "anchor_target_moved_lidar" in r_ml["reason"]

    # 5. Pre-MAD temperature span: shot 5 has BOTH +0.8 C thermal ramp AND disparity MAD outlier -> still rejected!
    ramp_mad = [
        _make_shot("pos_001", 95.0, 5.0, 5.5, temp_c=15.0, base_calib=base),
        _make_shot("pos_002", 95.0, 5.1, 5.6, temp_c=15.1, base_calib=base),
        _make_shot("pos_003", 95.0, 5.0, 5.5, temp_c=15.2, base_calib=base),
        _make_shot("pos_004", 95.0, 5.1, 5.6, temp_c=15.3, base_calib=base),
        _make_shot("pos_005", 95.0, 14.0, 14.5, temp_c=15.8, base_calib=base),  # MAD outlier + 0.8 C hotter!
    ]
    r_rm = anz.compute_anchored_calib(base, ramp_mad)
    assert r_rm["ok"] is False and "sensor_temp_drifting" in r_rm["reason"]
    assert r_rm["report"]["gates"]["sensor_temp_c_span_pre_mad"] == 0.8


def test_r1_p2_optional_submodel_ptp_stale_lodo_rename_and_self_verify_max_residual():
    """P2 regression: secondary sub-model ptp > 3.0 mpx dropped, lodo_* keys renamed to base_lodo_*, max abs err reported."""
    base = _make_blend_base_calib()
    base["all_estimators_lodo"]["D_fft_bp_45v"]["lodo_rmse_m"] = 0.41
    base["all_estimators_lodo"]["D_2d_ecc"]["lodo_rmse_m"] = 0.45

    # Case A: D_2d_ecc has std=1.39 mpx <= 1.5 but ptp=3.2 mpx > 3.0 -> MUST be dropped!
    shots_hi_ptp = []
    ecc_shifts = [3.4, 5.0, 5.0, 6.6]  # std = 1.306 <= 1.5, ptp = 3.2 > 3.0!
    for i, es in enumerate(ecc_shifts):
        s = _make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base, include_ecc=True)
        m_e = base["all_estimators_lodo"]["D_2d_ecc"]
        du = s["circle"]["cx"] - 512.0
        s["disparities"]["D_2d_ecc"] = round(m_e["A_px_m"] / 95.0 + m_e["C_px"] + (m_e["k_u_per_px"] * du + m_e["k_u2_per_px2"] * du * du) + es * 1e-3, 6)
        shots_hi_ptp.append(s)
    r_drop = anz.compute_anchored_calib(base, shots_hi_ptp)
    assert r_drop["ok"] is True
    assert "D_2d_ecc" not in r_drop["calib"]["all_estimators_lodo"]
    # Verify stale lodo_rmse_m renamed to base_lodo_rmse_m inside kept sub-model!
    assert "lodo_rmse_m" not in r_drop["calib"]["all_estimators_lodo"]["D_fft_bp_45v"]
    assert r_drop["calib"]["all_estimators_lodo"]["D_fft_bp_45v"]["base_lodo_rmse_m"] == 0.41

    # Case B: D_2d_ecc stable (ptp=0.6 mpx) -> kept with base_lodo_rmse_m; verify self_verify_max_abs_err_m & per_estimator!
    shots_ok = [
        _make_shot("pos_001", 95.0, 4.0, 4.5, base_calib=base, include_ecc=True),
        _make_shot("pos_002", 95.0, 5.0, 5.5, base_calib=base, include_ecc=True),
        _make_shot("pos_003", 95.0, 6.0, 6.5, base_calib=base, include_ecc=True),
    ]
    r_ok = anz.compute_anchored_calib(base, shots_ok)
    assert r_ok["ok"] is True
    assert "D_2d_ecc" in r_ok["calib"]["all_estimators_lodo"]
    assert "lodo_rmse_m" not in r_ok["calib"]["all_estimators_lodo"]["D_2d_ecc"]
    assert r_ok["calib"]["all_estimators_lodo"]["D_2d_ecc"]["base_lodo_rmse_m"] == 0.45
    assert r_ok["report"]["self_verify_max_abs_err_m"] > 0.15  # single-shot +-1 mpx residual is ~0.23 m, explicitly surfaced!
    assert abs(r_ok["report"]["self_verify_mean_err_m"]) < 0.01
    assert set(r_ok["report"]["self_verify_per_estimator"].keys()) == {"D_fft_bp_45v", "D_jf49"}
    assert "checks_applied" in r_ok["report"]["gates"] and "missing_telemetry" in r_ok["report"]["gates"]


def test_r2_p0_session_isolation_blocks_formal_before_reload_and_stalled_anchor_after_seal(tmp_path: pathlib.Path, monkeypatch):
    """R2 P0 regression: (1) formal shot between cleanup & reload is blocked; (2) late/stalled anchor shot after seal/end is rejected."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    out_cal_p = tmp_path / "out_r2_p0.json"
    rep_p = tmp_path / "rep_r2_p0.json"

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        captured_token: dict = {}
        formal_before_reload: dict = {}
        late_anchor_after_seal: dict = {}
        orig_post = anz._http_post_json

        def _intercept_post(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin"):
                code, resp = orig_post(url, payload, timeout=timeout)
                captured_token["tok"] = resp.get("anchor_token")
                return code, resp
            if url.endswith("/api/reload_calib"):
                # Right after cleanup & seal, BEFORE reload_calib:
                # (a) Formal 97.5 m UI shot (no token) MUST be rejected with 409!
                c_f, r_f = orig_post(f"{vurl}/api/capture", {"mode": "fast", "manual_ref_m": 97.5})
                formal_before_reload["code"] = c_f
                formal_before_reload["res"] = r_f
                # (b) Stalled anchor shot arriving with anchor_token AFTER seal MUST be rejected with 409!
                c_l, r_l = orig_post(
                    f"{vurl}/api/capture",
                    {"mode": "fast", "manual_ref_m": 95.0, "capture_uuid": "stalled-shot-4", "anchor_token": captured_token["tok"]},
                )
                late_anchor_after_seal["code"] = c_l
                late_anchor_after_seal["res"] = r_l
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _intercept_post)
        res = anz.run_live_anchor(
            vurl, base_cal_p, out_cal_p, report_path=rep_p, n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert res["ok"] is True
        assert formal_before_reload["code"] == 409 and formal_before_reload["res"]["ok"] is False
        assert late_anchor_after_seal["code"] == 409 and "wrong_phase" in late_anchor_after_seal["res"]["error"]
        assert app.records == []
        assert app.calib_sha256 == res["out_calib_sha256"]

        # (c) Stalled anchor shot arriving even AFTER /api/anchor/end MUST also be rejected with 409!
        c_post_end, r_post_end = orig_post(
            f"{vurl}/api/capture",
            {"mode": "fast", "manual_ref_m": 95.0, "capture_uuid": "stalled-post-end", "anchor_token": captured_token["tok"]},
        )
        assert c_post_end == 409 and "inactive_or_expired" in r_post_end["error"]
        assert app.records == []

        # (d) Now formal UI shot succeeds and is stamped with the NEW anchored calib_sha256!
        c_ok, r_ok = orig_post(f"{vurl}/api/capture", {"mode": "fast", "manual_ref_m": 97.5})
        assert c_ok == 200 and r_ok["ok"] is True
        assert r_ok["record"]["calib_sha256"] == res["out_calib_sha256"]
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r2_p1_live_report_cannot_overwrite_viewer_records_json(tmp_path: pathlib.Path, monkeypatch):
    """R2 P1 regression: live --report targeting Viewer's records.json must refuse BEFORE _fail_early touches disk."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c1 = app.capture_and_measure(manual_ref_m=97.5, mode="fast")
        assert c1["ok"] is True
        ok_fl, _ = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True
        rec_path = app.out_dir / "records.json"
        orig_records_txt = rec_path.read_text(encoding="utf-8")
        assert isinstance(json.loads(orig_records_txt), list)

        with pytest.raises(ValueError, match="reserved Viewer session file|protected"):
            anz.run_live_anchor(
                vurl, base_cal_p, tmp_path / "out.json", report_path=rec_path, n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            )
        # Formal records.json MUST still be an untouched list!
        assert rec_path.read_text(encoding="utf-8") == orig_records_txt
        rc_cli = anz.main([
            "--viewer-url", vurl, "--base-calib", str(base_cal_p),
            "--out-calib", str(tmp_path / "out_cli.json"), "--report", str(rec_path),
            "--n-shots", "3", "--mode", "fast", "--interval-s", "0", "--manual-ref-m", "95.0",
        ])
        assert rc_cli == 2 and rec_path.read_text(encoding="utf-8") == orig_records_txt
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r2_p1_same_path_white_content_swap_fallback_mode_and_missing_offline_assets(tmp_path: pathlib.Path, monkeypatch):
    """R2 P1 regression: (1) same-path white array swap rejected via white_sha256; (2) fallback clears base paths; (3) nonexistent asset paths rejected."""
    # 1. Live shots with identical white_src path but swapped white array content (1000 vs 1400) -> rejected via white_sha256!
    app, srv, th, vurl, base_cal, base_cal_p, cpath, wpath = _make_mock_viewer_env(tmp_path / "swap")
    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        shot_recs = []
        for idx in range(3):
            if idx == 1:
                new_w = np.full((180, 180), 1400.0, dtype=np.float32)
                new_w.setflags(write=False)
                with app.lock:
                    app.white_net_f32 = new_w  # SAME app.white_src path, DIFFERENT content!
            r = app.capture_and_measure(manual_ref_m=95.0, mode="fast")
            assert r["ok"] is True
            shot_recs.append(r["record"])
        assert len({r["white_src"] for r in shot_recs}) == 1
        assert len({r["white_sha256"] for r in shot_recs}) == 2
        res_swap = anz.compute_anchored_calib(base_cal, shot_recs, manual_ref_m=95.0)
        assert res_swap["ok"] is False and "mixed_white_sha256" in res_swap["reason"]

        # 2. Fallback opt-in MUST NOT leak base white_path / dark_path, and reloading clears Viewer white_net_f32!
        base_fb = _make_blend_base_calib()
        base_fb["white_path"] = str(wpath)
        base_fb["centers_path"] = str(cpath)
        base_fb["dark_path"] = str(wpath)  # pretend real dark path on base
        shots_fb = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_fb) for i in range(4)]
        for s in shots_fb:
            s["white_src"] = "uniform_fallback"
            s["dark_src"] = "scalar_94.5_fallback"
        res_fb = anz.compute_anchored_calib(base_fb, shots_fb, allow_uniform_white=True, allow_dark_fallback=True)
        assert res_fb["ok"] is True
        cal_fb = res_fb["calib"]
        assert "white_path" not in cal_fb and cal_fb["white_mode"] == "uniform_fallback"
        assert "dark_path" not in cal_fb and cal_fb["dark_mode"] == "scalar_94.5_fallback"
        fb_p = tmp_path / "swap" / "cal_fb.json"
        fb_p.write_text(json.dumps(cal_fb), encoding="utf-8")
        ok_fl, _ = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True
        rl_fb = app.load_calib_file(fb_p)
        assert rl_fb["ok"] is True
        assert app.white_net_f32 is None and app.dark_src == "scalar_94.5_fallback"
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 3. Offline nonexistent asset paths MUST be rejected by default!
    base_miss = _make_blend_base_calib()
    shots_miss = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_miss) for i in range(4)]
    for s in shots_miss:
        s["white_src"] = str(tmp_path / "no_such_white.npy")
        s["centers_src"] = str(tmp_path / "no_such_centers.npy")
        s["dark_src"] = str(tmp_path / "no_such_dark.npy")
    r_miss = anz.compute_anchored_calib(base_miss, shots_miss)
    assert r_miss["ok"] is False and "missing_white_path_file" in r_miss["reason"]


def test_r2_p1_slow_reload_reconciles_in_progress_and_reports_indeterminate(tmp_path: pathlib.Path, monkeypatch):
    """R2 P1 regression: HTTP timeout during slow asset rebuild waits for reload_state or reports indeterminate (never false failed)."""
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    orig_build = app._build_optical_assets

    def _slow_build(*args, **kwargs):
        _time.sleep(0.35)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(app, "_build_optical_assets", _slow_build)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json

        def _timeout_reload_fast(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/reload_calib"):
                return orig_post(url, payload, timeout=0.08)  # fires BEFORE 0.35 s rebuild finishes!
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _timeout_reload_fast)

        # Case 1: Sufficient reconcile timeout -> polls reload_state while in_progress, then verifies exact out_sha!
        r_ok = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_slow_ok.json", report_path=tmp_path / "rep_slow_ok.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            reload_reconcile_timeout_s=5.0, sleep_fn=lambda _s: None,
        )
        assert r_ok["ok"] is True
        assert r_ok["report"]["reload_status"] == "verified_via_status_after_http_error"
        assert app.calib_sha256 == r_ok["out_calib_sha256"]

        # Case 2: Reconcile timeout shorter than rebuild -> MUST report 'indeterminate', NEVER falsely 'failed'!
        r_ind = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_slow_ind.json", report_path=tmp_path / "rep_slow_ind.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            reload_reconcile_timeout_s=0.04, sleep_fn=lambda _s: None,
        )
        assert r_ind["ok"] is False
        assert r_ind["report"]["reload_status"] == "indeterminate"
        assert "indeterminate" in r_ind["reason"]
        # After slow rebuild settles, anchor session lock is cleanly released!
        _time.sleep(0.45)
        assert app.status()["anchor_session_active"] is False
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r2_p1_mad_insufficient_joint_inliers_fails_and_r2_p2_mixed_ref_source():
    """R2 P1/P2 regression: (1) MAD leaving < min_valid_shots joint inliers FAILS instead of keeping all; (2) mixed ref_source rejected & coverage counts accurate."""
    base = _make_blend_base_calib()

    # 1. Exact 5-shot dual-component counterexample:
    #    D_fft_bp_45v: [0.0, 0.0, 2.5, 2.5, 2.5] -> med=2.5, mad=0, thr=2.0 -> drops shots 1 & 2 (std=1.37 <= 1.5, ptp=2.5 <= 3.0!)
    #    D_jf49:       [2.5, 2.5, 2.5, 0.0, 0.0] -> med=2.5, mad=0, thr=2.0 -> drops shots 4 & 5 (std=1.37 <= 1.5, ptp=2.5 <= 3.0!)
    #    Joint inliers = ONLY shot 3 (1 < 3) -> MUST FAIL instead of falling back to all 5!
    fft_vals = [0.0, 0.0, 2.5, 2.5, 2.5]
    jf_vals = [2.5, 2.5, 2.5, 0.0, 0.0]
    shots_mad = [_make_shot(f"pos_{i+1:03d}", 95.0, fft_vals[i], jf_vals[i], base_calib=base) for i in range(5)]
    r_mad = anz.compute_anchored_calib(base, shots_mad)
    assert r_mad["ok"] is False and "insufficient_inliers_after_mad(1<3" in r_mad["reason"]
    assert r_mad["report"]["kept_ids"] == ["pos_003"]
    assert len(r_mad["report"]["mad_dropped_ids"]) == 4

    # 2. Mixed ref_source (lidar_apd2, manual, none) -> 'none' rejected in stage 1, lidar_apd2+manual rejected as mixed_ref_source!
    s_mix = [
        _make_shot("pos_001", 95.0, 5.0, 5.5, base_calib=base),
        _make_shot("pos_002", 95.0, 5.1, 5.6, base_calib=base),
        _make_shot("pos_003", 95.0, 5.2, 5.7, base_calib=base),
    ]
    s_mix[1]["ref_source"] = "manual"
    s_mix[2]["ref_source"] = "none"
    r_none = anz.compute_anchored_calib(base, s_mix)
    assert r_none["ok"] is False and "insufficient_clean_shots" in r_none["reason"]
    assert any("invalid_ref_source" in x for x in r_none["report"]["per_shot"][2]["reject_reasons"])

    s_mix[2]["ref_source"] = "manual"
    r_mix = anz.compute_anchored_calib(base, s_mix)
    assert r_mix["ok"] is False and "mixed_ref_source" in r_mix["reason"]

    # When allow_mixed_ref_source=True is explicitly enabled, coverage count is exact (1/3 -> lidar_rms_checked=False!)
    r_allow = anz.compute_anchored_calib(base, s_mix, allow_mixed_ref_source=True)
    assert r_allow["ok"] is True
    ca = r_allow["report"]["gates"]["checks_applied"]
    assert ca["lidar_rms_checked_shots"] == 1 and ca["n_valid_shots"] == 3
    assert ca["lidar_rms_checked"] is False


def test_r3_p0_isolated_anchor_never_pollutes_formal_on_expiry_or_restart(tmp_path: pathlib.Path, monkeypatch):
    """R3 P0 regression: anchor shots archive strictly under _anchor_runs/ and NEVER enter formal records on expiry or Viewer restart."""
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, cpath, wpath = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    out_dir = app.out_dir
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        bg = app.begin_anchor_session(ttl_s=60.0)
        assert bg["ok"] is True
        tok = bg["anchor_token"]
        anchor_run_dir = pathlib.Path(bg["anchor_run_dir"])

        # Capture 3 anchor shots at 95 m
        for i in range(3):
            r = app.capture_and_measure(manual_ref_m=95.0, mode="fast", capture_uuid=f"anc-{i}", anchor_token=tok)
            assert r["ok"] is True and r["isolated_anchor"] is True
            assert r["record"]["id"] == f"anchor_{i+1:03d}"
            assert r["record"]["is_anchor_shot"] is True

        # Formal records & records.json MUST still be completely empty!
        assert app.records == []
        assert not (out_dir / "records.json").exists()
        assert (anchor_run_dir / "anchor_001" / "meta.json").is_file()
        assert (anchor_run_dir / "anchor_003" / "meta.json").is_file()

        # Force session expiry WITHOUT calling /end -> formal 97.5 m shot succeeds cleanly as pos_001 with ZERO anchor leakage!
        with app.lock:
            app._anchor_session["expires_at"] = _time.monotonic() - 5.0
        f_shot = app.capture_and_measure(manual_ref_m=97.5, mode="fast")
        assert f_shot["ok"] is True and f_shot["record"]["id"] == "pos_001"
        ok_fl, err_fl = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True and err_fl == ""
        disk_recs = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
        assert [r["z_ref_m"] for r in disk_recs] == [97.5]
        assert [r["id"] for r in disk_recs] == ["pos_001"]
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # Restart a fresh Viewer on the exact same out_dir -> MUST load ONLY [97.5], ZERO anchor shots!
    app2 = b1v.B1RangingApp(
        out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1,
        calib_path=base_cal_p, centers_path=cpath, white_path=wpath, use_lidar=False, mock=True,
    )
    try:
        assert [r["z_ref_m"] for r in app2.records] == [97.5]
        assert [r["id"] for r in app2.records] == ["pos_001"]
    finally:
        app2.shutdown()

    # Bonus: offline --from-dir can directly replay the archived _anchor_runs/<session_id> directory!
    rc_off = anz.main([
        "--base-calib", str(base_cal_p), "--from-dir", str(anchor_run_dir),
        "--out-calib", str(tmp_path / "off_from_anchor_dir.json"),
    ])
    assert rc_off == 0 and (tmp_path / "off_from_anchor_dir.json").is_file()


def test_r3_p1_lost_begin_and_end_replies_recover_or_refuse_ok(tmp_path: pathlib.Path, monkeypatch):
    """R3 P1 regression: (1) lost /begin reply recovers via idempotent retry or releases lock + writes report; (2) lost /end refuses ok=True."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json

        # Case A: Drop first /begin reply AFTER server opened session -> attempt 2 recovers exact session via client_session_id!
        bg_calls = {"n": 0}
        def _drop_first_begin(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin"):
                bg_calls["n"] += 1
                code, resp = orig_post(url, payload, timeout=timeout)
                if bg_calls["n"] == 1:
                    raise TimeoutError("simulated lost /begin response")
                return code, resp
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _drop_first_begin)
        r_a = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_a.json", report_path=tmp_path / "rep_a.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_a["ok"] is True and r_a["report"]["session_released"] is True
        assert app.status()["anchor_session_active"] is False

        # Case B: Drop ALL 3 /begin replies AFTER server opened attempt 1 -> client writes report AND releases session via client_session_id!
        def _drop_all_begin(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin"):
                orig_post(url, payload, timeout=timeout)
                raise TimeoutError("simulated persistent lost /begin response")
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _drop_all_begin)
        rep_b = tmp_path / "rep_b.json"
        r_b = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_b.json", report_path=rep_b,
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_b["ok"] is False and "anchor_begin_exc" in r_b["reason"]
        assert rep_b.is_file()
        assert app.status()["anchor_session_active"] is False  # Viewer NOT left locked!

        # Case C: Drop ALL /end requests -> Viewer stays locked, so script MUST return ok=False & session_released=False!
        def _drop_all_end(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/end"):
                raise TimeoutError("simulated lost /end request")
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _drop_all_end)
        rep_c = tmp_path / "rep_c.json"
        r_c = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_c.json", report_path=rep_c,
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_c["ok"] is False and "anchor_session_release_failed" in r_c["reason"]
        assert r_c["report"]["session_released"] is False
        assert json.loads(rep_c.read_text(encoding="utf-8"))["session_released"] is False
        # Cleanly unlock manually for shutdown
        with app.lock:
            app._anchor_session = None
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r3_p1_mid_preflight_white_switch_blocks_report_overwrite_and_atomic_reload_rollback(tmp_path: pathlib.Path, monkeypatch):
    """R3 P1 regressions: (1) white swap between st0 and /begin re-checked under lock so report never overwrites active .npy; (2) preview_maps error rolls back reload cleanly."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    new_w = tmp_path / "white_switched.npy"
    new_w_arr = np.full((180, 180), 1337.0, dtype=np.float32)
    np.save(new_w, new_w_arr)
    orig_w_bytes = new_w.read_bytes()
    new_w_arr.setflags(write=False)

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # 1. Switch Viewer's white right before /api/anchor/begin while --report points at new_w!
        orig_post = anz._http_post_json
        swapped = {"done": False}

        def _swap_white_before_begin(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin") and not swapped["done"]:
                swapped["done"] = True
                with app.lock:
                    app.white_path = new_w
                    app.white_src = str(new_w)
                    app.white_net_f32 = new_w_arr
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _swap_white_before_begin)
        with pytest.raises(ValueError, match="protected"):
            anz.run_live_anchor(
                vurl, base_cal_p, tmp_path / "out_sw.json", report_path=new_w,
                n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
            )
        # Active white .npy MUST be byte-for-byte untouched AND anchor session MUST be released!
        assert new_w.read_bytes() == orig_w_bytes
        assert app.status()["anchor_session_active"] is False

        # 2. Exception in cam.set_preview_maps during reload_calib MUST leave live calib_sha256 unchanged (single commit point!)
        monkeypatch.setattr(anz, "_http_post_json", orig_post)
        old_sha = app.calib_sha256
        cal2_p = tmp_path / "cal2.json"
        cal2 = dict(base_cal)
        cal2["C_px"] = -0.7500
        cal2_p.write_text(json.dumps(cal2, indent=2), encoding="utf-8")

        def _boom_preview(_cx, _cy):
            raise RuntimeError("injected preview map failure")

        monkeypatch.setattr(app.cam, "set_preview_maps", _boom_preview)
        code_rl, res_rl = orig_post(f"{vurl}/api/reload_calib", {"calib_path": str(cal2_p)})
        assert code_rl == 409 and res_rl["ok"] is False and "injected preview map failure" in res_rl["error"]
        st_after = app.status()
        assert st_after["calib_sha256"] == old_sha  # NOT switched!
        assert st_after["reload_state"]["in_progress"] is False
        assert st_after["reload_state"]["last_ok"] is False
        assert st_after["reload_state"]["last_sha256"] == old_sha
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r4_p1_begin_retry_409_cleanup_and_late_begin_tombstone(tmp_path: pathlib.Path, monkeypatch):
    """R4 P1 regression: (1) lost /begin reply followed by 409 still releases session; (2) late /begin after cancel rejected by tombstone."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json

        # 1. Attempt 1 /begin opens session on server but reply drops; Attempt 2 gets 409 -> client MUST release session!
        seen_cid: dict = {}
        attempt = {"n": 0}

        def _begin_drop_then_409(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin"):
                attempt["n"] += 1
                seen_cid["cid"] = payload.get("client_session_id")
                if attempt["n"] == 1:
                    orig_post(url, payload, timeout=timeout)  # server opened session!
                    raise TimeoutError("lost attempt-1 /begin reply")
                return 409, {"ok": False, "error": "simulated_transient_409"}
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _begin_drop_then_409)
        r1 = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r4_1.json", report_path=tmp_path / "rep_r4_1.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r1["ok"] is False and "anchor_begin_failed" in r1["reason"]
        assert app.status()["anchor_session_active"] is False  # NOT left locked!

        # 2. Late/stalled /begin arriving with the cancelled client_session_id MUST be rejected by server tombstone!
        c_late, r_late = orig_post(
            f"{vurl}/api/anchor/begin",
            {"ttl_s": 120.0, "allow_nonempty": False, "client_session_id": seen_cid["cid"]},
        )
        assert c_late == 409 and "already_ended" in r_late["error"]
        assert app.status()["anchor_session_active"] is False
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r4_p1_final_status_verifies_live_calib_sha_after_end_and_protects_station_tiff(tmp_path: pathlib.Path, monkeypatch):
    """R4 P1 regressions: (1) calib reverted after /end before final status check fails with sha mismatch; (2) --report cannot overwrite pos_001/*.tiff."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json
        base_sha = anz._sha256_file(base_cal_p)

        # 1. Right after /api/anchor/end succeeds, another client reloads base_cal_p before final status check!
        reverted = {"done": False}
        def _revert_calib_right_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not reverted["done"]:
                reverted["done"] = True
                c_rev, r_rev = orig_post(f"{vurl}/api/reload_calib", {"calib_path": str(base_cal_p)})
                assert c_rev == 200 and r_rev["ok"] is True
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _revert_calib_right_after_end)
        rep_sha = tmp_path / "rep_sha_mismatch.json"
        r_mm = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_sha_mismatch.json", report_path=rep_sha,
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_mm["ok"] is False and "final_live_calib_sha_mismatch" in r_mm["reason"]
        assert r_mm["report"]["session_released"] is True
        assert r_mm["report"]["final_live_calib_sha256"] == base_sha

        # 2. Capture formal pos_001 with real TIFF -> --report pointing at pos_001/lf_raw_00.tiff MUST refuse without touching TIFF!
        monkeypatch.setattr(anz, "_http_post_json", orig_post)
        f1 = app.capture_and_measure(manual_ref_m=97.5, mode="fast")
        assert f1["ok"] is True
        ok_fl, _ = app.flush_disk_writes(timeout=10.0)
        assert ok_fl is True
        tiff_p = app.out_dir / "pos_001" / "lf_00.tiff"
        assert tiff_p.is_file()
        orig_tiff_bytes = tiff_p.read_bytes()

        with pytest.raises(ValueError, match="protected capture directory"):
            anz.run_live_anchor(
                vurl, base_cal_p, tmp_path / "out_tiff.json", report_path=tiff_p,
                n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            )
        assert tiff_p.read_bytes() == orig_tiff_bytes
        rc_cli = anz.main([
            "--viewer-url", vurl, "--base-calib", str(base_cal_p),
            "--out-calib", str(tmp_path / "out_tiff2.json"), "--report", str(tiff_p),
            "--n-shots", "3", "--mode", "fast", "--interval-s", "0", "--manual-ref-m", "95.0",
        ])
        assert rc_cli == 2 and tiff_p.read_bytes() == orig_tiff_bytes
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_r5_p1_dropped_end_tombstone_unconfirmed_second_session_handoff_and_offline_file_parent(tmp_path: pathlib.Path, monkeypatch):
    """R5 P1 regressions: (1) dropped /end reports release_ok=False (tombstone_unconfirmed); (2) 2nd session after /end blocks ok=True; (3) --from-dir records.json protects sibling pos_001/lf_00.tiff."""
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json

        # 1. Both /begin and /end dropped on network -> Viewer has NO tombstone, so release_ok MUST be False (tombstone_unconfirmed)!
        def _drop_begin_and_end(url: str, payload: dict, timeout: float = 45.0):
            if url.endswith("/api/anchor/begin") or url.endswith("/api/anchor/end"):
                raise TimeoutError("dropped before reaching server")
            return orig_post(url, payload, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _drop_begin_and_end)
        r_drop = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r5_drop.json", report_path=tmp_path / "rep_r5_drop.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_drop["ok"] is False
        assert "release_ok=False" in r_drop["reason"] and "tombstone_unconfirmed" in r_drop["reason"]

        # 2. Second anchor session opens right after our /end returns 200 (before final status check) -> MUST NOT claim ok=True!
        opened_second = {"done": False, "tok2": ""}

        def _open_second_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not opened_second["done"]:
                opened_second["done"] = True
                c2, r2 = orig_post(f"{vurl}/api/anchor/begin", {"ttl_s": 120.0, "allow_nonempty": False})
                assert c2 == 200 and r2["ok"] is True
                opened_second["tok2"] = r2["anchor_token"]
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _open_second_after_end)
        r_lock = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r5_lock.json", report_path=tmp_path / "rep_r5_lock.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_lock["ok"] is False and "viewer_locked_after_handoff" in r_lock["reason"]
        # Cleanly release 2nd session
        c_end2, r_end2 = orig_post(f"{vurl}/api/anchor/end", {"anchor_token": opened_second["tok2"]})
        assert c_end2 == 200 and r_end2["ok"] is True
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 3. Offline --from-dir <capture_dir>/records.json MUST protect sibling pos_001/lf_00.tiff even on gate failure!
    cap_dir = tmp_path / "offline_cap"
    pos_dir = cap_dir / "pos_001"
    pos_dir.mkdir(parents=True)
    tiff_off = pos_dir / "lf_00.tiff"
    tiff_off.write_bytes(b"FAKE_TIFF_RAW_BYTES_12345")
    rec_off = cap_dir / "records.json"
    shots_off = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_cal) for i in range(4)]
    rec_off.write_text(json.dumps(shots_off), encoding="utf-8")

    rc_off = anz.main([
        "--base-calib", str(base_cal_p), "--from-dir", str(rec_off),
        "--out-calib", str(tmp_path / "off_out_r5.json"), "--report", str(tiff_off),
        "--max-jump-mpx", "1.0",
    ])
    assert rc_off == 2
    assert tiff_off.read_bytes() == b"FAKE_TIFF_RAW_BYTES_12345"


def test_r6_p1_handoff_waits_for_concurrent_reload_and_case_insensitive_analysis_dir(tmp_path: pathlib.Path, monkeypatch):
    """R6 P1 regressions: (1) concurrent reload in progress right after /end is awaited so SHA mismatch or in_progress fails; (2) Windows Analysis/B1_Campaign protects campaign root TIFF."""
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json
        orig_build = app._build_optical_assets
        slow_gate = threading.Event()
        in_concurrent_reload = {"active": False}
        bg_thread_box: list[threading.Thread] = []

        def _gated_build(*args, **kwargs):
            if in_concurrent_reload["active"]:
                slow_gate.wait(timeout=2.0)
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(app, "_build_optical_assets", _gated_build)

        def _spawn_concurrent_reload_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not in_concurrent_reload["active"]:
                in_concurrent_reload["active"] = True
                def _bg_reload():
                    orig_post(f"{vurl}/api/reload_calib", {"calib_path": str(base_cal_p)})
                t = threading.Thread(target=_bg_reload, daemon=True)
                t.start()
                bg_thread_box.append(t)
                # Wait briefly until Viewer marks reload_state.in_progress=True BEFORE client's final /api/status!
                for _ in range(50):
                    if app.status()["reload_state"]["in_progress"]:
                        break
                    _time.sleep(0.01)
                # Release after 0.20 s so handoff wait sees in_progress -> settles -> catches base_sha mismatch!
                threading.Timer(0.20, slow_gate.set).start()
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _spawn_concurrent_reload_after_end)
        r_conc = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r6_conc.json", report_path=tmp_path / "rep_r6_conc.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            reload_reconcile_timeout_s=5.0, sleep_fn=lambda _s: None,
        )
        for t in bg_thread_box:
            t.join(timeout=3.0)
        assert r_conc["ok"] is False and "final_live_calib_sha_mismatch" in r_conc["reason"]
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 2. Mixed-case Windows path Analysis/B1_Campaign/records.json MUST still protect campaign root pos_001/lf_00.tiff!
    camp_root = tmp_path / "mixed_case_camp"
    ana_dir = camp_root / "Analysis" / "B1_Campaign"
    pos_dir = camp_root / "pos_001"
    ana_dir.mkdir(parents=True)
    pos_dir.mkdir(parents=True)
    tiff_p = pos_dir / "lf_00.tiff"
    tiff_p.write_bytes(b"PROTECTED_CAMPAIGN_TIFF")
    rec_p = ana_dir / "records.json"
    shots_mc = [_make_shot(f"pos_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_cal) for i in range(4)]
    rec_p.write_text(json.dumps(shots_mc), encoding="utf-8")

    rc_mc = anz.main([
        "--base-calib", str(base_cal_p), "--from-dir", str(rec_p),
        "--out-calib", str(tmp_path / "off_out_r6.json"), "--report", str(tiff_p),
        "--max-jump-mpx", "1.0",
    ])
    assert rc_mc == 2 and tiff_p.read_bytes() == b"PROTECTED_CAMPAIGN_TIFF"


def test_r7_p1_final_handoff_verifies_white_sha_exp_ms_transient_poll_and_uppercase_offline_dirs(tmp_path: pathlib.Path, monkeypatch):
    """R7 P1/P2 regressions: (1) post-/end white swap or exp_ms change fails handoff; (2) transient status timeout keeps polling; (3) uppercase POS_/ANCHOR_ dirs read offline."""
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json
        orig_get = anz._http_get_json

        # 1. White changed right after /end (same calib_sha256!) -> MUST fail with final_live_white_sha_mismatch!
        swapped_w = {"done": False}
        def _swap_white_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not swapped_w["done"]:
                swapped_w["done"] = True
                w2 = np.full((180, 180), 1777.0, dtype=np.float32)
                w2.setflags(write=False)
                with app.lock:
                    app.white_net_f32 = w2
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _swap_white_after_end)
        r_w = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r7_w.json", report_path=tmp_path / "rep_r7_w.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_w["ok"] is False and "final_live_white_sha_mismatch" in r_w["reason"]

        # Restore base calib & white for next check
        assert app.load_calib_file(base_cal_p)["ok"] is True

        # 2. Exposure changed 30 -> 50 ms right after /end -> MUST fail with final_live_exp_ms_mismatch!
        changed_exp = {"done": False}
        def _change_exp_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not changed_exp["done"]:
                changed_exp["done"] = True
                c_e, r_e = orig_post(f"{vurl}/api/exposure", {"exp_ms": 50})
                assert c_e == 200 and r_e["ok"] is True
                for _ in range(50):
                    if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 50:
                        break
                    _time.sleep(0.02)
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _change_exp_after_end)
        r_e = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r7_e.json", report_path=tmp_path / "rep_r7_e.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r_e["ok"] is False and "final_live_exp_ms_mismatch" in r_e["reason"]

        # Restore 30 ms exposure
        app.cam.set_exposure_ms(30)
        for _ in range(50):
            if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 30:
                break
            _time.sleep(0.02)

        # 3. Single transient /api/status timeout during handoff wait MUST keep polling and succeed once settled!
        monkeypatch.setattr(anz, "_http_post_json", orig_post)
        in_handoff = {"active": False, "get_n": 0}
        def _post_mark_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200:
                in_handoff["active"] = True
            return code, resp

        def _get_one_transient_timeout(url: str, timeout: float = 10.0):
            st = orig_get(url, timeout=timeout)
            if in_handoff["active"] and url.endswith("/api/status"):
                in_handoff["get_n"] += 1
                if in_handoff["get_n"] == 1:
                    st["busy"] = True  # triggers handoff wait loop
                elif in_handoff["get_n"] == 2:
                    raise TimeoutError("single transient status timeout")
            return st

        monkeypatch.setattr(anz, "_http_post_json", _post_mark_end)
        monkeypatch.setattr(anz, "_http_get_json", _get_one_transient_timeout)
        r_t = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r7_t.json", report_path=tmp_path / "rep_r7_t.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            reload_reconcile_timeout_s=3.0, sleep_fn=lambda _s: None,
        )
        assert r_t["ok"] is True and in_handoff["get_n"] >= 3
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # 4. Uppercase ANCHOR_001..003 offline station folders MUST be discovered cleanly!
    up_dir = tmp_path / "upper_anchor_run"
    for i in range(3):
        sd = up_dir / f"ANCHOR_{i+1:03d}"
        sd.mkdir(parents=True)
        shot = _make_shot(f"ANCHOR_{i+1:03d}", 95.0, 5.0 + 0.1 * i, 5.5 + 0.1 * i, base_calib=base_cal)
        (sd / "meta.json").write_text(json.dumps(shot), encoding="utf-8")
    recs_up, _ = anz._load_offline_shots(up_dir)
    assert len(recs_up) == 3
    assert [r["id"] for r in recs_up] == ["ANCHOR_001", "ANCHOR_002", "ANCHOR_003"]


def test_r8_p1_missing_base_exp_ms_propagated_and_handoff_poll_respects_budget(tmp_path: pathlib.Path, monkeypatch):
    """R8 P1/P2 regressions: (1) shot exp_ms written into anchored calib even if base lacks exp_ms, catching post-/end 30->50ms switch; (2) handoff /api/status timeout capped to remaining budget."""
    import time as _time

    # Base calib intentionally omits exp_ms!
    base_no_exp = _make_blend_base_calib()
    app, srv, th, vurl, _, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path, est_override=base_no_exp)
    # Remove exp_ms from base_cal_p on disk so base truly has no exp_ms
    cal_disk = json.loads(base_cal_p.read_text(encoding="utf-8"))
    cal_disk.pop("exp_ms", None)
    base_cal_p.write_text(json.dumps(cal_disk, indent=2), encoding="utf-8")
    assert app.load_calib_file(base_cal_p)["ok"] is True

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("f", 95.0, 5.0, 5.5, cx=513.0, base_calib=cal_disk)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_post = anz._http_post_json
        orig_get = anz._http_get_json

        # 1. Even without exp_ms in base_calib, 30 ms shots stamp exp_ms=30 and reject post-/end switch to 50 ms!
        sw = {"done": False}
        def _switch_exp_after_end(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200 and not sw["done"]:
                sw["done"] = True
                orig_post(f"{vurl}/api/exposure", {"exp_ms": 50})
                for _ in range(50):
                    if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 50:
                        break
                    _time.sleep(0.02)
            return code, resp

        monkeypatch.setattr(anz, "_http_post_json", _switch_exp_after_end)
        out_p1 = tmp_path / "out_r8_exp.json"
        r1 = anz.run_live_anchor(
            vurl, base_cal_p, out_p1, report_path=tmp_path / "rep_r8_exp.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0, sleep_fn=lambda _s: None,
        )
        assert r1["ok"] is False and "final_live_exp_ms_mismatch" in r1["reason"]
        assert json.loads(out_p1.read_text(encoding="utf-8"))["exp_ms"] == 30

        # Restore 30 ms exposure and base calib
        app.cam.set_exposure_ms(30)
        for _ in range(50):
            if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 30:
                break
            _time.sleep(0.02)
        assert app.load_calib_file(base_cal_p)["ok"] is True

        # 2. Handoff status poll timeout MUST be capped to remaining budget (<= 0.05 s), NOT 8 s!
        monkeypatch.setattr(anz, "_http_post_json", orig_post)
        in_handoff = {"active": False}
        observed_timeouts: list[float] = []

        def _post_mark(url: str, payload: dict, timeout: float = 45.0):
            code, resp = orig_post(url, payload, timeout=timeout)
            if url.endswith("/api/anchor/end") and code == 200:
                in_handoff["active"] = True
            return code, resp

        def _get_slow_bounded(url: str, timeout: float = 10.0):
            if in_handoff["active"] and url.endswith("/api/status"):
                observed_timeouts.append(float(timeout))
                if len(observed_timeouts) == 1:
                    st = orig_get(url, timeout=timeout)
                    st["busy"] = True
                    return st
                raise TimeoutError(f"timed out at bounded timeout={timeout:.4f}s")
            return orig_get(url, timeout=timeout)

        monkeypatch.setattr(anz, "_http_post_json", _post_mark)
        monkeypatch.setattr(anz, "_http_get_json", _get_slow_bounded)
        r2 = anz.run_live_anchor(
            vurl, base_cal_p, tmp_path / "out_r8_to.json", report_path=tmp_path / "rep_r8_to.json",
            n_shots=3, mode="fast", interval_s=0.0, manual_ref_m=95.0,
            reload_reconcile_timeout_s=0.05, sleep_fn=lambda _s: None,
        )
        assert r2["ok"] is False and "viewer_busy_at_handoff" in r2["reason"]
        assert len(observed_timeouts) >= 2 and all(t <= 0.06 for t in observed_timeouts[1:])
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_viewer_ui_anchor_button_e2e_cancel_fail_drift_warn_and_reanchor(tmp_path: pathlib.Path, monkeypatch):
    """Verify Viewer UI anchor button (/api/anchor/start, /cancel, HTML, status, drift warn, re-anchor, failure)."""
    import time as _time
    import urllib.request as _urlreq

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    base_sha = anz._sha256_file(base_cal_p)

    mode_ctl = {"noisy": False, "k": 0}

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        mode_ctl["k"] += 1
        k = mode_ctl["k"]
        if mode_ctl["noisy"]:
            sh = [0.0, 6.0, -4.0, 9.0][(k - 1) % 4]
            s = _make_shot(f"n{k}", 95.0, sh, sh, cx=513.0, base_calib=base_cal)
        else:
            s = _make_shot(f"f{k}", 95.0, 6.0 + 0.1 * (k % 3), 6.5 + 0.1 * (k % 3), cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)

    def _wait_job_done(timeout_s: float = 10.0) -> dict:
        dl = _time.monotonic() + timeout_s
        while _time.monotonic() < dl:
            st = anz._http_get_json(f"{vurl}/api/status")
            if st["anchor_job"]["state"] != "running":
                return st
            _time.sleep(0.05)
        raise AssertionError("anchor_job did not finish in time")

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # 1. Verify HTML exposes button & status bar elements and status reports can_anchor=True
        html = _urlreq.urlopen(f"{vurl}/", timeout=5.0).read().decode("utf-8")
        for needle in ('id="btnAnchor"', 'id="anchorBar"', 'id="anchorTitle"', '/api/anchor/start', '/api/anchor/cancel'):
            assert needle in html
        st0 = anz._http_get_json(f"{vurl}/api/status")
        assert st0["can_anchor"] is True
        assert st0["calib_zero_anchor"] is None
        assert st0["anchor_job"]["state"] == "idle"

        # 2. Cancel mid-countdown: start with 10s interval, cancel during wait -> <1.5s clean cancel, 0 records, base SHA intact
        c_s, r_s = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 4, "mode": "fast", "interval_s": 10.0, "manual_ref_m": 95.0}
        )
        assert c_s == 200 and r_s["ok"] is True
        # While running, formal capture, duplicate anchor start, and shutdown MUST all return 409!
        c_dup, _ = anz._http_post_json(f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0})
        c_cap, _ = anz._http_post_json(f"{vurl}/api/capture", {"mode": "fast", "manual_ref_m": 97.5})
        c_sd, _ = anz._http_post_json(f"{vurl}/api/shutdown", {})
        assert c_dup == 409 and c_cap == 409 and c_sd == 409

        # Wait for waiting phase then cancel
        dl_w = _time.monotonic() + 6.0
        while _time.monotonic() < dl_w:
            if anz._http_get_json(f"{vurl}/api/status")["anchor_job"]["phase"] == "waiting":
                break
            _time.sleep(0.04)
        t_cancel = _time.monotonic()
        c_can, r_can = anz._http_post_json(f"{vurl}/api/anchor/cancel", {})
        assert c_can == 200 and r_can["ok"] is True
        st_can = _wait_job_done(timeout_s=5.0)
        assert _time.monotonic() - t_cancel < 3.0
        assert st_can["anchor_job"]["state"] == "cancelled"
        assert st_can["anchor_session_active"] is False
        assert st_can["calib_sha256"] == base_sha
        assert st_can["records"] == []

        # 3. Noisy/disturbed anchor fails cleanly with Chinese hint and leaves base calib untouched
        mode_ctl["noisy"] = True
        c_n, r_n = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 4, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_n == 200 and r_n["ok"] is True
        st_fail = _wait_job_done(timeout_s=8.0)
        assert st_fail["anchor_job"]["state"] == "failed"
        assert "离散超限" in st_fail["anchor_job"]["message"]
        assert st_fail["anchor_session_active"] is False
        assert st_fail["calib_sha256"] == base_sha
        assert st_fail["records"] == []

        # 4. Clean E2E UI anchor succeeds, hot-reloads anchored calib, keeps base_calib_path, 0 formal records
        mode_ctl["noisy"] = False
        c_ok, r_ok = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 4, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_ok == 200 and r_ok["ok"] is True
        st_ok = _wait_job_done(timeout_s=8.0)
        assert st_ok["anchor_job"]["state"] == "ok"
        assert st_ok["anchor_session_active"] is False
        assert st_ok["records"] == []
        sha1 = st_ok["anchor_job"]["out_calib_sha256"]
        assert sha1 and st_ok["calib_sha256"] == sha1
        assert st_ok["calib_zero_anchor"]["z_anchor_mean_m"] == 95.0
        assert st_ok["calib_anchor_drift_warn"] == ""
        assert pathlib.Path(st_ok["base_calib_path"]).resolve() == base_cal_p.resolve()

        # 5. Changing live exposure after anchor triggers calib_anchor_drift_warn; restoring & re-anchoring uses original base_cal_p!
        c_e50, _ = anz._http_post_json(f"{vurl}/api/exposure", {"exp_ms": 50})
        assert c_e50 == 200
        for _ in range(50):
            if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 50:
                break
            _time.sleep(0.02)
        st_warn = anz._http_get_json(f"{vurl}/api/status")
        assert "曝光" in st_warn["calib_anchor_drift_warn"]

        c_e30, _ = anz._http_post_json(f"{vurl}/api/exposure", {"exp_ms": 30})
        assert c_e30 == 200
        for _ in range(50):
            if not app.cam.status().get("exp_pending") and app.cam.status().get("exp_ms") == 30:
                break
            _time.sleep(0.02)

        # Re-anchor a second time: base_calib_path inside new JSON MUST still be original base_cal_p!
        c_re, r_re = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_re == 200 and r_re["ok"] is True
        st_re = _wait_job_done(timeout_s=8.0)
        assert st_re["anchor_job"]["state"] == "ok"
        assert pathlib.Path(st_re["calib_zero_anchor"]["base_calib_path"]).resolve() == base_cal_p.resolve()
        assert st_re["calib_anchor_drift_warn"] == ""

        # Formal shot right after UI anchor starts cleanly at pos_001 with < 0.15 m error!
        c_f, r_f = anz._http_post_json(f"{vurl}/api/capture", {"mode": "fast", "manual_ref_m": 95.0})
        assert c_f == 200 and r_f["ok"] is True
        assert r_f["record"]["id"] == "pos_001"
        assert abs(r_f["record"]["error_m"]) < 0.15
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_ui_anchor_cancel_during_solving_commit_gate_and_shutdown(tmp_path: pathlib.Path, monkeypatch):
    """Cancel during solving must abort before write/reload; cancel after commit starts must 409; shutdown waits/fails closed."""
    import threading as _threading
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path / "env1")
    base_sha = anz._sha256_file(base_cal_p)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("s1", 95.0, 6.0, 6.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)

    orig_compute = anz.compute_anchored_calib
    orig_load = app.load_calib_file
    solve_entered = _threading.Event()
    solve_release = _threading.Event()
    reload_entered = _threading.Event()
    reload_release = _threading.Event()
    ctl = {"pause_solve": True, "pause_reload": False}

    def _wrapped_compute(*args, **kwargs):
        if ctl["pause_solve"]:
            solve_entered.set()
            assert solve_release.wait(timeout=8.0)
        return orig_compute(*args, **kwargs)

    def _wrapped_load(*args, **kwargs):
        if ctl["pause_reload"]:
            reload_entered.set()
            assert reload_release.wait(timeout=8.0)
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(anz, "compute_anchored_calib", _wrapped_compute)
    monkeypatch.setattr(app, "load_calib_file", _wrapped_load)

    def _wait_done(u: str, timeout_s: float = 8.0) -> dict:
        dl = _time.monotonic() + timeout_s
        while _time.monotonic() < dl:
            st = anz._http_get_json(f"{u}/api/status")
            if st["anchor_job"]["state"] != "running":
                return st
            _time.sleep(0.03)
        raise AssertionError("anchor_job timeout")

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # A) Cancel during solving -> HTTP 200, MUST NOT write anchored JSON or hot-reload!
        c_st, r_st = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_st == 200 and r_st["ok"] is True
        assert solve_entered.wait(timeout=6.0)
        c_can, r_can = anz._http_post_json(f"{vurl}/api/anchor/cancel", {})
        assert c_can == 200 and r_can["ok"] is True
        solve_release.set()

        st_a = _wait_done(vurl)
        assert st_a["anchor_job"]["state"] == "cancelled"
        assert st_a["anchor_job"]["reload_committed"] is False
        assert st_a["calib_sha256"] == base_sha
        assert st_a["anchor_session_active"] is False
        rep_a = json.loads(pathlib.Path(r_st["report_path"]).read_text(encoding="utf-8"))
        assert rep_a["aborted_stage"] == "solving"
        assert rep_a["reload_status"] == "aborted"
        # No anchored calib JSON should have been created beside base_cal_p
        assert list(base_cal_p.parent.glob("*_anchored_*.json")) == [pathlib.Path(r_st["report_path"])]

        # B) Cancel once commit/reload starts -> HTTP 409, job completes cleanly with live SHA switched
        ctl["pause_solve"] = False
        ctl["pause_reload"] = True
        c_st2, r_st2 = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_st2 == 200 and r_st2["ok"] is True
        assert reload_entered.wait(timeout=6.0)
        c_can2, r_can2 = anz._http_post_json(f"{vurl}/api/anchor/cancel", {})
        assert c_can2 == 409 and r_can2["ok"] is False
        reload_release.set()

        st_b = _wait_done(vurl)
        assert st_b["anchor_job"]["state"] == "ok"
        assert st_b["anchor_job"]["reload_committed"] is True
        assert st_b["calib_sha256"] == st_b["anchor_job"]["out_calib_sha256"]
        assert st_b["calib_sha256"] != base_sha
    finally:
        solve_release.set()
        reload_release.set()
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # C) Direct shutdown() while worker stuck in solving: returns (False, ...) and worker NEVER hot-reloads afterward!
    app2, srv2, th2, vurl2, base_cal2, base_cal_p2, _, _ = _make_mock_viewer_env(tmp_path / "env2")
    base_sha2 = anz._sha256_file(base_cal_p2)
    sd_entered = _threading.Event()
    sd_release = _threading.Event()

    def _stuck_compute(*args, **kwargs):
        sd_entered.set()
        sd_release.wait(timeout=10.0)
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(anz, "compute_anchored_calib", _stuck_compute)
    try:
        assert app2.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_s, r_s = anz._http_post_json(
            f"{vurl2}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_s == 200 and r_s["ok"] is True
        assert sd_entered.wait(timeout=6.0)

        ok_sd1, err_sd1 = app2.shutdown(job_join_timeout_s=0.25)
        assert ok_sd1 is False
        assert "still_running" in err_sd1

        sd_release.set()
        if app2._anchor_job_thread is not None:
            app2._anchor_job_thread.join(timeout=5.0)
        assert app2.calib_sha256 == base_sha2
        ok_sd2, err_sd2 = app2.shutdown()
        assert ok_sd2 is True and err_sd2 == ""
    finally:
        sd_release.set()
        srv2.shutdown()
        th2.join(timeout=2.0)
        app2.shutdown()
        srv2.server_close()


def test_ui_anchor_public_end_cannot_hijack_ui_session(tmp_path: pathlib.Path, monkeypatch):
    """Public POST /api/anchor/end with UI anchor_client_session_id must 409 and keep UI session locked."""
    import threading as _threading
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    base_sha = anz._sha256_file(base_cal_p)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("s1", 95.0, 6.0, 6.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    orig_compute = anz.compute_anchored_calib
    entered = _threading.Event()
    release = _threading.Event()

    def _paused_compute(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=8.0)
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(anz, "compute_anchored_calib", _paused_compute)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_s, r_s = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_s == 200 and r_s["ok"] is True
        assert entered.wait(timeout=6.0)

        st_mid = anz._http_get_json(f"{vurl}/api/status")
        ui_cid = st_mid["anchor_client_session_id"]
        assert ui_cid.startswith("ui_")
        assert st_mid["anchor_session_active"] is True

        # Attempt public hijack via /api/anchor/end with UI's own client_session_id -> 409 & NOT tombstoned
        c_end, r_end = anz._http_post_json(f"{vurl}/api/anchor/end", {"client_session_id": ui_cid})
        assert c_end == 409 and r_end["ok"] is False
        assert "ui_anchor_job_owns_session" in r_end["error"]

        # Unrelated external CLI client B calling /end while UI holds lock MUST still tombstone B!
        ext_b_cid = "ext_cli_b_tombstone_test"
        c_end_b, r_end_b = anz._http_post_json(f"{vurl}/api/anchor/end", {"client_session_id": ext_b_cid})
        assert c_end_b == 409 and r_end_b["error"] == "anchor_token_mismatch"

        # Session must STILL be locked against formal captures
        c_cap, _ = anz._http_post_json(f"{vurl}/api/capture", {"mode": "fast", "manual_ref_m": 97.5})
        assert c_cap == 409

        release.set()
        dl = _time.monotonic() + 8.0
        while _time.monotonic() < dl:
            st_fin = anz._http_get_json(f"{vurl}/api/status")
            if st_fin["anchor_job"]["state"] != "running":
                break
            _time.sleep(0.03)
        assert st_fin["anchor_job"]["state"] == "ok"
        assert st_fin["calib_sha256"] != base_sha
        assert st_fin["records"] == []

        # After UI finishes, tombstoned external client B's late /begin MUST still be rejected!
        c_late_b, r_late_b = anz._http_post_json(
            f"{vurl}/api/anchor/begin", {"client_session_id": ext_b_cid}
        )
        assert c_late_b == 409 and r_late_b["error"] == "anchor_client_session_id_already_ended"

        # Also verify external A holding lock -> unrelated external C /end tombstones C!
        c_a, r_a = anz._http_post_json(f"{vurl}/api/anchor/begin", {"client_session_id": "ext_a_cid"})
        assert c_a == 200 and r_a["ok"] is True
        c_c, r_c = anz._http_post_json(f"{vurl}/api/anchor/end", {"client_session_id": "ext_c_cid"})
        assert c_c == 409 and r_c["error"] == "anchor_token_mismatch"
        c_a_end, r_a_end = anz._http_post_json(f"{vurl}/api/anchor/end", {"anchor_token": r_a["anchor_token"]})
        assert c_a_end == 200 and r_a_end["ok"] is True
        c_c_late, r_c_late = anz._http_post_json(f"{vurl}/api/anchor/begin", {"client_session_id": "ext_c_cid"})
        assert c_c_late == 409 and r_c_late["error"] == "anchor_client_session_id_already_ended"
    finally:
        release.set()
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_ui_anchor_handoff_failure_reports_committed_truth(tmp_path: pathlib.Path, monkeypatch):
    """Pre-release white drift or unexpected formal records at handoff must fail truthfully with reload_committed=True."""
    import time as _time

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path / "white_drift")

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("s1", 95.0, 6.0, 6.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)

    orig_fin = app._finalize_ui_anchor_handoff
    injected = {"done": False}

    def _mutate_white_before_handoff(*args, **kwargs):
        if not injected["done"]:
            injected["done"] = True
            with app.lock:
                arr = np.full((180, 180), 1234.0, dtype=np.float32)
                arr.setflags(write=False)
                app.white_net_f32 = arr
                app._white_sha_pair = (0, "")
        return orig_fin(*args, **kwargs)

    monkeypatch.setattr(app, "_finalize_ui_anchor_handoff", _mutate_white_before_handoff)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_s, r_s = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_s == 200 and r_s["ok"] is True
        dl = _time.monotonic() + 8.0
        while _time.monotonic() < dl:
            st = anz._http_get_json(f"{vurl}/api/status")
            if st["anchor_job"]["state"] != "running":
                break
            _time.sleep(0.03)
        assert injected["done"] is True
        assert st["anchor_session_active"] is False
        assert st["anchor_job"]["state"] == "failed"
        assert st["anchor_job"]["reload_committed"] is True
        assert st["anchor_job"]["error"] == "final_live_white_sha_mismatch"
        assert st["anchor_job"]["out_calib_sha256"] == st["calib_sha256"]
        assert st["anchor_job"]["final_live_calib_sha256"] == st["calib_sha256"]
        rep = json.loads(pathlib.Path(r_s["report_path"]).read_text(encoding="utf-8"))
        assert rep["reload_status"] == "committed_handoff_failed"
        assert rep["handoff_status"] == "failed"
        assert rep["final_live_calib_sha256"] == st["calib_sha256"]
        assert rep["fail_reason"] == "final_live_white_sha_mismatch"
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()

    # Subcase B: unexpected formal record present at handoff must fail with final_live_records_count_mismatch
    app2, srv2, th2, vurl2, base_cal2, _, _, _ = _make_mock_viewer_env(tmp_path / "rec_drift")
    orig_fin2 = app2._finalize_ui_anchor_handoff
    inj2 = {"done": False}

    def _inject_record_before_handoff(*args, **kwargs):
        if not inj2["done"]:
            inj2["done"] = True
            with app2.lock:
                app2.records.append({"id": "pos_001", "z_ref_m": 97.5})
        return orig_fin2(*args, **kwargs)

    monkeypatch.setattr(app2, "_finalize_ui_anchor_handoff", _inject_record_before_handoff)
    try:
        assert app2.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_s2, r_s2 = anz._http_post_json(
            f"{vurl2}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_s2 == 200 and r_s2["ok"] is True
        dl2 = _time.monotonic() + 8.0
        while _time.monotonic() < dl2:
            st2 = anz._http_get_json(f"{vurl2}/api/status")
            if st2["anchor_job"]["state"] != "running":
                break
            _time.sleep(0.03)
        assert inj2["done"] is True
        assert st2["anchor_job"]["state"] == "failed"
        assert st2["anchor_job"]["reload_committed"] is True
        assert "final_live_records_count_mismatch" in st2["anchor_job"]["error"]
        rep2 = json.loads(pathlib.Path(r_s2["report_path"]).read_text(encoding="utf-8"))
        assert rep2["reload_status"] == "committed_handoff_failed"
    finally:
        srv2.shutdown()
        th2.join(timeout=2.0)
        app2.shutdown()
        srv2.server_close()


def test_ui_anchor_shutdown_blocks_mid_build_reload_commit(tmp_path: pathlib.Path, monkeypatch):
    """If shutdown() starts while load_calib_file is mid-build, commit lock MUST reject reload and leave live SHA intact."""
    import threading as _threading

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    base_sha = anz._sha256_file(base_cal_p)

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("s1", 95.0, 6.0, 6.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)
    orig_build = app._build_optical_assets
    build_entered = _threading.Event()
    build_release = _threading.Event()

    def _paused_build(*args, **kwargs):
        build_entered.set()
        assert build_release.wait(timeout=8.0)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(app, "_build_optical_assets", _paused_build)
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_s, r_s = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_s == 200 and r_s["ok"] is True
        assert build_entered.wait(timeout=6.0)

        # Shutdown starts while load_calib_file is already past its entry check and paused inside _build_optical_assets!
        ok_sd1, err_sd1 = app.shutdown(job_join_timeout_s=0.25)
        assert ok_sd1 is False and "still_running" in err_sd1

        build_release.set()
        if app._anchor_job_thread is not None:
            app._anchor_job_thread.join(timeout=6.0)
        # Live SHA MUST NOT have changed after shutdown began!
        assert app.calib_sha256 == base_sha
        ok_sd2, err_sd2 = app.shutdown()
        assert ok_sd2 is True and err_sd2 == ""
    finally:
        build_release.set()
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_ui_anchor_base_lineage_tamper_and_start_race(tmp_path: pathlib.Path, monkeypatch):
    """Broken/missing base lineage, on-disk base tamper, and pre-lock external reload race must all fail closed."""
    # A) Start Viewer from an anchored JSON whose original base file is missing -> can_anchor=False & /start 409
    app0, srv0, th0, vurl0, base_cal0, base_cal_p0, _, _ = _make_mock_viewer_env(tmp_path / "env_orphan")
    try:
        orphan_p = tmp_path / "env_orphan" / "orphan_anchored.json"
        orphan_cal = dict(base_cal0)
        orphan_cal["zero_anchor"] = {
            "z_anchor_mean_m": 95.0,
            "base_calib_path": str(tmp_path / "env_orphan" / "deleted_base.json"),
            "base_calib_sha256": "0" * 64,
        }
        orphan_p.write_text(json.dumps(orphan_cal), encoding="utf-8")
        rl = app0.load_calib_file(orphan_p)
        assert rl["ok"] is True
        st0 = anz._http_get_json(f"{vurl0}/api/status")
        assert st0["can_anchor"] is False
        assert "不存在" in st0["base_calib_lineage_error"]
        assert app0.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        c_o, r_o = anz._http_post_json(
            f"{vurl0}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_o == 409 and r_o["ok"] is False
    finally:
        srv0.shutdown()
        th0.join(timeout=2.0)
        app0.shutdown()
        srv0.server_close()

    # B) Same-path base file mutated on disk -> rejected with SHA mismatch; C) external reload race between preflight & begin
    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path / "env_tamper")
    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)
        orig_text = base_cal_p.read_text(encoding="utf-8")
        tampered = dict(base_cal)
        tampered["C_px"] = float(base_cal["C_px"]) + 0.123
        base_cal_p.write_text(json.dumps(tampered), encoding="utf-8")
        c_t, r_t = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_t == 409 and r_t["ok"] is False
        assert "已变更" in r_t["error"]

        # Restore original base file and create a second distinct base calib B for race injection
        base_cal_p.write_text(orig_text, encoding="utf-8")
        base_b_p = tmp_path / "env_tamper" / "base_b.json"
        cal_b = dict(base_cal)
        cal_b["C_px"] = float(base_cal["C_px"]) - 0.05
        base_b_p.write_text(json.dumps(cal_b), encoding="utf-8")
        sha_b = anz._sha256_file(base_b_p)

        orig_begin = app.begin_anchor_session
        raced = {"done": False}

        def _race_begin(*args, **kwargs):
            if not raced["done"]:
                raced["done"] = True
                rl_b = app.load_calib_file(base_b_p)
                assert rl_b["ok"] is True
            return orig_begin(*args, **kwargs)

        monkeypatch.setattr(app, "begin_anchor_session", _race_begin)
        c_r, r_r = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert raced["done"] is True
        assert c_r == 409 and r_r["ok"] is False
        assert "已变更" in r_r["error"]
        st_after = anz._http_get_json(f"{vurl}/api/status")
        assert st_after["anchor_session_active"] is False
        assert st_after["calib_sha256"] == sha_b
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_ui_anchor_strict_http_params_and_dark_drift_warn(tmp_path: pathlib.Path, monkeypatch):
    """Strict boolean/int/range validation returns HTTP 400; dark master drift triggers calib_anchor_drift_warn."""
    import time as _time
    import urllib.error as _urlerr
    import urllib.request as _urlreq

    dark_dir = tmp_path / "darks"
    dark_dir.mkdir(parents=True, exist_ok=True)
    dark_p = dark_dir / "master_dark_0030ms.npy"
    np.save(dark_p, np.full((180, 180), 95.0, dtype=np.float32))

    app, srv, th, vurl, base_cal, base_cal_p, _, _ = _make_mock_viewer_env(tmp_path)
    # Bind real dark master into base calib & reload
    base_cal["dark_path"] = str(dark_p)
    base_cal_p.write_text(json.dumps(base_cal), encoding="utf-8")
    assert app.load_calib_file(base_cal_p)["ok"] is True

    def _fake_station(raw_stack, lat, dark, white, **kwargs):
        s = _make_shot("s1", 95.0, 6.0, 6.5, cx=513.0, base_calib=base_cal)
        return {
            "ok": True, "reason": "", "circle": s["circle"], "disparities": s["disparities"], "roi_sat_px": 0, "roi_max_adu": 2000,
        }, np.zeros((20, 20), dtype=np.float32)

    monkeypatch.setattr(core, "measure_b1_lf_station", _fake_station)

    def _raw_post(path: str, raw_json: str) -> int:
        req = _urlreq.Request(
            f"{vurl}{path}",
            data=raw_json.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _urlreq.urlopen(req, timeout=5.0) as resp:
                return int(resp.status)
        except _urlerr.HTTPError as he:
            return int(he.code)

    try:
        assert app.cam.wait_fresh_frames(n_discard=1, min_delay_s=0.02, timeout_s=4.0)

        # Strict HTTP 400 validation checks (including allow_nonempty: "false" and n_shots: 1e309)
        assert _raw_post("/api/anchor/start", '{"allow_nonempty": "false"}') == 400
        assert _raw_post("/api/anchor/begin", '{"allow_nonempty": "false"}') == 400
        assert _raw_post("/api/anchor/start", '{"n_shots": 1e309}') == 400
        assert _raw_post("/api/anchor/start", '{"n_shots": 2}') == 400
        assert _raw_post("/api/anchor/start", '{"n_shots": true}') == 400
        assert _raw_post("/api/anchor/start", '{"interval_s": -1}') == 400
        assert _raw_post("/api/anchor/start", '{"mode": "bogus"}') == 400
        assert _raw_post("/api/anchor/start", '{"manual_ref_m": -5}') == 400

        # Complete anchor with real dark master
        c_ok, r_ok = anz._http_post_json(
            f"{vurl}/api/anchor/start", {"n_shots": 3, "mode": "fast", "interval_s": 0.0, "manual_ref_m": 95.0}
        )
        assert c_ok == 200 and r_ok["ok"] is True
        dl = _time.monotonic() + 8.0
        while _time.monotonic() < dl:
            st = anz._http_get_json(f"{vurl}/api/status")
            if st["anchor_job"]["state"] != "running":
                break
            _time.sleep(0.03)
        assert st["anchor_job"]["state"] == "ok"
        assert st["calib_anchor_drift_warn"] == ""

        # Mutate dark master on disk and update app.dark_f32 while keeping white & centers hashes identical!
        new_dark = np.full((180, 180), 108.0, dtype=np.float32)
        new_dark.setflags(write=False)
        with app.lock:
            app.dark_f32 = new_dark
            app._dark_sha_pair = (0, "")
        st_dd = anz._http_get_json(f"{vurl}/api/status")
        assert "暗场" in st_dd["calib_anchor_drift_warn"]
    finally:
        srv.shutdown()
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_ui_anchor_frontend_js_callbacks_via_node(tmp_path: pathlib.Path):
    """Execute actual HTML_PAGE <script> callbacks in Node to verify manualRef clearing, double-click lock, error persistence, and handoff text."""
    import re as _re
    import shutil as _shutil
    import subprocess as _sub

    node_bin = _shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    m = _re.search(r"<script>(.*)</script>", b1v.HTML_PAGE, _re.S)
    assert m is not None
    viewer_js = m.group(1)

    harness = r"""
const fs = require('fs');
const vm = require('vm');
const viewerJs = fs.readFileSync(process.argv[2], 'utf8');

function mkEl(id) {
  const classes = new Set();
  return {
    id, value: '', textContent: '', innerHTML: '', title: '', disabled: false, src: '',
    style: {}, options: [{value:'steady5'},{value:'fast'},{value:'30'},{value:'50'}],
    children: [],
    classList: {
      add: (...c) => c.forEach(x => classes.add(x)),
      remove: (...c) => c.forEach(x => classes.delete(x)),
      toggle: (x, on) => (on ? classes.add(x) : classes.delete(x)),
      contains: x => classes.has(x),
    },
    get className() { return [...classes].join(' '); },
    set className(v) { classes.clear(); String(v||'').split(/\s+/).filter(Boolean).forEach(x => classes.add(x)); },
    appendChild(ch) { this.children.push(ch); },
    click() { if (typeof this.onclick === 'function') return this.onclick(); },
  };
}
const ids = ['pill','metaPill','clock','btnShot','modeSel','manualRef','btnAnchor','btnUndo','btnWhite','expSel','btnQuit','anchorBar','anchorTitle','anchorDetail','anchorDots','vLf','vRef','vErr','shot','summaryBar','sumTitle','sumMae','sumMax','sumRmse','tbody','plot'];
const els = Object.fromEntries(ids.map(id => [id, mkEl(id)]));
els.modeSel.value = 'steady5';
els.expSel.value = '30';

let mockStatus = {
  busy: false, cap_cur: 0, cap_tot: 0, pending_writes: 0, pending_records: [], error: '',
  cam: { fresh: true, exp_ms: 30, exp_pending: false, sensor_temp_c: 24.5 },
  lidar: { connected: true, scanning: true, error: '' },
  has_calib: true, has_white: true, calib_estimator: 'blend_fftbp_jf49', calib_sha256: 'sha_base_0000',
  anchor_session_active: false, anchor_session_phase: '',
  anchor_job: { state: 'idle', phase: '', started_at: '', finished_at: '', reload_committed: false },
  calib_zero_anchor: null, calib_anchor_drift_warn: '', can_anchor: true, base_calib_lineage_error: '',
  default_mode: 'steady5', eval_mode: false, summary: { n: 0, mae_m: null }, records: [],
};

const posts = [];
let startGate = null;
let dropStartResp = false;
let failStatusCount = 0;
let nextStartResp = { ok: true, state: 'running' };
let nextCapResp = { ok: true, record: { id: 'pos_001' } };

const winListeners = {};
const sandbox = {
  console, Number, String, Boolean, Math, Date, Array, Object, JSON, Set, Promise,
  document: {
    activeElement: null,
    getElementById: id => els[id] || (els[id] = mkEl(id)),
    querySelectorAll: () => [],
    createElement: tag => mkEl(tag),
  },
  window: { addEventListener: (ev, fn) => { winListeners[ev] = fn; } },
  setInterval: () => 0,
  fetch: async (url, opts) => {
    if (url === '/api/status') {
      if (failStatusCount > 0) { failStatusCount--; throw new Error('status_network_drop'); }
      return { ok: true, json: async () => JSON.parse(JSON.stringify(mockStatus)) };
    }
    const body = opts && opts.body ? JSON.parse(opts.body) : {};
    posts.push({ url, body });
    if (url === '/api/anchor/start') {
      if (startGate) await startGate;
      if (dropStartResp) { dropStartResp = false; throw new Error('start_resp_dropped'); }
      return { ok: !!nextStartResp.ok, json: async () => nextStartResp };
    }
    if (url === '/api/capture') return { ok: true, json: async () => nextCapResp };
    return { ok: true, json: async () => ({ ok: true }) };
  },
};
vm.createContext(sandbox);
vm.runInContext(viewerJs, sandbox);

(async () => {
  await sandbox.poll(true);
  if (els.btnAnchor.disabled || els.btnShot.disabled) {
    throw new Error('initial ready poll did not enable controls');
  }

  // 1) Manual 95m anchor + in-flight lockout: while /api/anchor/start is pending, btnShot & Space MUST NOT fire formal capture with 95m!
  els.manualRef.value = '95';
  let releaseStart;
  startGate = new Promise(r => { releaseStart = r; });
  const p1 = els.btnAnchor.onclick();
  if (!els.btnShot.disabled || !els.manualRef.disabled || !els.btnAnchor.disabled) {
    throw new Error('formal controls not locked during in-flight /api/anchor/start');
  }
  const p2 = els.btnAnchor.onclick(); // rapid second click while in-flight
  const pShotMid = els.btnShot.onclick(); // click btnShot while start in-flight
  if (winListeners.keydown) winListeners.keydown({ code: 'Space', preventDefault: () => {} });
  if (posts.filter(p => p.url === '/api/capture').length !== 0) {
    throw new Error('formal capture fired while /api/anchor/start was in-flight');
  }
  mockStatus.anchor_job = { state: 'running', phase: 'capturing', shot_cur: 1, shot_tot: 5, started_at: 't0', finished_at: '' };
  mockStatus.anchor_session_active = true;
  releaseStart();
  await Promise.all([p1, p2, pShotMid]);
  startGate = null;
  const startPosts = posts.filter(p => p.url === '/api/anchor/start');
  if (startPosts.length !== 1) throw new Error('double click sent ' + startPosts.length + ' requests');
  if (startPosts[0].body.manual_ref_m !== 95) throw new Error('anchor did not send manual_ref_m=95');
  if (els.manualRef.value !== '') throw new Error('manualRef was not cleared after anchor start: ' + els.manualRef.value);
  if (!els.btnShot.disabled) throw new Error('btnShot unlocked while server reported anchor running');

  // Anchor finishes cleanly; subsequent formal shot at 97.5m must NOT carry manual_ref_m=95
  mockStatus.anchor_job = { state: 'ok', phase: 'done', started_at: 't0', finished_at: 't0e', reload_committed: true };
  mockStatus.anchor_session_active = false;
  await sandbox.poll(true);
  await els.btnShot.onclick();
  const capPosts = posts.filter(p => p.url === '/api/capture');
  if (capPosts.length !== 1) throw new Error('expected 1 capture post, got ' + capPosts.length);
  if ('manual_ref_m' in capPosts[0].body) throw new Error('manual_ref_m leaked into formal shot: ' + JSON.stringify(capPosts[0].body));

  // 2) Startup error after a previous failed job must persist across poll(), then clear when external CLI hot-reloads!
  mockStatus.anchor_job = { state: 'failed', phase: 'done', started_at: 't1', finished_at: 't2', reload_committed: false, error: 'old_fail', message: '旧失败' };
  await sandbox.poll(true);
  nextStartResp = { ok: false, error: '激光雷达未扫描且未填手输距离' };
  await els.btnAnchor.onclick();
  if (els.anchorTitle.textContent !== '无法启动零点锚定' || els.anchorDetail.textContent !== '激光雷达未扫描且未填手输距离') {
    throw new Error('startup error vanished after old failed job: ' + els.anchorTitle.textContent + ' | ' + els.anchorDetail.textContent);
  }
  // External CLI hot-reload changes calib_sha256 & sets idle -> must clear stale startup error and show green anchored bar!
  mockStatus.calib_sha256 = 'sha_ext_cli_9999';
  mockStatus.anchor_job = { state: 'idle', phase: '', started_at: '', finished_at: '', reload_committed: false };
  mockStatus.calib_zero_anchor = { z_anchor_mean_m: 95.02, n_shots_kept: 5, n_shots_total: 5, per_estimator: {} };
  await sandbox.poll(true);
  if (!els.anchorBar.classList.contains('ok') || !els.anchorTitle.textContent.includes('零点已锚定')) {
    throw new Error('external CLI reload did not clear stale error: ' + els.anchorBar.className + ' | ' + els.anchorTitle.textContent);
  }

  // 3) Handoff failure after reload committed must NOT falsely claim original calib remains!
  mockStatus.calib_sha256 = 'sha_committed_7777';
  mockStatus.anchor_job = {
    state: 'failed', phase: 'done', started_at: 't3', finished_at: 't4',
    reload_committed: true, out_calib_sha256: 'sha_committed_7777',
    error: 'final_live_white_sha_mismatch', message: '交接复核发现白场已变更',
  };
  await sandbox.poll(true);
  if (els.anchorTitle.textContent.includes('仍保持原标定') || !els.anchorTitle.textContent.includes('新标定已生效')) {
    throw new Error('handoff failure banner lied about live calib: ' + els.anchorTitle.textContent);
  }

  // 4) Dropped /api/anchor/start response + failed /api/status must keep controls locked and manualRef cleared until resync!
  mockStatus.anchor_job = { state: 'idle', phase: '', started_at: '', finished_at: '', reload_committed: false };
  mockStatus.anchor_session_active = false;
  mockStatus.calib_zero_anchor = null;
  await sandbox.poll(true);
  els.manualRef.value = '95';
  dropStartResp = true;
  failStatusCount = 1;
  await els.btnAnchor.onclick();
  if (els.manualRef.value !== '') throw new Error('manualRef lingered after dropped start response: ' + els.manualRef.value);
  if (!els.btnShot.disabled || !els.btnAnchor.disabled) throw new Error('controls unlocked before valid status resync');
  const capBefore = posts.filter(p => p.url === '/api/capture').length;
  await els.btnShot.onclick();
  if (winListeners.keydown) winListeners.keydown({ code: 'Space', preventDefault: () => {} });
  if (posts.filter(p => p.url === '/api/capture').length !== capBefore) {
    throw new Error('formal capture fired while unsynced after dropped start response');
  }
  // Server cancels anchor from second client; status recovers -> controls unlock and next shot has NO manual_ref_m!
  mockStatus.anchor_job = { state: 'cancelled', phase: 'done', started_at: 't5', finished_at: 't6', reload_committed: false };
  await sandbox.poll();
  if (els.btnShot.disabled) throw new Error('btnShot stayed locked after valid status resync');
  await els.btnShot.onclick();
  const lastCap = posts.filter(p => p.url === '/api/capture').slice(-1)[0];
  if (!lastCap || ('manual_ref_m' in lastCap.body)) {
    throw new Error('manual_ref_m leaked after dropped start response recovery: ' + JSON.stringify(lastCap));
  }
  console.log('NODE_UI_JS_OK');
})().catch(err => { console.error(err); process.exit(1); });
"""
    js_p = tmp_path / "viewer.js"
    har_p = tmp_path / "harness.js"
    js_p.write_text(viewer_js, encoding="utf-8")
    har_p.write_text(harness, encoding="utf-8")
    proc = _sub.run([node_bin, str(har_p), str(js_p)], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Node UI harness failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "NODE_UI_JS_OK" in proc.stdout

