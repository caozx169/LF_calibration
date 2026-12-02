"""Regression, HTTP loopback, SN-enforcement, pacing, and python -O tests for Commit 3b (12/01-02 tools)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from lf_common.camera import CameraStreamWorker, MockCameraBackend

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "scripts" / "tools"
SNAPSHOT_PATH = REPO_ROOT / "configs" / "rig_devices.p16gen2.snapshot.json"


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _http_post(url: str, raw_body: bytes, timeout: float = 10.0) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        url,
        data=raw_body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _wait_until(pred, timeout_s: float = 8.0, msg: str = "condition") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {msg}")


# ---------------------------------------------------------------------------
# 1. Subprocess --help across ALL 15 12/01-02 scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    [
        "b1_9x9_core.py",
        "fit_b1_9x9_calib.py",
        "extract_20261130_lossless_cache.py",
        "lf_4d_fast_diff_engine.py",
        "lf_turbulence_core.py",
        "render_rig_layout.py",
        "capture_dark_and_leak_check.py",
        "capture_pupil_cards.py",
        "capture_pupil_edge_sweep.py",
        "capture_rgb_pupil_white.py",
        "pupil_cards_viewer.py",
        "rgb_pupil_viewer.py",
        "b1_9x9_ranging_viewer.py",
        "lf_turbulence_viewer.py",
        "lf_fast_station_viewer.py",
    ],
)
def test_all_1201_1202_scripts_help_smoke(script_name: str):
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / script_name), "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. HTTP Loopback (port=0) tests for ALL 5 12/01-02 viewers
# ---------------------------------------------------------------------------


def test_pupil_cards_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import pupil_cards_viewer as pcv

    out_root = tmp_path / "pcv_out"
    app = pcv.PupilViewerApp(out_root=out_root, port=0, frames=1, mock=True)
    srv = pcv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(lambda: app.cam.connected and app.cam.raw_frame_seq >= 1, msg="pcv mock cam ready")

        for route in ("/", "/index.html"):
            c_root, _, b_root = _http_get(f"{base}{route}")
            assert c_root == 200
            html = b_root.decode("utf-8")
            for dom_id in ("camSn", "progPill", "tempPill", "motorPill", "liveImg", "msgText", "dirText", "cardsGrid"):
                assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        st = json.loads(b_st)
        assert st["ok"] is True and len(st["cards"]) == 9

        c_jpg, _, b_jpg = _http_get(f"{base}/snap/live.jpg")
        assert c_jpg == 200 and b_jpg.startswith(b"\xff\xd8")

        # Malformed JSON -> 400 with zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/capture", b"{bad")
        assert c_bad == 400
        assert app.status_dict()["done_count"] == 0

        # Unknown card_id -> 400
        c_unk, _, _ = _http_post(f"{base}/api/capture", b'{"card_id": "UNKNOWN_CARD"}')
        assert c_unk == 400

        # 409 when busy
        assert app.cap_lock.acquire(blocking=False)
        try:
            c_409, _, _ = _http_post(f"{base}/api/capture", b'{"card_id": "OPEN_start"}')
            assert c_409 == 409
        finally:
            app.cap_lock.release()

        # Real mock capture
        c_cap, _, b_cap = _http_post(f"{base}/api/capture", b'{"card_id": "OPEN_start"}', timeout=15.0)
        assert c_cap == 200 and json.loads(b_cap)["ok"] is True
        assert (app.session_dir / "session_summary.json").is_file()
        assert (app.session_dir / "capture_note.txt").is_file()
        sub_dirs = list(app.session_dir.glob("OPEN_start_*"))
        assert len(sub_dirs) == 1
        assert (sub_dirs[0] / "frame_00.tif").is_file()
        assert (sub_dirs[0] / "card_meta.json").is_file()

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        th.join(timeout=2.0)
        app.close()
        srv.server_close()


def test_rgb_pupil_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import rgb_pupil_viewer as rpv

    out_root = tmp_path / "rgb_out"
    app = rpv.RGBPupilViewerApp(out_root=out_root, port=0, mock=True)
    srv = rpv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(lambda: app.cam.connected and app.cam.raw_frame_seq >= 1, msg="rpv mock cam ready")

        for route in ("/", "/index.html"):
            c_root, _, b_root = _http_get(f"{base}{route}")
            assert c_root == 200
            html = b_root.decode("utf-8")
            assert "rgb_screen_calibrator.html" in html
            for dom_id in ("camSn", "progPill", "expPill", "tempPill", "motorPill", "liveImg", "msgText", "errText", "rowsBox"):
                assert f'id="{dom_id}"' in html

        for sroute in ("/screen", "/screen.html"):
            c_scr, _, b_scr = _http_get(f"{base}{sroute}")
            assert c_scr == 200 and b'id="hud"' in b_scr

        # Query-string parsing ?fs=1 and ?fs=0 via parse_query_params
        c_fs1, _, b_fs1 = _http_get(f"{base}/api/screen?fs=1")
        assert c_fs1 == 200 and json.loads(b_fs1)["color"] == "BLUE"
        _, _, b_st1 = _http_get(f"{base}/api/status")
        assert json.loads(b_st1)["screen"]["fullscreen"] is True

        c_fs0, _, _ = _http_get(f"{base}/api/screen?fs=0")
        assert c_fs0 == 200
        _, _, b_st0 = _http_get(f"{base}/api/status")
        assert json.loads(b_st0)["screen"]["fullscreen"] is False

        c_jpg, _, b_jpg = _http_get(f"{base}/snap/live.jpg")
        assert c_jpg == 200 and b_jpg.startswith(b"\xff\xd8")

        # Malformed JSON -> 400
        c_bad, _, _ = _http_post(f"{base}/api/set_screen", b"{bad")
        assert c_bad == 400
        c_bad_col, _, _ = _http_post(f"{base}/api/set_screen", b'{"color": "ULTRAVIOLET"}')
        assert c_bad_col == 400

        c_set, _, b_set = _http_post(f"{base}/api/set_screen", b'{"color": "RED"}')
        assert c_set == 200 and json.loads(b_set)["ok"] is True
        c_ack, _, _ = _http_post(f"{base}/api/screen_ack", b'{"seq": 2, "color": "RED", "fullscreen": true}')
        assert c_ack == 200

        # 409 when busy
        assert app.cap_lock.acquire(blocking=False)
        try:
            c_409_card, _, _ = _http_post(f"{base}/api/capture_card", b'{"card_id": "OPEN"}')
            c_409_man, _, _ = _http_post(f"{base}/api/capture_manual", b'{"color": "BLUE", "card_id": "OPEN"}')
            assert c_409_card == 409
            assert c_409_man == 409
        finally:
            app.cap_lock.release()

        # Invalid manual request -> 400
        c_inv, _, _ = _http_post(f"{base}/api/capture_manual", b'{"color": "BLUE", "card_id": "INVALID"}')
        assert c_inv == 400

        # Valid manual single capture
        c_man, _, b_man = _http_post(f"{base}/api/capture_manual", b'{"color": "BLUE", "card_id": "OPEN"}', timeout=20.0)
        assert c_man == 200 and json.loads(b_man)["ok"] is True
        assert (app.session_dir / "session_state.json").is_file()
        assert (app.session_dir / "capture_note.txt").is_file()

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        th.join(timeout=2.0)
        app.close()
        srv.server_close()


def test_b1_9x9_ranging_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import b1_9x9_ranging_viewer as b1v

    out_dir = tmp_path / "b1_out"
    app = b1v.B1RangingApp(out_dir=out_dir, exp_ms=30, lf_frames=1, lidar_frames=1, mock=True)
    srv = b1v.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(lambda: app.cam.status()["fresh"] and app.lidar.scanning, msg="b1 mock cam + lidar ready")

        for route in ("/", "/index.html"):
            c_root, _, b_root = _http_get(f"{base}{route}")
            assert c_root == 200
            html = b_root.decode("utf-8")
            for dom_id in (
                "pill", "expSel", "btnWhite", "btnQuit", "live", "shot", "btnShot",
                "modeSel", "manualRef", "btnUndo", "vLf", "vRef", "vErr", "plot", "tbody",
            ):
                assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        st = json.loads(b_st)
        assert st["cam"]["connected"] is True and st["lidar"]["scanning"] is True

        c_csv, _, b_csv = _http_get(f"{base}/measurements.csv")
        assert c_csv == 200 and b"z_lf_m" in b_csv

        c_jpg, _, b_jpg = _http_get(f"{base}/snap/live.jpg")
        assert c_jpg == 200 and b_jpg.startswith(b"\xff\xd8")

        with urllib.request.urlopen(f"{base}/stream/live.mjpg", timeout=5) as resp:
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            assert b"--frame\r\nContent-Type: image/jpeg" in resp.read(128)

        # /shot/<id>.jpg prefix route
        shot_dir = out_dir / "pos_001"
        shot_dir.mkdir(parents=True, exist_ok=True)
        (shot_dir / "shot_overlay.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        c_shot, _, b_shot = _http_get(f"{base}/shot/pos_001.jpg")
        assert c_shot == 200 and b_shot.startswith(b"\xff\xd8")
        c_shot_404, _, _ = _http_get(f"{base}/shot/pos_999.jpg")
        assert c_shot_404 == 404
        c_shot_400, _, _ = _http_get(f"{base}/shot/..bad.jpg")
        assert c_shot_400 == 400

        # /api/reload_calib
        c_rel_bad, _, _ = _http_post(f"{base}/api/reload_calib", b'{"calib_path": "/does/not/exist.json"}')
        assert c_rel_bad == 400
        calib_file = tmp_path / "frozen.json"
        calib_file.write_text(json.dumps({"exp_ms": 30, "estimator": "D_2d_ecc", "A_px_m": 100.0, "C_px": 0.0}), encoding="utf-8")
        c_rel_ok, _, b_rel_ok = _http_post(f"{base}/api/reload_calib", json.dumps({"calib_path": str(calib_file)}).encode("utf-8"))
        assert c_rel_ok == 200 and json.loads(b_rel_ok)["ok"] is True

        # Malformed JSON -> 400
        c_bad, _, _ = _http_post(f"{base}/api/capture", b"{bad")
        assert c_bad == 400

        # 409 when busy
        assert app.cap_lock.acquire(blocking=False)
        try:
            c_409_cap, _, _ = _http_post(f"{base}/api/capture", b"{}")
            c_409_exp, _, _ = _http_post(f"{base}/api/exposure", b'{"exp_ms": 50}')
            c_409_wh, _, _ = _http_post(f"{base}/api/capture_white", b"{}")
            assert c_409_cap == 409
            assert c_409_exp == 409
            assert c_409_wh == 409
        finally:
            app.cap_lock.release()

        # Exposure switch
        c_exp, _, b_exp = _http_post(f"{base}/api/exposure", b'{"exp_ms": 50}')
        assert c_exp == 200 and json.loads(b_exp)["ok"] is True
        _wait_until(lambda: app.cam.status()["exp_ms"] == 50, msg="b1 exposure updated to 50")

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_lf_turbulence_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import lf_turbulence_viewer as ltv

    out_root = tmp_path / "turb_out"
    app = ltv.TurbulenceObserverApp(out_root=out_root, exp_ms=80, mock=True, mock_mode="turbulence")
    srv = ltv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(lambda: app.status_payload()["cam"]["fresh"] and app._jpg_seq >= 1, msg="ltv mock ready")

        for route in ("/", "/index.html"):
            c_root, _, b_root = _http_get(f"{base}{route}")
            assert c_root == 200
            html = b_root.decode("utf-8")
            for dom_id in (
                "pill", "camInfo", "mockSel", "expSel", "btnQuit", "btnModeFar", "btnModeNear",
                "btnClearNear", "liveWrap", "dragBox", "vmaxSel", "btnResetRef", "diffImg", "liveImg",
                "btnRec", "durSel", "tagInp", "zInp", "recStat", "mDf", "mDn", "mCorr", "mShift",
                "mR0", "mR0u", "plot", "sessBody", "reportCard", "reportTitle", "reportJsonLink", "reportImg",
            ):
                assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        assert json.loads(b_st)["cam"]["mock"] is True

        for sroute in ("/stream/live.mjpg", "/stream/diff.mjpg"):
            with urllib.request.urlopen(f"{base}{sroute}", timeout=5) as resp:
                assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
                assert b"--frame\r\nContent-Type: image/jpeg" in resp.read(128)

        # /session/<id>/<file>
        s_dir = out_root / "turb_demo"
        s_dir.mkdir(parents=True, exist_ok=True)
        (s_dir / "summary.json").write_text('{"n_frames": 10}', encoding="utf-8")
        c_sf, _, b_sf = _http_get(f"{base}/session/turb_demo/summary.json")
        assert c_sf == 200 and json.loads(b_sf)["n_frames"] == 10

        # Malformed JSON -> 400 zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/roi", b"{bad")
        assert c_bad == 400

        c_roi, _, b_roi = _http_post(f"{base}/api/roi", b'{"which": "far", "box": [30, 120, 100, 190]}')
        assert c_roi == 200 and json.loads(b_roi)["ok"] is True
        c_cfg, _, b_cfg = _http_post(f"{base}/api/config", b'{"mock_mode": "shake", "vmax_pct": 15}')
        assert c_cfg == 200 and json.loads(b_cfg)["ok"] is True
        c_rst, _, b_rst = _http_post(f"{base}/api/reset_ref", b"{}")
        assert c_rst == 200 and json.loads(b_rst)["ok"] is True

        # 409 when recording
        with app.lock:
            app.rec_state = "recording"
        try:
            c_409_rec, _, _ = _http_post(f"{base}/api/record", b'{"duration_s": 10}')
            c_409_roi, _, _ = _http_post(f"{base}/api/roi", b'{"which": "near", "box": null}')
            assert c_409_rec == 409
            assert c_409_roi == 409
        finally:
            with app.lock:
                app.rec_state = "idle"

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


def test_lf_fast_station_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import lf_fast_station_viewer as fsv

    out_root = tmp_path / "fast_out"
    app = fsv.FastStationApp(
        out_root=out_root,
        exp_ms=30,
        duration_s=2.0,
        lidar_frames=1,
        mock=True,
        init_far_roi=(30, 120, 110, 190),
        init_near_roi=(30, 120, 15, 80),
    )
    srv = fsv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(
            lambda: app.status_payload()["cam"]["fresh"] and app.lidar.status()["seq"] >= 1 and app._jpg_seq >= 1,
            msg="fsv mock ready",
        )

        for route in ("/", "/index.html"):
            c_root, _, b_root = _http_get(f"{base}{route}")
            assert c_root == 200
            html = b_root.decode("utf-8")
            for dom_id in (
                "pill", "hdrSub", "btnQuit", "banner", "btnFar", "btnNear", "btnClrNear",
                "liveWrap", "dragBox", "lFarSat", "lNearSat", "lLidar", "lTemp",
                "outDir", "expSel", "durSel", "noteInp", "btnCap", "btnUndo", "lidMeta", "stCnt", "stBody",
            ):
                assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        assert json.loads(b_st)["cam"]["mock"] is True

        for sroute in ("/stream/live.mjpg", "/stream/lidar.mjpg"):
            with urllib.request.urlopen(f"{base}{sroute}", timeout=5) as resp:
                assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
                assert b"--frame\r\nContent-Type: image/jpeg" in resp.read(128)

        # Malformed JSON -> 400 zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/capture", b"{bad")
        assert c_bad == 400
        assert len(app.stations) == 0

        # Capture + 409 busy check + undo
        c_cap, _, b_cap = _http_post(f"{base}/api/capture", b'{"duration_s": 2.0, "note": "smoke"}')
        assert c_cap == 200 and json.loads(b_cap)["ok"] is True

        c_409, _, _ = _http_post(f"{base}/api/roi", b'{"which": "near", "box": null}')
        assert c_409 == 409

        _wait_until(lambda: app.status_payload()["cap_state"] == "idle", timeout_s=12.0, msg="fsv capture finish")
        st_after = app.status_payload()
        assert st_after["cap_error"] == ""
        assert len(st_after["stations"]) == 1
        st_folder = out_root / st_after["stations"][0]["folder"]
        assert (st_folder / "station_meta.json").is_file()
        assert (st_folder / "capture_note.txt").is_file()
        assert (st_folder / "roi_far_u16.npz").is_file()
        assert (st_folder / "lidar_frames.npz").is_file()
        assert (st_folder / "ref_full_00.tiff").is_file()

        c_undo, _, b_undo = _http_post(f"{base}/api/undo", b"{}")
        assert c_undo == 200 and json.loads(b_undo)["ok"] is True
        assert (out_root / "_trash_undo" / st_after["stations"][0]["folder"]).is_dir()

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        th.join(timeout=2.0)
        app.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. TurbulenceSourceWorker SN enforcement, pacing & flush_after_exp_change
# ---------------------------------------------------------------------------


def test_turbulence_worker_explicit_sn_vs_empty_sn_fallback():
    from scripts.tools.lf_turbulence_viewer import TurbulenceSourceWorker

    # Explicit --sn must NOT silently fall back to info[0] when SN is absent
    be_only_13 = MockCameraBackend(
        devices=[{"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"}],
        pixel_format="Mono12",
        shape=(16, 16),
        frame_delay_s=0.01,
    )
    w_strict = TurbulenceSourceWorker(
        exp_ms=30,
        target_sn="CFR24070002",
        mock=False,
        backend_factory=lambda: be_only_13,
    )
    try:
        _wait_until(lambda: "CFR24070002" in w_strict.status()["error"], timeout_s=3.0, msg="strict SN error reported")
        st_s = w_strict.status()
        assert st_s["connected"] is False
        assert be_only_13.open_count == 0
    finally:
        w_strict.stop()

    # Empty --sn allows index fallback and resolves camera profile from opened SN
    be_fb = MockCameraBackend(
        devices=[{"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"}],
        pixel_format="Mono12",
        shape=(16, 16),
        frame_delay_s=0.01,
    )
    w_fb = TurbulenceSourceWorker(
        exp_ms=30,
        target_sn="",
        mock=False,
        backend_factory=lambda: be_fb,
    )
    try:
        _wait_until(lambda: w_fb.status()["fresh"], timeout_s=4.0, msg="fallback SN connected")
        st_f = w_fb.status()
        assert st_f["connected"] is True
        assert st_f["sn"] == "CFR24070004"
        assert st_f["mla_n"] == 13
    finally:
        w_fb.stop()


def test_camera_stream_worker_exp_flush_and_min_interval_pacing():
    be = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)
    worker = CameraStreamWorker(
        backend_factory=lambda: be,
        exp_ms=20.0,
        flush_after_exp_change=1,
        reconnect=False,
        auto_start=True,
    )
    try:
        _wait_until(lambda: worker.connected and worker.raw_frame_seq >= 1, msg="worker connected")
        seq_before = worker.raw_frame_seq
        worker.request_exposure(40.0)
        _wait_until(lambda: worker.pending_exp_ms is None and abs(worker.exp_ms - 40.0) < 0.1, msg="exp updated")
        # Wait briefly for next streamed frame after flush
        _wait_until(lambda: worker.raw_frame_seq >= seq_before + 1, msg="post-flush frame ingested")
        # Burst pacing check
        res = worker.grab_raw_burst(n_frames=3, timeout=4.0, min_interval_s=0.08)
        assert res["ok"] is True and len(res["frames"]) == 3
        assert res["ts_list"][1] - res["ts_list"][0] >= 0.06
        assert res["ts_list"][2] - res["ts_list"][1] >= 0.06
    finally:
        worker.shutdown()


# ---------------------------------------------------------------------------
# 4. python -O safety across viewers and capture_pupil_edge_sweep
# ---------------------------------------------------------------------------


def test_python_dash_o_safety_viewers_and_edge_sweep(tmp_path: pathlib.Path):
    out_sweep = tmp_path / "edge_sweep_o"
    out_turb = tmp_path / "turb_o"
    out_fast = tmp_path / "fast_o"
    script = f"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, r"{str(TOOLS_DIR)}")
from lf_common.camera import MockCameraBackend
from lf_common.rig import DualRigController
import capture_pupil_edge_sweep as cpes
import lf_turbulence_viewer as ltv
import lf_fast_station_viewer as fsv

# 1. lf_turbulence_viewer _record_worker with lat=None under -O must record error (not crash or succeed silently)
app_t = ltv.TurbulenceObserverApp(out_root=pathlib.Path(r"{str(out_turb)}"), mock=True)
app_t.lat = None
app_t.far_roi = None
app_t._record_worker(1.0, "o_test")
assert app_t.rec_state == "idle"
assert "not initialized" in app_t.rec_error
app_t.shutdown()

# 2. lf_fast_station_viewer _capture_worker with lat=None under -O must record cap_error
app_f = fsv.FastStationApp(out_root=pathlib.Path(r"{str(out_fast)}"), mock=True, enable_lidar=False)
app_f.lat = None
app_f.far_roi = None
app_f._capture_worker("ST99", 1.0, "o_test")
assert app_f.cap_state == "idle"
assert "not initialized" in app_f.cap_error
app_f.shutdown()

# 3. capture_pupil_edge_sweep --mode sweep-card under -O with MockCameraBackend & mock DualRigController
be = MockCameraBackend(
    devices=[{{"index": 1, "sn": "CFR24070002", "model_name": "MARS-6500"}}],
    pixel_format="Mono12",
    shape=(360, 480),
)
cpes.DualRigController = lambda: DualRigController(mock=True)
cpes.open_camera_auto = lambda force_ip="192.168.102.12", target_sn="CFR24070002": (
    None,
    be,
    be.open(serial=target_sn, allow_index_fallback=False, force_ip=force_ip),
)
sys.argv = [
    "capture_pupil_edge_sweep.py",
    "--session-dir", r"{str(out_sweep)}",
    "--mode", "sweep-card",
    "--card", "OPEN",
    "--exp-ms", "30",
    "--f-best", "33000",
    "--offsets", "0",
    "--frames", "2",
]
rc = cpes.main()
if rc != 0:
    raise SystemExit(rc)
"""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -O safety test failed:\n{proc.stdout}\n{proc.stderr}"
    assert (out_sweep / "session_state.json").is_file()
    assert (out_sweep / "capture_note.txt").is_file()
    assert (out_sweep / "OPEN" / "s01_f33000_dfp000" / "station_meta.json").is_file()


def test_lf_turbulence_core_and_fit_calib_io_delegation(tmp_path: pathlib.Path):
    from scripts.tools import lf_turbulence_core as ltc

    arr = np.arange(16, dtype=np.uint16).reshape(4, 4)
    tiff_p = tmp_path / "delegated.tiff"
    nbytes, sha = ltc.write_tiff_u16_atomic(tiff_p, arr)
    assert tiff_p.is_file()
    assert nbytes == 256 + 32
    assert len(sha) == 64

    # Test fit_b1_9x9_calib CLI end-to-end writing frozen JSON via write_json_atomic
    sdir = tmp_path / "b1_sess"
    sdir.mkdir()
    recs = []
    for i, z in enumerate((30.0, 50.0, 80.0, 100.0)):
        d = 120.0 / z + 0.1
        recs.append({
            "id": f"pos_{i+1:03d}",
            "lf_ok": True,
            "z_ref_m": z,
            "occluded": False,
            "roi_sat_px": 0,
            "exp_ms": 30,
            "circle": {"cx": 512.0},
            "disparities": {"D_2d_ecc": d, "D_esf_cent": d, "D_lsf_peak": d, "D_disk_cent": d},
        })
    (sdir / "records.json").write_text(json.dumps(recs), encoding="utf-8")
    out_calib = tmp_path / "calib_out.json"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "fit_b1_9x9_calib.py"), str(sdir), "--out", str(out_calib)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    calib = json.loads(out_calib.read_text(encoding="utf-8"))
    assert abs(calib["A_px_m"] - 120.0) < 0.1


def test_capture_scripts_mock_helpers_and_contracts(tmp_path: pathlib.Path):
    from scripts.tools import (
        capture_dark_and_leak_check as cdlc,
        capture_pupil_cards as cpc,
        capture_rgb_pupil_white as crw,
    )

    # 1. capture_dark_and_leak_check: explicit SN strict vs empty SN fallback + frame_u16_stats
    be_strict = MockCameraBackend(
        devices=[{"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500"}],
        pixel_format="Mono12",
        shape=(32, 32),
    )
    with pytest.raises(RuntimeError):
        cdlc.open_camera_auto(target_sn="CFR24070002", backend=be_strict)
    _, cam_fb, info_fb = cdlc.open_camera_auto(target_sn="", backend=be_strict)
    assert info_fb["sn"] == "CFR24070004"
    cam_fb.close()

    arr_u16 = np.array([[0, 100], [4090, 4095]], dtype=np.uint16)
    st_dark = cdlc.frame_u16_stats(arr_u16)
    assert st_dark["n_zero"] == 1 and st_dark["n_sat4095"] == 1 and st_dark["max"] == 4095

    # 2. capture_pupil_cards: Mono12 config, dual sat/p999 stats, grab + auto_pick_exposure
    be_cards = MockCameraBackend(
        devices=[{"index": 1, "sn": "CFR24070002", "model_name": "MARS-6500"}],
        pixel_format="Mono12",
        shape=(120, 160),
    )
    _, cam_c, _ = cpc.open_camera_auto(target_sn="CFR24070002", backend=be_cards)
    try:
        cpc.configure_camera(cam_c, black_level=80.0)
        frames, exp_rb, fmeta = cpc.grab_frames_clean(cam_c, exp_ms=20.0, n_frames=2, flush_frames=1)
        assert len(frames) == 2 and abs(exp_rb - 20.0) < 0.1 and len(fmeta) == 2
        st_c = cpc.fast_frame_stats(arr_u16)
        assert st_c["sat4090"] == 2 and st_c["sat4095"] == 1 and "p999" in st_c
        best_exp, best_st = cpc.auto_pick_exposure(cam_c, init_ms=20.0)
        assert best_exp >= 1.0 and "p999" in best_st
    finally:
        cam_c.close()

    # 3. capture_rgb_pupil_white: zone_9_means, compute_folded_cell_and_qa, save_state_and_note
    rng = np.random.default_rng(1)
    master = np.full((180, 180), 200.0, dtype=np.float32) + rng.normal(0.0, 2.0, (180, 180)).astype(np.float32)
    master[4::9, 4::9] += 1800.0
    zs = crw.zone_9_means(master)
    st_crw = crw.fast_frame_stats(master.astype(np.uint16))
    assert "center" in zs and zs["center"] > 200.0
    sdir = tmp_path / "crw_state"
    sdir.mkdir()
    qa_jpg = sdir / "qa.jpg"
    metrics = crw.compute_folded_cell_and_qa(
        master, "BLUE_OPEN", 30.0, st_crw, zs, 25.0, qa_jpg, dark_pedestal=95.0, pitch_nom=9
    )
    assert metrics["n_cells_folded"] > 10 and qa_jpg.is_file()
    crw.save_state_and_note(sdir, {"captures": [], "locked_exp_ms": {"BLUE": 30.0}}, {"sn": "MOCK", "model": "MARS-6500", "black_level": 80.0})
    assert (sdir / "session_state.json").is_file() and (sdir / "capture_note.txt").is_file()
