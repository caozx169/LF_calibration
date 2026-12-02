"""Regression, HTTP loopback, flat-layout delivery, barrier, and python -O tests for Commit 3a."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

from lf_common.camera import (
    CameraStreamWorker,
    DahengCameraBackend,
    MockCameraBackend,
    _read_gxipy_temps,
    configure_mars_mono12,
)
from lf_common.io import compute_u16_histogram_stats
from lf_common.rig import DualRigController, MockEafBackend
from lf_common.viewer import parse_query_params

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


def _http_post(url: str, raw_body: bytes, timeout: float = 5.0) -> tuple[int, dict[str, str], bytes]:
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


def _wait_until(pred, timeout_s: float = 6.0, msg: str = "condition") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {msg}")


# ---------------------------------------------------------------------------
# 1. Part A: Minimal lf_common extensions
# ---------------------------------------------------------------------------


def test_lf_common_extensions_pacing_framerate_stats_query_and_temp_fallback(monkeypatch):
    # 1a. configure_mars_mono12(..., disable_frame_rate_limit=True)
    be_fr = MockCameraBackend(pixel_format="Mono12", shape=(16, 16))
    be_fr.open(serial="MOCK-CFR24070004")
    assert be_fr.get_feature("AcquisitionFrameRateMode") == (1, "On")
    configure_mars_mono12(be_fr, exp_ms=20.0, disable_frame_rate_limit=True)
    assert be_fr.get_feature("AcquisitionFrameRateMode") == (0, "Off")
    be_fr.close()

    # 1b. CameraStreamWorker.grab_raw_burst(..., min_interval_s=...)
    be_pace = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)
    worker = CameraStreamWorker(backend_factory=lambda: be_pace, reconnect=False, auto_start=True)
    try:
        _wait_until(lambda: worker.connected, msg="worker connected")
        t0 = time.monotonic()
        res = worker.grab_raw_burst(n_frames=3, timeout=4.0, min_interval_s=0.10)
        dt = time.monotonic() - t0
        assert res["ok"] is True
        assert len(res["frames"]) == 3
        assert dt >= 0.18
        assert res["ts_list"][1] - res["ts_list"][0] >= 0.08
        assert res["ts_list"][2] - res["ts_list"][1] >= 0.08
    finally:
        worker.shutdown()

    # 1c. DahengCameraBackend.open(..., force_ip=...) GigE LLA recovery
    class _FakeDm:
        def __init__(self):
            self.ip = "169.254.12.34"
            self.force_calls = []

        def update_all_device_list(self, _timeout_ms=2000):
            return 1, [{"index": 1, "sn": "CFR24070002", "model_name": "MARS-6500", "ip": self.ip, "mac": "AA:BB:CC:DD:EE:FF"}]

        def gige_force_ip(self, mac, ip, mask, gw):
            self.force_calls.append((mac, ip, mask, gw))
            self.ip = ip

        def open_device_by_sn(self, sn):
            class _FakeCam:
                def __init__(self):
                    self.DeviceSerialNumber = type("F", (), {"is_implemented": lambda s: True, "get": lambda s: sn})()
                    self.DeviceModelName = type("F", (), {"is_implemented": lambda s: True, "get": lambda s: "MARS-6500"})()
                    self.Width = type("F", (), {"is_implemented": lambda s: True, "get": lambda s: 9344})()
                    self.Height = type("F", (), {"is_implemented": lambda s: True, "get": lambda s: 7000})()
            return _FakeCam()

    fake_dm = _FakeDm()
    fake_gx = types.SimpleNamespace(DeviceManager=lambda: fake_dm)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    daheng = DahengCameraBackend()
    daheng._gx = fake_gx
    daheng._dm = fake_dm
    info = daheng.open(serial="CFR24070002", force_ip="192.168.102.12")
    assert fake_dm.force_calls == [("AA:BB:CC:DD:EE:FF", "192.168.102.12", "255.255.255.0", "0.0.0.0")]
    assert info["ip"] == "192.168.102.12"

    # 1d. _read_gxipy_temps safe fallback & DeviceTemperatureSelector restore
    class _Feat:
        def __init__(self, val, rng=None):
            self.val = val
            self.rng = rng
            self.writes = []

        def is_implemented(self):
            return True

        def is_readable(self):
            return True

        def get(self):
            return self.val

        def set(self, v):
            self.writes.append(v)
            self.val = v

        def get_range(self):
            return self.rng

    class _FakeCamFallback:
        def __init__(self):
            self.DeviceTemperatureSelector = _Feat((2, "Mainboard"), {"Sensor": 1, "Mainboard": 2})
            self.DeviceTemperature = _Feat(24.5)
            self._Device__dev_handle = object()
            self._Device__remote_device_feature_control = types.SimpleNamespace(
                is_implemented=lambda name: name == "TecEnable",
                get_bool_feature=lambda name: types.SimpleNamespace(get=lambda: True),
            )

    class _BoomBool:
        def __init__(self, *_a):
            raise RuntimeError("BOOL_TEC_ENABLE boom")

    fake_gx_err = types.SimpleNamespace(
        BoolFeature=_BoomBool,
        GxFeatureID=types.SimpleNamespace(BOOL_TEC_ENABLE=99),
    )
    fcam = _FakeCamFallback()
    temps = _read_gxipy_temps(fcam, gx_mod=fake_gx_err)
    assert temps["tec_enable"] is True
    assert fcam.DeviceTemperatureSelector.val == 2  # restored to original Mainboard selector

    # 1e. compute_u16_histogram_stats opt-in p999_adu & dual sat
    arr = np.array([0, 100, 4089, 4090, 4094, 4095], dtype=np.uint16)
    base_st = compute_u16_histogram_stats(arr)
    assert "p999_adu" not in base_st
    assert "sat4090_cnt" not in base_st
    ext_st = compute_u16_histogram_stats(arr, include_p999=True, include_dual_sat=True)
    assert ext_st["p999_adu"] == 4095
    assert ext_st["sat4090_cnt"] == 3
    assert ext_st["sat4095_cnt"] == 1

    # 1f. parse_query_params
    fake_h = types.SimpleNamespace(path="/api/screen?fs=1&mode=red")
    assert parse_query_params(fake_h) == {"fs": ["1"], "mode": ["red"]}


# ---------------------------------------------------------------------------
# 2. Out-of-repo flat-layout P16Gen2 delivery & repo-root import tests
# ---------------------------------------------------------------------------


def test_out_of_repo_flat_layout_delivery_and_repo_imports(tmp_path: pathlib.Path):
    flat_dir = tmp_path / "p16gen2_flat"
    flat_dir.mkdir()
    shutil.copytree(
        REPO_ROOT / "lf_common",
        flat_dir / "lf_common",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        REPO_ROOT / "configs",
        flat_dir / "configs",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for ext in ("*.py", "*.html"):
        for src_p in TOOLS_DIR.glob(ext):
            if src_p.name == "__init__.py":
                continue
            shutil.copy2(src_p, flat_dir / src_p.name)

    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    clean_env["PYTHONUTF8"] = "1"

    # 2a. Direct execution (--help) from flat_dir with cleared PYTHONPATH (including Circle tools!)
    for fn in [
        "calibrate_rig_limits.py",
        "lf_lidar_viewer.py",
        "fov_lidar_viewer.py",
        "capture_white_matrix.py",
        "capture_fov_lidar.py",
        "capture_board_scan.py",
        "mars_white_timeseries_viewer.py",
        "circle_depth_viewer.py",
        "capture_circle_exposure_sequence.py",
    ]:
        proc = subprocess.run(
            [sys.executable, fn, "--help"],
            cwd=str(flat_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{fn} --help failed:\n{proc.stderr}"

    # 2b. Top-level bare imports in flat_dir: verify __file__ resolves inside flat_dir!
    check_flat = f"""
import pathlib
import lf_common
import lf_common.circle_target
import rig_control
import calibrate_rig_limits
import lf_lidar_viewer
import fov_lidar_viewer
import capture_white_matrix
import capture_fov_lidar
import capture_board_scan
import mars_white_timeseries_viewer
import circle_depth_viewer
import capture_circle_exposure_sequence

flat = pathlib.Path({repr(str(flat_dir))}).resolve()
for mod in (lf_common, lf_common.circle_target, rig_control, calibrate_rig_limits, lf_lidar_viewer,
            fov_lidar_viewer, capture_white_matrix, capture_fov_lidar, capture_board_scan,
            mars_white_timeseries_viewer, circle_depth_viewer, capture_circle_exposure_sequence):
    p = pathlib.Path(mod.__file__).resolve()
    assert flat in p.parents, f"{{mod.__name__}} resolved outside flat_dir: {{p}}"
"""
    proc_bare = subprocess.run(
        [sys.executable, "-c", check_flat],
        cwd=str(flat_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bare.returncode == 0, f"Flat bare import failed:\n{proc_bare.stdout}\n{proc_bare.stderr}"

    # 2c. Circle depth viewer (--replay-raw) + TargetMeter + exposure sequence post-capture TargetMeter import in flat_dir!
    cal_dir = tmp_path / "circle_cal"
    cal_dir.mkdir()
    centers_path = cal_dir / "centers.npy"
    centers = np.zeros((20, 20, 2), dtype=np.float32)
    yy_c, xx_c = np.indices((20, 20))
    centers[..., 0] = 100.0 + yy_c * 13.0
    centers[..., 1] = 100.0 + xx_c * 13.0
    np.save(centers_path, centers)
    cal_path = cal_dir / "circle_lookup_newwhite.json"
    cal_path.write_text(
        json.dumps(
            {
                "method": "circle_pchip",
                "centers_file": str(centers_path),
                "view_shape_hw": [20, 20],
                "disparity_knots": [-1.0, 1.0],
                "inverse_distance_knots": [0.02, 0.06],
                "training_field_box_xy": [[0.1, 0.1], [0.9, 0.9]],
            }
        ),
        encoding="utf-8",
    )
    raw_replay = cal_dir / "replay_7000x9344.raw"
    np.zeros((7000, 9344), dtype=np.uint8).tofile(raw_replay)
    cdv_out = tmp_path / "cdv_flat_out"
    check_circle_flat = f"""
import pathlib, time, types
from fastapi.testclient import TestClient
import circle_depth_viewer as cdv
from lf_common.circle_target import TargetMeter, read_mono8, extract_views, locate_anywhere

args = types.SimpleNamespace(
    calibration=pathlib.Path({repr(str(cal_path))}),
    repo=pathlib.Path({repr(str(flat_dir))}),
    output=pathlib.Path({repr(str(cdv_out))}),
    serial="CFR24070004",
    port=0,
    exposure_ms=100.0,
    gain_db=0.0,
    replay_raw=pathlib.Path({repr(str(raw_replay))}),
)
viewer = cdv.Viewer(args)
app = cdv.create_app(viewer)
with TestClient(app) as client:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = client.get("/api/status").json()
        if st["model_ready"] and st["camera"]["fresh"]:
            break
        time.sleep(0.05)
    st = client.get("/api/status").json()
    assert st["model_ready"] is True
    assert st["camera"]["replay"] is True
    assert st["camera"]["fresh"] is True
    r_prev = client.get("/preview.jpg")
    assert r_prev.status_code == 200 and r_prev.content.startswith(b"\\xff\\xd8")

# Verify capture_circle_exposure_sequence post-capture TargetMeter import works in flat_dir
m = TargetMeter(pathlib.Path({repr(str(cal_path))}))
assert m.cal["method"] == "circle_pchip"
assert callable(read_mono8) and callable(extract_views) and callable(locate_anywhere)
"""
    proc_circle = subprocess.run(
        [sys.executable, "-c", check_circle_flat],
        cwd=str(flat_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_circle.returncode == 0, f"Flat circle_depth_viewer/TargetMeter failed:\n{proc_circle.stdout}\n{proc_circle.stderr}"

    # 2d. Two-directory P16Gen2 split layout (zwo_eaf_sdk/ vs lidar_tools/) per motorized_rig_manual.md
    zwo_dir = tmp_path / "zwo_eaf_sdk"
    lidar_dir = tmp_path / "lidar_tools"
    zwo_dir.mkdir()
    lidar_dir.mkdir()
    shutil.copytree(flat_dir / "lf_common", zwo_dir / "lf_common")
    shutil.copytree(flat_dir / "lf_common", lidar_dir / "lf_common")
    for fn in ("rig_control.py", "calibrate_rig_limits.py"):
        shutil.copy2(TOOLS_DIR / fn, zwo_dir / fn)
    for ext in ("*.py", "*.html"):
        for src_p in TOOLS_DIR.glob(ext):
            if src_p.name in ("__init__.py", "rig_control.py", "calibrate_rig_limits.py"):
                continue
            shutil.copy2(src_p, lidar_dir / src_p.name)

    check_split = f"""
import pathlib, sys
sys.path.insert(0, {repr(str(zwo_dir))})
import rig_control
import calibrate_rig_limits
import lf_lidar_viewer
import fov_lidar_viewer
import circle_depth_viewer

zwo = pathlib.Path({repr(str(zwo_dir))}).resolve()
lid = pathlib.Path({repr(str(lidar_dir))}).resolve()
assert zwo in pathlib.Path(rig_control.__file__).resolve().parents
assert zwo in pathlib.Path(calibrate_rig_limits.__file__).resolve().parents
assert lid in pathlib.Path(lf_lidar_viewer.__file__).resolve().parents
assert lid in pathlib.Path(fov_lidar_viewer.__file__).resolve().parents
assert lid in pathlib.Path(circle_depth_viewer.__file__).resolve().parents
"""
    proc_split = subprocess.run(
        [sys.executable, "-c", check_split],
        cwd=str(lidar_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_split.returncode == 0, f"Two-directory split layout failed:\n{proc_split.stdout}\n{proc_split.stderr}"

    # 2e. Direct mock calibration execution from flat_dir
    rep_out = tmp_path / "flat_cal_report.json"
    proc_cal = subprocess.run(
        [sys.executable, "calibrate_rig_limits.py", "--mock", "--report", str(rep_out)],
        cwd=str(flat_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cal.returncode == 0, f"Flat calibrate_rig_limits --mock failed:\n{proc_cal.stderr}"
    rep_data = json.loads(rep_out.read_text(encoding="utf-8"))
    assert rep_data["gate_passed"] is True

    # 2f. Repo-root scripts.tools.* imports with cleared PYTHONPATH
    check_repo = """
import scripts.tools.rig_control
import scripts.tools.calibrate_rig_limits
import scripts.tools.lf_lidar_viewer
import scripts.tools.fov_lidar_viewer
import scripts.tools.mars_white_timeseries_viewer
import scripts.tools.capture_white_matrix
import scripts.tools.capture_board_scan
import scripts.tools.capture_fov_lidar
import scripts.tools.circle_depth_viewer
import scripts.tools.capture_circle_exposure_sequence
"""
    proc_repo = subprocess.run(
        [sys.executable, "-c", check_repo],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_repo.returncode == 0, f"Repo scripts.tools.* import failed:\n{proc_repo.stderr}"


# ---------------------------------------------------------------------------
# 3. CLI --help & --mock --write smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    [
        "calibrate_rig_limits.py",
        "lf_lidar_viewer.py",
        "fov_lidar_viewer.py",
        "mars_white_timeseries_viewer.py",
        "circle_depth_viewer.py",
        "capture_white_matrix.py",
        "capture_board_scan.py",
        "capture_fov_lidar.py",
        "capture_mer3_white_timeseries.py",
        "capture_circle_exposure_sequence.py",
        "capture_circle_live_once.py",
        "capture_galaxy_exposure_stack.py",
    ],
)
def test_all_migrated_clis_help_smoke(script_name: str):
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


def test_calibrate_rig_limits_mock_write_json(tmp_path: pathlib.Path):
    cfg_out = tmp_path / "rig_devices.json"
    rep_out = tmp_path / "cal_report.json"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "calibrate_rig_limits.py"),
            "--mock",
            "--write",
            "--cfg",
            str(cfg_out),
            "--report",
            str(rep_out),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cfg = json.loads(cfg_out.read_text(encoding="utf-8"))
    rep = json.loads(rep_out.read_text(encoding="utf-8"))
    assert "motors" in cfg and "zoom" in cfg["motors"] and "focus" in cfg["motors"]
    assert rep["gate_passed"] is True


# ---------------------------------------------------------------------------
# 4. HTTP Loopback (port=0) tests for all 4 base viewers
# ---------------------------------------------------------------------------


def test_mars_white_timeseries_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import mars_white_timeseries_viewer as mwt

    out_root = tmp_path / "mwt_out"
    cam = mwt.CameraWorker(exp_ms=20.0, black_level=80.0, mock=True)
    rec = mwt.TimeseriesRecorder(camera=cam, out_root=out_root)
    app = mwt.ViewerApp(camera=cam, recorder=rec)
    srv = mwt.build_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(lambda: cam.status()["connected"] and cam.raw_frame_seq >= 1, msg="mock cam ready")

        c_root, _, b_root = _http_get(f"{base}/")
        assert c_root == 200
        html = b_root.decode("utf-8")
        for dom_id in ("fullImg", "statusLine", "mainBtn", "subInfo"):
            assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        st = json.loads(b_st)
        assert st["camera"]["connected"] is True

        c_full, _, b_full = _http_get(f"{base}/snap/full.jpg")
        c_crop, _, b_crop = _http_get(f"{base}/snap/crop.jpg")
        assert c_full == 200 and b_full.startswith(b"\xff\xd8")
        assert c_crop == 200 and b_crop.startswith(b"\xff\xd8")

        # Malformed JSON -> 400 with zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/start", b"{bad")
        assert c_bad == 400
        assert rec.status()["state"] == "idle"

        # Verify NO /api/shutdown on mars_white_timeseries_viewer
        c_sd, _, _ = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 404

        # Start recording -> 409 on exposure/tec while recording
        c_start, _, b_start = _http_post(
            f"{base}/api/start",
            json.dumps({"mode": "smoke", "frames_per_group": 1, "note": "loopback"}).encode("utf-8"),
        )
        assert c_start == 200 and json.loads(b_start)["ok"] is True

        c_exp_busy, _, _ = _http_post(f"{base}/api/exposure", b'{"exp_ms": 30}')
        c_tec_busy, _, _ = _http_post(f"{base}/api/tec", b'{"enable": false}')
        assert c_exp_busy == 409
        assert c_tec_busy == 409

        _wait_until(lambda: rec.status()["groups_done"] >= 1, timeout_s=6.0, msg="group 0 saved")
        c_stop, _, _ = _http_post(f"{base}/api/stop", b"{}")
        assert c_stop == 200
        _wait_until(lambda: not rec.is_recording(), timeout_s=6.0, msg="recorder stopped")

        sdir = pathlib.Path(json.loads(b_start)["session_dir"])
        assert (sdir / "manifest.json").is_file()
        assert (sdir / "timeseries.csv").is_file()
        assert (sdir / "capture_note.txt").is_file()
        assert (sdir / "sample_0000" / "frame_00.tif").is_file()
    finally:
        rec.stop()
        cam.shutdown()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_lf_lidar_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import lf_lidar_viewer as llv

    out_dir = tmp_path / "llv_out"
    app = llv.SyncCaptureApp(out_dir=out_dir, lidar_frames=1, lf_frames=1, mock=True)
    srv = llv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(
            lambda: app.cam.connected and app.cam.raw_frame_seq >= 1 and app.lidar.scanning and app.lidar.latest_raw_seq >= 1,
            msg="llv mock cam + lidar ready",
        )

        c_root, _, b_root = _http_get(f"{base}/")
        assert c_root == 200
        html = b_root.decode("utf-8")
        for dom_id in ("st_cam", "st_motor", "st_lidar", "st_tgt", "bCap", "e50", "bFlip", "note"):
            assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        st = json.loads(b_st)
        assert st["camera"]["connected"] is True and st["lidar"]["scanning"] is True

        for snap in ("/snap/lf.jpg", "/snap/lidar.jpg", "/snap/lidar_rgb.jpg"):
            code, _, body = _http_get(f"{base}{snap}")
            assert code == 200 and body.startswith(b"\xff\xd8")

        with urllib.request.urlopen(f"{base}/stream/lf.mjpg", timeout=5) as resp:
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            assert b"--frame\r\nContent-Type: image/jpeg" in resp.read(128)

        # Malformed JSON -> 400 zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/capture", b"{bad json")
        assert c_bad == 400
        assert app.status()["saved_count"] == 0

        # 409 when cap_lock is held
        assert app.cap_lock.acquire(blocking=False)
        try:
            c_409, _, _ = _http_post(f"{base}/api/camera", b'{"flip180": false}')
            assert c_409 == 409
        finally:
            app.cap_lock.release()

        # Real mock capture + undo
        c_cap, _, b_cap = _http_post(f"{base}/api/capture", b'{"note": "test_pt"}', timeout=12.0)
        assert c_cap == 200
        res_cap = json.loads(b_cap)
        assert res_cap["ok"] is True
        st_dir = out_dir / res_cap["station"]
        assert (st_dir / "lf_raw.tif").is_file()
        assert (st_dir / "lidar_points.npz").is_file()
        assert (st_dir / "meta.json").is_file()

        c_undo, _, b_undo = _http_post(f"{base}/api/undo", b"{}")
        assert c_undo == 200 and json.loads(b_undo)["ok"] is True

        # Shutdown route
        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        app.shutdown()
        srv.server_close()


def test_fov_lidar_viewer_loopback_port0(tmp_path: pathlib.Path):
    from scripts.tools import fov_lidar_viewer as flv

    sdir = tmp_path / "fov_out"
    app = flv.FovLidarViewerApp(session_dir=sdir, lf_frames_per_step=1, lidar_frames=1, mock=True)
    srv = flv.create_http_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_until(
            lambda: app.cam.connected and app.cam.raw_frame_seq >= 1 and app.lidar.scanning and app.lidar.latest_raw_seq >= 1,
            msg="fov mock cam + lidar ready",
        )

        c_root, _, b_root = _http_get(f"{base}/")
        assert c_root == 200
        html = b_root.decode("utf-8")
        for dom_id in ("p_cam", "p_lid", "p_mot", "st_input", "btn_multi", "btn_fixed", "st_tbody", "job_banner", "job_msg"):
            assert f'id="{dom_id}"' in html

        c_st, _, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        assert json.loads(b_st)["camera"]["connected"] is True

        c_jpg, _, b_jpg = _http_get(f"{base}/snap/lf.jpg")
        assert c_jpg == 200 and b_jpg.startswith(b"\xff\xd8")

        with urllib.request.urlopen(f"{base}/stream/lf.mjpg", timeout=5) as resp:
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            assert b"--frame\r\nContent-Type: image/jpeg" in resp.read(128)

        # Malformed JSON -> 400 zero side effects
        c_bad, _, _ = _http_post(f"{base}/api/capture", b"{bad")
        assert c_bad == 400
        assert app.status()["job"]["running"] is False

        # 409 when capture lock held
        assert app.cap_lock.acquire(blocking=False)
        try:
            c_409, _, _ = _http_post(f"{base}/api/camera", b'{"fov_guides": false}')
            assert c_409 == 409
        finally:
            app.cap_lock.release()

        # Fixed capture + QA endpoint
        c_cap, _, b_cap = _http_post(
            f"{base}/api/capture",
            b'{"station": "st01", "capture_mode": "fixed"}',
        )
        assert c_cap == 200 and json.loads(b_cap)["ok"] is True
        _wait_until(lambda: not app.status()["job"]["running"], timeout_s=10.0, msg="fov fixed capture finish")
        assert app.status()["job"]["phase"] == "done"

        c_qa, _, b_qa = _http_get(f"{base}/qa/st01")
        assert c_qa == 200 and b_qa.startswith(b"\xff\xd8")

        c_sd, _, b_sd = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd == 200 and json.loads(b_sd)["ok"] is True
        th.join(timeout=4.0)
        assert not th.is_alive()
    finally:
        app.shutdown()
        srv.server_close()


def test_circle_depth_viewer_fastapi_testclient_replay(tmp_path: pathlib.Path, monkeypatch):
    from fastapi.testclient import TestClient
    from scripts.tools import circle_depth_viewer as cdv

    raw_path = tmp_path / "replay.raw"
    raw_arr = np.full((64, 64), 100, dtype=np.uint8)
    raw_arr.tofile(raw_path)

    class _MockMeter:
        def __init__(self, cal_path, repo_path):
            self.cal = {"method": "mock_pchip"}

        def load_model(self):
            return

        def preview(self, raw, target=None):
            return np.full((64, 64, 3), 120, dtype=np.uint8)

        def measure(self, raw, raw_path="", on_detect=None):
            if on_detect is not None:
                on_detect([32.0, 32.0, 10.0])
            return {
                "method": "mock_pchip",
                "raw": str(raw_path),
                "calibration": "mock.json",
                "target_full_xy_radius": [32.0, 32.0, 10.0],
                "disparity": 0.5,
                "depth_m": 20.05,
                "within_training_field_box": True,
                "within_intended_19p5_20p5m": True,
            }

    monkeypatch.setattr(cdv, "TargetMeter", _MockMeter)
    monkeypatch.setattr(cdv, "read_mono8", lambda p: np.fromfile(p, dtype=np.uint8).reshape(64, 64))

    args = types.SimpleNamespace(
        calibration=tmp_path / "cal.json",
        repo=tmp_path,
        output=tmp_path / "cdv_out",
        serial="CFR24070004",
        port=0,
        exposure_ms=100.0,
        gain_db=0.0,
        replay_raw=raw_path,
    )
    viewer = cdv.Viewer(args)
    app = cdv.create_app(viewer)
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.headers.get("Cache-Control") == "no-store"

        _wait_until(lambda: viewer.model_ready and viewer.camera.status()["fresh"], msg="cdv replay ready")

        r_st = client.get("/api/status")
        assert r_st.status_code == 200
        assert r_st.json()["camera"]["replay"] is True

        r_prev = client.get("/preview.jpg")
        assert r_prev.status_code == 200 and r_prev.content.startswith(b"\xff\xd8")

        # Invalid laser_m -> 422
        r_bad = client.post("/api/capture", json={"laser_m": -5})
        assert r_bad.status_code == 422

        r_cap = client.post("/api/capture", json={"laser_m": 20.0})
        assert r_cap.status_code == 200
        ident = r_cap.json()["id"]

        _wait_until(lambda: not viewer.busy, timeout_s=6.0, msg="cdv capture complete")
        assert viewer.records[ident]["status"] == "complete"
        assert (args.output / ident / "measurement.json").is_file()

        r_csv = client.get("/measurements.csv")
        assert r_csv.status_code == 200 and ident in r_csv.text

        r_sd = client.post("/api/shutdown")
        assert r_sd.status_code == 200 and r_sd.json() == {"stopped": True}


# ---------------------------------------------------------------------------
# 5. Frame-barrier failure propagation & python -O tests
# ---------------------------------------------------------------------------


def test_fov_wait_fresh_frames_failure_propagates_to_station_capture(tmp_path: pathlib.Path):
    from scripts.tools import fov_lidar_viewer as flv
    from scripts.tools import lf_lidar_viewer as llv

    # 5a. Direct timeout / disconnect raises in FovCameraWorker.wait_fresh_frames()
    be_disc = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_plan=["ok", "disconnect"], frame_delay_s=0.02)
    cam_disc = flv.FovCameraWorker(auto_start=True, backend_factory=lambda: be_disc)
    try:
        time.sleep(0.12)
        with pytest.raises(RuntimeError):
            cam_disc.wait_fresh_frames(n_discard=2, min_delay_s=0.02, timeout_s=0.4)
    finally:
        cam_disc.shutdown()

    # 5b. End-to-end station capture MUST fail and NEVER write station_meta.json when barrier fails!
    cfg = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    rig = DualRigController(cfg_path=SNAPSHOT_PATH, backend=MockEafBackend(cfg, initial_pos={"zoom": 33738, "focus": 32750}))
    # Provide enough frames to connect & start, then stall on timeouts so wait_fresh_frames after focus move fails
    plan = ["ok", "ok", "ok"] + ["timeout"] * 20
    be_stall = MockCameraBackend(pixel_format="Mono12", shape=(32, 32), frame_plan=plan, frame_delay_s=0.03)
    cam_stall = flv.FovCameraWorker(auto_start=True, backend_factory=lambda: be_stall)
    lidar = llv.LidarWorker(init_power=35, auto_start=True, mock=True)
    sdir = tmp_path / "barrier_fail_sess"
    app = flv.FovLidarViewerApp(session_dir=sdir, rig=rig, cam=cam_stall, lidar=lidar, lf_frames_per_step=1, lidar_frames=1)
    try:
        _wait_until(
            lambda: cam_stall.connected and cam_stall.raw_frame_seq >= 1 and lidar.scanning and lidar.latest_raw_seq >= 1,
            msg="stall cam + lidar ready",
        )
        # Move focus to trigger wait_fresh_frames() barrier; ensure timeout_s is short via monkeypatch on cam_stall
        orig_wait = cam_stall.wait_fresh_frames
        cam_stall.wait_fresh_frames = lambda n_discard=2, min_delay_s=0.25, timeout_s=4.0, **kw: orig_wait(
            n_discard=n_discard, min_delay_s=0.05, timeout_s=0.25, **kw
        )
        res = app.start_capture(station="fail_st", capture_mode="multi_focus", focus_steps=[32600])
        assert res["ok"] is True
        _wait_until(lambda: not app.status()["job"]["running"], timeout_s=8.0, msg="barrier failure propagates")
        job = app.status()["job"]
        assert job["phase"] == "error"
        assert not (sdir / "fail_st").exists()
        assert list(sdir.glob("_tmp_*")) == []
    finally:
        app.shutdown()


def test_capture_board_scan_python_dash_o_safe(tmp_path: pathlib.Path):
    out_dir = tmp_path / "board_o"
    script = f"""
import pathlib, sys
import numpy as np
sys.path.insert(0, r"{str(TOOLS_DIR)}")
import capture_board_scan as cbs
import capture_white_matrix as cwm
from lf_common.rig import DualRigController

class _FakeFeat:
    def __init__(self, v): self.v = v
    def set(self, v): self.v = v
    def get(self): return self.v

class _FakeCam:
    ExposureTime = _FakeFeat(30000.0)
    def close_device(self): pass

yy, xx = np.mgrid[0:13*60, 0:13*80]
_pattern = (1200 + 600 * np.cos(2 * np.pi * xx / 91.0) * np.cos(2 * np.pi * yy / 91.0)).astype(np.uint16)
cwm.open_mars6500 = lambda: (None, _FakeCam(), {{"model": "MOCK", "sn": "MOCK-13", "width": 13*80, "height": 13*60}})
cwm.grab_burst = lambda cam, n: [_pattern.copy() for _ in range(n)]
cwm.read_camera_temps = lambda cam: {{"sensor_temp_c": 24.0, "mainboard_temp_c": 30.0, "tec_enable": True}}
cbs.DualRigController = lambda: DualRigController(mock=True)

sys.argv = [
    "capture_board_scan.py",
    "--mode", "offaxis",
    "--f-peak", "32750",
    "--n-frames", "2",
    "--out-dir", r"{str(out_dir)}",
]
rc = cbs.main()
assert rc == 0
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
    assert proc.returncode == 0, f"python -O capture_board_scan failed:\n{proc.stdout}\n{proc.stderr}"
    assert (out_dir / "scan_summary.json").is_file()
    assert (out_dir / "capture_note.txt").is_file()


def test_circle_depth_viewer_imports_lf_common_target_meter_cleanly():
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    clean_env["PYTHONUTF8"] = "1"
    check_code = """
import pathlib
import sys
import lf_common.circle_target as ct
import scripts.tools.circle_depth_viewer as cdv

assert cdv.TargetMeter is ct.TargetMeter
assert cdv.read_mono8 is ct.read_mono8
assert all("scripts_202610_circle_v5" not in p for p in sys.path)
"""
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"lf_common TargetMeter import failed:\n{proc.stdout}\n{proc.stderr}"


def test_capture_white_matrix_open_mars6500_raw_strict_int_and_dual_sn_reversed_order(monkeypatch):
    from scripts.tools import capture_white_matrix as cwm

    class _StrictEnum:
        def __init__(self, initial, valid):
            self.val = initial
            self.valid = valid
            self.writes = []

        def is_implemented(self):
            return True

        def get(self):
            return self.val

        def set(self, v):
            self.writes.append(v)
            if type(v) is not int:
                raise TypeError(f"Expected enum_value type is int, not {type(v)}")
            self.val = (v, self.valid[v])

    class _SimpleFeat:
        def __init__(self, val):
            self.val = val

        def is_implemented(self):
            return True

        def get(self):
            return self.val

        def set(self, v):
            self.val = v

    class _FakeRawCam:
        def __init__(self, sn: str):
            self.DeviceModelName = _SimpleFeat("MARS-6500-18GTM-TF")
            self.DeviceSerialNumber = _SimpleFeat(sn)
            self.Width = _SimpleFeat(9344)
            self.Height = _SimpleFeat(7000)
            self.PixelFormat = _StrictEnum((0x01080001, "Mono8"), {0x01080001: "Mono8", 0x01100005: "Mono12"})
            self.BlackLevelAuto = _StrictEnum((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.BlackLevel = _SimpleFeat(0.0)
            self.GainAuto = _StrictEnum((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.Gain = _SimpleFeat(0.0)
            self.ExposureAuto = _StrictEnum((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.TriggerMode = _StrictEnum((1, "On"), {0: "Off", 1: "On"})
            self.ReverseX = _SimpleFeat(True)
            self.ReverseY = _SimpleFeat(True)
            self.ExposureTime = _SimpleFeat(10000.0)

    devs_a = [
        {"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
        {"index": 2, "sn": "CFR24070002", "model_name": "MARS-6500-18GTM-TF"},
    ]
    devs_b = list(reversed(devs_a))

    for dev_list in (devs_a, devs_b):
        class _FakeDm:
            def __init__(self, devices):
                self.devices = devices
                self.opened_sns = []

            def update_all_device_list(self, _timeout_ms=2000):
                return len(self.devices), list(self.devices)

            def open_device_by_sn(self, sn: str):
                self.opened_sns.append(sn)
                return _FakeRawCam(sn)

        fake_gx = types.SimpleNamespace(DeviceManager=lambda: _FakeDm(dev_list))
        monkeypatch.setattr(cwm, "load_gxipy", lambda: fake_gx)

        # Ambiguous call without serial or mla_block must fail fast
        with pytest.raises(RuntimeError, match="Multiple cameras"):
            cwm.open_mars6500()

        # --mla-block 9 selects CFR24070002 regardless of enumeration order
        _, cam9, meta9 = cwm.open_mars6500(mla_block=9)
        assert meta9["sn"] == "CFR24070002"
        assert meta9["pixel_format"] == "Mono12"
        assert cam9.PixelFormat.writes == [0x01100005]

        # --mla-block 13 selects CFR24070004 regardless of enumeration order
        _, cam13, meta13 = cwm.open_mars6500(mla_block=13)
        assert meta13["sn"] == "CFR24070004"
        assert meta13["pixel_format"] == "Mono12"
        assert cam13.PixelFormat.writes == [0x01100005]


def test_calibrate_rig_limits_and_fov_viewer_dual_mars_sn_reversed_order(tmp_path: pathlib.Path):
    from scripts.tools import calibrate_rig_limits as crl
    from scripts.tools import fov_lidar_viewer as flv
    from scripts.tools import lf_lidar_viewer as llv

    cfg = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    devs_a = [
        {"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
        {"index": 2, "sn": "CFR24070002", "model_name": "MARS-6500-18GTM-TF"},
    ]
    devs_b = list(reversed(devs_a))

    for dev_list in (devs_a, devs_b):
        # 1. calibrate_rig_limits.RealRigHardware binds exact SN for mla_block=9 and 13
        for mla_b, expected_sn in ((9, "CFR24070002"), (13, "CFR24070004")):
            rig_be = MockEafBackend(cfg, initial_pos={"zoom": 35000, "focus": 33000})
            cam_be = MockCameraBackend(devices=dev_list, pixel_format="Mono12", shape=(16, 16))
            hw = crl.RealRigHardware(
                "60008053e069f0dc",
                "6000c49e7e82a410",
                mla_block=mla_b,
                exp_ms=20.0,
                rig_backend=rig_be,
                cam_backend=cam_be,
            )
            try:
                assert hw.cam_meta["sn"] == expected_sn
            finally:
                hw.close()

        # 2. Ambiguous FovCameraWorker without serial fails fast on dual MARS
        be_amb = MockCameraBackend(devices=dev_list, pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)
        w_amb = flv.FovCameraWorker(auto_start=True, backend_factory=lambda: be_amb)
        try:
            _wait_until(lambda: "Multiple cameras" in w_amb.status()["error"], timeout_s=3.0, msg="ambiguous dual MARS error")
            assert w_amb.connected is False
        finally:
            w_amb.shutdown()

        # 3. FovLidarViewerApp resolves expected SN for mla_block 9 vs 13
        for mla_b, expected_sn in ((9, "CFR24070002"), (13, "CFR24070004")):
            rig = DualRigController(cfg_path=SNAPSHOT_PATH, backend=MockEafBackend(cfg, initial_pos={"zoom": 33738, "focus": 32750}))
            be_sel = MockCameraBackend(devices=dev_list, pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)
            lidar = llv.LidarWorker(init_power=35, auto_start=True, mock=True)
            app = flv.FovLidarViewerApp(
                session_dir=tmp_path / f"fov_sn_{mla_b}",
                mla_block=mla_b,
                mock=False,
                rig=rig,
                cam=flv.FovCameraWorker(
                    auto_start=True,
                    mla_block=mla_b,
                    serial=expected_sn,
                    backend_factory=lambda b=be_sel: b,
                ),
                lidar=lidar,
            )
            try:
                _wait_until(lambda: app.cam.connected, timeout_s=3.0, msg="selected MARS connected")
                assert app.camera_sn == expected_sn
                assert app.cam.status()["sn"] == expected_sn
            finally:
                app.shutdown()


def test_lf_lidar_viewer_retains_neuv_dll_directory_handle(monkeypatch):
    from scripts.tools import lf_lidar_viewer as llv

    sentinel = object()
    monkeypatch.setattr(llv, "_NEUV_DLL_HANDLES", [])
    monkeypatch.setattr(llv, "_NEUV_ADDED_DLL_DIRS", set())
    monkeypatch.setattr(os, "add_dll_directory", lambda _d: sentinel)

    class _FakeSdk:
        def __getattr__(self, _name):
            return types.SimpleNamespace(argtypes=None, restype=None)

    monkeypatch.setattr(llv.ctypes, "CDLL", lambda _p: _FakeSdk())
    w = llv.LidarWorker(auto_start=False, mock=False)
    w._init_sdk()
    assert sentinel in llv._NEUV_DLL_HANDLES

