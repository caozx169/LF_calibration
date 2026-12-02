"""Unit tests for lf_common.camera."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from lf_common.camera import (
    CameraStreamWorker,
    MockCameraBackend,
    configure_mars_mono12,
    read_camera_temps,
    restore_settings,
    set_camera_tec,
    snapshot_settings,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_import_camera_has_zero_sdk_or_hardware_calls():
    code = """
import sys
import lf_common
import lf_common.camera
assert "gxipy" not in sys.modules
assert "numpy.compat" not in sys.modules
assert lf_common.camera._DLL_DIR_HANDLES == []
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_unique_sn_enforcement_zero_or_multiple_matches_fail_fast():
    two_mars = [
        {"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
        {"index": 2, "sn": "CFR24070002", "model_name": "MARS-6500-18GTM-TF"},
    ]
    be = MockCameraBackend(devices=two_mars)
    info = be.open(serial="CFR24070002")
    assert info["sn"] == "CFR24070002"
    be.close()

    with pytest.raises(RuntimeError, match="not found"):
        be.open(serial="CFR99999999")

    dup_be = MockCameraBackend(
        devices=[
            {"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
            {"index": 2, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
        ]
    )
    with pytest.raises(RuntimeError, match="matched 2 devices"):
        dup_be.open(serial="CFR24070004")


def test_mono12_profile_vs_mono8_and_bayerrg8_snapshot_restore():
    # MARS Mono12 profile
    mars = MockCameraBackend(pixel_format="Mono8", shape=(16, 16))
    mars.open(serial="MOCK-CFR24070004")
    meta = configure_mars_mono12(mars, exp_ms=25.0, black_level=80.0, gain_db=0.0, reverse_xy=False)
    assert meta["pixel_format"] == "Mono12"
    assert mars.get_feature("PixelFormat") == (17825797, "Mono12")
    assert mars.get_feature("BlackLevel") == 80.0
    assert mars.get_feature("Gain") == 0.0
    assert mars.get_feature("ReverseX") is False
    assert mars.get_feature("ReverseY") is False
    assert mars.buffer_count_calls == [2]
    assert mars.newest_only_calls == [True]
    mars.close()

    # Mono8 snapshot + restore preserves enum tuple and reads back
    mono8 = MockCameraBackend(
        pixel_format="Mono8",
        shape=(16, 16),
        initial_features={"ExposureTime": 100000.0, "Gain": 1.5, "BlackLevel": 12.0},
    )
    mono8.open(serial="MOCK-CFR24070004")
    names = ["PixelFormat", "ExposureTime", "Gain", "BlackLevel", "TriggerMode"]
    orig8 = snapshot_settings(mono8, names)
    mono8.set_feature("ExposureTime", 50000.0)
    mono8.set_feature("Gain", 0.0)
    readback8 = restore_settings(mono8, orig8, names, verify=True)
    assert readback8 == orig8
    assert mono8.get_feature("PixelFormat") == (17301505, "Mono8")
    assert mono8.get_feature("BlackLevel") == 12.0
    mono8.close()

    # BayerRG8 snapshot + restore
    bayer = MockCameraBackend(
        devices=[{"index": 1, "sn": "MAE26070011", "model_name": "MER3-2020-42U3DC"}],
        pixel_format="BayerRG8",
        shape=(16, 16),
        initial_features={"ExposureTime": 60000.0, "Gain": 2.0, "ExposureAuto": (1, "Once")},
    )
    bayer.open(serial="MAE26070011")
    bnames = ["PixelFormat", "ExposureTime", "Gain", "ExposureAuto", "TriggerMode"]
    orig_b = snapshot_settings(bayer, bnames)
    bayer.set_feature("ExposureAuto", 0)
    bayer.set_feature("ExposureTime", 20000.0)
    bayer.set_feature("Gain", 0.0)
    readback_b = restore_settings(bayer, orig_b, bnames, verify=True)
    assert readback_b["PixelFormat"] == (17301513, "BayerRG8")
    assert readback_b["ExposureAuto"] == (1, "Once")
    bayer.close()


def test_software_trigger_and_frame_result_timeout_vs_incomplete():
    be = MockCameraBackend(
        pixel_format="BayerRG8",
        shape=(8, 8),
        frame_plan=["ok", "incomplete", "ok"],
    )
    be.open(serial="MOCK-CFR24070004")
    be.set_trigger_mode("software")
    be.stream_on()

    # Without trigger -> timeout (not incomplete)
    r_to = be.get_image(timeout_ms=100)
    assert r_to.is_timeout is True and r_to.is_incomplete is False and r_to.data is None

    # With software trigger -> complete frame
    be.trigger_software()
    r_ok = be.get_image(timeout_ms=100)
    assert not r_ok.is_timeout and not r_ok.is_incomplete
    assert r_ok.status == 0 and r_ok.frame_id == 1 and r_ok.device_ticks == 1_000_000
    assert r_ok.host_monotonic_ns > 0 and r_ok.host_wall_s > 0

    # Incomplete frame -> is_incomplete=True, is_timeout=False
    be.trigger_software()
    r_inc = be.get_image(timeout_ms=100)
    assert r_inc.is_timeout is False and r_inc.is_incomplete is True and r_inc.status == -1
    be.stream_off()
    be.close()


def test_worker_buffer_reuse_safety_and_named_multi_previews():
    be = MockCameraBackend(
        pixel_format="Mono12",
        shape=(32, 32),
        reusable_buffer=True,
        frame_delay_s=0.01,
        frame_plan=[
            np.full((32, 32), 100, dtype=np.uint16),
            np.full((32, 32), 200, dtype=np.uint16),
            np.full((32, 32), 300, dtype=np.uint16),
            np.full((32, 32), 400, dtype=np.uint16),
            np.full((32, 32), 500, dtype=np.uint16),
        ],
    )

    def preview_fn(arr: np.ndarray, _w: CameraStreamWorker) -> dict[str, bytes]:
        return {"full": b"FULL-" + bytes([int(arr[0, 0]) % 255]), "crop": b"CROP-" + bytes([int(arr[0, 0]) % 255])}

    worker = CameraStreamWorker(
        backend_factory=lambda: be,
        preview_builder=preview_fn,
        reconnect=False,
        auto_start=False,
    )
    # Remove accidental check; start worker
    worker.start()
    try:
        deadline = time.monotonic() + 3.0
        while not worker.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.connected

        burst = worker.grab_raw_burst(n_frames=3, timeout=3.0)
        assert burst["ok"] is True
        vals = [int(f[0, 0]) for f in burst["frames"]]
        # Because reusable_buffer=True overwrites the internal array on every get_image,
        # seeing 3 distinct values proves CameraStreamWorker copied each frame!
        assert len(set(vals)) == 3
        seq_f, jpg_f = worker.get_preview("full")
        seq_c, jpg_c = worker.get_preview("crop")
        assert seq_f > 0 and jpg_f.startswith(b"FULL-")
        assert seq_c > 0 and jpg_c.startswith(b"CROP-")
    finally:
        worker.shutdown()


def test_worker_cancel_mid_burst_then_fresh_burst_no_stale_leak():
    # First 2 frames succeed, then 3 timeouts pause burst long enough to cancel, then fresh frames arrive
    plan = [
        np.full((16, 16), 11, dtype=np.uint16),
        "timeout",
        "timeout",
        "timeout",
        np.full((16, 16), 77, dtype=np.uint16),
        np.full((16, 16), 78, dtype=np.uint16),
    ]
    be = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_plan=plan, frame_delay_s=0.02)
    worker = CameraStreamWorker(backend_factory=lambda: be, reconnect=False, auto_start=True)
    try:
        deadline = time.monotonic() + 3.0
        while not worker.connected and time.monotonic() < deadline:
            time.sleep(0.01)

        res_holder: dict = {}

        def run_first():
            res_holder["first"] = worker.grab_raw_burst(n_frames=3, timeout=3.0)

        t = threading.Thread(target=run_first)
        t.start()
        time.sleep(0.04)
        worker.cancel_active_capture("user_cancel")
        t.join(timeout=2.0)

        assert res_holder["first"]["ok"] is False
        assert "user_cancel" in res_holder["first"]["error"]

        # Fresh burst must NOT contain the stale frame from the cancelled burst
        second = worker.grab_raw_burst(n_frames=2, timeout=3.0)
        assert second["ok"] is True
        assert [int(f[0, 0]) for f in second["frames"]] != [11, 77]
    finally:
        worker.shutdown()


def test_worker_disconnect_reconnect_and_shutdown_wake_waiters():
    call_num = {"n": 0}

    def factory():
        call_num["n"] += 1
        if call_num["n"] == 1:
            return MockCameraBackend(
                pixel_format="Mono12",
                shape=(16, 16),
                frame_plan=["ok", "disconnect"],
                frame_delay_s=0.02,
            )
        return MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)

    worker = CameraStreamWorker(backend_factory=factory, reconnect=True, mock=True, auto_start=True)
    try:
        deadline = time.monotonic() + 3.0
        while not worker.connected and time.monotonic() < deadline:
            time.sleep(0.01)

        burst1 = worker.grab_raw_burst(n_frames=4, timeout=3.0)
        assert burst1["ok"] is False
        assert "stream_error" in burst1["error"]

        # Reconnects cleanly on second backend
        deadline = time.monotonic() + 3.0
        while (call_num["n"] < 2 or not worker.connected) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.connected

        # Shutdown wakes a pending burst waiter immediately
        slow_res: dict = {}

        def slow_burst():
            slow_res["res"] = worker.grab_raw_burst(n_frames=500, timeout=10.0)

        t = threading.Thread(target=slow_burst)
        t.start()
        time.sleep(0.03)
        t0 = time.monotonic()
        worker.shutdown()
        t.join(timeout=2.0)
        assert (time.monotonic() - t0) < 1.5
        assert slow_res["res"]["ok"] is False
    finally:
        worker.shutdown()


def test_zero_tec_fan_writes_on_startup_mock_status_and_explicit_tec_verify():
    be = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_delay_s=0.01)
    worker = CameraStreamWorker(backend_factory=lambda: be, reconnect=False, mock=True, auto_start=True)
    try:
        deadline = time.monotonic() + 3.0
        while not worker.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        _ = worker.status()
        _ = worker.read_temps_fresh()
        assert be.tec_write_count == 0
        assert be.fan_write_count == 0

        # Explicit TEC verification
        ok, err = set_camera_tec(be, enable=False, target_c=-5.0)
        assert ok is True and err == ""
        assert be.tec_write_count == 1
        assert read_camera_temps(be)["tec_target_c"] == -5.0

        be_fail = MockCameraBackend(fail_tec_verify=True)
        be_fail.open(serial="MOCK-CFR24070004")
        ok_f, err_f = set_camera_tec(be_fail, enable=True, target_c=0.0)
        assert ok_f is False and "mismatch" in err_f
        be_fail.close()
    finally:
        worker.shutdown()


def test_wait_fresh_frames_fails_on_disconnect_or_timeout():
    be = MockCameraBackend(pixel_format="Mono12", shape=(16, 16), frame_plan=["ok", "disconnect"], frame_delay_s=0.02)
    worker = CameraStreamWorker(backend_factory=lambda: be, reconnect=False, auto_start=True)
    try:
        time.sleep(0.1)
        with pytest.raises(RuntimeError):
            worker.wait_fresh_frames(n_discard=2, min_delay_s=0.02, timeout_s=0.5)
    finally:
        worker.shutdown()
