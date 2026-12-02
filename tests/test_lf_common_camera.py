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
    GX_PIXEL_FORMAT_MONO12,
    CameraStreamWorker,
    MockCameraBackend,
    _select_device_from_list,
    configure_mars_mono12,
    read_camera_temps,
    resolve_mars_serial,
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


def test_configure_mars_mono12_raw_device_strict_int_enums_and_readback():
    class _StrictEnumFeature:
        def __init__(self, initial: tuple[int, str], valid_map: dict[int, str]):
            self.val = initial
            self.valid_map = valid_map
            self.set_calls: list[object] = []

        def is_implemented(self) -> bool:
            return True

        def get(self):
            return self.val

        def set(self, v) -> None:
            self.set_calls.append(v)
            if type(v) is not int:
                raise TypeError(f"Expected enum_value type is int, not {type(v)}")
            if v not in self.valid_map:
                raise ValueError(f"Out of range enum value: {v}")
            self.val = (v, self.valid_map[v])

    class _SimpleFeature:
        def __init__(self, val):
            self.val = val

        def is_implemented(self) -> bool:
            return True

        def get(self):
            return self.val

        def set(self, v) -> None:
            self.val = v

    class _DataStream:
        def __init__(self):
            self.buf_nums: list[int] = []
            self.StreamBufferHandlingMode = _StrictEnumFeature(
                (1, "OldestFirst"), {1: "OldestFirst", 2: "OldestFirstOverwrite", 3: "NewestOnly"}
            )

        def set_acquisition_buffer_number(self, n: int) -> None:
            self.buf_nums.append(int(n))

    class _RawGxipyDevice:
        def __init__(self, reject_mono12: bool = False):
            self.DeviceModelName = _SimpleFeature("MARS-6500-18GTM-TF")
            self.DeviceSerialNumber = _SimpleFeature("CFR24070004")
            self.Width = _SimpleFeature(9344)
            self.Height = _SimpleFeature(7000)
            self.PixelFormat = _StrictEnumFeature(
                (0x01080001, "Mono8"),
                {0x01080001: "Mono8", 0x01100005: "Mono8" if reject_mono12 else "Mono12"},
            )
            self.BlackLevelAuto = _StrictEnumFeature((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.BlackLevel = _SimpleFeature(0.0)
            self.GainAuto = _StrictEnumFeature((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.Gain = _SimpleFeature(0.0)
            self.ExposureAuto = _StrictEnumFeature((2, "Continuous"), {0: "Off", 2: "Continuous"})
            self.TriggerMode = _StrictEnumFeature((1, "On"), {0: "Off", 1: "On"})
            self.AcquisitionFrameRateMode = _StrictEnumFeature((1, "On"), {0: "Off", 1: "On"})
            self.ReverseX = _SimpleFeature(True)
            self.ReverseY = _SimpleFeature(True)
            self.ExposureTime = _SimpleFeature(10000.0)
            self.data_stream = [_DataStream()]

    raw_ok = _RawGxipyDevice(reject_mono12=False)
    meta = configure_mars_mono12(
        raw_ok,
        exp_ms=25.0,
        black_level=80.0,
        gain_db=0.0,
        reverse_xy=False,
        disable_frame_rate_limit=True,
    )
    assert meta["pixel_format"] == "Mono12"
    assert meta["sn"] == "CFR24070004"
    assert raw_ok.PixelFormat.set_calls == [GX_PIXEL_FORMAT_MONO12]
    assert raw_ok.PixelFormat.get() == (0x01100005, "Mono12")
    assert raw_ok.BlackLevelAuto.set_calls == [0]
    assert raw_ok.GainAuto.set_calls == [0]
    assert raw_ok.ExposureAuto.set_calls == [0]
    assert raw_ok.TriggerMode.set_calls == [0]
    assert raw_ok.AcquisitionFrameRateMode.set_calls == [0]
    assert raw_ok.data_stream[0].buf_nums == [2]
    assert raw_ok.data_stream[0].StreamBufferHandlingMode.set_calls == [3]

    raw_bad = _RawGxipyDevice(reject_mono12=True)
    with pytest.raises(RuntimeError, match="PixelFormat verification failed"):
        configure_mars_mono12(raw_bad, exp_ms=20.0)


def test_configure_mars_mono12_requires_pixel_format_on_mock_and_raw_device():
    # 1. MockCameraBackend with PixelFormat unimplemented / removed
    be = MockCameraBackend(pixel_format="Mono8", shape=(16, 16))
    be.open(serial="MOCK-CFR24070004")
    be._features.pop("PixelFormat")
    assert be.is_implemented("PixelFormat") is False
    with pytest.raises(RuntimeError, match="does not implement required PixelFormat"):
        configure_mars_mono12(be, exp_ms=20.0)
    be.close()

    # 2. Raw gxipy-like device lacking PixelFormat attribute
    class _StubFeat:
        def __init__(self, val, implemented=True, readable=True):
            self.val = val
            self._impl = implemented
            self._read = readable

        def is_implemented(self) -> bool:
            return self._impl

        def is_readable(self) -> bool:
            return self._read

        def get(self):
            return self.val

        def set(self, v) -> None:
            self.val = v

    class _RawWithoutPixelFormat:
        def __init__(self):
            self.DeviceModelName = _StubFeat("MARS-6500-18GTM-TF")
            self.DeviceSerialNumber = _StubFeat("CFR24070004")
            self.Width = _StubFeat(9344)
            self.Height = _StubFeat(7000)
            self.ExposureTime = _StubFeat(20000.0)

    with pytest.raises(RuntimeError, match="does not implement required PixelFormat"):
        configure_mars_mono12(_RawWithoutPixelFormat(), exp_ms=20.0)

    # 3. Raw device where PixelFormat exists but is_implemented() == False
    raw_unimpl = _RawWithoutPixelFormat()
    raw_unimpl.PixelFormat = _StubFeat((0x01100005, "Mono12"), implemented=False)
    with pytest.raises(RuntimeError, match="does not implement required PixelFormat"):
        configure_mars_mono12(raw_unimpl, exp_ms=20.0)

    # 4. Raw device where PixelFormat is implemented but not readable for verification
    raw_unread = _RawWithoutPixelFormat()
    raw_unread.PixelFormat = _StubFeat((0x01100005, "Mono12"), implemented=True, readable=False)
    with pytest.raises(RuntimeError, match="not readable"):
        configure_mars_mono12(raw_unread, exp_ms=20.0)


def test_load_gxipy_resolves_genicam_root_and_real_sdk_enum_if_installed(tmp_path: pathlib.Path):
    import os

    # 1. Missing sdk_root and unset GALAXY_GENICAM_ROOT -> actionable RuntimeError (no bare KeyError)
    missing_sdk = tmp_path / "no_sdk"
    env_missing = dict(os.environ)
    env_missing.pop("GALAXY_GENICAM_ROOT", None)
    env_missing["PYTHONUTF8"] = "1"
    code_err = f"""
from lf_common.camera import load_gxipy
try:
    load_gxipy(r"{str(missing_sdk)}")
except RuntimeError as exc:
    assert "GALAXY_GENICAM_ROOT" in str(exc), str(exc)
else:
    raise AssertionError("Expected RuntimeError when GALAXY_GENICAM_ROOT is unset and sdk_root missing")
"""
    proc_err = subprocess.run(
        [sys.executable, "-c", code_err],
        cwd=str(REPO_ROOT),
        env=env_missing,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_err.returncode == 0, proc_err.stderr

    # 2. If GalaxySDK is installed on this machine, verify load_gxipy() auto-resolves GALAXY_GENICAM_ROOT
    sdk_genicam = pathlib.Path(r"C:\Program Files\Daheng Imaging\GalaxySDK\GenICam")
    if sdk_genicam.is_dir():
        code_real = """
import os
from lf_common.camera import load_gxipy, GX_PIXEL_FORMAT_MONO12, GX_DS_BUFFER_NEWEST_ONLY
assert "GALAXY_GENICAM_ROOT" not in os.environ
gx = load_gxipy()
assert os.environ.get("GALAXY_GENICAM_ROOT", "").endswith("GenICam")
assert gx.GxPixelFormatEntry.MONO12 == GX_PIXEL_FORMAT_MONO12
assert gx.GxDSStreamBufferHandlingModeEntry.NEWEST_ONLY == GX_DS_BUFFER_NEWEST_ONLY
# Verify real EnumFeature.set strictly rejects str with ParameterTypeError
feat = gx.EnumFeature.__new__(gx.EnumFeature)
try:
    feat.set("MONO12")
except gx.ParameterTypeError:
    pass
else:
    raise AssertionError("Expected real EnumFeature.set('MONO12') to raise ParameterTypeError")
"""
        proc_real = subprocess.run(
            [sys.executable, "-c", code_real],
            cwd=str(REPO_ROOT),
            env=env_missing,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_real.returncode == 0, proc_real.stderr


def test_ambiguous_model_contains_fails_fast_and_mla_sn_resolution():
    devs_a = [
        {"index": 1, "sn": "CFR24070004", "model_name": "MARS-6500-18GTM-TF"},
        {"index": 2, "sn": "CFR24070002", "model_name": "MARS-6500-18GTM-TF"},
    ]
    devs_b = list(reversed(devs_a))

    for devs in (devs_a, devs_b):
        with pytest.raises(RuntimeError, match="Multiple cameras.*CFR24070004.*CFR24070002|Multiple cameras.*CFR24070002.*CFR24070004"):
            _select_device_from_list(devs, model_contains="MARS")

        sn_9 = resolve_mars_serial(mla_block=9, rig_cfg={"camera": {"sn": "CFR24070004", "mla_block_p": 13}})
        sn_13 = resolve_mars_serial(mla_block=13, rig_cfg={"camera": {"sn": "CFR24070002", "mla_block_p": 9}})
        assert sn_9 == "CFR24070002"
        assert sn_13 == "CFR24070004"
        assert _select_device_from_list(devs, serial=sn_9)["sn"] == "CFR24070002"
        assert _select_device_from_list(devs, serial=sn_13)["sn"] == "CFR24070004"
