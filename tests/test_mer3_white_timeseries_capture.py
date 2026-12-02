"""Exercise capture lifecycle and saved evidence without loading the camera SDK."""
from argparse import Namespace
import hashlib
import json

import numpy as np
import pytest

from scripts.tools import capture_mer3_white_timeseries as m


class Feature:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        if isinstance(self.value, tuple):
            self.value = (value, str(value))
        else:
            self.value = value

    def is_implemented(self):
        return True

    def is_readable(self):
        return True


class Frame:
    def __init__(self, frame_id, ticks):
        self.frame_id, self.ticks = frame_id, ticks

    def get_status(self):
        return 0

    def get_frame_id(self):
        return self.frame_id

    def get_timestamp(self):
        return self.ticks

    def get_numpy_array(self):
        return np.full(m.SHAPE, self.frame_id, np.uint8)


class Camera:
    def __init__(self):
        values = dict(DeviceModelName="MER3-2020-42U3DC", DeviceSerialNumber="MAE26070011",
                      Width=m.SHAPE[1], Height=m.SHAPE[0], OffsetX=0, OffsetY=0,
                      PixelFormat=(17301513, "BayerRG8"), ExposureTime=60000., Gain=2.,
                      ExposureAuto=1, GainAuto=1, BalanceWhiteAuto=1, BlackLevel=4.,
                      BlackLevelAuto=1, GammaEnable=True, AcquisitionMode=1, TriggerMode=1)
        for name, value in values.items():
            setattr(self, name, Feature(value))
        self.data_stream = [self]
        self.t = 0
        self.opened = self.closed = False
        self.stream_starts = self.stream_stops = self.flushes = 0
        self.timestamps_backwards = False

    def stream_on(self):
        self.stream_starts += 1

    def stream_off(self):
        self.stream_stops += 1

    def close_device(self):
        self.closed = True

    def flush_queue(self):
        self.flushes += 1

    def get_image(self, timeout):
        self.t += 1
        ticks = self.t * 1000000000
        if self.timestamps_backwards and self.t == 3:
            ticks = 1
        return Frame(self.t, ticks)

    def update_all_device_list(self, timeout):
        return 1, [{"sn": "MAE26070011"}]

    def open_device_by_sn(self, serial):
        self.opened = True
        return self


@pytest.fixture
def setup_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SHAPE", (8, 8))
    args = Namespace(output=tmp_path / "run", serial="MAE26070011", duration_minutes=.1,
                     frames=2, exposure_ms=20., gain_db=0., black_level=8., power_on_utc=None,
                     aperture_label="fully open", focus_note="unchanged", assembly_note="unchanged")
    return args, Camera()


def test_schedule_has_initial_endpoint_and_phase_boundaries():
    times = m.schedule(18000)
    assert len(times) == 67
    assert times[:3] == [0, 60, 120]
    assert times[30:33] == [1800, 2100, 2400]
    assert times[-2:] == [17400, 18000]
    assert m.schedule(90) == [0, 60, 90]
    with pytest.raises(ValueError):
        m.schedule(float("inf"))


def test_complete_preserves_pixels_and_restores_camera(setup_capture):
    args, camera = setup_capture
    original = m.settings(camera)
    result = m.capture(args, camera, clock=lambda: camera.t)
    assert result["status"] == "complete"
    assert result["saved_samples"] == 2 and result["saved_raw_frames"] == 4
    assert result["camera_released"] and result["settings_restored"]
    assert m.settings(camera) == original
    assert camera.stream_starts == camera.stream_stops == 1
    assert camera.t == 7  # Unsaved frames at t=3,4,5 were continuously received too.
    for path in sorted(args.output.glob("sample_*/*.raw")):
        index = json.loads((path.parent / "sample.json").read_text())
        row = next(r for r in index["frames"] if r["raw"] == str(path.relative_to(args.output)))
        assert path.stat().st_size == 64
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        assert np.fromfile(path, np.uint8).tolist() == [row["frame_id"]] * 64
    state = json.loads((args.output / "capture_manifest.json").read_text())
    assert state["status"] == "complete" and state["settings_restored"]


def test_clock_reset_fails_and_releases_camera(setup_capture):
    args, camera = setup_capture
    original = m.settings(camera)
    camera.timestamps_backwards = True
    with pytest.raises(RuntimeError, match="timestamp"):
        m.capture(args, camera, clock=lambda: camera.t)
    state = json.loads((args.output / "capture_manifest.json").read_text())
    assert state["status"] == "failed" and state["saved_samples"] == 1
    assert camera.closed and m.settings(camera) == original


def test_write_failure_restores_camera(setup_capture, monkeypatch):
    args, camera = setup_capture
    original = m.settings(camera)

    def no_space(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(m, "save_burst", no_space)
    with pytest.raises(OSError, match="disk full"):
        m.capture(args, camera, clock=lambda: camera.t)
    state = json.loads((args.output / "capture_manifest.json").read_text())
    assert state["status"] == "failed" and state["saved_raw_frames"] == 0
    assert camera.closed and m.settings(camera) == original


def test_graceful_stop_is_not_complete(setup_capture, monkeypatch):
    args, camera = setup_capture
    save = m.save_burst

    def save_then_stop(*a, **kw):
        result = save(*a, **kw)
        (args.output / "STOP").touch()
        return result

    monkeypatch.setattr(m, "save_burst", save_then_stop)
    state = m.capture(args, camera, clock=lambda: camera.t)
    assert state["status"] == "stopped" and state["saved_samples"] == 1
    assert state["settings_restored"] and camera.closed


def test_wrong_serial_is_never_opened(setup_capture):
    args, camera = setup_capture
    args.serial = "other_camera"
    with pytest.raises(RuntimeError, match="Expected serial"):
        m.capture(args, camera, clock=lambda: camera.t)
    assert not camera.opened


def test_existing_output_is_not_overwritten(setup_capture):
    args, camera = setup_capture
    args.output.mkdir()
    (args.output / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        m.capture(args, camera, clock=lambda: camera.t)
    assert (args.output / "keep").read_text() == "original"
    assert not camera.opened


def test_stop_preserves_partial_first_burst(setup_capture, monkeypatch):
    args, camera = setup_capture
    read = camera.get_image

    def read_then_stop(timeout):
        image = read(timeout)
        (args.output / "STOP").touch()
        return image

    monkeypatch.setattr(camera, "get_image", read_then_stop)
    state = m.capture(args, camera, clock=lambda: camera.t)
    assert state["status"] == "stopped" and state["saved_samples"] == 0
    assert state["saved_raw_frames"] == 1 and not state["partial_sample"]["complete"]
    assert len(list(args.output.glob("sample_*/*.raw"))) == 1
    assert camera.closed and state["settings_restored"]


def test_interrupt_inside_stream_on_still_stops_stream(setup_capture, monkeypatch):
    args, camera = setup_capture

    def start_then_interrupt():
        camera.stream_starts += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(camera, "stream_on", start_then_interrupt)
    state = m.capture(args, camera, clock=lambda: camera.t)
    assert state["status"] == "stopped"
    assert camera.stream_stops == 1 and camera.closed and state["settings_restored"]


def test_receive_timeout_is_not_incomplete_frame(setup_capture, monkeypatch):
    args, camera = setup_capture
    read = camera.get_image

    def first_timeout(timeout):
        image = read(timeout)
        return None if camera.t == 1 else image

    monkeypatch.setattr(camera, "get_image", first_timeout)
    state = m.capture(args, camera, clock=lambda: camera.t)
    assert state["status"] == "complete"
    assert state["receive_timeouts"] == 1 and state["incomplete_frames"] == 0
