"""Simple one-button Web Viewer for MARS-6500 white-field & cold-start thermal drift recording.

Features:
  - Auto-detects and auto-reconnects any Daheng MARS-6500 (13x13 or 9x9, Mono12) without
    hardcoding MLA pitch or device index.
  - Continuous streaming during recording so sensor thermal load stays steady.
  - Live full-frame preview (INTER_AREA, moire-free for both 9x9 and 13x13) + 1:1 center
    micro-lens crop (3x zoom) + live ADU / saturation + live SDK Sensor/Mainboard temp & TEC.
  - Works around Daheng gxipy Device.py bug where self.TecEnable is overwritten by BOOL_FAN_ENABLE.
  - One big button to start 30-minute dense cold-start recording (0-10 min every 1 min,
    10-30 min every 2 min, 3 frames/group -> 21 groups, ~8.2 GB) or optional 60-minute / single
    5-frame white-field burst.
  - Saves uncompressed 16-bit Mono12 TIFFs atomically, plus sample.json, manifest.json,
    timeseries.csv, and capture_note.txt.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import hashlib
import http.server
import json
import math
import os
import pathlib
import socketserver
import struct
import sys
import threading
import time
import types
from urllib.parse import urlparse

import cv2
import numpy as np

if "numpy.compat" not in sys.modules:
    _m = types.ModuleType("numpy.compat")
    _m.long = int
    sys.modules["numpy.compat"] = _m

sys.path.insert(0, r"C:\Program Files\Daheng Imaging\GalaxySDK\Development\Samples\Python")
try:
    import gxipy as gx  # noqa: E402
except ImportError:
    gx = None

ZWO_DIR = r"C:\Users\Thinkpad\zwo_eaf_sdk"
if ZWO_DIR not in sys.path:
    sys.path.insert(0, ZWO_DIR)

PREVIEW_W, PREVIEW_H = 720, 540
CROP_RAW_SIZE = 128
CROP_DISP_SIZE = 384


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def local_now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_schedule_seconds(mode: str) -> list[int]:
    if mode == "30m":
        # 0..10 min every 1 min (11 pts), 12..30 min every 2 min (10 pts) -> 21 groups
        return list(range(0, 601, 60)) + list(range(720, 1801, 120))
    if mode == "60m":
        return list(range(0, 601, 60)) + list(range(720, 1801, 120)) + [2100, 2400, 2700, 3000, 3600]
    if mode == "single":
        return [0]
    if mode == "smoke":
        # Fast 3-point schedule for local testing
        return [0, 2, 4]
    raise ValueError(f"Unknown schedule mode: {mode}")


def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
    """Atomically write uncompressed 16-bit little-endian grayscale TIFF and return (bytes, sha256)."""
    arr = np.ascontiguousarray(arr, dtype="<u2")
    h, w = arr.shape
    raw_bytes = arr.tobytes()
    nbytes = len(raw_bytes)
    data_offset = 256
    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_offset),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, nbytes),
        (339, 3, 1, 1),
    ]
    buf = bytearray()
    buf += struct.pack("<2sHI", b"II", 42, 8)
    buf += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        if typ == 3:
            buf += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
        else:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
    buf += struct.pack("<I", 0)
    buf += b"\x00" * (data_offset - len(buf))

    hasher = hashlib.sha256()
    hasher.update(buf)
    hasher.update(raw_bytes)
    sha256_hex = hasher.hexdigest()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(buf)
        f.write(raw_bytes)
    os.replace(tmp_path, path)
    return data_offset + nbytes, sha256_hex


def write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def compute_exact_u16_stats(arr: np.ndarray) -> dict:
    """Exact full-frame Mono12 statistics via histogram (~15 ms on 65MP)."""
    if arr.size == 0:
        return {
            "min_adu": 0,
            "mean_adu": 0.0,
            "p99_adu": 0,
            "max_adu": 0,
            "sat_cnt": 0,
            "sat_pct": 0.0,
            "zero_cnt": 0,
        }
    total = int(arr.size)
    max_val = int(arr.max())
    min_val = int(arr.min())
    sat_cnt = int(np.count_nonzero(arr >= 4090))
    zero_cnt = int(np.count_nonzero(arr == 0))
    if max_val <= 4095:
        hist = np.bincount(arr.ravel(), minlength=4096)
        csum = np.cumsum(hist)
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
        mean_v = float(np.dot(hist.astype(np.float64), np.arange(4096, dtype=np.float64)) / total)
    else:
        p99 = int(np.percentile(arr, 99))
        mean_v = float(arr.mean())
    return {
        "min_adu": min_val,
        "mean_adu": round(mean_v, 2),
        "p99_adu": p99,
        "max_adu": max_val,
        "sat_cnt": sat_cnt,
        "sat_pct": round(100.0 * sat_cnt / total, 5),
        "zero_cnt": zero_cnt,
    }


def make_placeholder_jpg(w: int, h: int, lines: list[str]) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (20, 24, 31)
    y0 = max(40, h // 2 - 18 * (len(lines) - 1))
    for i, text in enumerate(lines):
        cv2.putText(
            img,
            text,
            (28, y0 + i * 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72 if i == 0 else 0.56,
            (185, 205, 225) if i == 0 else (130, 150, 175),
            2 if i == 0 else 1,
            cv2.LINE_AA,
        )
    ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return jpg.tobytes() if ok else b""


def read_motors_readonly() -> dict:
    try:
        import rig_control  # type: ignore

        rig = rig_control.DualRigController()
        try:
            return {"ok": True, "motors": rig.status()}
        finally:
            rig.close()
    except Exception as e:
        return {"ok": False, "error": str(e), "motors": {}}


def read_camera_temps(cam) -> dict:
    """Safely read SDK temperatures and true TEC status (bypassing gxipy Device.py TecEnable bug)."""
    out: dict = {
        "sensor_temp_c": None,
        "mainboard_temp_c": None,
        "temperatures": {},
        "tec_enable": None,
        "tec_target_c": None,
        "fan_enable": None,
    }
    if cam is None or gx is None:
        return out

    # 1. Read all DeviceTemperatureSelector entries
    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            rng = cam.DeviceTemperatureSelector.get_range()
            entries: list[tuple[str, int]] = []
            if isinstance(rng, dict):
                for k, v in rng.items():
                    if isinstance(v, int):
                        entries.append((str(k), v))
                    elif isinstance(k, int):
                        entries.append((str(v), k))
            if not entries:
                entries = [("Sensor", 1), ("Mainboard", 2)]
            for name, code in entries:
                try:
                    cam.DeviceTemperatureSelector.set(code)
                    if cam.DeviceTemperature.is_implemented() and cam.DeviceTemperature.is_readable():
                        val = round(float(cam.DeviceTemperature.get()), 3)
                        out["temperatures"][name] = val
                        low = name.lower()
                        if "sensor" in low or code == 1:
                            out["sensor_temp_c"] = val
                        elif "mainboard" in low or "board" in low or code == 2:
                            out["mainboard_temp_c"] = val
                except Exception:
                    pass
        elif hasattr(cam, "DeviceTemperature") and cam.DeviceTemperature.is_implemented():
            val = round(float(cam.DeviceTemperature.get()), 3)
            out["temperatures"]["Default"] = val
            out["sensor_temp_c"] = val
    except Exception:
        pass

    # 2. Read TRUE BOOL_TEC_ENABLE directly (gxipy Device.py overwrites self.TecEnable with BOOL_FAN_ENABLE)
    try:
        dev_handle = getattr(cam, "_Device__dev_handle", None)
        if dev_handle is not None and hasattr(gx, "BoolFeature") and hasattr(gx.GxFeatureID, "BOOL_TEC_ENABLE"):
            true_tec = gx.BoolFeature(dev_handle, gx.GxFeatureID.BOOL_TEC_ENABLE)
            if true_tec.is_implemented() and true_tec.is_readable():
                out["tec_enable"] = bool(true_tec.get())
    except Exception:
        pass

    # 3. Read TEC target temperature
    try:
        if hasattr(cam, "TecTargetTemperature") and cam.TecTargetTemperature.is_implemented():
            if cam.TecTargetTemperature.is_readable():
                out["tec_target_c"] = round(float(cam.TecTargetTemperature.get()), 2)
    except Exception:
        pass

    # 4. Read FanEnable
    try:
        if hasattr(cam, "FanEnable") and cam.FanEnable.is_implemented():
            if cam.FanEnable.is_readable():
                out["fan_enable"] = bool(cam.FanEnable.get())
    except Exception:
        pass

    return out


def set_camera_tec(cam, enable: bool = True, target_c: float = 0.0) -> tuple[bool, str]:
    if cam is None or gx is None:
        return False, "Camera not connected"
    try:
        dev_handle = getattr(cam, "_Device__dev_handle", None)
        if dev_handle is None:
            return False, "Missing device handle"
        true_tec = gx.BoolFeature(dev_handle, gx.GxFeatureID.BOOL_TEC_ENABLE)
        if not true_tec.is_implemented():
            return False, "TEC not implemented on this camera"
        true_tec.set(bool(enable))
        if hasattr(cam, "TecTargetTemperature") and cam.TecTargetTemperature.is_implemented():
            if cam.TecTargetTemperature.is_writable():
                cam.TecTargetTemperature.set(float(target_c))
        return True, ""
    except Exception as e:
        return False, str(e)


@dataclasses.dataclass
class _BurstReq:
    req_id: int
    target_n: int
    deadline_mono: float
    frames: list = dataclasses.field(default_factory=list)
    ts_list: list = dataclasses.field(default_factory=list)
    seqs: list = dataclasses.field(default_factory=list)
    exp_ms_list: list = dataclasses.field(default_factory=list)
    cancelled: bool = False
    done_event: threading.Event = dataclasses.field(default_factory=threading.Event)


class CameraWorker:
    def __init__(self, exp_ms: float = 20.0, black_level: float = 80.0, mock: bool = False):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.mock = bool(mock)

        self.exp_ms = float(exp_ms)
        self.black_level = float(black_level)
        self.gain_db = 0.0
        self.pending_exp_ms: float | None = None
        self.pending_tec_cmd: tuple[bool, float] | None = None
        self.flip180 = True

        self.cap_req_lock = threading.Lock()
        self._active_req: _BurstReq | None = None
        self._req_counter = 0

        self.connected = False
        self.connected_at_mono: float | None = None
        self.connected_at_utc: str = ""
        self.serial_number = ""
        self.model_name = ""
        self.width = 0
        self.height = 0
        self.pixel_format = ""
        self.last_error = ""

        self.fps = 0.0
        self.raw_frame_seq = 0
        self.last_frame_unix = 0.0
        self.live_min_adu = 0
        self.live_mean_adu = 0.0
        self.live_p99_adu = 0
        self.live_max_adu = 0
        self.live_sat_pct = 0.0

        self.temp_info: dict = {
            "sensor_temp_c": None,
            "mainboard_temp_c": None,
            "temperatures": {},
            "tec_enable": None,
            "tec_target_c": None,
            "fan_enable": None,
        }
        self._last_temp_poll = 0.0

        self.latest_full_jpg = make_placeholder_jpg(
            PREVIEW_W, PREVIEW_H, ["Waiting for MARS-6500...", "Power on camera; viewer auto-connects."]
        )
        self.latest_crop_jpg = make_placeholder_jpg(
            CROP_DISP_SIZE, CROP_DISP_SIZE, ["Center 1:1 Crop", "Waiting..."]
        )

        self._temp_req_event = threading.Event()
        self._temp_done_event = threading.Event()

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def request_exposure(self, exp_ms: float) -> None:
        exp_val = max(0.1, min(1000.0, float(exp_ms)))
        with self.lock:
            self.pending_exp_ms = exp_val

    def request_tec(self, enable: bool, target_c: float = 0.0) -> None:
        with self.lock:
            self.pending_tec_cmd = (bool(enable), float(target_c))

    def read_temps_fresh(self, timeout: float = 2.0) -> dict:
        if self.mock:
            with self.lock:
                return dict(self.temp_info)
        self._temp_done_event.clear()
        self._temp_req_event.set()
        self._temp_done_event.wait(timeout=timeout)
        with self.lock:
            return json.loads(json.dumps(self.temp_info))

    def _ingest_frame(self, arr: np.ndarray, applied_exp_ms: float) -> int:
        ts = time.time()
        now_mono = time.monotonic()
        with self.lock:
            self.raw_frame_seq += 1
            raw_seq = self.raw_frame_seq
            self.last_frame_unix = ts
        with self.cap_req_lock:
            req = self._active_req
            if req is not None:
                if req.cancelled or now_mono > req.deadline_mono:
                    req.cancelled = True
                    self._active_req = None
                    req.done_event.set()
                else:
                    req.frames.append(arr.copy())
                    req.ts_list.append(ts)
                    req.seqs.append(raw_seq)
                    req.exp_ms_list.append(float(applied_exp_ms))
                    if len(req.frames) >= req.target_n:
                        self._active_req = None
                        req.done_event.set()
        return raw_seq

    def _update_preview(self, arr: np.ndarray) -> None:
        # Fast strided live stats (~1M px on 65MP, < 3 ms)
        sub = arr[::8, ::8]
        min_v = int(sub.min())
        max_v = int(sub.max())
        mean_v = float(sub.mean())
        p99_v = int(np.percentile(sub, 99))
        sat_pct = float(np.mean(sub >= 4090) * 100.0)

        # Moire-free full preview via INTER_AREA
        small = cv2.resize(arr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        u8_full = np.clip(small >> 4, 0, 255).astype(np.uint8)
        if self.flip180:
            u8_full = cv2.flip(u8_full, -1)
        bgr_full = cv2.cvtColor(u8_full, cv2.COLOR_GRAY2BGR)
        # Highlight saturated pixels in red on preview
        sat_small = small >= 4090
        if self.flip180:
            sat_small = cv2.flip(sat_small.astype(np.uint8), -1).astype(bool)
        if np.any(sat_small):
            bgr_full[sat_small] = (0, 0, 255)
        cx, cy = PREVIEW_W // 2, PREVIEW_H // 2
        cv2.line(bgr_full, (cx - 18, cy), (cx + 18, cy), (80, 220, 140), 1)
        cv2.line(bgr_full, (cx, cy - 18), (cx, cy + 18), (80, 220, 140), 1)

        # Center 1:1 raw crop (zoomed 3x with nearest neighbor so pixel/microlens structure is sharp)
        h, w = arr.shape
        r = CROP_RAW_SIZE // 2
        y0 = max(0, h // 2 - r)
        x0 = max(0, w // 2 - r)
        crop = arr[y0 : y0 + CROP_RAW_SIZE, x0 : x0 + CROP_RAW_SIZE]
        u8_crop = np.clip(crop >> 4, 0, 255).astype(np.uint8)
        if self.flip180:
            u8_crop = cv2.flip(u8_crop, -1)
        disp_crop = cv2.resize(u8_crop, (CROP_DISP_SIZE, CROP_DISP_SIZE), interpolation=cv2.INTER_NEAREST)
        bgr_crop = cv2.cvtColor(disp_crop, cv2.COLOR_GRAY2BGR)
        sat_crop = cv2.resize((crop >= 4090).astype(np.uint8), (CROP_DISP_SIZE, CROP_DISP_SIZE), interpolation=cv2.INTER_NEAREST)
        if self.flip180:
            sat_crop = cv2.flip(sat_crop, -1)
        bgr_crop[sat_crop > 0] = (0, 0, 255)

        ok1, jpg1 = cv2.imencode(".jpg", bgr_full, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        ok2, jpg2 = cv2.imencode(".jpg", bgr_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        with self.lock:
            self.live_min_adu = min_v
            self.live_mean_adu = round(mean_v, 1)
            self.live_p99_adu = p99_v
            self.live_max_adu = max_v
            self.live_sat_pct = round(sat_pct, 3)
            if ok1:
                self.latest_full_jpg = jpg1.tobytes()
            if ok2:
                self.latest_crop_jpg = jpg2.tobytes()

    def _run_mock(self) -> None:
        h, w = 540, 720
        yy, xx = np.mgrid[0:h, 0:w]
        grid = 0.5 + 0.5 * np.cos(2 * math.pi * xx / 13.0) * np.cos(2 * math.pi * yy / 13.0)
        t0 = time.monotonic()
        with self.lock:
            self.connected = True
            self.connected_at_mono = t0
            self.connected_at_utc = utc_now_iso()
            self.serial_number = "MOCK-MARS6500"
            self.model_name = "MARS-6500-18GTM-TF (MOCK)"
            self.width = w
            self.height = h
            self.pixel_format = "MONO12"
            self.last_error = ""
        rng = np.random.default_rng(0)
        t_last = time.perf_counter()
        while not self.stop_event.is_set():
            with self.lock:
                if self.pending_exp_ms is not None:
                    self.exp_ms = self.pending_exp_ms
                    self.pending_exp_ms = None
                if self.pending_tec_cmd is not None:
                    en, tgt = self.pending_tec_cmd
                    self.temp_info["tec_enable"] = en
                    self.temp_info["tec_target_c"] = tgt
                    self.pending_tec_cmd = None
                cur_exp = self.exp_ms
            elapsed = time.monotonic() - t0
            s_temp = round(24.0 - 24.0 * (1.0 - math.exp(-elapsed / 120.0)), 2)
            mb_temp = round(26.0 + 12.0 * (1.0 - math.exp(-elapsed / 300.0)), 2)
            with self.lock:
                self.temp_info["sensor_temp_c"] = s_temp
                self.temp_info["mainboard_temp_c"] = mb_temp
                self.temp_info["temperatures"] = {"Sensor": s_temp, "Mainboard": mb_temp}
                if self.temp_info["tec_enable"] is None:
                    self.temp_info["tec_enable"] = True
                    self.temp_info["tec_target_c"] = 0.0
                    self.temp_info["fan_enable"] = True
            scale = min(3800.0, 120.0 * cur_exp)
            arr = np.clip(80.0 + scale * (0.65 + 0.35 * grid) + rng.normal(0, 4.0, (h, w)), 0, 4095).astype(np.uint16)
            self._ingest_frame(arr, cur_exp)
            self._update_preview(arr)
            now = time.perf_counter()
            with self.lock:
                self.fps = round(1.0 / max(now - t_last, 1e-4), 1)
            t_last = now
            time.sleep(0.15)

    def _run(self) -> None:
        if self.mock:
            self._run_mock()
            return
        if gx is None:
            with self.lock:
                self.last_error = "gxipy SDK not installed"
                self.latest_full_jpg = make_placeholder_jpg(PREVIEW_W, PREVIEW_H, ["gxipy SDK not installed"])
            return

        while not self.stop_event.is_set():
            cam = None
            try:
                dm = gx.DeviceManager()
                dev_num, dev_infos = dm.update_device_list()
                if dev_num < 1:
                    with self.lock:
                        self.connected = False
                        self.fps = 0.0
                        self.last_error = "Waiting for camera power-on (0 Daheng devices)"
                        self.latest_full_jpg = make_placeholder_jpg(
                            PREVIEW_W,
                            PREVIEW_H,
                            ["Waiting for MARS-6500...", "Power on camera; auto-retrying every 1s."],
                        )
                    self.stop_event.wait(1.0)
                    continue

                chosen = dev_infos[0]
                for info in dev_infos:
                    model_s = str(info.get("model_name", "") or "").upper()
                    if "MARS" in model_s:
                        chosen = info
                        break
                sn_hint = str(chosen.get("sn", "") or "")
                cam = dm.open_device_by_sn(sn_hint) if sn_hint else dm.open_device_by_index(1)

                # Read identity
                sn = sn_hint
                model = str(chosen.get("model_name", "") or "")
                try:
                    if cam.DeviceSerialNumber.is_implemented():
                        sn = str(cam.DeviceSerialNumber.get())
                except Exception:
                    pass
                try:
                    if cam.DeviceModelName.is_implemented():
                        model = str(cam.DeviceModelName.get())
                except Exception:
                    pass

                # Apply standard Mono12 settings (do NOT mutate TEC automatically)
                px_fmt = "UNKNOWN"
                try:
                    if cam.PixelFormat.is_implemented():
                        cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO12)
                        px_fmt = "MONO12"
                except Exception:
                    try:
                        px_fmt = str(cam.PixelFormat.get())
                    except Exception:
                        pass

                try:
                    if cam.BlackLevelAuto.is_implemented():
                        cam.BlackLevelAuto.set(0)
                    if cam.BlackLevel.is_implemented():
                        cam.BlackLevel.set(float(self.black_level))
                except Exception:
                    pass
                try:
                    if cam.GainAuto.is_implemented():
                        cam.GainAuto.set(0)
                    if cam.Gain.is_implemented():
                        cam.Gain.set(float(self.gain_db))
                except Exception:
                    pass
                try:
                    if cam.ExposureAuto.is_implemented():
                        cam.ExposureAuto.set(0)
                    if cam.TriggerMode.is_implemented():
                        cam.TriggerMode.set(0)
                except Exception:
                    pass
                try:
                    if cam.ReverseX.is_implemented():
                        cam.ReverseX.set(False)
                    if cam.ReverseY.is_implemented():
                        cam.ReverseY.set(False)
                except Exception:
                    pass

                with self.lock:
                    cur_exp = float(self.exp_ms)
                cam.ExposureTime.set(cur_exp * 1000.0)

                w_px = int(cam.Width.get()) if cam.Width.is_implemented() else 0
                h_px = int(cam.Height.get()) if cam.Height.is_implemented() else 0

                try:
                    ds = cam.data_stream[0]
                    ds.set_acquisition_buffer_number(2)
                    if hasattr(ds, "StreamBufferHandlingMode"):
                        ds.StreamBufferHandlingMode.set(gx.GxStreamBufferHandlingModeEntry.NEWEST_ONLY)
                except Exception:
                    pass

                temps = read_camera_temps(cam)
                cam.stream_on()
                with self.lock:
                    self.connected = True
                    self.connected_at_mono = time.monotonic()
                    self.connected_at_utc = utc_now_iso()
                    self.serial_number = sn
                    self.model_name = model
                    self.width = w_px
                    self.height = h_px
                    self.pixel_format = px_fmt
                    self.temp_info = temps
                    self._last_temp_poll = time.monotonic()
                    self.last_error = ""

                t_last = time.perf_counter()
                ema_fps = 0.0
                consecutive_timeouts = 0
                while not self.stop_event.is_set():
                    # Apply pending exposure change
                    with self.lock:
                        p_exp = self.pending_exp_ms
                        p_tec = self.pending_tec_cmd
                    if p_exp is not None:
                        try:
                            cam.stream_off()
                            target_us = float(p_exp * 1000.0)
                            try:
                                erng = cam.ExposureTime.get_range()
                                if isinstance(erng, dict):
                                    lo = float(erng.get("min", 100.0))
                                    hi = float(erng.get("max", 1_000_000.0))
                                    target_us = max(lo, min(hi, target_us))
                            except Exception:
                                pass
                            cam.ExposureTime.set(target_us)
                            actual_exp = round(float(cam.ExposureTime.get()) / 1000.0, 3)
                            with self.lock:
                                self.exp_ms = actual_exp
                                self.last_error = ""
                        except Exception as ee:
                            with self.lock:
                                self.last_error = f"Exposure set failed: {ee}"
                        finally:
                            with self.lock:
                                if self.pending_exp_ms == p_exp:
                                    self.pending_exp_ms = None
                            try:
                                cam.stream_on()
                            except Exception:
                                raise
                    if p_tec is not None:
                        ok_tec, err_tec = set_camera_tec(cam, p_tec[0], p_tec[1])
                        temps_after = read_camera_temps(cam)
                        with self.lock:
                            self.temp_info = temps_after
                            if self.pending_tec_cmd == p_tec:
                                self.pending_tec_cmd = None
                            if not ok_tec:
                                self.last_error = f"TEC set failed: {err_tec}"

                    # Poll temperatures every 2s or on immediate request
                    now_m = time.monotonic()
                    if self._temp_req_event.is_set() or (now_m - self._last_temp_poll) >= 2.0:
                        temps = read_camera_temps(cam)
                        with self.lock:
                            self.temp_info = temps
                            self._last_temp_poll = now_m
                        if self._temp_req_event.is_set():
                            self._temp_req_event.clear()
                            self._temp_done_event.set()

                    with self.lock:
                        cur_exp = float(self.exp_ms)

                    raw = cam.data_stream[0].get_image(timeout=2000)
                    if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                        consecutive_timeouts += 1
                        if consecutive_timeouts >= 5:
                            raise RuntimeError("Camera stream timed out (5 consecutive frames)")
                        continue
                    consecutive_timeouts = 0

                    arr = raw.get_numpy_array()
                    if arr is None:
                        continue

                    self._ingest_frame(arr, cur_exp)
                    self._update_preview(arr)

                    now = time.perf_counter()
                    inst_fps = 1.0 / max(now - t_last, 1e-4)
                    t_last = now
                    ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                    with self.lock:
                        self.fps = round(ema_fps, 1)

                cam.stream_off()
            except Exception as e:
                self.cancel_active_burst()
                with self.lock:
                    self.connected = False
                    self.fps = 0.0
                    self.last_error = str(e)
                    self.latest_full_jpg = make_placeholder_jpg(
                        PREVIEW_W, PREVIEW_H, ["Camera disconnected / error:", str(e)[:72], "Auto-retrying..."]
                    )
                self._temp_done_event.set()
                self.stop_event.wait(1.5)
            finally:
                if cam is not None:
                    try:
                        cam.stream_off()
                    except Exception:
                        pass
                    try:
                        cam.close_device()
                    except Exception:
                        pass

    def cancel_active_burst(self) -> None:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None:
                req.cancelled = True
                self._active_req = None
                req.done_event.set()

    def grab_raw_burst(self, n_frames: int = 3, timeout: float | None = None) -> dict:
        n_req = max(1, int(n_frames))
        total_timeout = float(timeout) if timeout is not None else max(8.0, n_req * 3.0 + 4.0)
        deadline = time.monotonic() + total_timeout
        with self.cap_req_lock:
            if self._active_req is not None and not self._active_req.cancelled:
                return {"ok": False, "error": "Another burst is already active", "frames": []}
            self._req_counter += 1
            req = _BurstReq(req_id=self._req_counter, target_n=n_req, deadline_mono=deadline)
            self._active_req = req
        req.done_event.wait(timeout=total_timeout)
        with self.cap_req_lock:
            if self._active_req is req:
                req.cancelled = True
                self._active_req = None
            frames = list(req.frames)
            ts_list = list(req.ts_list)
            seqs = list(req.seqs)
            exp_list = list(req.exp_ms_list)
        if len(frames) != n_req:
            return {
                "ok": False,
                "error": f"Incomplete burst ({len(frames)}/{n_req})",
                "frames": frames,
            }
        return {
            "ok": True,
            "error": "",
            "frames": frames,
            "ts_list": ts_list,
            "seqs": seqs,
            "exp_list": exp_list,
        }

    def status(self) -> dict:
        with self.lock:
            conn_age = None
            if self.connected and self.connected_at_mono is not None:
                conn_age = round(time.monotonic() - self.connected_at_mono, 1)
            return {
                "connected": self.connected,
                "connected_age_s": conn_age,
                "connected_at_utc": self.connected_at_utc,
                "serial_number": self.serial_number,
                "model_name": self.model_name,
                "width": self.width,
                "height": self.height,
                "pixel_format": self.pixel_format,
                "exp_ms": self.exp_ms,
                "pending_exp_ms": self.pending_exp_ms,
                "black_level": self.black_level,
                "gain_db": self.gain_db,
                "fps": self.fps,
                "raw_frame_seq": self.raw_frame_seq,
                "live_min_adu": self.live_min_adu,
                "live_mean_adu": self.live_mean_adu,
                "live_p99_adu": self.live_p99_adu,
                "live_max_adu": self.live_max_adu,
                "live_sat_pct": self.live_sat_pct,
                "temps": json.loads(json.dumps(self.temp_info)),
                "last_error": self.last_error,
            }


class TimeseriesRecorder:
    def __init__(self, camera: CameraWorker, out_root: pathlib.Path):
        self.camera = camera
        self.out_root = out_root
        self.lock = threading.Lock()
        self.state = "idle"  # idle | recording | completed | stopped | error
        self.mode = "30m"
        self.frames_per_group = 3
        self.note = ""
        self.schedule_s: list[int] = []
        self.session_dir: pathlib.Path | None = None
        self.start_mono: float | None = None
        self.start_utc: str = ""
        self.end_utc: str = ""
        self.current_group_idx = 0
        self.next_target_s: int | None = None
        self.busy_capturing = False
        self.last_error = ""
        self.groups_log: list[dict] = []

        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    def is_recording(self) -> bool:
        with self.lock:
            return self.state == "recording"

    def start(self, mode: str = "30m", frames_per_group: int | None = None, note: str = "") -> tuple[bool, str]:
        cam_st = self.camera.status()
        if not cam_st["connected"]:
            return False, "Camera is not connected yet"
        if cam_st["pending_exp_ms"] is not None:
            return False, "Exposure change still applying, retry in 1s"

        sched = build_schedule_seconds(mode)
        n_frames = int(frames_per_group) if frames_per_group is not None else (5 if mode == "single" else 3)
        n_frames = max(1, min(20, n_frames))

        with self.lock:
            if self.state == "recording":
                return False, "Recording is already running"

            ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            date_tag = datetime.datetime.now().strftime("%Y%m%d")
            sn_safe = (cam_st["serial_number"] or "unknown").replace(" ", "_")
            prefix = "white_single" if mode == "single" else f"white_thermal_{mode}"
            sdir = self.out_root / date_tag / f"{prefix}_{ts_tag}_{sn_safe}"
            sdir.mkdir(parents=True, exist_ok=True)

            self.state = "recording"
            self.mode = mode
            self.frames_per_group = n_frames
            self.note = note.strip()
            self.schedule_s = sched
            self.session_dir = sdir
            self.start_mono = time.monotonic()
            self.start_utc = utc_now_iso()
            self.end_utc = ""
            self.current_group_idx = 0
            self.next_target_s = sched[0]
            self.busy_capturing = False
            self.last_error = ""
            self.groups_log = []
            self._cancel_event.clear()

            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            return True, str(sdir)

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            if self.state != "recording":
                return False, "Not currently recording"
            self._cancel_event.set()
        self.camera.cancel_active_burst()
        return True, "Stop requested"

    def _write_manifest(self, status_str: str, motors_init: dict, cam_init: dict) -> None:
        with self.lock:
            sdir = self.session_dir
            if sdir is None:
                return
            manifest = {
                "schema": "mars-white-timeseries/v1",
                "status": status_str,
                "mode": self.mode,
                "frames_per_group": self.frames_per_group,
                "schedule_seconds": self.schedule_s,
                "groups_completed": len(self.groups_log),
                "groups_total": len(self.schedule_s),
                "note": self.note,
                "start_utc": self.start_utc,
                "end_utc": self.end_utc,
                "camera": {
                    "serial_number": cam_init["serial_number"],
                    "model_name": cam_init["model_name"],
                    "width": cam_init["width"],
                    "height": cam_init["height"],
                    "pixel_format": cam_init["pixel_format"],
                    "exposure_ms": cam_init["exp_ms"],
                    "black_level": cam_init["black_level"],
                    "gain_db": cam_init["gain_db"],
                    "connected_at_utc": cam_init["connected_at_utc"],
                    "connected_age_at_start_s": cam_init["connected_age_s"],
                },
                "motors_at_start": motors_init,
                "last_error": self.last_error,
                "groups": list(self.groups_log),
            }
        write_json_atomic(sdir / "manifest.json", manifest)

    def _worker(self) -> None:
        cam_init = self.camera.status()
        motors_init = read_motors_readonly()
        with self.lock:
            sdir = self.session_dir
            sched = list(self.schedule_s)
            n_frames = self.frames_per_group
            start_mono = self.start_mono or time.monotonic()
            note = self.note
            mode = self.mode
        assert sdir is not None

        # Write capture_note.txt immediately
        note_lines = [
            f"session_dir: {sdir}",
            f"start_local: {local_now_iso()}",
            f"start_utc: {self.start_utc}",
            f"mode: {mode} (groups={len(sched)}, frames_per_group={n_frames})",
            f"camera_model: {cam_init['model_name']}",
            f"camera_sn: {cam_init['serial_number']}",
            f"resolution: {cam_init['width']}x{cam_init['height']} {cam_init['pixel_format']}",
            f"exposure_ms: {cam_init['exp_ms']}",
            f"black_level: {cam_init['black_level']}",
            f"gain_db: {cam_init['gain_db']}",
            f"camera_connected_age_at_start_s: {cam_init['connected_age_s']}",
            f"initial_temps: {json.dumps(cam_init['temps'], ensure_ascii=False)}",
            f"motors_at_start: {json.dumps(motors_init, ensure_ascii=False)}",
            f"user_note: {note}",
        ]
        (sdir / "capture_note.txt").write_text("\n".join(note_lines) + "\n", encoding="utf-8")

        csv_path = sdir / "timeseries.csv"
        csv_fields = [
            "group_idx",
            "target_s",
            "actual_elapsed_s",
            "utc_iso",
            "sensor_temp_c",
            "mainboard_temp_c",
            "tec_enable",
            "tec_target_c",
            "fan_enable",
            "exp_ms",
            "min_adu",
            "mean_adu",
            "p99_adu",
            "max_adu",
            "sat_pct",
            "zero_cnt",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()

        self._write_manifest("recording", motors_init, cam_init)

        final_status = "completed"
        try:
            for idx, target_s in enumerate(sched):
                with self.lock:
                    self.current_group_idx = idx
                    self.next_target_s = target_s

                while not self._cancel_event.is_set():
                    rem = (start_mono + target_s) - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._cancel_event.wait(timeout=min(0.25, rem))

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                with self.lock:
                    self.busy_capturing = True

                temps_before = self.camera.read_temps_fresh()
                actual_elapsed = round(time.monotonic() - start_mono, 3)
                grp_utc = utc_now_iso()
                burst = self.camera.grab_raw_burst(n_frames=n_frames)
                temps_after = self.camera.read_temps_fresh()

                if not burst["ok"]:
                    if self._cancel_event.is_set():
                        final_status = "stopped"
                        break
                    raise RuntimeError(f"Group {idx} capture failed: {burst['error']}")

                gdir = sdir / f"sample_{idx:04d}"
                gdir.mkdir(parents=True, exist_ok=True)
                frame_records = []
                for fi, (arr, f_ts, f_seq, f_exp) in enumerate(
                    zip(burst["frames"], burst["ts_list"], burst["seqs"], burst["exp_list"])
                ):
                    fpath = gdir / f"frame_{fi:02d}.tif"
                    nbytes, sha_hex = write_tiff_u16_atomic(fpath, arr)
                    st = compute_exact_u16_stats(arr)
                    frame_records.append(
                        {
                            "file": fpath.name,
                            "bytes": nbytes,
                            "sha256": sha_hex,
                            "unix_ts": round(f_ts, 6),
                            "raw_seq": f_seq,
                            "exp_ms": f_exp,
                            **st,
                        }
                    )

                mean_of_means = round(float(np.mean([r["mean_adu"] for r in frame_records])), 2)
                min_of_mins = int(min(r["min_adu"] for r in frame_records))
                max_of_maxs = int(max(r["max_adu"] for r in frame_records))
                max_p99 = int(max(r["p99_adu"] for r in frame_records))
                max_sat_pct = round(float(max(r["sat_pct"] for r in frame_records)), 5)
                sum_zeros = int(sum(r["zero_cnt"] for r in frame_records))

                sample_meta = {
                    "group_idx": idx,
                    "target_elapsed_s": target_s,
                    "actual_elapsed_s": actual_elapsed,
                    "utc_iso": grp_utc,
                    "local_iso": local_now_iso(),
                    "temps_before": temps_before,
                    "temps_after": temps_after,
                    "summary": {
                        "min_adu": min_of_mins,
                        "mean_adu": mean_of_means,
                        "p99_adu": max_p99,
                        "max_adu": max_of_maxs,
                        "sat_pct": max_sat_pct,
                        "zero_cnt": sum_zeros,
                    },
                    "frames": frame_records,
                }
                write_json_atomic(gdir / "sample.json", sample_meta)

                row = {
                    "group_idx": idx,
                    "target_s": target_s,
                    "actual_elapsed_s": actual_elapsed,
                    "utc_iso": grp_utc,
                    "sensor_temp_c": temps_before["sensor_temp_c"],
                    "mainboard_temp_c": temps_before["mainboard_temp_c"],
                    "tec_enable": temps_before["tec_enable"],
                    "tec_target_c": temps_before["tec_target_c"],
                    "fan_enable": temps_before["fan_enable"],
                    "exp_ms": frame_records[0]["exp_ms"],
                    "min_adu": min_of_mins,
                    "mean_adu": mean_of_means,
                    "p99_adu": max_p99,
                    "max_adu": max_of_maxs,
                    "sat_pct": max_sat_pct,
                    "zero_cnt": sum_zeros,
                }
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=csv_fields)
                    writer.writerow(row)

                with self.lock:
                    self.groups_log.append(row)
                    self.busy_capturing = False

                self._write_manifest("recording", motors_init, cam_init)

        except Exception as e:
            final_status = "error"
            with self.lock:
                self.last_error = str(e)
        finally:
            with self.lock:
                self.busy_capturing = False
                self.next_target_s = None
                self.end_utc = utc_now_iso()
                self.state = final_status
            self._write_manifest(final_status, motors_init, cam_init)

    def status(self) -> dict:
        with self.lock:
            elapsed_s = None
            next_in_s = None
            if self.state == "recording" and self.start_mono is not None:
                elapsed_s = round(time.monotonic() - self.start_mono, 1)
                if self.next_target_s is not None:
                    next_in_s = max(0.0, round((self.start_mono + self.next_target_s) - time.monotonic(), 1))
            return {
                "state": self.state,
                "mode": self.mode,
                "frames_per_group": self.frames_per_group,
                "note": self.note,
                "session_dir": str(self.session_dir) if self.session_dir else "",
                "start_utc": self.start_utc,
                "end_utc": self.end_utc,
                "elapsed_s": elapsed_s,
                "next_in_s": next_in_s,
                "groups_done": len(self.groups_log),
                "groups_total": len(self.schedule_s),
                "busy_capturing": self.busy_capturing,
                "last_error": self.last_error,
                "groups_log": list(self.groups_log[-30:]),
            }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>白场热漂录制</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 20px;
    background: #11161d;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    display: flex;
    justify-content: center;
  }
  .wrap {
    width: 100%;
    max-width: 760px;
  }
  .preview {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 8px;
    background: #0b0e13;
    border: 1px solid #2b3545;
    margin-bottom: 12px;
  }
  .status-line {
    font-size: 14px;
    color: #9fb0c3;
    margin-bottom: 14px;
    font-family: Consolas, "Microsoft YaHei", monospace;
  }
  .status-line b { color: #e6edf3; }
  .status-line .warn { color: #ff7b72; }
  .status-line .ok { color: #56d364; }
  .big-btn {
    width: 100%;
    padding: 22px 16px;
    font-size: 22px;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    cursor: pointer;
    color: #fff;
    background: #238636;
  }
  .big-btn:hover:not(:disabled) { background: #2ea043; }
  .big-btn.stop { background: #c93c37; }
  .big-btn.stop:hover:not(:disabled) { background: #e5534b; }
  .big-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .sub {
    margin-top: 12px;
    font-size: 13px;
    color: #8b9bb0;
    line-height: 1.6;
    word-break: break-all;
  }
  .err { color: #ff7b72; }
</style>
</head>
<body>
  <div class="wrap">
    <img id="fullImg" class="preview" src="/snap/full.jpg" alt="preview" />
    <div id="statusLine" class="status-line">等待相机连接...</div>
    <button id="mainBtn" class="big-btn" disabled onclick="toggleRecord()">等待相机连接...</button>
    <div id="subInfo" class="sub"></div>
  </div>

<script>
let lastState = null;
let imgBusy = false;

function fmtTime(sec) {
  if (sec === null || sec === undefined) return "--";
  const s = Math.max(0, Math.round(sec));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

async function toggleRecord() {
  if (!lastState) return;
  const url = lastState.recorder.state === 'recording' ? '/api/stop' : '/api/start';
  const body = lastState.recorder.state === 'recording' ? {} : { mode: '30m', note: '' };
  await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  await pollStatus();
}

function render(data) {
  lastState = data;
  const c = data.camera;
  const r = data.recorder;
  const btn = document.getElementById('mainBtn');
  const st = document.getElementById('statusLine');
  const sub = document.getElementById('subInfo');

  if (c.connected) {
    const tS = c.temps.sensor_temp_c !== null ? `${c.temps.sensor_temp_c.toFixed(1)}°C` : '--';
    const tM = c.temps.mainboard_temp_c !== null ? `${c.temps.mainboard_temp_c.toFixed(1)}°C` : '--';
    const satCls = c.live_max_adu >= 4090 ? 'warn' : 'ok';
    st.innerHTML = `SN <b>${c.serial_number || '--'}</b> · Sensor <b>${tS}</b> · Board <b>${tM}</b> · Mean/Max <b class="${satCls}">${c.live_mean_adu}/${c.live_max_adu}</b> · ${c.exp_ms}ms`;
  } else {
    st.textContent = c.last_error || '等待相机通电连接...';
  }

  if (r.state === 'recording') {
    btn.disabled = false;
    btn.className = 'big-btn stop';
    btn.textContent = r.busy_capturing
      ? `正在存盘（${r.groups_done}/${r.groups_total}）`
      : `停止录制（${r.groups_done}/${r.groups_total} · 下组 ${fmtTime(r.next_in_s)}）`;
    sub.textContent = `已录 ${fmtTime(r.elapsed_s)} · ${r.session_dir}`;
  } else if (!c.connected) {
    btn.disabled = true;
    btn.className = 'big-btn';
    btn.textContent = '等待相机连接...';
    sub.textContent = '';
  } else {
    btn.disabled = false;
    btn.className = 'big-btn';
    btn.textContent = '开始录制（30 分钟白场）';
    if (r.state === 'completed') {
      sub.textContent = `已完成 ${r.groups_done}/${r.groups_total} 组 · ${r.session_dir}`;
    } else if (r.state === 'stopped') {
      sub.textContent = `已停止，已存 ${r.groups_done}/${r.groups_total} 组 · ${r.session_dir}`;
    } else if (r.state === 'error') {
      sub.innerHTML = `<span class="err">错误：${r.last_error}</span> · ${r.session_dir}`;
    } else {
      sub.textContent = '调 MBA 屏幕亮度让 Max 低于 3800（无红点），点击按钮直接开始。';
    }
  }
}

async function pollStatus() {
  try {
    const res = await fetch('/api/status', { cache: 'no-store' });
    render(await res.json());
  } catch (e) {
    document.getElementById('statusLine').textContent = '本地服务已断开';
  }
}

function refreshImg() {
  if (imgBusy) return;
  imgBusy = true;
  const img = document.getElementById('fullImg');
  img.onload = img.onerror = () => { imgBusy = false; };
  img.src = '/snap/full.jpg?t=' + Date.now();
}

pollStatus();
setInterval(pollStatus, 1000);
setInterval(refreshImg, 500);
</script>
</body>
</html>
"""


class ViewerApp:
    def __init__(self, camera: CameraWorker, recorder: TimeseriesRecorder):
        self.camera = camera
        self.recorder = recorder

    def status(self) -> dict:
        return {
            "camera": self.camera.status(),
            "recorder": self.recorder.status(),
        }


def make_handler(app: ViewerApp):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._send_bytes(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            elif path == "/api/status":
                self._send_json(200, app.status())
            elif path == "/snap/full.jpg":
                with app.camera.lock:
                    jpg = app.camera.latest_full_jpg
                self._send_bytes(200, "image/jpeg", jpg)
            elif path == "/snap/crop.jpg":
                with app.camera.lock:
                    jpg = app.camera.latest_crop_jpg
                self._send_bytes(200, "image/jpeg", jpg)
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {e}"})
                return

            if path == "/api/start":
                mode = str(body.get("mode", "30m"))
                n_frames = body.get("frames_per_group", None)
                note = str(body.get("note", ""))
                ok, msg = app.recorder.start(mode=mode, frames_per_group=n_frames, note=note)
                self._send_json(200 if ok else 409, {"ok": ok, "session_dir": msg if ok else "", "error": "" if ok else msg})
            elif path == "/api/stop":
                ok, msg = app.recorder.stop()
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg, "error": "" if ok else msg})
            elif path == "/api/exposure":
                if app.recorder.is_recording():
                    self._send_json(409, {"ok": False, "error": "Cannot change exposure while recording"})
                    return
                ms = float(body.get("exp_ms", 20.0))
                app.camera.request_exposure(ms)
                self._send_json(200, {"ok": True, "requested_exp_ms": ms})
            elif path == "/api/tec":
                if app.recorder.is_recording():
                    self._send_json(409, {"ok": False, "error": "Cannot change TEC while recording"})
                    return
                en = bool(body.get("enable", True))
                tgt = float(body.get("target_c", 0.0))
                app.camera.request_tec(en, tgt)
                self._send_json(200, {"ok": True, "requested_tec": {"enable": en, "target_c": tgt}})
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

    return Handler


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def default_out_root() -> pathlib.Path:
    if os.name == "nt" and pathlib.Path("D:/").exists():
        return pathlib.Path("D:/")
    return pathlib.Path.cwd() / "white_thermal_captures"


def main() -> int:
    parser = argparse.ArgumentParser(description="MARS-6500 White-Field Thermal Drift Viewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--exp-ms", type=float, default=20.0)
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--out-root", type=str, default=str(default_out_root()))
    parser.add_argument("--mock", action="store_true", help="Run with synthetic camera for testing")
    args = parser.parse_args()

    out_root = pathlib.Path(args.out_root)
    camera = CameraWorker(exp_ms=args.exp_ms, black_level=args.black_level, mock=args.mock)
    recorder = TimeseriesRecorder(camera=camera, out_root=out_root)
    app = ViewerApp(camera=camera, recorder=recorder)

    server = _ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"MARS-6500 White Thermal Viewer running at http://{args.host}:{args.port} (out_root={out_root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        camera.stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
