"""Unified synchronized capture Web Viewer for MARS-6500 (Mono12) + Neuvition Titan M1-R LiDAR.

v2 (Post-Audit Remediation):
  - CameraWorker uses lock-protected single-request burst capture with unique req_id, single overall
    deadline, clean cancellation on timeout (zero late-frame leakage across stations), monotonic
    raw frame sequence numbers, and per-frame actual exposure logging.
  - LidarWorker strictly collects post-trigger fresh frames (no stale 1.5 s cache reuse), records
    frame_seqs/frame_ids/timestamps, clears stale RGB/probe/raw buffers on standby or disconnect,
    and preserves nearer pixels during depth-map dilation.
  - SyncCaptureApp freezes /api/camera, /api/lidar, and /api/app (HTTP 409) during capture, rejects
    incomplete LF/LiDAR bursts (never marks 1/10 as ok=True), computes exact full-frame Mono12
    histogram statistics, and stages writes atomically into _tmp_<station> before publish.
  - Web UI enforces single in-flight status polling, surfaces HTTP/network errors clearly, shows
    pending hardware settings / frame age, and labels live preview stats accurately.

v3 (lf_common migration):
  - Migrated camera worker onto ``lf_common.camera.CameraStreamWorker``, HTTP server onto
    ``lf_common.viewer.create_viewer_server``, rig reads onto ``lf_common.rig``, and TIFF/stats
    onto ``lf_common.io``.
  - Intentional behavior fix: malformed JSON on POST endpoints now returns HTTP 400 with zero
    side effects instead of silently coercing invalid JSON to ``{}``.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import pathlib
import shutil
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Sequence

import cv2
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from lf_common.camera import (  # noqa: E402
    BurstRequest,
    CameraBackend,
    CameraStreamWorker,
)
from lf_common.io import (  # noqa: E402
    compute_exact_u16_stats as _compute_exact_u16_stats,
    write_tiff_u16 as _write_tiff_u16,
)
from lf_common.rig import read_motors_readonly as _read_motors_readonly  # noqa: E402
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg as _make_placeholder_jpg,
    send_html,
    send_jpg,
    send_json,
    stream_mjpg,
)

NEUV_DIR = pathlib.Path(r"C:\Program Files (x86)\Neuvition\NeuViewer")
_NEUV_DLL_HANDLES: list[Any] = []
_NEUV_ADDED_DLL_DIRS: set[str] = set()
LIDAR_IP = "192.168.1.101"
LIDAR_PORT = 6668

PREVIEW_W, PREVIEW_H = 721, 540  # Pitch-locked to 12.96 px MLA grid (zero moire)
LIDAR_MAP_W, LIDAR_MAP_H = 720, 360

NEUV_DTYPE = np.dtype(
    [
        ("x", "<i4"), ("y", "<i4"), ("z", "<i4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("lid", "u1"), ("apd_id", "u1"), ("_p1", "u1"),
        ("row", "<u2"), ("col", "<u2"), ("_p2", "<u2"),
        ("tof", "<u4"), ("intensity", "u1"), ("_p3", "u1", (3,)),
        ("time_sec", "<u4"), ("time_usec", "<u4"),
        ("level", "u1"), ("tofts", "u1"), ("intensityts", "u1"), ("_p4", "u1"),
    ]
)


class NeuvLaserStatus(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_uint8),
        ("temperature", ctypes.c_float),
        ("pulserate", ctypes.c_uint16),
        ("powervoltage", ctypes.c_uint16),
        ("firstcurrent", ctypes.c_uint16),
        ("secondcurrent", ctypes.c_uint16),
        ("pulsewidth", ctypes.c_float),
        ("laserpower", ctypes.c_uint16),
        ("boardtemp", ctypes.c_float),
        ("probe1temp", ctypes.c_float),
        ("probe2temp", ctypes.c_float),
        ("fpgatemp", ctypes.c_float),
        ("evk1status", ctypes.c_uint8),
        ("evk2status", ctypes.c_uint8),
        ("spistatus", ctypes.c_uint8),
        ("imustatus", ctypes.c_uint8),
        ("launchtimes", ctypes.c_uint32),
    ]


CB_CONNECT = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p)
CB_DISCONNECT = ctypes.CFUNCTYPE(None, ctypes.c_int)
CB_RESPONSE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int)
CB_FRAMEDATA = ctypes.CFUNCTYPE(
    None, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
)
CB_MJPGDATA = ctypes.CFUNCTYPE(
    None, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
)
CB_IMUDATA = ctypes.CFUNCTYPE(
    None, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
)
CB_PCZDATA = ctypes.CFUNCTYPE(None, ctypes.c_bool)
CB_DUMMY = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


class NeuvEventCallBack(ctypes.Structure):
    _fields_ = [
        ("on_connect", CB_CONNECT),
        ("on_disconnect", CB_DISCONNECT),
        ("on_response", CB_RESPONSE),
        ("on_framedata", CB_FRAMEDATA),
        ("on_mjpgdata", CB_MJPGDATA),
        ("on_imudata", CB_IMUDATA),
        ("on_pczdata", CB_PCZDATA),
        ("extra1", CB_DUMMY),
        ("extra2", CB_DUMMY),
    ]


def write_tiff_u16(path: str | pathlib.Path, arr: np.ndarray) -> int:
    """Write uncompressed 16-bit little-endian grayscale TIFF and return expected byte size."""
    return _write_tiff_u16(path, arr)


def compute_exact_u16_stats(arr: np.ndarray) -> dict:
    """Compute exact full-frame Mono12 statistics via histogram (~15 ms on 65MP, zero subsample bias)."""
    return _compute_exact_u16_stats(arr, sat_threshold=4090, include_full_aliases=True)


def read_motors_readonly(*, mock: bool = False) -> dict:
    return _read_motors_readonly(mock=mock)


def make_placeholder_jpg(w: int, h: int, text: str | Sequence[str]) -> bytes:
    return _make_placeholder_jpg(w, h, text)


_CameraCaptureReq = BurstRequest


class CameraWorker(CameraStreamWorker):
    def __init__(
        self,
        exp_ms: int = 50,
        auto_start: bool = True,
        *,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
        serial: str | None = None,
        model_contains: str | None = "MARS",
        allow_index_fallback: bool = True,
        poll_temps: bool = False,
        temp_poll_interval_s: float = 2.0,
        reconnect: bool = False,
        preview_builder: Callable[[np.ndarray, CameraStreamWorker], Any] | None = None,
    ):
        self.flip180 = True
        self.gain_shift = 4  # 4 -> 1x, 3 -> 2x, 2 -> 4x
        self.show_crosshair = True
        self.sat_pct = 0.0  # Preview subsample metric (clearly labeled in UI)
        self.p99_adu = 0    # Preview subsample max (clearly labeled in UI)
        self.mean_adu = 0.0
        super().__init__(
            backend_factory=backend_factory,
            mock=mock,
            serial=serial,
            model_contains=model_contains,
            allow_index_fallback=allow_index_fallback,
            exp_ms=float(exp_ms),
            black_level=80.0,
            gain_db=0.0,
            reverse_xy=False,
            newest_only=True,
            buffer_count=2,
            preview_builder=preview_builder or self._build_lf_preview,
            placeholders={"main": make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting MARS-6500...")},
            poll_temps=poll_temps,
            temp_poll_interval_s=temp_poll_interval_s,
            reconnect=reconnect,
            auto_start=auto_start,
        )

    def _build_lf_preview(self, arr: np.ndarray, _worker: CameraStreamWorker) -> bytes:
        small = cv2.resize(arr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_LINEAR)
        sub = small[::4, ::4]
        sat_pct = float(np.mean(sub >= 4090) * 100.0)
        p99_adu = int(sub.max())
        mean_adu = float(sub.mean())

        sh = self.gain_shift
        if sh == 4:
            u8 = (small >> 4).astype(np.uint8)
        else:
            u8 = np.minimum(small >> sh, 255).astype(np.uint8)
        if self.flip180:
            u8 = cv2.flip(u8, -1)

        if self.show_crosshair:
            cx, cy = PREVIEW_W // 2, PREVIEW_H // 2
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                gx_i = int(round(PREVIEW_W * frac))
                gy_i = int(round(PREVIEW_H * frac))
                cv2.line(u8, (gx_i, 0), (gx_i, PREVIEW_H - 1), 135, 1)
                cv2.line(u8, (0, gy_i), (PREVIEW_W - 1, gy_i), 135, 1)
            cv2.line(u8, (cx - 26, cy), (cx + 26, cy), 255, 1)
            cv2.line(u8, (cx, cy - 26), (cx, cy + 26), 255, 1)

        jpg = encode_jpg(u8, quality=72)
        with self.lock:
            self.sat_pct = round(sat_pct, 3)
            self.p99_adu = p99_adu
            self.mean_adu = round(mean_adu, 1)
        return jpg

    def grab_raw_burst(
        self,
        n_frames: int = 1,
        timeout: float | None = None,
        *,
        require_contiguous_ids: bool = False,
        min_interval_s: float = 0.0,
    ) -> dict:
        """Acquire exactly n_frames fresh raw frames under a single req_id and single overall deadline."""
        res = super().grab_raw_burst(
            n_frames=n_frames,
            timeout=timeout,
            require_contiguous_ids=require_contiguous_ids,
            min_interval_s=min_interval_s,
        )
        return {
            "ok": res["ok"],
            "req_id": res["req_id"],
            "requested": res["requested"],
            "kept": res["kept"],
            "frames": res["frames"],
            "t_frames_unix": res["ts_list"],
            "frame_seqs": res["seqs"],
            "exp_ms_per_frame": [int(round(e)) for e in res["exp_ms_per_frame"]],
            "error": res["error"],
        }

    def grab_raw(self, timeout: float = 4.0):
        res = self.grab_raw_burst(n_frames=1, timeout=timeout)
        if not res["ok"]:
            return None, 0.0
        return res["frames"][0], res["t_frames_unix"][0]

    def has_pending_cmd(self) -> bool:
        with self.lock:
            return self.pending_exp_ms is not None

    def status(self) -> dict:
        with self.lock:
            age = round(max(0.0, time.time() - self.last_frame_unix), 2) if self.last_frame_unix > 0.0 else None
            return {
                "connected": self.connected,
                "error": self.last_error,
                "fps": self.fps,
                "exp_ms": self.exp_ms,
                "exp_pending": self.pending_exp_ms is not None,
                "pending_exp_ms": self.pending_exp_ms,
                "flip180": self.flip180,
                "gain_mult": 1 << (4 - self.gain_shift),
                "crosshair": self.show_crosshair,
                "sat_pct": self.sat_pct,
                "p99_adu": self.p99_adu,
                "preview_sat_pct": self.sat_pct,
                "preview_max_adu": self.p99_adu,
                "mean_adu": self.mean_adu,
                "raw_frame_seq": self.raw_frame_seq,
                "frame_age_s": age,
            }


class LidarWorker:
    def __init__(self, init_power: int = 35, depth_max_m: float = 115.0, auto_start: bool = True, *, mock: bool = False):
        self.lock = threading.Lock()
        self.map_cond = threading.Condition()
        self.rgb_cond = threading.Condition()
        self.raw_cond = threading.Condition()
        self.stop_event = threading.Event()
        self.mock = bool(mock)

        self.init_power = max(10, min(60, int(init_power)))
        self.power_pct = self.init_power
        self.scanning = False
        self.connected = False
        self.last_error = ""

        self.display_mode = "intensity"  # intensity | depth | apd
        self.depth_max_m = float(depth_max_m)
        self.flip_v = False

        self.latest_map_jpg = make_placeholder_jpg(LIDAR_MAP_W, LIDAR_MAP_H, "Connecting Titan M1-R...")
        self.map_seq = 0
        self.latest_rgb_jpg = make_placeholder_jpg(640, 360, "Waiting LiDAR 1080P RGB...")
        self.rgb_seq = 0
        self.latest_rgb_full = None  # (w, h, ch, bgr_ndarray)

        self.latest_raw_buf = None
        self.latest_raw_seq = 0
        self.latest_raw_ts = 0.0
        self.fps = 0.0
        self.frame_times = deque(maxlen=8)
        self.laser_status = {}
        self.target_probe = {"found": False}

        # Multi-frame strictly post-trigger capture collector (guarded by raw_cond)
        self.cap_req_id = 0
        self.cap_active = False
        self.cap_target_n = 0
        self.cap_frames: list[bytes] = []
        self.cap_timestamps: list[float] = []
        self.cap_seqs: list[int] = []
        self.cap_frame_ids: list[int] = []

        # Pending commands processed by control loop (keeps SDK thread-safe)
        self.cmd_queue = deque()
        self.cmd_event = threading.Event()
        self._cmd_in_progress = False

        # Keep ctypes refs alive on self
        self._sdk = None
        self._cb_refs = None
        self._cb_struct = None

        self.ctrl_thread: threading.Thread | None = None
        self.render_thread: threading.Thread | None = None
        if auto_start:
            self.ctrl_thread = threading.Thread(target=self._ctrl_loop, daemon=True)
            self.render_thread = threading.Thread(target=self._render_loop, daemon=True)
            self.ctrl_thread.start()
            self.render_thread.start()

    def _clear_live_state(self, map_text: str, rgb_text: str) -> None:
        """Clear cached RGB, raw cloud, and target probe on standby/disconnect so UI never shows stale state."""
        with self.raw_cond:
            self.latest_raw_buf = None
            self.latest_raw_ts = 0.0
            self.frame_times.clear()
            self.cap_active = False
            self.cap_frames = []
            self.cap_timestamps = []
            self.cap_seqs = []
            self.cap_frame_ids = []
            self.raw_cond.notify_all()
        with self.lock:
            self.fps = 0.0
            self.latest_rgb_full = None
            self.target_probe = {"found": False}
        with self.map_cond:
            self.latest_map_jpg = make_placeholder_jpg(LIDAR_MAP_W, LIDAR_MAP_H, map_text)
            self.map_seq += 1
            self.map_cond.notify_all()
        with self.rgb_cond:
            self.latest_rgb_jpg = make_placeholder_jpg(640, 360, rgb_text)
            self.rgb_seq += 1
            self.rgb_cond.notify_all()

    def _ingest_raw_frame(self, buf: bytes, now: float | None = None, frame_id: int = 0) -> None:
        """Deliver one incoming LiDAR frame buffer cleanly under raw_cond."""
        ts = time.time() if now is None else float(now)
        with self.raw_cond:
            self.latest_raw_buf = buf
            self.latest_raw_seq += 1
            self.latest_raw_ts = ts
            self.frame_times.append(ts)
            if len(self.frame_times) >= 2:
                dt = (self.frame_times[-1] - self.frame_times[0]) / (len(self.frame_times) - 1)
                fps_now = round(1.0 / max(dt, 1e-4), 2)
                with self.lock:
                    self.fps = fps_now
            if self.cap_active:
                self.cap_frames.append(buf)
                self.cap_timestamps.append(ts)
                self.cap_seqs.append(self.latest_raw_seq)
                self.cap_frame_ids.append(int(frame_id))
                if len(self.cap_frames) >= self.cap_target_n:
                    self.cap_active = False
            self.raw_cond.notify_all()

    def _init_sdk(self):
        neuv_str = str(NEUV_DIR)
        if neuv_str not in _NEUV_ADDED_DLL_DIRS and hasattr(os, "add_dll_directory"):
            _NEUV_DLL_HANDLES.append(os.add_dll_directory(neuv_str))
            _NEUV_ADDED_DLL_DIRS.add(neuv_str)
        sdk = ctypes.CDLL(str(NEUV_DIR / "neuv_win_sdk.dll"))
        sdk.set_event_callback.argtypes = [NeuvEventCallBack]
        sdk.set_event_callback.restype = ctypes.c_void_p
        sdk.setup_client.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_bool]
        sdk.setup_client.restype = ctypes.c_int
        sdk.get_laser_power.restype = ctypes.c_int
        sdk.set_laser_power.argtypes = [ctypes.c_int]
        sdk.set_laser_power.restype = ctypes.c_int
        sdk.get_laser_status.restype = NeuvLaserStatus
        sdk.set_camera_status.argtypes = [ctypes.c_bool]
        sdk.set_mjpg_curl.argtypes = [ctypes.c_bool]

        @CB_CONNECT
        def on_connect(code, msg):
            if int(code) == 0:
                with self.lock:
                    self.connected = True
                    self.last_error = ""

        @CB_DISCONNECT
        def on_disconnect(code):
            with self.lock:
                self.connected = False
                self.scanning = False
                self.last_error = f"LiDAR disconnected (code={int(code)})"
            self._clear_live_state("LiDAR Disconnected", "LiDAR RGB Disconnected")

        @CB_RESPONSE
        def on_response(code, cmd):
            pass

        @CB_FRAMEDATA
        def on_framedata(code, microsec, pts_ptr, count, frame_id):
            if not pts_ptr or count <= 0:
                return
            buf = ctypes.string_at(pts_ptr, count * 44)
            self._ingest_raw_frame(buf, frame_id=int(frame_id))

        @CB_MJPGDATA
        def on_mjpg(code, microsec, buf_ptr, rows, cols, ch):
            if not buf_ptr or rows <= 0 or cols <= 0 or ch not in (1, 3, 4):
                return
            raw_bytes = ctypes.string_at(buf_ptr, rows * cols * ch)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((rows, cols, ch))
            bgr = arr if ch == 3 else (cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if ch == 1 else arr[:, :, :3])
            small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_NEAREST)
            ok, jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            with self.lock:
                self.latest_rgb_full = (cols, rows, 3, bgr.copy())
            if ok:
                with self.rgb_cond:
                    self.latest_rgb_jpg = jpg.tobytes()
                    self.rgb_seq += 1
                    self.rgb_cond.notify_all()

        @CB_IMUDATA
        def on_imu(code, microsec, pts, count, imu):
            pass

        @CB_PCZDATA
        def on_pcz(s):
            pass

        @CB_DUMMY
        def on_dummy(a, b):
            pass

        self._cb_refs = (on_connect, on_disconnect, on_response, on_framedata, on_mjpg, on_imu, on_pcz, on_dummy)
        self._cb_struct = NeuvEventCallBack(
            on_connect, on_disconnect, on_response, on_framedata, on_mjpg, on_imu, on_pcz, on_dummy, on_dummy
        )
        self._sdk = sdk
        return sdk

    def _read_status(self, sdk) -> None:
        try:
            sdk.laser_status_update()
            time.sleep(0.25)
            st = sdk.get_laser_status()
            pwr = int(sdk.get_laser_power())
            lt = float(st.temperature)
            bt = float(st.boardtemp)
            ft = float(st.fpgatemp)
            if not (-20.0 <= lt <= 120.0 and -20.0 <= bt <= 120.0):
                return
            with self.lock:
                if 10 <= pwr <= 65:
                    self.power_pct = pwr
                self.laser_status = {
                    "state": int(st.state),
                    "laser_temp_c": round(lt, 2),
                    "board_temp_c": round(bt, 2),
                    "fpga_temp_c": round(ft, 2) if -20.0 <= ft <= 120.0 else None,
                    "pulserate": int(st.pulserate),
                    "laser_power_raw": int(st.laserpower),
                }
        except Exception:
            pass

    def _run_mock_ctrl(self) -> None:
        with self.lock:
            self.scanning = True
            self.power_pct = self.init_power
            self.connected = True
            self.laser_status = {
                "state": 1,
                "laser_temp_c": 26.5,
                "board_temp_c": 31.0,
                "fpga_temp_c": 42.0,
                "pulserate": 1000,
                "laser_power_raw": self.init_power,
            }
        rgb_mock = np.full((270, 480, 3), (32, 38, 46), dtype=np.uint8)
        cv2.putText(rgb_mock, "MOCK LiDAR RGB", (110, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 215, 235), 2)
        rgb_jpg = encode_jpg(rgb_mock, quality=72)
        with self.lock:
            self.latest_rgb_full = (480, 270, 3, rgb_mock.copy())
        with self.rgb_cond:
            self.latest_rgb_jpg = rgb_jpg
            self.rgb_seq += 1
            self.rgb_cond.notify_all()

        fid = 0
        while not self.stop_event.is_set():
            while self.cmd_queue and not self.stop_event.is_set():
                with self.lock:
                    self._cmd_in_progress = True
                try:
                    cmd, val = self.cmd_queue.popleft()
                    if cmd == "power":
                        with self.lock:
                            self.power_pct = max(10, min(60, int(val)))
                    elif cmd == "scan":
                        want = bool(val)
                        with self.lock:
                            self.scanning = want
                        if not want:
                            self._clear_live_state("LiDAR Standby (Click Scan to Resume)", "LiDAR Standby (RGB Off)")
                finally:
                    with self.lock:
                        self._cmd_in_progress = False
            if self.scanning:
                fid += 1
                pts = np.zeros(240, dtype=NEUV_DTYPE)
                pts["x"] = 120
                pts["y"] = -40
                pts["z"] = 30000
                pts["col"] = np.linspace(720, 880, 240, dtype=np.uint16)
                pts["row"] = np.linspace(280, 380, 240, dtype=np.uint16)
                pts["intensity"] = 200
                pts["apd_id"] = 2
                self._ingest_raw_frame(pts.tobytes(), frame_id=fid)
            self.cmd_event.wait(timeout=0.08)
            self.cmd_event.clear()

    def _ctrl_loop(self) -> None:
        if self.mock:
            self._run_mock_ctrl()
            return
        sdk = None
        try:
            sdk = self._init_sdk()
            h = sdk.set_event_callback(self._cb_struct)
            sdk.setup_client(LIDAR_IP.encode("ascii"), LIDAR_PORT, h, False)
            time.sleep(2.2)

            sdk.start_scan()
            time.sleep(0.5)
            sdk.set_laser_power(self.init_power)
            time.sleep(1.5)
            sdk.start_stream()
            sdk.set_camera_status(True)
            sdk.set_mjpg_curl(True)
            with self.lock:
                self.scanning = True
                self.power_pct = self.init_power
                self.connected = True
            self._read_status(sdk)

            last_poll = time.time()
            while not self.stop_event.is_set():
                self.cmd_event.wait(timeout=1.0)
                self.cmd_event.clear()
                while self.cmd_queue and not self.stop_event.is_set():
                    with self.lock:
                        self._cmd_in_progress = True
                    try:
                        cmd, val = self.cmd_queue.popleft()
                        if cmd == "power":
                            pwr = max(10, min(60, int(val)))
                            sdk.set_laser_power(pwr)
                            time.sleep(1.2)
                            with self.lock:
                                self.power_pct = pwr
                            self._read_status(sdk)
                        elif cmd == "scan":
                            want = bool(val)
                            if want and not self.scanning:
                                sdk.start_scan()
                                time.sleep(0.4)
                                sdk.start_stream()
                                sdk.set_camera_status(True)
                                sdk.set_mjpg_curl(True)
                                with self.lock:
                                    self.scanning = True
                            elif (not want) and self.scanning:
                                sdk.set_mjpg_curl(False)
                                sdk.set_camera_status(False)
                                sdk.stop_stream()
                                time.sleep(0.2)
                                sdk.stop_scan()
                                with self.lock:
                                    self.scanning = False
                                self._clear_live_state(
                                    "LiDAR Standby (Click Scan to Resume)",
                                    "LiDAR Standby (RGB Off)",
                                )
                    finally:
                        with self.lock:
                            self._cmd_in_progress = False
                if self.scanning and (time.time() - last_poll) >= 4.0:
                    last_poll = time.time()
                    self._read_status(sdk)
        except Exception as e:
            with self.lock:
                self.connected = False
                self.scanning = False
                self.last_error = str(e)
            self._clear_live_state(f"LiDAR ERR: {e}", "LiDAR RGB Unavailable")
        finally:
            if sdk is not None:
                try:
                    sdk.set_mjpg_curl(False)
                    sdk.set_camera_status(False)
                    sdk.stop_stream()
                    time.sleep(0.2)
                    sdk.stop_scan()
                    time.sleep(0.2)
                    sdk.teardown_client()
                except Exception:
                    pass
            with self.lock:
                self.scanning = False
                self.connected = False

    def _probe_target(self, valid: np.ndarray) -> dict:
        """Quick aiming-only retroreflector probe (NOT metric target validation; see eval_4f_100m.py)."""
        if len(valid) == 0:
            return {"found": False}
        col = valid["col"]
        row = valid["row"]
        zm = valid["z"].astype(np.float32) * 1e-3
        inten = valid["intensity"]
        apd = valid["apd_id"]

        base_geom = (zm >= 8.0) & (col >= 180) & (col <= 1380) & (row >= 120) & (row <= 640)
        cand = base_geom & (inten >= 175)
        if int(cand.sum()) < 15:
            cand = base_geom & (inten >= 130)
        n_cand = int(cand.sum())
        if n_cand < 12:
            return {"found": False, "cand_pts": n_cand}

        zc = zm[cand]
        zmin, zmax = float(zc.min()), float(zc.max())
        if zmax - zmin < 0.8:
            z_peak = float(np.median(zc))
        else:
            bins = np.arange(max(5.0, zmin - 0.3), zmax + 0.9, 0.6)
            h, e = np.histogram(zc, bins=bins)
            idx = int(np.argmax(h))
            z_peak = float(0.5 * (e[idx] + e[idx + 1]))

        mt = cand & (np.abs(zm - z_peak) <= 0.65)
        nt = int(mt.sum())
        if nt < 12:
            return {"found": False, "cand_pts": n_cand}

        c_t = col[mt]
        r_t = row[mt]
        z_t = zm[mt]
        i_t = inten[mt]
        a_t = apd[mt]

        c_lo, c_hi = int(np.percentile(c_t, 2)), int(np.percentile(c_t, 98))
        r_lo, r_hi = int(np.percentile(r_t, 2)), int(np.percentile(r_t, 98))
        apd2_pct = round(float(np.mean(a_t == 2) * 100.0), 1)
        m2 = a_t == 2
        z_med = float(np.median(z_t[m2])) if m2.sum() >= 10 else float(np.median(z_t))

        return {
            "found": True,
            "aiming_only": True,
            "pts": nt,
            "z_m": round(z_med, 3),
            "int_p50": int(np.median(i_t)),
            "int_max": int(i_t.max()),
            "apd2_pct": apd2_pct,
            "col_range": [c_lo, c_hi],
            "row_range": [r_lo, r_hi],
        }

    def _render_frame(self, buf: bytes) -> tuple[bytes, dict]:
        arr = np.frombuffer(buf, dtype=NEUV_DTYPE)
        valid = arr[arr["z"] > 0]

        mode = self.display_mode
        flip_v = self.flip_v

        canvas = np.full((LIDAR_MAP_H, LIDAR_MAP_W, 3), (16, 18, 22), dtype=np.uint8)
        probe = {"found": False}

        if len(valid) > 0:
            sx = LIDAR_MAP_W / 1800.0
            sy = LIDAR_MAP_H / 720.0
            px = np.clip((valid["col"].astype(np.float32) * sx).astype(np.int32), 0, LIDAR_MAP_W - 1)
            py = np.clip((valid["row"].astype(np.float32) * sy).astype(np.int32), 0, LIDAR_MAP_H - 1)
            if flip_v:
                py = (LIDAR_MAP_H - 1) - py

            k2 = np.ones((2, 2), np.uint8)
            if mode == "apd":
                mask_img = np.zeros((LIDAR_MAP_H, LIDAR_MAP_W), dtype=np.uint8)
                mask_img[py, px] = valid["apd_id"]
                mask_d = cv2.dilate(mask_img, k2, iterations=1)
                canvas[mask_d == 1] = (70, 75, 235)
                canvas[mask_d == 2] = (90, 215, 110)
                canvas[mask_d == 3] = (235, 165, 65)
            elif mode == "depth":
                # Invert before max-dilation so nearer objects take priority over farther background!
                zm = valid["z"].astype(np.float32) * 1e-3
                d_span = max(20.0, float(self.depth_max_m) - 5.0)
                norm = np.clip((zm - 5.0) * (254.0 / d_span) + 1.0, 1, 255).astype(np.uint8)
                near_code = (256 - norm.astype(np.int32)).astype(np.uint8)  # 255=nearest, 1=farthest, 0=empty
                grid_near = np.zeros((LIDAR_MAP_H, LIDAR_MAP_W), dtype=np.uint8)
                np.maximum.at(grid_near, (py, px), near_code)
                near_d = cv2.dilate(grid_near, k2, iterations=1)
                fg = near_d > 0
                grid_d = np.zeros_like(near_d)
                grid_d[fg] = (256 - near_d[fg].astype(np.int32)).astype(np.uint8)
                colored = cv2.applyColorMap(grid_d, cv2.COLORMAP_TURBO)
                canvas[fg] = colored[fg]
            else:
                val = np.maximum(valid["intensity"], 1)
                grid = np.zeros((LIDAR_MAP_H, LIDAR_MAP_W), dtype=np.uint8)
                np.maximum.at(grid, (py, px), val)
                grid_d = cv2.dilate(grid, k2, iterations=1)
                colored = cv2.applyColorMap(grid_d, cv2.COLORMAP_INFERNO)
                canvas[grid_d > 0] = colored[grid_d > 0]

            # Ultra-fast aiming-only target check (green box = aiming cue only)
            base_c = (valid["z"] >= 8000) & (valid["col"] >= 180) & (valid["col"] <= 1380)
            cand = base_c & (valid["intensity"] >= 180)
            if int(cand.sum()) < 12:
                cand = base_c & (valid["intensity"] >= 130)
            nc = int(cand.sum())
            if nc >= 12:
                zc = valid["z"][cand] * 1e-3
                z_med = float(np.median(zc))
                mt = cand & (np.abs(valid["z"] * 1e-3 - z_med) <= 0.8)
                nt = int(mt.sum())
                if nt >= 12:
                    ct = valid["col"][mt]
                    rt = valid["row"][mt]
                    at = valid["apd_id"][mt]
                    probe = {
                        "found": True,
                        "aiming_only": True,
                        "pts": nt,
                        "z_m": round(float(np.median(valid["z"][mt] * 1e-3)), 3),
                        "int_p50": int(np.median(valid["intensity"][mt])),
                        "apd2_pct": round(float(np.mean(at == 2) * 100.0), 1),
                        "col_range": [int(ct.min()), int(ct.max())],
                        "row_range": [int(rt.min()), int(rt.max())],
                    }

        # APD2 center band guides (col 600..1000)
        x600 = int(600 * LIDAR_MAP_W / 1800.0)
        x1000 = int(1000 * LIDAR_MAP_W / 1800.0)
        cv2.line(canvas, (x600, 0), (x600, LIDAR_MAP_H - 1), (45, 130, 75), 1)
        cv2.line(canvas, (x1000, 0), (x1000, LIDAR_MAP_H - 1), (45, 130, 75), 1)

        if probe.get("found"):
            c0, c1 = probe["col_range"]
            r0, r1 = probe["row_range"]
            bx0 = int(c0 * LIDAR_MAP_W / 1800.0)
            bx1 = int(c1 * LIDAR_MAP_W / 1800.0)
            by0 = int(r0 * LIDAR_MAP_H / 720.0)
            by1 = int(r1 * LIDAR_MAP_H / 720.0)
            if flip_v:
                by0, by1 = (LIDAR_MAP_H - 1) - by1, (LIDAR_MAP_H - 1) - by0
            box_col = (100, 255, 160) if probe["apd2_pct"] >= 85.0 else (80, 210, 255)
            cv2.rectangle(canvas, (max(0, bx0 - 3), max(0, by0 - 3)), (min(LIDAR_MAP_W - 1, bx1 + 3), min(LIDAR_MAP_H - 1, by1 + 3)), box_col, 1)

        ok, jpg = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        return (jpg.tobytes() if ok else b""), probe

    def _render_loop(self) -> None:
        last_seq = 0
        while not self.stop_event.is_set():
            with self.raw_cond:
                self.raw_cond.wait_for(
                    lambda: (self.latest_raw_seq != last_seq and self.latest_raw_buf is not None) or self.stop_event.is_set(),
                    timeout=0.8,
                )
                if self.stop_event.is_set():
                    break
                if self.latest_raw_seq == last_seq or self.latest_raw_buf is None:
                    continue
                buf = self.latest_raw_buf
                last_seq = self.latest_raw_seq

            jpg, probe = self._render_frame(buf)
            with self.lock:
                if not self.scanning:
                    continue
                self.target_probe = probe
            if jpg:
                with self.map_cond:
                    self.latest_map_jpg = jpg
                    self.map_seq += 1
                    self.map_cond.notify_all()

    def set_power(self, pwr: int) -> None:
        self.cmd_queue.append(("power", int(pwr)))
        self.cmd_event.set()

    def set_scanning(self, on: bool) -> None:
        self.cmd_queue.append(("scan", bool(on)))
        self.cmd_event.set()

    def has_pending_cmd(self) -> bool:
        with self.lock:
            return bool(self._cmd_in_progress or len(self.cmd_queue) > 0)

    def cancel_active_capture(self) -> None:
        with self.raw_cond:
            self.cap_active = False
            self.raw_cond.notify_all()

    def collect_frames(self, n_frames: int = 3, timeout: float = 15.0) -> dict:
        """Strictly collect n_frames POST-TRIGGER fresh LiDAR frames under one overall deadline."""
        n_req = max(1, int(n_frames))
        with self.lock:
            if not self.scanning:
                return {
                    "ok": False, "req_id": -1, "requested": n_req, "kept": 0,
                    "frames": [], "t_frames_unix": [], "frame_seqs": [], "frame_ids": [],
                    "error": "LiDAR is in standby",
                }
        deadline = time.monotonic() + float(timeout)
        with self.raw_cond:
            if self.cap_active:
                return {
                    "ok": False, "req_id": -1, "requested": n_req, "kept": 0,
                    "frames": [], "t_frames_unix": [], "frame_seqs": [], "frame_ids": [],
                    "error": "Another LiDAR frame capture is already active",
                }
            self.cap_req_id += 1
            my_id = self.cap_req_id
            self.cap_frames = []
            self.cap_timestamps = []
            self.cap_seqs = []
            self.cap_frame_ids = []
            self.cap_target_n = n_req
            self.cap_active = True

            while self.cap_active and len(self.cap_frames) < n_req and not self.stop_event.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self.raw_cond.wait(timeout=rem)

            if self.cap_req_id == my_id:
                self.cap_active = False
            frames = list(self.cap_frames)
            ts_list = list(self.cap_timestamps)
            seqs = list(self.cap_seqs)
            fids = list(self.cap_frame_ids)
            self.cap_frames = []
            self.cap_timestamps = []
            self.cap_seqs = []
            self.cap_frame_ids = []

        if len(frames) != n_req:
            return {
                "ok": False, "req_id": my_id, "requested": n_req, "kept": len(frames),
                "frames": frames, "t_frames_unix": ts_list, "frame_seqs": seqs, "frame_ids": fids,
                "error": f"LiDAR frame incomplete ({len(frames)}/{n_req})",
            }
        return {
            "ok": True, "req_id": my_id, "requested": n_req, "kept": len(frames),
            "frames": frames, "t_frames_unix": ts_list, "frame_seqs": seqs, "frame_ids": fids,
            "error": "",
        }

    def get_latest_rgb(self):
        with self.lock:
            if self.latest_rgb_full is None:
                return None
            return self.latest_rgb_full[3].copy()

    def status(self) -> dict:
        with self.lock:
            age = round(max(0.0, time.time() - self.latest_raw_ts), 2) if self.latest_raw_ts > 0.0 else None
            return {
                "connected": self.connected,
                "scanning": self.scanning,
                "error": self.last_error,
                "fps": self.fps,
                "power_pct": self.power_pct,
                "cmd_pending": bool(self._cmd_in_progress or len(self.cmd_queue) > 0),
                "mode": self.display_mode,
                "depth_max_m": self.depth_max_m,
                "flip_v": self.flip_v,
                "frame_age_s": age,
                "laser_status": dict(self.laser_status),
                "target_probe": dict(self.target_probe),
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        self.cmd_event.set()
        self.cancel_active_capture()
        with self.raw_cond:
            self.raw_cond.notify_all()
        with self.map_cond:
            self.map_cond.notify_all()
        with self.rgb_cond:
            self.rgb_cond.notify_all()
        if self.ctrl_thread is not None:
            self.ctrl_thread.join(timeout=6.0)
        if self.render_thread is not None:
            self.render_thread.join(timeout=2.0)


class SyncCaptureApp:
    def __init__(
        self,
        out_dir: pathlib.Path,
        exp_ms: int = 50,
        lidar_power: int = 35,
        lidar_frames: int = 3,
        lf_frames: int = 1,
        depth_max_m: float = 115.0,
        cam: CameraWorker | None = None,
        lidar: LidarWorker | None = None,
        mock: bool = False,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "session_manifest.jsonl"
        self.mock = bool(mock)

        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.lidar_frames_per_shot = int(lidar_frames)
        self.lf_frames_per_shot = int(lf_frames)

        self.saved_stations = sorted(
            [p.name for p in self.out_dir.iterdir() if p.is_dir() and p.name.startswith("pos_")]
        )
        self.next_idx = self._compute_next_idx()
        self.motors_cache = read_motors_readonly(mock=self.mock)

        self.cam = cam if cam is not None else CameraWorker(exp_ms=exp_ms, mock=self.mock)
        self.lidar = lidar if lidar is not None else LidarWorker(init_power=lidar_power, depth_max_m=depth_max_m, mock=self.mock)

    def _compute_next_idx(self) -> int:
        mx = 0
        for name in self.saved_stations:
            parts = name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                mx = max(mx, int(parts[1]))
        return mx + 1

    def capture_station(self, note: str = "", lf_timeout: float | None = None, lidar_timeout: float | None = None) -> dict:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "Capture already in progress"}
        tmp_dir: pathlib.Path | None = None
        try:
            if self.cam.has_pending_cmd():
                return {"ok": False, "error": "Camera exposure change is still pending; retry once settled"}
            if self.lidar.has_pending_cmd():
                return {"ok": False, "error": "LiDAR power/scan command is still pending; retry once settled"}

            with self.lock:
                n_frames = int(self.lidar_frames_per_shot)
                n_lf = int(self.lf_frames_per_shot)
            lidar_st0 = self.lidar.status()
            lidar_active = bool(lidar_st0["scanning"])
            t_req = time.time()

            lf_to = float(lf_timeout) if lf_timeout is not None else max(6.0, n_lf * 2.5 + 3.0)
            lid_to = float(lidar_timeout) if lidar_timeout is not None else max(12.0, n_frames * 2.5 + 3.0)

            # Start LF burst & LiDAR fresh-frame collection in parallel
            lf_res_box: dict = {}

            def _grab_lf():
                lf_res_box["res"] = self.cam.grab_raw_burst(n_frames=n_lf, timeout=lf_to)

            lf_t = threading.Thread(target=_grab_lf, daemon=True)
            lf_t.start()

            lid_res = {"ok": True, "requested": 0, "kept": 0, "frames": [], "t_frames_unix": [], "frame_seqs": [], "frame_ids": [], "error": ""}
            if lidar_active:
                lid_res = self.lidar.collect_frames(n_frames=n_frames, timeout=lid_to)
                if not lid_res["ok"]:
                    # Abort LF immediately so lf_t finishes deterministically before releasing cap_lock
                    self.cam.cancel_active_capture()

            lf_t.join(timeout=lf_to + 2.0)
            if lf_t.is_alive():
                self.cam.cancel_active_capture()
                lf_t.join(timeout=2.0)

            lf_res = lf_res_box.get("res") or {
                "ok": False, "requested": n_lf, "kept": 0, "frames": [], "t_frames_unix": [],
                "frame_seqs": [], "exp_ms_per_frame": [], "error": "LF capture thread exited abnormally",
            }

            if lidar_active and not lid_res["ok"]:
                return {"ok": False, "error": lid_res["error"], "lidar_kept": lid_res["kept"], "lidar_requested": n_frames}
            if not lf_res["ok"] or len(lf_res["frames"]) != n_lf:
                return {"ok": False, "error": lf_res["error"] or f"LF burst incomplete ({len(lf_res['frames'])}/{n_lf})", "lf_kept": len(lf_res["frames"]), "lf_requested": n_lf}

            arrs = lf_res["frames"]
            ts_l = lf_res["t_frames_unix"]
            lf_seqs = lf_res["frame_seqs"]
            lf_exps = lf_res["exp_ms_per_frame"]
            frames = lid_res["frames"]
            lidar_ts = lid_res["t_frames_unix"]

            lf_arr = arrs[0]
            lf_ts = ts_l[0]
            rgb_bgr = self.lidar.get_latest_rgb() if lidar_active else None
            map_jpg = self.lidar.latest_map_jpg if lidar_active else None

            motors = read_motors_readonly(mock=self.mock)
            if motors.get("ok"):
                self.motors_cache = motors

            # Stage everything into an atomic temporary directory first
            ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_note = "".join(c for c in note.strip() if c.isalnum() or c in ("-", "_"))[:24]
            with self.lock:
                idx = self.next_idx
            folder_name = f"pos_{idx:03d}_{ts_str}" + (f"_{safe_note}" if safe_note else "")
            tmp_dir = self.out_dir / f"_tmp_{folder_name}_{int(time.monotonic_ns() % 1000000)}"
            st_dir = self.out_dir / folder_name
            tmp_dir.mkdir(parents=True, exist_ok=False)

            # 1. Save MARS-6500 16-bit raw TIFF(s) + float32 burst mean if N>1 + upright preview JPG
            expected_files: list[tuple[pathlib.Path, int]] = []
            lf_tif = tmp_dir / "lf_raw.tif"
            exp_bytes = write_tiff_u16(lf_tif, lf_arr)
            expected_files.append((lf_tif, exp_bytes))
            extra_lf_files = []
            if len(arrs) > 1:
                acc = lf_arr.astype(np.float32)
                for k_f in range(1, len(arrs)):
                    fn_k = f"lf_raw_{k_f:02d}.tif"
                    p_k = tmp_dir / fn_k
                    eb_k = write_tiff_u16(p_k, arrs[k_f])
                    expected_files.append((p_k, eb_k))
                    extra_lf_files.append(fn_k)
                    acc += arrs[k_f].astype(np.float32)
                acc /= float(len(arrs))
                mean_p = tmp_dir / "lf_raw_mean_f32.npy"
                np.save(mean_p, acc)
                expected_files.append((mean_p, 1))

            full_stats = compute_exact_u16_stats(lf_arr)
            small = cv2.resize(lf_arr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_LINEAR)
            prev_u8 = (small >> 4).astype(np.uint8)
            if self.cam.flip180:
                prev_u8 = cv2.flip(prev_u8, -1)
            prev_p = tmp_dir / "lf_preview.jpg"
            cv2.imwrite(str(prev_p), prev_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            expected_files.append((prev_p, 1))

            # 2. Pack N LiDAR frames into compressed NPZ (if scanning)
            per_frame_counts = []
            pts = np.empty(0, dtype=NEUV_DTYPE)
            probe = {"found": False}
            if lidar_active and frames:
                chunks = []
                fidx_chunks = []
                for fi, buf in enumerate(frames):
                    a = np.frombuffer(buf, dtype=NEUV_DTYPE)
                    v = a[a["z"] > 0]
                    chunks.append(v)
                    fidx_chunks.append(np.full(len(v), fi, dtype=np.uint16))
                    per_frame_counts.append(int(len(v)))
                pts = np.concatenate(chunks) if chunks else np.empty(0, dtype=NEUV_DTYPE)
                fidx = np.concatenate(fidx_chunks) if fidx_chunks else np.empty(0, dtype=np.uint16)

                npz_path = tmp_dir / "lidar_points.npz"
                np.savez_compressed(
                    npz_path,
                    frame_idx=fidx,
                    x_mm=pts["x"],
                    y_mm=pts["y"],
                    z_mm=pts["z"],
                    row=pts["row"],
                    col=pts["col"],
                    intensity=pts["intensity"],
                    apd_id=pts["apd_id"],
                    lid=pts["lid"],
                    tof=pts["tof"],
                    time_sec=pts["time_sec"],
                    time_usec=pts["time_usec"],
                )
                expected_files.append((npz_path, 1))

                if rgb_bgr is not None:
                    cv2.imwrite(str(tmp_dir / "lidar_rgb.png"), rgb_bgr)
                if map_jpg:
                    (tmp_dir / "lidar_map.jpg").write_bytes(map_jpg)

                probe = self.lidar._probe_target(pts)
                if probe.get("found"):
                    probe["pts_per_frame"] = round(probe["pts"] / max(1, len(frames)), 1)

            cam_st = self.cam.status()
            lid_st = self.lidar.status()
            actual_exp_ms = int(lf_exps[0]) if lf_exps else int(cam_st["exp_ms"])
            meta = {
                "station": folder_name,
                "station_idx": idx,
                "note": note.strip(),
                "captured_at": datetime.datetime.now().isoformat(timespec="milliseconds"),
                "t_req_unix": round(t_req, 4),
                "lf": {
                    "file": "lf_raw.tif",
                    "req_id": lf_res["req_id"],
                    "frames_requested": n_lf,
                    "frames_kept": len(arrs),
                    "extra_files": extra_lf_files,
                    "mean_file": "lf_raw_mean_f32.npy" if len(arrs) > 1 else None,
                    "shape": [int(lf_arr.shape[0]), int(lf_arr.shape[1])],
                    "dtype": "uint16",
                    "pixel_format": "Mono12",
                    "black_level": 80.0,
                    "gain_db": 0.0,
                    "exp_ms": actual_exp_ms,
                    "exp_ms_per_frame": lf_exps,
                    "frame_seqs": lf_seqs,
                    "t_capture_unix": round(lf_ts, 4),
                    "t_frames_unix": [round(t, 4) for t in ts_l],
                    "sat_pct_full": full_stats["sat_pct_full"],
                    "p99_adu_full": full_stats["p99_adu_full"],
                    "max_adu_full": full_stats["max_adu_full"],
                    "mean_adu_full": full_stats["mean_adu_full"],
                    "p99_adu": full_stats["p99_adu_full"],
                    "mean_adu": full_stats["mean_adu_full"],
                },
                "lidar": {
                    "active": lidar_active,
                    "req_id": lid_res["req_id"] if lidar_active else None,
                    "file": "lidar_points.npz" if lidar_active else None,
                    "frames_requested": n_frames if lidar_active else 0,
                    "frames_kept": len(frames) if frames else 0,
                    "frame_seqs": lid_res["frame_seqs"] if lidar_active else [],
                    "frame_ids": lid_res["frame_ids"] if lidar_active else [],
                    "per_frame_valid_counts": per_frame_counts,
                    "total_valid_points": int(len(pts)),
                    "t_frames_unix": [round(t, 4) for t in lidar_ts],
                    "power_pct": lid_st["power_pct"],
                    "laser_status": lid_st["laser_status"],
                    "rgb_saved": rgb_bgr is not None,
                    "target_probe": probe,
                },
                "motors": self.motors_cache.get("motors", {}),
                "dt_lf_minus_lidar0_ms": round((lf_ts - lidar_ts[0]) * 1000.0, 1) if lidar_ts else None,
            }
            meta_p = tmp_dir / "meta.json"
            meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            expected_files.append((meta_p, 1))

            # Verify staged files before atomic publish
            for fp, min_or_exact in expected_files:
                if not fp.exists():
                    raise IOError(f"Staged file missing: {fp.name}")
                sz = fp.stat().st_size
                if fp.suffix == ".tif" and sz != min_or_exact:
                    raise IOError(f"TIFF size mismatch on {fp.name}: {sz} != {min_or_exact}")
                if sz < min_or_exact:
                    raise IOError(f"Staged file truncated: {fp.name} ({sz} bytes)")

            # Atomic publish
            tmp_dir.rename(st_dir)
            tmp_dir = None

            with open(self.manifest_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({
                    "station": folder_name,
                    "note": note.strip(),
                    "exp_ms": actual_exp_ms,
                    "lf_frames_requested": n_lf,
                    "lf_frames": len(arrs),
                    "lf_sat_pct_full": full_stats["sat_pct_full"],
                    "lf_p99_adu_full": full_stats["p99_adu_full"],
                    "lidar_active": lidar_active,
                    "lidar_power_pct": lid_st["power_pct"],
                    "lidar_frames_requested": n_frames if lidar_active else 0,
                    "lidar_frames": len(frames) if frames else 0,
                    "target_probe": probe,
                    "motors": {k: v.get("pos") for k, v in self.motors_cache.get("motors", {}).items()},
                }, ensure_ascii=False) + "\n")

            with self.lock:
                self.next_idx = idx + 1
                self.saved_stations.append(folder_name)
                cnt = len(self.saved_stations)

            return {
                "ok": True,
                "station": folder_name,
                "saved_count": cnt,
                "lf_frames": len(arrs),
                "lidar_frames": len(frames) if frames else 0,
                "lidar_active": lidar_active,
                "lf_sat_pct": round(full_stats["sat_pct_full"], 3),
                "lf_p99_adu": full_stats["p99_adu_full"],
                "target_probe": probe,
            }
        except Exception as e:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return {"ok": False, "error": str(e)}
        finally:
            self.cap_lock.release()

    def undo_last(self) -> dict:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "Capture in progress"}
        try:
            with self.lock:
                if not self.saved_stations:
                    return {"ok": False, "error": "No saved stations"}
                last = self.saved_stations.pop()
                cnt = len(self.saved_stations)
            p = self.out_dir / last
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
            return {"ok": True, "removed": last, "saved_count": cnt}
        finally:
            self.cap_lock.release()

    def status(self) -> dict:
        with self.lock:
            saved_cnt = len(self.saved_stations)
            recent = list(self.saved_stations[-5:])
            lid_n = self.lidar_frames_per_shot
            lf_n = self.lf_frames_per_shot
            motors = self.motors_cache.get("motors", {})
        return {
            "out_dir": str(self.out_dir),
            "saved_count": saved_cnt,
            "recent_stations": recent,
            "lidar_frames_per_shot": lid_n,
            "lf_frames_per_shot": lf_n,
            "capturing": self.cap_lock.locked(),
            "camera": self.cam.status(),
            "lidar": self.lidar.status(),
            "motors": {k: v.get("pos") for k, v in motors.items()},
        }

    def shutdown(self) -> None:
        self.cam.shutdown()
        self.lidar.shutdown()


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>LF + LiDAR Sync Capture Viewer (v2)</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #0d1015; color: #e5e9f0;
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    overflow: hidden; display: flex; flex-direction: column;
  }
  .bar {
    min-height: 44px; background: #161a22; border-bottom: 1px solid #282f3c;
    display: flex; align-items: center; flex-wrap: wrap; gap: 6px;
    padding: 5px 10px; font-size: 12px; flex-shrink: 0;
  }
  .bar2 {
    min-height: 36px; background: #12161d; border-bottom: 1px solid #242a36;
    display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
    padding: 4px 10px; font-size: 12px; flex-shrink: 0;
    font-family: Consolas, "Microsoft YaHei", monospace;
  }
  .sep { width: 1px; height: 20px; background: #2d3544; margin: 0 2px; }
  .lbl { color: #9aa5b5; font-size: 12px; }
  button {
    cursor: pointer; border: 1px solid #394254; background: #232934; color: #e5e9f0;
    border-radius: 4px; padding: 4px 9px; font-size: 12px; font-weight: 600;
  }
  button:hover { background: #303847; }
  button.on { background: #0f766e; border-color: #14b8a6; color: #fff; }
  button.warn { background: #92400e; border-color: #d97706; color: #fef3c7; }
  button.cap { background: #2563eb; border-color: #3b82f6; color: #fff; padding: 5px 14px; font-size: 13px; }
  button.cap:hover { background: #1d4ed8; }
  button.cap:disabled { background: #475569; border-color: #64748b; cursor: wait; }
  button.stop { background: #7f1d1d; border-color: #991b1b; color: #fecaca; margin-left: auto; }
  input#note {
    background: #0d1015; border: 1px solid #394254; color: #e5e9f0;
    border-radius: 4px; padding: 4px 8px; width: 115px; font-size: 12px;
  }
  .pill { padding: 2px 7px; border-radius: 3px; background: #1e2430; color: #88c0d0; }
  .pill.ok { color: #86efac; background: #132a1e; }
  .pill.bad { color: #fca5a5; background: #331618; }
  #msg { color: #a3be8c; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 480px; }
  #msg.err { color: #fca5a5; font-weight: 600; }
  .main {
    flex: 1; display: grid; grid-template-columns: 1.12fr 0.88fr;
    gap: 6px; padding: 6px; min-height: 0; background: #090b0f;
  }
  .pane {
    background: #000; border: 1px solid #242b38; border-radius: 4px;
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .pane-hdr {
    height: 26px; background: #151922; border-bottom: 1px solid #242b38;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 8px; font-size: 11px; color: #b6c2d2; flex-shrink: 0;
  }
  .pane-body { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; background: #000; }
  .pane-body img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .right-col { display: grid; grid-template-rows: 1fr 1fr; gap: 6px; min-height: 0; }
</style>
</head>
<body>
<div class="bar">
  <span class="lbl">曝光:</span>
  <button id="e10" onclick="cfgCam({exp_ms:10})">10</button>
  <button id="e20" onclick="cfgCam({exp_ms:20})">20</button>
  <button id="e50" onclick="cfgCam({exp_ms:50})">50</button>
  <button id="e80" onclick="cfgCam({exp_ms:80})">80</button>
  <button id="e120" onclick="cfgCam({exp_ms:120})">120</button>
  <button id="e200" onclick="cfgCam({exp_ms:200})">200ms</button>
  <button id="bFlip" onclick="toggleFlip()">180°</button>
  <button id="bGain" onclick="cycleGain()">1x</button>
  <button id="bCross" onclick="toggleCross()">十字</button>
  <div class="sep"></div>
  <span class="lbl">雷达:</span>
  <button id="m_intensity" onclick="cfgLidar({mode:'intensity'})">强度</button>
  <button id="m_depth" onclick="cfgLidar({mode:'depth'})">深度</button>
  <button id="bDMax" onclick="toggleDMax()" title="深度伪彩上限">115m</button>
  <button id="m_apd" onclick="cfgLidar({mode:'apd'})">通道</button>
  <button id="bLFlip" onclick="toggleLFlip()">上下翻</button>
  <span class="lbl">功率:</span>
  <button id="p35" onclick="cfgLidar({power_pct:35})">35%</button>
  <button id="p45" onclick="cfgLidar({power_pct:45})">45%</button>
  <button id="p50" onclick="cfgLidar({power_pct:50})">50%</button>
  <button id="p60" onclick="cfgLidar({power_pct:60})">60%</button>
  <button id="bScan" onclick="toggleScan()">扫描中</button>
  <div class="sep"></div>
  <span class="lbl">LF帧:</span>
  <button id="lf1" onclick="cfgApp({lf_frames:1})">1</button>
  <button id="lf5" onclick="cfgApp({lf_frames:5})">5</button>
  <button id="lf10" onclick="cfgApp({lf_frames:10})">10</button>
  <span class="lbl">雷达帧:</span>
  <button id="f1" onclick="cfgApp({lidar_frames:1})">1f</button>
  <button id="f3" onclick="cfgApp({lidar_frames:3})">3f</button>
  <button id="f5" onclick="cfgApp({lidar_frames:5})">5f</button>
  <input id="note" type="text" placeholder="标签(如100m_C/dark)" title="可选点位标签">
  <button class="cap" id="bCap" onclick="doCap()">同步采集 (Space) [0]</button>
  <button onclick="doUndo()">撤销</button>
  <button class="stop" onclick="doStop()">释放设备</button>
</div>
<div class="bar2">
  <span class="pill" id="st_cam" title="实时栏为缩略采样值；准确全幅统计在采集落盘后显示">LF --</span>
  <span class="pill" id="st_motor">Zoom/Focus --</span>
  <span class="pill" id="st_lidar">LiDAR --</span>
  <span class="pill" id="st_tgt" title="仅用于现场取景瞄准，不替代离线几何验靶">Target --</span>
  <span id="msg"></span>
</div>
<div class="main">
  <div class="pane">
    <div class="pane-hdr">
      <span>MARS-6500 光场相机 (Mono12 / 9344×7000 实时无摩尔纹预览)</span>
      <span id="hdr_cam">--</span>
    </div>
    <div class="pane-body"><img src="/stream/lf.mjpg" alt="LF live"></div>
  </div>
  <div class="right-col">
    <div class="pane">
      <div class="pane-hdr">
        <span>Titan M1-R 实时点云 (绿虚线 = APD2 中央区 col 600–1000；绿框仅作取景参考)</span>
        <span id="hdr_lidar">--</span>
      </div>
      <div class="pane-body"><img src="/stream/lidar.mjpg" alt="LiDAR live"></div>
    </div>
    <div class="pane">
      <div class="pane-hdr">
        <span>Titan M1-R 内置 1080P 相机 (采前确认走廊无人遮挡)</span>
        <span id="hdr_out">--</span>
      </div>
      <div class="pane-body"><img src="/stream/lidar_rgb.mjpg" alt="LiDAR RGB"></div>
    </div>
  </div>
</div>
<script>
let busy = false;
let pollInFlight = false;
let state = null;
function blurActive() { if (document.activeElement && document.activeElement.tagName === 'BUTTON') document.activeElement.blur(); }
function setMsg(text, isErr) {
  const el = document.getElementById('msg');
  el.textContent = text;
  el.className = isErr ? 'err' : '';
}
async function postJson(url, obj) {
  try {
    const resp = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(obj || {})});
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      setMsg(`操作被拒绝(${resp.status}): ${data.error || '未知错误'}`, true);
    }
    return data;
  } catch (e) {
    setMsg(`通信异常: ${e.message || e}`, true);
    return {ok: false, error: String(e)};
  }
}
async function poll() {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    const resp = await fetch('/api/status');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const s = await resp.json();
    state = s;
    const c = s.camera, l = s.lidar;
    const satCls = c.preview_sat_pct > 0.5 ? 'bad' : 'ok';
    const elCam = document.getElementById('st_cam');
    elCam.className = 'pill ' + (c.connected ? satCls : 'bad');
    const expTag = c.exp_pending ? `${c.exp_ms}->${c.pending_exp_ms}ms(生效中)` : `${c.exp_ms}ms`;
    const cAge = (c.frame_age_s !== null && c.frame_age_s > 2.0) ? ` | 滞后${c.frame_age_s}s` : '';
    elCam.textContent = c.connected
      ? `LF ${c.fps}fps | ${expTag} | 预览max=${c.preview_max_adu} | 预览sat=${c.preview_sat_pct.toFixed(2)}%${cAge}`
      : `LF 断开${c.error ? ': ' + c.error : ''}`;
    document.getElementById('hdr_cam').textContent = `预览mean=${c.mean_adu} | BL=80 | Gain=0dB`;

    const mz = s.motors.zoom ?? '--', mf = s.motors.focus ?? '--';
    document.getElementById('st_motor').textContent = `Z=${mz} F=${mf}`;

    const tlas = l.laser_status && l.laser_status.laser_temp_c !== undefined ? `${l.laser_status.laser_temp_c}℃` : '--';
    const elL = document.getElementById('st_lidar');
    elL.className = 'pill ' + (l.connected && l.scanning ? 'ok' : 'bad');
    const lPend = l.cmd_pending ? '(执行中)' : '';
    const lAge = (l.scanning && l.frame_age_s !== null && l.frame_age_s > 2.0) ? ` | 滞后${l.frame_age_s}s` : '';
    elL.textContent = l.scanning
      ? `LiDAR ${l.fps}fps | ${l.power_pct}%${lPend} | T=${tlas}${lAge}`
      : (l.connected ? `LiDAR 待机${lPend} | ${l.power_pct}%` : `LiDAR 断开${l.error ? ': ' + l.error : ''}`);

    const tp = l.target_probe || {};
    const elT = document.getElementById('st_tgt');
    if (l.scanning && tp.found) {
      elT.className = 'pill ' + (tp.apd2_pct >= 85 ? 'ok' : '');
      elT.textContent = `取景靶: Z=${tp.z_m.toFixed(3)}m | ${tp.pts}pts | I=${tp.int_p50} | APD2=${tp.apd2_pct}% | col ${tp.col_range[0]}-${tp.col_range[1]}`;
    } else {
      elT.className = 'pill';
      elT.textContent = l.scanning ? '取景靶: 未检出高反目标' : '取景靶: 雷达未扫描';
    }
    document.getElementById('hdr_lidar').textContent = `模式:${l.mode} | T_board=${(l.laser_status||{}).board_temp_c ?? '--'}℃`;
    document.getElementById('hdr_out').textContent = `${s.out_dir} [${s.saved_count} 站]`;

    for (const ms of [10,20,50,80,120,200]) {
      const b = document.getElementById('e'+ms); if (b) b.className = (c.exp_ms === ms) ? 'on' : '';
    }
    document.getElementById('bFlip').className = c.flip180 ? 'on' : '';
    document.getElementById('bGain').textContent = `${c.gain_mult}x`;
    document.getElementById('bCross').className = c.crosshair ? 'on' : '';
    for (const m of ['intensity','depth','apd']) {
      const b = document.getElementById('m_'+m); if (b) b.className = (l.mode === m) ? 'on' : '';
    }
    document.getElementById('bLFlip').className = l.flip_v ? 'on' : '';
    document.getElementById('bDMax').textContent = `${Math.round(l.depth_max_m || 115)}m`;
    for (const p of [35,45,50,60]) {
      const b = document.getElementById('p'+p); if (b) b.className = (l.power_pct === p) ? 'on' : '';
    }
    const bs = document.getElementById('bScan');
    bs.textContent = l.scanning ? '扫描中' : '已待机(仅LF)';
    bs.className = l.scanning ? 'on' : 'warn';
    for (const nl of [1,5,10]) {
      const b = document.getElementById('lf'+nl); if (b) b.className = (s.lf_frames_per_shot === nl) ? 'on' : '';
    }
    for (const nf of [1,3,5]) {
      const b = document.getElementById('f'+nf); if (b) b.className = (s.lidar_frames_per_shot === nf) ? 'on' : '';
    }
    const bc = document.getElementById('bCap');
    bc.disabled = busy || s.capturing;
    const capLbl = l.scanning ? `同步采集 (Space) [${s.saved_count}]` : `仅采LF×${s.lf_frames_per_shot} (Space) [${s.saved_count}]`;
    bc.textContent = (busy || s.capturing) ? `采集中(LF${s.lf_frames_per_shot}/L${s.lidar_frames_per_shot})...` : capLbl;
  } catch (e) {
    document.getElementById('st_cam').className = 'pill bad';
    document.getElementById('st_lidar').className = 'pill bad';
    setMsg(`状态轮询失败: ${e.message || e}`, true);
  } finally {
    pollInFlight = false;
  }
}
async function cfgCam(obj) { blurActive(); await postJson('/api/camera', obj); poll(); }
async function cfgLidar(obj) { blurActive(); await postJson('/api/lidar', obj); poll(); }
async function cfgApp(obj) { blurActive(); await postJson('/api/app', obj); poll(); }
function toggleFlip() { if (state) cfgCam({flip180: !state.camera.flip180}); }
function toggleCross() { if (state) cfgCam({crosshair: !state.camera.crosshair}); }
function cycleGain() { if (!state) return; const g = state.camera.gain_mult; cfgCam({gain_mult: g===1?2:(g===2?4:1)}); }
function toggleLFlip() { if (state) cfgLidar({flip_v: !state.lidar.flip_v}); }
function toggleDMax() { if (state) cfgLidar({depth_max_m: (state.lidar.depth_max_m || 115) > 80 ? 50 : 115}); }
function toggleScan() { if (state) cfgLidar({scanning: !state.lidar.scanning}); }
async function doCap() {
  blurActive();
  if (busy) return;
  busy = true;
  document.getElementById('bCap').disabled = true;
  setMsg('正在采集光场原始帧 + 雷达新鲜帧并核验落盘...', false);
  try {
    const note = document.getElementById('note').value || '';
    const r = await postJson('/api/capture', {note});
    if (r.ok) {
      const tp = r.target_probe || {};
      const ztxt = tp.found ? ` | 取景Z=${tp.z_m.toFixed(3)}m (${tp.pts_per_frame}pts/f, APD2=${tp.apd2_pct}%)` : '';
      setMsg(`已存 ${r.station} | LF×${r.lf_frames} 全幅p99=${r.lf_p99_adu} sat=${r.lf_sat_pct}%${ztxt}`, false);
    } else {
      setMsg(`采集失败: ${r.error}`, true);
    }
  } finally {
    busy = false;
    poll();
  }
}
async function doUndo() {
  blurActive();
  const r = await postJson('/api/undo', {});
  if (r.ok) setMsg(`已撤销 ${r.removed}`, false);
  poll();
}
async function doStop() {
  blurActive();
  if (!confirm('关闭 Viewer 并释放相机与激光雷达？')) return;
  await postJson('/api/shutdown', {});
  setMsg('已停止扫描并释放所有设备', false);
}
document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  if (e.code === 'Space') { e.preventDefault(); doCap(); }
  else if (e.code === 'Backspace') { e.preventDefault(); doUndo(); }
});
setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""

app_inst: SyncCaptureApp | None = None
httpd_inst: ThreadingHTTPServer | None = None


def create_http_server(app: SyncCaptureApp, host: str = "0.0.0.0", port: int = 8765) -> ThreadingHTTPServer:
    def _post_capture(h, _payload: dict[str, Any]) -> None:
        send_json(h, app.capture_station(note=str(_payload.get("note", ""))))

    def _post_undo(h, _payload: dict[str, Any]) -> None:
        send_json(h, app.undo_last())

    def _post_camera(h, payload: dict[str, Any]) -> None:
        if app.cap_lock.locked():
            send_json(h, {"ok": False, "error": "Settings frozen while capture is in progress"}, code=409)
            return
        if "exp_ms" in payload:
            ms = int(payload["exp_ms"])
            if ms in (5, 10, 20, 50, 80, 120, 200, 500):
                with app.cam.lock:
                    app.cam.pending_exp_ms = ms
        if "flip180" in payload:
            app.cam.flip180 = bool(payload["flip180"])
        if "gain_mult" in payload:
            gm = int(payload["gain_mult"])
            if gm in (1, 2, 4):
                app.cam.gain_shift = {1: 4, 2: 3, 4: 2}[gm]
        if "crosshair" in payload:
            app.cam.show_crosshair = bool(payload["crosshair"])
        send_json(h, {"ok": True})

    def _post_lidar(h, payload: dict[str, Any]) -> None:
        if app.cap_lock.locked():
            send_json(h, {"ok": False, "error": "Settings frozen while capture is in progress"}, code=409)
            return
        if "mode" in payload and payload["mode"] in ("intensity", "depth", "apd"):
            app.lidar.display_mode = payload["mode"]
        if "depth_max_m" in payload:
            app.lidar.depth_max_m = float(max(20.0, min(200.0, float(payload["depth_max_m"]))))
        if "flip_v" in payload:
            app.lidar.flip_v = bool(payload["flip_v"])
        if "power_pct" in payload:
            app.lidar.set_power(int(payload["power_pct"]))
        if "scanning" in payload:
            app.lidar.set_scanning(bool(payload["scanning"]))
        send_json(h, {"ok": True})

    def _post_app(h, payload: dict[str, Any]) -> None:
        if app.cap_lock.locked():
            send_json(h, {"ok": False, "error": "Settings frozen while capture is in progress"}, code=409)
            return
        with app.lock:
            if "lidar_frames" in payload:
                nf = int(payload["lidar_frames"])
                if nf in (1, 3, 5, 10):
                    app.lidar_frames_per_shot = nf
            if "lf_frames" in payload:
                nl = int(payload["lf_frames"])
                if nl in (1, 3, 5, 10, 20):
                    app.lf_frames_per_shot = nl
        send_json(h, {"ok": True})

    get_routes = {
        "/": lambda h: send_html(h, HTML_PAGE),
        "/stream/lf.mjpg": lambda h: stream_mjpg(
            h, app.cam.cond, lambda: app.cam.frame_seq, lambda: app.cam.latest_jpg, app.cam.stop_event
        ),
        "/stream/lidar.mjpg": lambda h: stream_mjpg(
            h, app.lidar.map_cond, lambda: app.lidar.map_seq, lambda: app.lidar.latest_map_jpg, app.lidar.stop_event
        ),
        "/stream/lidar_rgb.mjpg": lambda h: stream_mjpg(
            h, app.lidar.rgb_cond, lambda: app.lidar.rgb_seq, lambda: app.lidar.latest_rgb_jpg, app.lidar.stop_event
        ),
        "/snap/lf.jpg": lambda h: send_jpg(h, app.cam.latest_jpg),
        "/snap/lidar.jpg": lambda h: send_jpg(h, app.lidar.latest_map_jpg),
        "/snap/lidar_rgb.jpg": lambda h: send_jpg(h, app.lidar.latest_rgb_jpg),
        "/api/status": lambda h: send_json(h, app.status()),
    }
    post_routes = {
        "/api/capture": _post_capture,
        "/api/undo": _post_undo,
        "/api/camera": _post_camera,
        "/api/lidar": _post_lidar,
        "/api/app": _post_app,
    }
    return create_viewer_server(
        host,
        port,
        get_routes,
        post_routes,
        on_shutdown=app.shutdown,
        register_shutdown=True,
        shutdown_delay_s=0.1,
    )


def main() -> None:
    global app_inst, httpd_inst
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out-dir", type=str, default=r"D:\20261127\lf_lidar_4f_100m")
    parser.add_argument("--exp-ms", type=int, default=50)
    parser.add_argument("--lidar-power", type=int, default=45)
    parser.add_argument("--lidar-frames", type=int, default=3)
    parser.add_argument("--lf-frames", type=int, default=1)
    parser.add_argument("--depth-max", type=float, default=115.0)
    parser.add_argument("--mock", action="store_true", help="Run offline with synthetic camera/LiDAR/rig")
    args = parser.parse_args()

    app_inst = SyncCaptureApp(
        out_dir=pathlib.Path(args.out_dir),
        exp_ms=args.exp_ms,
        lidar_power=args.lidar_power,
        lidar_frames=args.lidar_frames,
        lf_frames=args.lf_frames,
        depth_max_m=args.depth_max,
        mock=args.mock,
    )
    httpd_inst = create_http_server(app_inst, "0.0.0.0", args.port)
    print(f"LF+LiDAR Sync Viewer v2 running at http://127.0.0.1:{args.port} (out={args.out_dir})", flush=True)
    try:
        httpd_inst.serve_forever()
    finally:
        app_inst.shutdown()
        httpd_inst.server_close()


if __name__ == "__main__":
    main()
