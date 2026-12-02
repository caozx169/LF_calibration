"""Minimalist Real-Time Ranging Viewer for MARS-6500 9x9 (SN: CFR24070002) + Titan M1-R LiDAR + Board 1.

Designed for direct desktop operation (local or UU Remote) and clean OBS recording:
  - Light theme, large readable typography, zero secondary clutter or small explanatory copy.
  - Explicitly binds SN CFR24070002 (auto gige_force_ip -> 192.168.102.12 if link-local), Mono12,
    BL=80, Gain=0 dB, upright flip180=False, pitch-locked 9x9 live preview with center crosshair.
  - Synchronized burst capture (3 LF Mono12 TIFF + 3 Titan M1-R LiDAR frames) with strict LF/LiDAR
    independence: LF depth uses ONLY LF RAW + paired white/dark + frozen calib JSON.
  - Supports both calibration-collection mode (no calib JSON yet: measures disparities + pure APD2
    LiDAR Z and archives all raw data) and live ranging mode (loads frozen calib JSON, displays
    Z_lf / Z_ref / error in real time with live scatter plot).
  - Built-in paired white-field capture (5 frames at locked zoom/focus) so white + B1 can be shot
    in one session without switching tools.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import hashlib
import http.server
import io
import json
import math
import os
import pathlib
import shutil
import socketserver
import sys
import threading
import time
import traceback
import types
from typing import Any

import cv2
import numpy as np

if "numpy.compat" not in sys.modules:
    _m = types.ModuleType("numpy.compat")
    _m.long = int
    sys.modules["numpy.compat"] = _m

for _p in (
    r"C:\Program Files\Daheng Imaging\GalaxySDK\Development\Samples\Python",
    r"C:\Users\Thinkpad\lidar_tools",
    r"C:\Users\Thinkpad\zwo_eaf_sdk",
    str(pathlib.Path(__file__).resolve().parent),
):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

try:
    import gxipy as gx  # noqa: E402
except ImportError:
    gx = None

import b1_9x9_core as core  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402

CAM_SN = "CFR24070002"
CAM_IP = "192.168.102.12"
CAM_MASK = "255.255.255.0"
PREVIEW_W, PREVIEW_H = 828, 620  # Clean 4:3 display scaled from upright 9x9 (1038x777)

DEFAULT_OUT_DIR = pathlib.Path(r"D:\20261201\b1_9x9_4f_campaign")
DEFAULT_DARK_DIR = pathlib.Path(r"D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters")
DEFAULT_CENTERS_PATH = pathlib.Path(r"D:\20261201\_4f_bringup\mla_centers_9x9_20261201.npy")


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _encode_jpg(bgr: np.ndarray, quality: int = 86) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _find_best_dark_master(dark_dir: pathlib.Path, exp_ms: int) -> tuple[np.ndarray | float, str]:
    """Load exact-exposure 9x9 real master dark if available, else nearest exposure, else scalar 94.5."""
    if dark_dir and dark_dir.is_file() and dark_dir.suffix.lower() == ".npy":
        return np.load(dark_dir).astype(np.float32), str(dark_dir)
    if dark_dir and dark_dir.is_dir():
        exact = dark_dir / f"master_dark_{int(exp_ms):04d}ms.npy"
        if exact.is_file():
            return np.load(exact).astype(np.float32), str(exact)
        cands = sorted(dark_dir.glob("master_dark_*ms.npy"))
        if cands:
            def _ms(p: pathlib.Path) -> int:
                s = p.stem.replace("master_dark_", "").replace("ms", "")
                return int(s) if s.isdigit() else 999999
            best = min(cands, key=lambda p: abs(_ms(p) - int(exp_ms)))
            return np.load(best).astype(np.float32), str(best)
    return 94.5, "scalar_94.5_fallback"


# =============================================================================
# Camera Worker (SN CFR24070002, upright 9x9, auto GigE Force IP)
# =============================================================================
class Camera9x9Worker:
    def __init__(self, exp_ms: int = 30, sn: str = CAM_SN, auto_start: bool = True):
        self.sn = str(sn)
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.cap_req_lock = threading.Lock()
        self.stop_event = threading.Event()

        self.exp_ms = int(exp_ms)
        self.pending_exp_ms: int | None = None
        self._active_req: llv._CameraCaptureReq | None = None
        self._req_counter = 0

        self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting 9x9...")
        self.frame_seq = 0
        self.raw_frame_seq = 0
        self.last_frame_unix = 0.0
        self.fps = 0.0
        self.sensor_temp_c: float | None = None
        self.connected = False
        self.last_error = ""

        self.thread: threading.Thread | None = None
        if auto_start:
            self.thread = threading.Thread(target=self._loop, daemon=True, name="cam9x9")
            self.thread.start()

    def _ingest_raw_frame(self, arr: np.ndarray, applied_exp_ms: int) -> int:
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
                    min_iv = float(getattr(req, "min_interval_s", 0.0))
                    last_m = float(getattr(req, "last_accept_mono", -1e9))
                    if min_iv > 0.0 and len(req.frames) > 0 and (now_mono - last_m) < min_iv:
                        return raw_seq
                    req.last_accept_mono = now_mono
                    req.frames.append(arr.copy())
                    req.ts_list.append(ts)
                    req.seqs.append(raw_seq)
                    req.exp_ms_list.append(int(applied_exp_ms))
                    if len(req.frames) >= req.target_n:
                        self._active_req = None
                        req.done_event.set()
        return raw_seq

    def _open_camera_with_ip_recovery(self):
        if gx is None:
            raise RuntimeError("gxipy SDK not installed")
        dm = gx.DeviceManager()
        self._dm = dm  # Keep DeviceManager alive so __del__ does not call gx_close_lib()
        _, dev_list = dm.update_all_device_list(1500)
        info = next((d for d in dev_list if d.get("sn") == self.sn), None)
        if info is None:
            raise RuntimeError(f"Camera {self.sn} not found")
        if not str(info.get("ip", "")).startswith("192.168.102."):
            dm.gige_force_ip(info["mac"], CAM_IP, CAM_MASK, "0.0.0.0")
            time.sleep(0.8)
            dm.update_all_device_list(1500)
        cam = dm.open_device_by_sn(self.sn)
        cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
        cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO12)
        cam.BlackLevelAuto.set(gx.GxAutoEntry.OFF)
        cam.BlackLevel.set(80.0)
        cam.GainAuto.set(gx.GxAutoEntry.OFF)
        cam.Gain.set(0.0)
        cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
        if cam.ReverseX.is_writable():
            cam.ReverseX.set(False)
        if cam.ReverseY.is_writable():
            cam.ReverseY.set(False)
        cam.ExposureTime.set(float(self.exp_ms * 1000))
        try:
            ds = cam.data_stream[0]
            ds.set_acquisition_buffer_number(2)
            if hasattr(ds, "StreamBufferHandlingMode"):
                ds.StreamBufferHandlingMode.set(gx.GxStreamBufferHandlingModeEntry.NEWEST_ONLY)
        except Exception:
            pass
        return cam

    def _loop(self) -> None:
        cam = None
        try:
            cam = self._open_camera_with_ip_recovery()
            cam.stream_on()
            with self.lock:
                self.connected = True
                self.last_error = ""

            t_last = time.perf_counter()
            t_temp = 0.0
            ema_fps = 0.0
            while not self.stop_event.is_set():
                if self.pending_exp_ms is not None:
                    new_exp = int(self.pending_exp_ms)
                    cam.stream_off()
                    cam.ExposureTime.set(float(new_exp * 1000))
                    cam.stream_on()
                    # Flush 1 frame so stale exposure never leaks into bursts
                    cam.data_stream[0].get_image(timeout=2000)
                    with self.lock:
                        self.exp_ms = new_exp
                        if self.pending_exp_ms == new_exp:
                            self.pending_exp_ms = None

                with self.lock:
                    cur_exp = int(self.exp_ms)

                raw = cam.data_stream[0].get_image(timeout=2000)
                if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                    continue
                arr = raw.get_numpy_array()
                if arr is None:
                    continue

                self._ingest_raw_frame(arr, cur_exp)

                # Periodic temperature readback (~every 5 s)
                now_m = time.monotonic()
                if now_m - t_temp > 5.0:
                    t_temp = now_m
                    try:
                        cam.DeviceTemperatureSelector.set(0)
                        stemp = float(cam.DeviceTemperature.get())
                        with self.lock:
                            self.sensor_temp_c = round(stemp, 2)
                    except Exception:
                        pass

                # Fast pitch-locked 9x9 upright preview (zero moire, ~2 ms)
                sub = arr[4::9, 4::9]
                u8 = np.clip((sub.astype(np.int32) - 80) >> 4, 0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(cv2.resize(u8, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

                # Minimal center crosshair & gentle target alignment box (no text clutter)
                cx, cy = PREVIEW_W // 2, PREVIEW_H // 2
                cv2.line(bgr, (cx - 28, cy), (cx + 28, cy), (34, 197, 94), 1, cv2.LINE_AA)
                cv2.line(bgr, (cx, cy - 28), (cx, cy + 28), (34, 197, 94), 1, cv2.LINE_AA)
                cv2.rectangle(bgr, (cx - 64, cy - 64), (cx + 64, cy + 64), (34, 197, 94), 1)

                jpg = _encode_jpg(bgr, quality=78)
                now = time.perf_counter()
                inst_fps = 1.0 / max(now - t_last, 1e-4)
                t_last = now
                ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                with self.lock:
                    self.fps = round(ema_fps, 1)
                if jpg:
                    with self.cond:
                        self.latest_jpg = jpg
                        self.frame_seq += 1
                        self.cond.notify_all()
            cam.stream_off()
        except Exception as e:
            self.cancel_active_capture()
            with self.lock:
                self.connected = False
                self.fps = 0.0
                self.last_error = str(e)
            with self.cond:
                self.latest_jpg = llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, f"Camera error: {e}")
                self.frame_seq += 1
                self.cond.notify_all()
        finally:
            if cam is not None:
                try:
                    cam.close_device()
                except Exception:
                    pass
            self._dm = None

    def set_exposure_ms(self, exp_ms: int) -> None:
        exp_ms = max(5, min(500, int(exp_ms)))
        with self.lock:
            if exp_ms != self.exp_ms:
                self.pending_exp_ms = exp_ms

    def has_pending_cmd(self) -> bool:
        with self.lock:
            return self.pending_exp_ms is not None

    def cancel_active_capture(self) -> None:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None:
                req.cancelled = True
                self._active_req = None
                req.done_event.set()

    def capture_progress(self) -> tuple[int, int]:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None and not req.cancelled:
                return len(req.frames), int(req.target_n)
        return 0, 0

    def grab_raw_burst(
        self,
        n_frames: int = 3,
        timeout: float | None = None,
        min_interval_s: float = 0.0,
    ) -> dict:
        n_req = max(1, int(n_frames))
        est_span = n_req * max(0.35, float(min_interval_s))
        total_timeout = float(timeout) if timeout is not None else max(8.0, est_span + 8.0)
        deadline = time.monotonic() + total_timeout
        with self.cap_req_lock:
            if self._active_req is not None and not self._active_req.cancelled:
                return {"ok": False, "error": "Capture already active", "frames": []}
            self._req_counter += 1
            req = llv._CameraCaptureReq(req_id=self._req_counter, target_n=n_req, deadline_mono=deadline)
            req.min_interval_s = float(min_interval_s)
            req.last_accept_mono = -1e9
            self._active_req = req
        req.done_event.wait(timeout=total_timeout)
        with self.cap_req_lock:
            if self._active_req is req:
                req.cancelled = True
                self._active_req = None
            frames = list(req.frames)
            ts_list = list(req.ts_list)
            exp_list = list(req.exp_ms_list)
        if len(frames) != n_req:
            return {"ok": False, "error": f"Incomplete burst ({len(frames)}/{n_req})", "frames": frames}
        if len(set(exp_list)) > 1:
            return {"ok": False, "error": f"Exposure changed mid-burst: {exp_list}", "frames": frames}
        return {"ok": True, "frames": frames, "t_frames_unix": ts_list, "exp_ms": exp_list[0], "error": ""}

    def status(self) -> dict:
        with self.lock:
            age = round(max(0.0, time.time() - self.last_frame_unix), 2) if self.last_frame_unix > 0 else None
            return {
                "connected": self.connected,
                "fresh": bool(self.connected and age is not None and age < 3.0),
                "exp_ms": self.exp_ms,
                "exp_pending": self.pending_exp_ms is not None,
                "fps": self.fps,
                "sensor_temp_c": self.sensor_temp_c,
                "error": self.last_error,
            }

    def shutdown(self) -> None:
        self.stop_event.set()
        self.cancel_active_capture()
        with self.cond:
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=4.0)


# =============================================================================
# Main Synchronized 9x9 B1 Ranging Application
# =============================================================================
class B1RangingApp:
    def __init__(
        self,
        out_dir: pathlib.Path,
        exp_ms: int = 30,
        lf_frames: int = 3,
        lidar_frames: int = 3,
        lidar_power: int = 45,
        centers_path: pathlib.Path | None = None,
        dark_dir: pathlib.Path | None = None,
        white_path: pathlib.Path | None = None,
        calib_path: pathlib.Path | None = None,
        eval_mode: bool = False,
        use_lidar: bool = True,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lf_frames = int(lf_frames)
        self.lidar_frames = int(lidar_frames)
        self.eval_mode = bool(eval_mode)
        self.use_lidar = bool(use_lidar)

        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.busy = False
        self.last_error = ""

        # Auto-discover existing frozen calib, paired white, and refined centers inside out_dir
        auto_calib = self.out_dir / "calib_9x9_b1_frozen.json"
        auto_white = self.out_dir / "white_paired" / "white_net_f32.npy"
        auto_centers = self.out_dir / "white_paired" / "mla_centers_refined.npy"

        self.calib_path: pathlib.Path | None = (
            pathlib.Path(calib_path) if calib_path else (auto_calib if auto_calib.is_file() else None)
        )
        self.calib: dict[str, Any] | None = None
        self.calib_sha256: str = ""

        if centers_path and pathlib.Path(centers_path).is_file():
            self.centers_path = pathlib.Path(centers_path)
        elif auto_centers.is_file():
            self.centers_path = auto_centers
        else:
            self.centers_path = DEFAULT_CENTERS_PATH

        self.dark_dir = pathlib.Path(dark_dir) if dark_dir else DEFAULT_DARK_DIR
        self.white_path: pathlib.Path | None = (
            pathlib.Path(white_path) if white_path else (auto_white if auto_white.is_file() else None)
        )

        self.lat: core.Lattice9x9 | None = None
        self.dark_f32: np.ndarray | float = 94.5
        self.dark_src: str = ""
        self.white_net_f32: np.ndarray | None = None
        self.white_src: str = ""

        if self.calib_path and self.calib_path.is_file():
            self.load_calib_file(self.calib_path)
        else:
            self._load_optical_assets(exp_ms)

        self.motors_info = llv.read_motors_readonly()
        self.records: list[dict[str, Any]] = []
        self._load_existing_records()
        self._write_capture_note()

        self.cam = Camera9x9Worker(exp_ms=exp_ms, sn=CAM_SN, auto_start=True)
        self.lidar = (
            llv.LidarWorker(init_power=lidar_power, depth_max_m=125.0, auto_start=True)
            if self.use_lidar
            else None
        )

    def _load_optical_assets(self, exp_ms: int) -> None:
        if self.centers_path and self.centers_path.is_file():
            self.lat = core.Lattice9x9(np.load(self.centers_path), flip180=False)
        else:
            # Uniform nominal 9.0085 fallback lattice if no .npy yet
            ys = np.arange(10.5, 6985.0, 9.0085, dtype=np.float32)
            xs = np.arange(14.5, 9330.0, 9.0085, dtype=np.float32)
            gy, gx_a = np.meshgrid(ys, xs, indexing="ij")
            self.lat = core.Lattice9x9(np.stack([gy, gx_a], axis=-1), flip180=False)

        self.dark_f32, self.dark_src = _find_best_dark_master(self.dark_dir, exp_ms)
        if self.white_path and self.white_path.is_file():
            if self.white_path.suffix.lower() == ".npy":
                self.white_net_f32 = np.load(self.white_path).astype(np.float32)
            else:
                im = cv2.imread(str(self.white_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
                self.white_net_f32 = np.maximum(im - self.dark_f32, 1.0)
            self.white_src = str(self.white_path)

    def load_calib_file(self, path: pathlib.Path) -> dict[str, Any]:
        p = pathlib.Path(path)
        cfg = json.loads(p.read_text(encoding="utf-8"))
        sha = _sha256_file(p)
        if cfg.get("centers_path") and pathlib.Path(cfg["centers_path"]).is_file():
            self.centers_path = pathlib.Path(cfg["centers_path"])
        if cfg.get("dark_path") and pathlib.Path(cfg["dark_path"]).exists():
            self.dark_dir = pathlib.Path(cfg["dark_path"])
        if cfg.get("white_path") and pathlib.Path(cfg["white_path"]).is_file():
            self.white_path = pathlib.Path(cfg["white_path"])
        exp_ms = int(cfg.get("exp_ms", 30))
        self._load_optical_assets(exp_ms)
        with self.lock:
            self.calib_path = p
            self.calib = cfg
            self.calib_sha256 = sha
        return {"ok": True, "calib": cfg, "sha256": sha}

    def _load_existing_records(self) -> None:
        rp = self.out_dir / "records.json"
        if rp.is_file():
            try:
                self.records = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                self.records = []

    def _save_records_and_csv(self) -> None:
        _atomic_write_json(self.out_dir / "records.json", self.records)
        csv_path = self.out_dir / "measurements.csv"
        tmp = csv_path.with_suffix(".csv.tmp")
        fields = [
            "id", "time_local", "z_lf_m", "z_ref_m", "error_m", "ref_source",
            "status_tag", "D_2d_ecc", "D_esf_cent", "D_lsf_peak", "D_disk_cent",
            "cx_px", "cy_px", "r_in_px", "roi_sat_px", "lidar_rms_mm", "lidar_pts", "occluded",
        ]
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in self.records:
                d = r.get("disparities") or {}
                c = r.get("circle") or {}
                l = r.get("lidar") or {}
                w.writerow({
                    "id": r.get("id"),
                    "time_local": r.get("time_local"),
                    "z_lf_m": r.get("z_lf_m"),
                    "z_ref_m": r.get("z_ref_m"),
                    "error_m": r.get("error_m"),
                    "ref_source": r.get("ref_source"),
                    "status_tag": r.get("status_tag"),
                    "D_2d_ecc": d.get("D_2d_ecc"),
                    "D_esf_cent": d.get("D_esf_cent"),
                    "D_lsf_peak": d.get("D_lsf_peak"),
                    "D_disk_cent": d.get("D_disk_cent"),
                    "cx_px": c.get("cx"),
                    "cy_px": c.get("cy"),
                    "r_in_px": c.get("r_in"),
                    "roi_sat_px": r.get("roi_sat_px"),
                    "lidar_rms_mm": l.get("plane_rms_mm"),
                    "lidar_pts": l.get("n_pts_apd2"),
                    "occluded": r.get("occluded"),
                })
        tmp.replace(csv_path)

    def _write_capture_note(self) -> None:
        m = self.motors_info.get("motors") or {}
        lines = [
            f"Session: {self.out_dir.name}",
            f"Updated: {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"Camera: MARS-6500-18GTM-TF SN={CAM_SN} (9x9 MLA, chrome=true, Mono12, BlackLevel=80, Gain=0dB, flip180=False)",
            "Lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (EM diaphragm locked open F2.8, VR unpowered)",
            f"Motors_start: {json.dumps(m, ensure_ascii=False)}",
            f"Dark_ref: {self.dark_src}",
            f"White_ref: {self.white_src or 'pending'}",
            f"Centers_ref: {self.centers_path}",
            f"Frozen_calib: {self.calib_path} (sha256={self.calib_sha256[:16]})" if self.calib_path else "Frozen_calib: none (calibration-collection mode)",
        ]
        (self.out_dir / "capture_note.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _next_station_id(self) -> str:
        mx = 0
        for p in self.out_dir.iterdir():
            if p.is_dir() and p.name.startswith("pos_"):
                tok = p.name.split("_")[1]
                if tok.isdigit():
                    mx = max(mx, int(tok))
        for r in self.records:
            tok = str(r.get("id", "")).replace("pos_", "")
            if tok.isdigit():
                mx = max(mx, int(tok))
        return f"pos_{mx + 1:03d}"

    def _render_shot_overlay(self, ctr_view: np.ndarray, lf_res: dict[str, Any]) -> bytes:
        p1, p99 = np.percentile(ctr_view, [1.0, 99.5])
        u8 = np.clip((ctr_view - p1) / max(p99 - p1, 1e-4) * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        circ = lf_res.get("circle") or {}
        if lf_res.get("ok") and circ.get("cx") is not None:
            cx, cy, rin = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
            cv2.circle(bgr, (int(round(cx)), int(round(cy))), int(round(rin)), (34, 197, 94), 2, cv2.LINE_AA)
            cv2.circle(bgr, (int(round(cx)), int(round(cy))), 3, (34, 197, 94), -1, cv2.LINE_AA)
            # Zoomed inset crop around B1 in bottom-right corner if target is small (100 m!)
            if rin < 45.0:
                pad = max(36, int(round(rin * 2.2)))
                h, w = bgr.shape[:2]
                y0, y1 = max(0, int(round(cy)) - pad), min(h, int(round(cy)) + pad)
                x0, x1 = max(0, int(round(cx)) - pad), min(w, int(round(cx)) + pad)
                crop = bgr[y0:y1, x0:x1]
                if crop.size > 0:
                    isz = 220
                    zoomed = cv2.resize(crop, (isz, isz), interpolation=cv2.INTER_LINEAR)
                    cv2.rectangle(zoomed, (0, 0), (isz - 1, isz - 1), (34, 197, 94), 2)
                    bgr[h - isz - 12 : h - 12, w - isz - 12 : w - 12] = zoomed
        out = cv2.resize(bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        return _encode_jpg(out, quality=88)

    def capture_white_field(self, n_frames: int = 5) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        try:
            with self.lock:
                self.busy = True
                self.last_error = ""
            if self.cam.has_pending_cmd():
                return {"ok": False, "error": "曝光切换中"}

            burst = self.cam.grab_raw_burst(n_frames=n_frames, timeout=18.0)
            if not burst["ok"]:
                return {"ok": False, "error": burst["error"]}

            frames = burst["frames"]
            exp_ms = int(burst["exp_ms"])
            stack = np.stack(frames, axis=0)
            mean_f32 = stack.mean(axis=0, dtype=np.float32)
            sat_cnt = int(np.count_nonzero(stack >= 4095))
            p999 = float(np.percentile(mean_f32[::4, ::4], 99.9))

            dark_f32, dark_src = _find_best_dark_master(self.dark_dir, exp_ms)
            white_net = np.maximum(mean_f32 - dark_f32, 1.0).astype(np.float32)

            # Save paired white field atomically inside session directory
            wdir = self.out_dir / "white_paired"
            tmp = self.out_dir / "_tmp_white_paired"
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            for i, fr in enumerate(frames):
                llv.write_tiff_u16(tmp / f"white_{i:02d}.tiff", fr)
            np.save(tmp / "white_net_f32.npy", white_net)

            # Check / refine lattice phase strictly within +-1.8 px (bridge-safe!)
            shift_info = {"dy_px": 0.0, "dx_px": 0.0, "applied": False}
            if self.lat is not None:
                c_ref, shift_info = core.refine_centers_against_white(white_net, self.lat.centers_native)
                np.save(tmp / "mla_centers_refined.npy", c_ref)
                new_lat = core.Lattice9x9(c_ref, flip180=False)
            else:
                new_lat = self.lat

            w_meta = {
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "exp_ms": exp_ms,
                "n_frames": int(n_frames),
                "sat_4095_total": sat_cnt,
                "p999_adu": round(p999, 1),
                "dark_src": dark_src,
                "motors": llv.read_motors_readonly().get("motors"),
                "sensor_temp_c": self.cam.status().get("sensor_temp_c"),
                "lattice_shift": shift_info,
            }
            _atomic_write_json(tmp / "white_meta.json", w_meta)

            if wdir.exists():
                bak = self.out_dir / f"white_paired_prev_{int(time.time())}"
                wdir.rename(bak)
            tmp.rename(wdir)

            with self.lock:
                self.dark_f32 = dark_f32
                self.dark_src = dark_src
                self.white_net_f32 = white_net
                self.white_path = wdir / "white_net_f32.npy"
                self.white_src = str(self.white_path)
                if new_lat is not None:
                    self.lat = new_lat
                    self.centers_path = wdir / "mla_centers_refined.npy"
            self._write_capture_note()
            return {"ok": True, "white_meta": w_meta}
        except Exception as e:
            with self.lock:
                self.last_error = str(e)
            return {"ok": False, "error": str(e)}
        finally:
            with self.lock:
                self.busy = False
            self.cap_lock.release()

    def capture_and_measure(self, manual_ref_m: float | None = None, mode: str = "steady5") -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        tmp_dir: pathlib.Path | None = None
        try:
            with self.lock:
                self.busy = True
                self.last_error = ""
                lat = self.lat
                white_net = self.white_net_f32
                calib = dict(self.calib) if self.calib is not None else None
                calib_sha = self.calib_sha256

            if self.cam.has_pending_cmd():
                return {"ok": False, "error": "曝光切换中"}
            if lat is None:
                return {"ok": False, "error": "缺少9x9格点"}

            # Temporal anti-turbulence capture modes (at ~7 fps full-res)
            mode_k = str(mode or "steady5")
            if mode_k == "steady10":
                n_lf, min_iv, lf_to = 20, 0.48, 24.0
            elif mode_k == "fast":
                n_lf, min_iv, lf_to = self.lf_frames, 0.0, 16.0
            else:
                mode_k = "steady5"
                n_lf, min_iv, lf_to = 12, 0.40, 18.0

            # 1. Parallel synchronized LF + LiDAR capture
            lf_box: dict[str, Any] = {}
            def _grab_lf():
                lf_box["res"] = self.cam.grab_raw_burst(n_frames=n_lf, timeout=lf_to, min_interval_s=min_iv)

            t_lf = threading.Thread(target=_grab_lf, daemon=True)
            t_lf.start()

            lid_res = {"ok": False, "frames": [], "error": "disabled"}
            lidar_active = bool(self.lidar is not None and self.lidar.status().get("scanning"))
            if lidar_active:
                lid_res = self.lidar.collect_frames(n_frames=self.lidar_frames, timeout=12.0)
                if not lid_res["ok"]:
                    self.cam.cancel_active_capture()

            t_lf.join(timeout=lf_to + 4.0)
            lf_burst = lf_box.get("res") or {"ok": False, "error": "LF timeout", "frames": []}
            if not lf_burst["ok"]:
                return {"ok": False, "error": lf_burst["error"]}

            raw_frames = lf_burst["frames"]
            ts_frames = lf_burst.get("t_frames_unix") or []
            exp_ms = int(lf_burst["exp_ms"])

            # Match exact-exposure 9x9 real dark master
            dark_f32, dark_src = _find_best_dark_master(self.dark_dir, exp_ms)
            if white_net is None:
                # Allow collection even before white field, using uniform flat=1000 fallback (flagged in meta)
                white_use = np.full((7000, 9344), 1000.0, dtype=np.float32)
                white_real = False
            else:
                white_use = white_net
                white_real = True

            # 2. Strictly independent LF B1 detection & temporal anti-turbulence disparity measurement
            t0 = time.perf_counter()
            lf_res, ctr_view = core.measure_b1_lf_temporal(raw_frames, ts_frames, lat, dark_f32, white_use)
            dt_lf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # 3. Independent LiDAR pure-APD2 target plane extraction & occlusion check
            pts_dict: dict[str, np.ndarray] | None = None
            lidar_metrics: dict[str, Any] = {"ok": False, "reason": "lidar_off", "occluded": False}
            if lidar_active and lid_res["ok"] and lid_res["frames"]:
                chunks = []
                fidxs = []
                for fi, buf in enumerate(lid_res["frames"]):
                    arr_p = np.frombuffer(buf, dtype=llv.NEUV_DTYPE)
                    v = arr_p["z"] > 0
                    sub_p = arr_p[v]
                    chunks.append(sub_p)
                    fidxs.append(np.full(len(sub_p), fi, dtype=np.int16))
                if chunks:
                    all_p = np.concatenate(chunks)
                    all_fi = np.concatenate(fidxs)
                    pts_dict = {
                        "x_mm": all_p["x"].astype(np.int32),
                        "y_mm": all_p["y"].astype(np.int32),
                        "z_mm": all_p["z"].astype(np.int32),
                        "row": all_p["row"].astype(np.uint16),
                        "col": all_p["col"].astype(np.uint16),
                        "intensity": all_p["intensity"].astype(np.uint8),
                        "apd_id": all_p["apd_id"].astype(np.uint8),
                        "frame_idx": all_fi,
                        "frame_timestamps": np.array(lid_res["t_frames_unix"], dtype=np.float64),
                        "frame_seqs": np.array(lid_res["frame_seqs"], dtype=np.int64),
                        "frame_ids": np.array(lid_res["frame_ids"], dtype=np.int64),
                    }
                    lidar_metrics = core.extract_b1_lidar_apd2(pts_dict)

            # 4. Frozen LF depth prediction (strictly independent of LiDAR)
            z_lf_m: float | None = None
            d_corr: float | None = None
            if calib is not None and lf_res.get("ok"):
                z_lf_m, d_corr = core.predict_depth_m(
                    calib,
                    lf_res["disparities"],
                    float(lf_res["circle"]["cx"]),
                )
                if z_lf_m is not None:
                    z_lf_m = round(z_lf_m, 3)

            # Reference depth: manual override if typed, else auto pure-APD2 LiDAR
            if manual_ref_m is not None and math.isfinite(float(manual_ref_m)) and float(manual_ref_m) > 0:
                z_ref_m = round(float(manual_ref_m), 3)
                ref_source = "manual"
            elif lidar_metrics.get("ok"):
                z_ref_m = round(float(lidar_metrics["z_apd2_m"]), 3)
                ref_source = "lidar_apd2"
            else:
                z_ref_m = None
                ref_source = "none"

            error_m = round(z_lf_m - z_ref_m, 3) if (z_lf_m is not None and z_ref_m is not None) else None

            # Minimal status tag
            roi_sat = int(lf_res.get("roi_sat_px", 0))
            occluded = bool(lidar_metrics.get("occluded", False))
            if not lf_res.get("ok"):
                status_tag = "未检出"
            elif roi_sat > 0:
                status_tag = "过曝"
            elif occluded:
                status_tag = "遮挡"
            else:
                status_tag = "正常"

            # 5. Atomic disk write (RAW TIFFs + LiDAR NPZ + overlay JPG + meta.json)
            st_id = self._next_station_id()
            tmp_dir = self.out_dir / f"_tmp_{st_id}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            # Save up to 3 representative full RAW TIFFs (keeps disk <=390 MB/shot) + compact all-frame B1 ROI stack
            if len(raw_frames) <= 3:
                save_idxs = list(range(len(raw_frames)))
            else:
                save_idxs = [0, len(raw_frames) // 2, len(raw_frames) - 1]
            for oi, fi in enumerate(save_idxs):
                llv.write_tiff_u16(tmp_dir / f"lf_{oi:02d}.tiff", raw_frames[fi])
            if len(raw_frames) > 3 and lf_res.get("roi_raw_box"):
                ry0, ry1, rx0, rx1 = [int(v) for v in lf_res["roi_raw_box"]]
                roi_stack = np.stack([fr[ry0:ry1, rx0:rx1] for fr in raw_frames], axis=0)
                np.savez_compressed(
                    tmp_dir / "roi_stack.npz",
                    roi_u16=roi_stack,
                    roi_raw_box=np.array([ry0, ry1, rx0, rx1], dtype=np.int32),
                    t_frames_unix=np.array(ts_frames, dtype=np.float64),
                )
            if pts_dict is not None:
                np.savez_compressed(tmp_dir / "lidar_points.npz", **pts_dict)

            overlay_jpg = self._render_shot_overlay(ctr_view, lf_res)
            (tmp_dir / "shot_overlay.jpg").write_bytes(overlay_jpg)

            now_local = datetime.datetime.now().strftime("%H:%M:%S")
            rec = {
                "id": st_id,
                "time_local": now_local,
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "exp_ms": exp_ms,
                "capture_mode": mode_k,
                "n_lf_frames": len(raw_frames),
                "sensor_temp_c": self.cam.status().get("sensor_temp_c"),
                "dark_src": dark_src,
                "white_src": self.white_src if white_real else "uniform_fallback",
                "calib_sha256": calib_sha,
                "estimator": calib.get("estimator") if calib else None,
                "z_lf_m": z_lf_m,
                "z_ref_m": z_ref_m,
                "error_m": error_m,
                "ref_source": ref_source,
                "status_tag": status_tag,
                "roi_sat_px": roi_sat,
                "occluded": occluded,
                "d_corr": round(d_corr, 6) if d_corr is not None else None,
                "lf_ok": bool(lf_res.get("ok")),
                "lf_reason": lf_res.get("reason", ""),
                "circle": lf_res.get("circle", {}),
                "disparities": lf_res.get("disparities", {}),
                "temporal": lf_res.get("temporal"),
                "lidar": lidar_metrics,
                "dt_lf_ms": dt_lf_ms,
            }
            _atomic_write_json(tmp_dir / "meta.json", rec)
            final_dir = self.out_dir / st_id
            tmp_dir.rename(final_dir)
            tmp_dir = None

            with self.lock:
                self.records.append(rec)
                self._save_records_and_csv()
            return {"ok": True, "record": rec}
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.last_error = str(e)
            return {"ok": False, "error": str(e)}
        finally:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            with self.lock:
                self.busy = False
            self.cap_lock.release()

    def undo_last(self) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        try:
            with self.lock:
                if not self.records:
                    return {"ok": False, "error": "无记录"}
                last = self.records.pop()
                self._save_records_and_csv()
            st_dir = self.out_dir / str(last["id"])
            if st_dir.is_dir():
                trash = self.out_dir / "_undone"
                trash.mkdir(exist_ok=True)
                st_dir.rename(trash / f"{last['id']}_{int(time.time())}")
            return {"ok": True, "removed": last["id"]}
        finally:
            self.cap_lock.release()

    def run_turb_bench(self, n_frames: int = 40, min_interval_s: float = 0.45) -> dict[str, Any]:
        """Non-destructive live turbulence Allan-deviation benchmark (does not alter records.json)."""
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        try:
            with self.lock:
                self.busy = True
                lat = self.lat
                white_net = self.white_net_f32
                calib = dict(self.calib) if self.calib is not None else None
            if lat is None or white_net is None:
                return {"ok": False, "error": "missing lattice or white"}
            n_req = max(6, min(80, int(n_frames)))
            lf_to = max(15.0, n_req * max(0.35, float(min_interval_s)) + 12.0)
            lid_res = {"ok": False, "frames": []}
            lidar_active = bool(self.lidar is not None and self.lidar.status().get("scanning"))
            if lidar_active:
                lid_res = self.lidar.collect_frames(n_frames=3, timeout=10.0)
            burst = self.cam.grab_raw_burst(n_frames=n_req, timeout=lf_to, min_interval_s=float(min_interval_s))
            if not burst["ok"]:
                return {"ok": False, "error": burst["error"]}
            dark_f32, _ = _find_best_dark_master(self.dark_dir, int(burst["exp_ms"]))
            lf_res, _ = core.measure_b1_lf_temporal(burst["frames"], burst.get("t_frames_unix"), lat, dark_f32, white_net)
            z_ref = None
            if lidar_active and lid_res.get("ok") and lid_res.get("frames"):
                chunks, fidxs = [], []
                for fi, buf in enumerate(lid_res["frames"]):
                    arr_p = np.frombuffer(buf, dtype=llv.NEUV_DTYPE)
                    sub_p = arr_p[arr_p["z"] > 0]
                    chunks.append(sub_p)
                    fidxs.append(np.full(len(sub_p), fi, dtype=np.int16))
                if chunks:
                    all_p = np.concatenate(chunks)
                    lres = core.extract_b1_lidar_apd2({
                        "x_mm": all_p["x"].astype(np.int32),
                        "y_mm": all_p["y"].astype(np.int32),
                        "z_mm": all_p["z"].astype(np.int32),
                        "apd_id": all_p["apd_id"].astype(np.uint8),
                        "frame_idx": np.concatenate(fidxs),
                    })
                    if lres.get("ok"):
                        z_ref = lres["z_apd2_m"]
            z_lf = None
            z_trace = []
            if calib is not None and lf_res.get("ok"):
                cx = float(lf_res["circle"]["cx"])
                z_lf, _ = core.predict_depth_m(calib, lf_res["disparities"], cx)
                for dv in (lf_res.get("temporal") or {}).get("D_ecc_trace", []):
                    if dv is None:
                        z_trace.append(None)
                    else:
                        zv, _ = core.predict_depth_m(calib, {calib.get("estimator", "D_2d_ecc"): dv}, cx)
                        z_trace.append(round(zv, 3) if zv is not None else None)
            return {
                "ok": True,
                "z_ref_m": z_ref,
                "z_lf_m": round(z_lf, 3) if z_lf is not None else None,
                "circle": lf_res.get("circle"),
                "temporal": lf_res.get("temporal"),
                "z_trace_m": z_trace,
            }
        finally:
            with self.lock:
                self.busy = False
            self.cap_lock.release()

    def status(self) -> dict[str, Any]:
        cam_st = self.cam.status()
        lid_st = self.lidar.status() if self.lidar is not None else {"connected": False, "scanning": False}
        prog_cur, prog_tot = self.cam.capture_progress()
        with self.lock:
            recs = list(self.records)
            busy = self.busy
            err = self.last_error
            has_calib = self.calib is not None
            has_white = self.white_net_f32 is not None
        return {
            "busy": busy,
            "cap_cur": prog_cur,
            "cap_tot": prog_tot,
            "error": err or cam_st.get("error", ""),
            "cam": cam_st,
            "lidar": {
                "connected": bool(lid_st.get("connected")),
                "scanning": bool(lid_st.get("scanning")),
            },
            "has_calib": has_calib,
            "has_white": has_white,
            "eval_mode": self.eval_mode,
            "records": recs,
        }

    def shutdown(self) -> None:
        self.cam.shutdown()
        if self.lidar is not None:
            self.lidar.shutdown()


# =============================================================================
# Minimalist Desktop HTML UI (zero small text, zero clutter)
# =============================================================================
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>9×9 圆靶测距</title>
<style>
:root{font-family:"Segoe UI","Microsoft YaHei",sans-serif;background:#f5f7fa;color:#111827}
*{box-sizing:border-box}
body{margin:0;padding:18px 24px}
main{max-width:1480px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px}
.head-l{display:flex;align-items:center;gap:14px}
h1{margin:0;font-size:26px;font-weight:700;letter-spacing:.3px}
.pill{padding:6px 16px;border-radius:999px;font-size:16px;font-weight:700;background:#e5e7eb;color:#374151}
.pill.ok{background:#dcfce7;color:#15803d}
.pill.busy{background:#dbeafe;color:#1d4ed8}
.pill.bad{background:#fee2e2;color:#b91c1c}
.pill.warn{background:#fef3c7;color:#b45309}
.head-r{display:flex;align-items:center;gap:10px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:hidden}
.frame{position:relative;aspect-ratio:4/3;background:#eef2f7;display:flex;align-items:center;justify-content:center}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.frame img:not([src]){display:none}
.bar{display:flex;align-items:center;gap:12px;margin:14px 0}
button,.btn{font:inherit;font-size:18px;font-weight:600;border-radius:10px;border:1px solid #cbd5e1;background:#fff;color:#1f2937;padding:12px 22px;cursor:pointer;text-decoration:none}
button:hover,.btn:hover{background:#eff6ff}
button:disabled{opacity:.42;cursor:not-allowed}
.primary{background:#2563eb;border-color:#2563eb;color:#fff;font-size:22px;padding:14px 42px}
.primary:hover{background:#1d4ed8}
.danger{color:#b91c1c;border-color:#fecaca}
select,input{font:inherit;font-size:18px;border:1px solid #cbd5e1;border-radius:10px;padding:11px 14px;background:#fff;color:#111827;outline:none}
input{width:170px}
input:focus,select:focus{border-color:#2563eb}
.metrics{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px}
.metric{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:18px 24px}
.mlabel{font-size:18px;font-weight:600;color:#4b5563;margin-bottom:6px}
.mval{font-size:56px;font-weight:700;line-height:1.1;letter-spacing:-.5px}
.munit{font-size:22px;font-weight:600;color:#6b7280;margin-left:6px}
.good{color:#15803d}.bad{color:#dc2626}
.bottom{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-top:16px}
.plotbox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:12px 16px;height:260px}
.plotbox svg{width:100%;height:100%}
.tablebox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:auto;max-height:260px}
table{width:100%;border-collapse:collapse;font-size:18px}
th{position:sticky;top:0;background:#eef2f7;color:#374151;font-weight:700;text-align:left;padding:10px 14px;border-bottom:1px solid #d7e0ea}
td{padding:10px 14px;border-bottom:1px solid #eef2f7}
tbody tr{cursor:pointer}
tbody tr:hover,tbody tr.sel{background:#eff6ff}
.hidden{display:none!important}
</style>
</head>
<body>
<main>
<header>
  <div class="head-l">
    <h1>9×9 圆靶测距</h1>
    <span id="pill" class="pill">连接中</span>
  </div>
  <div class="head-r">
    <select id="expSel" class="setup-only">
      <option value="20">20 ms</option>
      <option value="30">30 ms</option>
      <option value="40">40 ms</option>
      <option value="50">50 ms</option>
      <option value="80">80 ms</option>
    </select>
    <button id="btnWhite" class="setup-only">拍白场</button>
    <a class="btn" href="/measurements.csv" download>CSV</a>
    <button id="btnQuit" class="danger">退出</button>
  </div>
</header>

<section class="views">
  <div class="card"><div class="frame"><img id="live" src="/stream/live.mjpg" alt=""></div></div>
  <div class="card"><div class="frame"><img id="shot" alt=""></div></div>
</section>

<section class="bar">
  <button id="btnShot" class="primary" disabled>拍照测距</button>
  <select id="modeSel">
    <option value="steady5" selected>5s 稳态</option>
    <option value="steady10">10s 稳态</option>
    <option value="fast">0.5s 快拍</option>
  </select>
  <input id="manualRef" type="number" step="0.01" min="1" max="500" placeholder="自动雷达">
  <button id="btnUndo">撤销</button>
</section>

<section class="metrics">
  <div class="metric"><div class="mlabel">光场</div><span id="vLf" class="mval">—</span><span class="munit">m</span></div>
  <div class="metric"><div class="mlabel">真值</div><span id="vRef" class="mval">—</span><span class="munit">m</span></div>
  <div class="metric"><div class="mlabel">误差</div><span id="vErr" class="mval">—</span><span class="munit">m</span></div>
</section>

<section class="bottom">
  <div class="plotbox"><svg id="plot" viewBox="0 0 600 220"></svg></div>
  <div class="tablebox">
    <table>
      <thead><tr><th>#</th><th>光场</th><th>真值</th><th>误差</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
let st=null, selId=null, lastShown='', ended=false, busyCli=false, pollLock=false;
const fmt=v=>Number.isFinite(v)?v.toFixed(2):'—';
const sfmt=v=>Number.isFinite(v)?((v>=0?'+':'')+v.toFixed(2)):'—';

async function post(url, body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  return await r.json();
}

function drawPlot(recs){
  const svg=$('plot');
  const pts=recs.filter(r=>Number.isFinite(r.z_ref_m)&&Number.isFinite(r.error_m));
  const W=600,H=220,L=54,R=20,T=18,B=34;
  const pw=W-L-R, ph=H-T-B;
  let xmin=85, xmax=110;
  if(pts.length){
    const xs=pts.map(p=>p.z_ref_m);
    xmin=Math.min(...xs)-2; xmax=Math.max(...xs)+2;
    if(xmax-xmin<6){const m=0.5*(xmin+xmax);xmin=m-3;xmax=m+3;}
  }
  const ymax=Math.max(1.5, ...pts.map(p=>Math.abs(p.error_m)*1.25));
  const sx=x=>L+(x-xmin)/(xmax-xmin)*pw;
  const sy=y=>T+(ymax-y)/(2*ymax)*ph;
  const yP=sy(1.0), yM=sy(-1.0), y0=sy(0);
  let out=`<rect x="${L}" y="${yP}" width="${pw}" height="${yM-yP}" fill="#dcfce7" opacity="0.65"/>`;
  out+=`<line x1="${L}" y1="${y0}" x2="${W-R}" y2="${y0}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>`;
  out+=`<line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  out+=`<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  for(const yv of [-1,0,1]){
    const py=sy(yv);
    out+=`<text x="${L-8}" y="${py+5}" text-anchor="end" font-size="14" font-weight="600" fill="#4b5563">${yv>0?'+1':yv}</text>`;
  }
  out+=`<text x="${L}" y="${H-10}" font-size="14" font-weight="600" fill="#4b5563">${xmin.toFixed(0)} m</text>`;
  out+=`<text x="${W-R}" y="${H-10}" text-anchor="end" font-size="14" font-weight="600" fill="#4b5563">${xmax.toFixed(0)} m</text>`;
  for(const p of pts){
    const cx=sx(p.z_ref_m), cy=sy(p.error_m);
    const col=Math.abs(p.error_m)<=1.0?'#15803d':'#dc2626';
    const rad=p.id===selId?8:6;
    out+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}" fill="${col}" stroke="#fff" stroke-width="2"/>`;
  }
  svg.innerHTML=out;
}

function render(){
  if(!st)return;
  for(const el of document.querySelectorAll('.setup-only')){
    el.classList.toggle('hidden', !!st.eval_mode);
  }
  const busy=st.busy||busyCli;
  const recs=st.records||[];
  if(!selId && recs.length) selId=recs[recs.length-1].id;
  const cur=recs.find(r=>r.id===selId) || (recs.length?recs[recs.length-1]:null);

  // Pill state (single word)
  const pill=$('pill');
  let ptxt='就绪', pcls='pill ok';
  if(ended){ptxt='已退出';pcls='pill';}
  else if(busy){ptxt=(st.cap_tot>3?`采集中 ${st.cap_cur}/${st.cap_tot}`:'采集中');pcls='pill busy';}
  else if(!st.cam.fresh){ptxt='连接中';pcls='pill warn';}
  else if(cur && cur.status_tag==='过曝'){ptxt='过曝';pcls='pill bad';}
  else if(cur && cur.status_tag==='遮挡'){ptxt='遮挡';pcls='pill bad';}
  else if(cur && cur.status_tag==='未检出'){ptxt='未检出';pcls='pill warn';}
  pill.textContent=ptxt; pill.className=pcls;

  $('btnShot').disabled=ended||busy||!st.cam.fresh;
  $('modeSel').disabled=ended||busy;
  $('btnWhite').disabled=ended||busy||!st.cam.fresh;
  $('btnWhite').textContent=st.has_white?'白场 ✓':'拍白场';
  $('btnWhite').style.borderColor=st.has_white?'#16a34a':'#cbd5e1';
  $('btnWhite').style.color=st.has_white?'#15803d':'#1f2937';
  $('btnUndo').disabled=ended||busy||recs.length===0;
  $('expSel').disabled=ended||busy||!st.cam.fresh;
  if(!st.cam.exp_pending && document.activeElement!==$('expSel')){
    const v=String(st.cam.exp_ms);
    if([...$('expSel').options].some(o=>o.value===v)) $('expSel').value=v;
  }

  $('vLf').textContent=cur?fmt(cur.z_lf_m):'—';
  $('vRef').textContent=cur?fmt(cur.z_ref_m):'—';
  const errEl=$('vErr');
  if(cur && Number.isFinite(cur.error_m)){
    errEl.textContent=sfmt(cur.error_m);
    errEl.className='mval '+(Math.abs(cur.error_m)<=1.0?'good':'bad');
  }else{
    errEl.textContent='—'; errEl.className='mval';
  }
  if(cur && cur.id!==lastShown){
    $('shot').src=`/shot/${cur.id}.jpg?t=${Date.now()}`;
    lastShown=cur.id;
  }

  const tb=$('tbody');
  tb.innerHTML='';
  for(let i=recs.length-1;i>=0;i--){
    const r=recs[i];
    const tr=document.createElement('tr');
    if(r.id===selId) tr.className='sel';
    const ec=Number.isFinite(r.error_m)?(Math.abs(r.error_m)<=1.0?'good':'bad'):'';
    tr.innerHTML=`<td>${r.id.replace('pos_','')}</td><td>${fmt(r.z_lf_m)}</td><td>${fmt(r.z_ref_m)}</td><td class="${ec}">${sfmt(r.error_m)}</td>`;
    tr.onclick=()=>{selId=r.id;render();};
    tb.appendChild(tr);
  }
  drawPlot(recs);
}

async function poll(){
  if(pollLock||ended)return;
  pollLock=true;
  try{
    const r=await fetch('/api/status');
    if(r.ok){st=await r.json();render();}
  }catch(_){}finally{pollLock=false;}
}

$('btnShot').onclick=async()=>{
  if($('btnShot').disabled)return;
  busyCli=true; render();
  try{
    const mv=$('manualRef').value.trim();
    const payload={mode:$('modeSel').value};
    if(mv) payload.manual_ref_m=Number(mv);
    const res=await post('/api/capture',payload);
    if(res.ok && res.record){selId=res.record.id; lastShown=''; $('manualRef').value='';}
  }finally{busyCli=false; await poll();}
};
$('btnWhite').onclick=async()=>{
  if($('btnWhite').disabled)return;
  busyCli=true; render();
  try{await post('/api/capture_white',{});}
  finally{busyCli=false; await poll();}
};
$('btnUndo').onclick=async()=>{
  if($('btnUndo').disabled)return;
  busyCli=true; render();
  try{await post('/api/undo',{}); selId=null; lastShown='';}
  finally{busyCli=false; await poll();}
};
$('expSel').onchange=async()=>{
  await post('/api/exposure',{exp_ms:Number($('expSel').value)});
  await poll();
};
$('btnQuit').onclick=async()=>{
  ended=true; render();
  try{await post('/api/shutdown',{});}catch(_){}
};
window.addEventListener('keydown',e=>{
  if(e.code==='Space' && document.activeElement!==$('manualRef')){
    e.preventDefault(); $('btnShot').click();
  }
});
poll();
setInterval(poll, 700);
</script>
</body>
</html>
"""


# =============================================================================
# Threaded HTTP Server
# =============================================================================
class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: B1RangingApp, server_ref: list):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, code: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                b = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            if path == "/api/status":
                self._send_json(app.status())
                return
            if path == "/measurements.csv":
                p = app.out_dir / "measurements.csv"
                b = p.read_bytes() if p.is_file() else b"id,time_local,z_lf_m,z_ref_m,error_m\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            if path == "/snap/live.jpg":
                with app.cam.cond:
                    jpg = app.cam.latest_jpg
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return
            if path == "/stream/live.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last_seq = -1
                try:
                    while not app.cam.stop_event.is_set():
                        with app.cam.cond:
                            app.cam.cond.wait_for(lambda: app.cam.frame_seq != last_seq or app.cam.stop_event.is_set(), timeout=1.5)
                            if app.cam.stop_event.is_set():
                                break
                            jpg = app.cam.latest_jpg
                            last_seq = app.cam.frame_seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return
            if path.startswith("/shot/") and path.endswith(".jpg"):
                st_id = path[len("/shot/") : -len(".jpg")]
                if "/" in st_id or "\\" in st_id or ".." in st_id:
                    self.send_error(400)
                    return
                jp = app.out_dir / st_id / "shot_overlay.jpg"
                if not jp.is_file():
                    self.send_error(404)
                    return
                b = jp.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception:
                self._send_json({"ok": False, "error": "invalid json"}, 400)
                return

            if path == "/api/capture":
                mref = body.get("manual_ref_m")
                mode = str(body.get("mode", "steady5"))
                res = app.capture_and_measure(manual_ref_m=float(mref) if mref is not None else None, mode=mode)
                self._send_json(res, 200 if res.get("ok") else 409)
                return
            if path == "/api/turb_bench":
                nf = int(body.get("n_frames", 40))
                iv = float(body.get("min_interval_s", 0.45))
                res = app.run_turb_bench(n_frames=nf, min_interval_s=iv)
                self._send_json(res, 200 if res.get("ok") else 409)
                return
            if path == "/api/capture_white":
                n_f = int(body.get("n_frames", 5))
                res = app.capture_white_field(n_frames=n_f)
                self._send_json(res, 200 if res.get("ok") else 409)
                return
            if path == "/api/undo":
                res = app.undo_last()
                self._send_json(res, 200 if res.get("ok") else 409)
                return
            if path == "/api/exposure":
                if app.busy:
                    self._send_json({"ok": False, "error": "busy"}, 409)
                    return
                app.cam.set_exposure_ms(int(body.get("exp_ms", 30)))
                self._send_json({"ok": True})
                return
            if path == "/api/reload_calib":
                cp = body.get("calib_path")
                if not cp or not pathlib.Path(cp).is_file():
                    self._send_json({"ok": False, "error": "calib file not found"}, 400)
                    return
                res = app.load_calib_file(pathlib.Path(cp))
                self._send_json(res)
                return
            if path == "/api/shutdown":
                self._send_json({"ok": True})
                def _stop():
                    time.sleep(0.25)
                    app.shutdown()
                    if server_ref:
                        server_ref[0].shutdown()
                threading.Thread(target=_stop, daemon=True).start()
                return
            self.send_error(404)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimalist 9x9 Board 1 Real-Time Ranging Viewer")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--exp-ms", type=int, default=50)
    ap.add_argument("--lf-frames", type=int, default=3)
    ap.add_argument("--lidar-frames", type=int, default=3)
    ap.add_argument("--lidar-power", type=int, default=45)
    ap.add_argument("--centers", type=str, default="")
    ap.add_argument("--dark-dir", type=str, default=str(DEFAULT_DARK_DIR))
    ap.add_argument("--white", type=str, default="")
    ap.add_argument("--calib", type=str, default="")
    ap.add_argument("--eval-mode", action="store_true", help="Hide setup controls (exposure & white-field) for clean recording")
    ap.add_argument("--no-lidar", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR

    app = B1RangingApp(
        out_dir=out_dir,
        exp_ms=args.exp_ms,
        lf_frames=args.lf_frames,
        lidar_frames=args.lidar_frames,
        lidar_power=args.lidar_power,
        centers_path=pathlib.Path(args.centers) if args.centers else None,
        dark_dir=pathlib.Path(args.dark_dir) if args.dark_dir else None,
        white_path=pathlib.Path(args.white) if args.white else None,
        calib_path=pathlib.Path(args.calib) if args.calib else None,
        eval_mode=args.eval_mode,
        use_lidar=not args.no_lidar,
    )

    server_ref: list = []
    srv = ThreadingHTTPServer(("127.0.0.1", int(args.port)), make_handler(app, server_ref))
    server_ref.append(srv)
    print(f"B1_9X9_VIEWER_READY http://127.0.0.1:{args.port} out_dir={out_dir}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
