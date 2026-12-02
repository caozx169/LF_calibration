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
import datetime
import json
import math
import os
import pathlib
import sys
import threading
import time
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
    CameraBackend,
    CameraStreamWorker,
    MockCameraBackend,
    read_camera_temps,
    set_camera_tec,
)
from lf_common.io import (  # noqa: E402
    compute_exact_u16_stats as _compute_exact_u16_stats,
    write_json_atomic as _write_json_atomic,
    write_tiff_u16_atomic as _write_tiff_u16_atomic,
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
)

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
    nbytes, sha_hex = _write_tiff_u16_atomic(path, arr, compute_sha256=True)
    return nbytes, str(sha_hex or "")


def write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    _write_json_atomic(path, obj, allow_nan=False, indent=2)


def compute_exact_u16_stats(arr: np.ndarray) -> dict:
    """Exact full-frame Mono12 statistics via histogram (~15 ms on 65MP)."""
    return _compute_exact_u16_stats(arr, sat_threshold=4090, include_full_aliases=False)


def make_placeholder_jpg(w: int, h: int, lines: list[str] | str) -> bytes:
    return _make_placeholder_jpg(w, h, lines)


def read_motors_readonly(*, mock: bool = False) -> dict:
    return _read_motors_readonly(mock=mock)


class CameraWorker(CameraStreamWorker):
    def __init__(
        self,
        exp_ms: float = 20.0,
        black_level: float = 80.0,
        mock: bool = False,
        *,
        backend_factory: Callable[[], CameraBackend] | None = None,
        auto_start: bool = True,
    ):
        self.flip180 = True
        self.connected_at_utc = ""
        self.live_min_adu = 0
        self.live_mean_adu = 0.0
        self.live_p99_adu = 0
        self.live_max_adu = 0
        self.live_sat_pct = 0.0
        self._was_connected = False

        if backend_factory is None and mock:
            def _mock_factory() -> CameraBackend:
                return MockCameraBackend(
                    devices=[{"index": 1, "sn": "MOCK-MARS6500", "model_name": "MARS-6500-18GTM-TF (MOCK)"}],
                    pixel_format="Mono12",
                    shape=(540, 720),
                    frame_delay_s=0.15,
                )
            backend_factory = _mock_factory

        placeholders = {
            "full": make_placeholder_jpg(
                PREVIEW_W, PREVIEW_H, ["Waiting for MARS-6500...", "Power on camera; viewer auto-connects."]
            ),
            "crop": make_placeholder_jpg(CROP_DISP_SIZE, CROP_DISP_SIZE, ["Center 1:1 Crop", "Waiting..."]),
        }
        super().__init__(
            backend_factory=backend_factory,
            mock=mock,
            model_contains="MARS",
            allow_index_fallback=True,
            exp_ms=float(exp_ms),
            black_level=float(black_level),
            gain_db=0.0,
            reverse_xy=False,
            newest_only=True,
            buffer_count=2,
            preview_builder=self._build_previews,
            placeholders=placeholders,
            poll_temps=True,
            temp_poll_interval_s=2.0,
            reconnect=True,
            auto_start=auto_start,
        )

    @property
    def latest_full_jpg(self) -> bytes:
        _, jpg = self.get_preview("full")
        return jpg

    @property
    def latest_crop_jpg(self) -> bytes:
        _, jpg = self.get_preview("crop")
        return jpg

    def _build_previews(self, arr: np.ndarray, _worker: CameraStreamWorker) -> dict[str, bytes]:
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
        sat_small = small >= 4090
        if self.flip180:
            sat_small = cv2.flip(sat_small.astype(np.uint8), -1).astype(bool)
        if np.any(sat_small):
            bgr_full[sat_small] = (0, 0, 255)
        cx, cy = PREVIEW_W // 2, PREVIEW_H // 2
        cv2.line(bgr_full, (cx - 18, cy), (cx + 18, cy), (80, 220, 140), 1)
        cv2.line(bgr_full, (cx, cy - 18), (cx, cy + 18), (80, 220, 140), 1)

        # Center 1:1 raw crop (zoomed 3x with nearest neighbor)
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

        jpg1 = encode_jpg(bgr_full, quality=78)
        jpg2 = encode_jpg(bgr_crop, quality=85)
        with self.lock:
            if self.connected and not self.connected_at_utc:
                self.connected_at_utc = utc_now_iso()
            self.live_min_adu = min_v
            self.live_mean_adu = round(mean_v, 1)
            self.live_p99_adu = p99_v
            self.live_max_adu = max_v
            self.live_sat_pct = round(sat_pct, 3)
        return {"full": jpg1, "crop": jpg2}

    def cancel_active_burst(self) -> None:
        self.cancel_active_capture()

    def grab_raw_burst(self, n_frames: int = 3, timeout: float | None = None) -> dict:
        res = super().grab_raw_burst(n_frames=n_frames, timeout=timeout)
        if not res["ok"]:
            return {
                "ok": False,
                "error": res["error"] or f"Incomplete burst ({res['kept']}/{res['requested']})",
                "frames": res["frames"],
            }
        return {
            "ok": True,
            "error": "",
            "frames": res["frames"],
            "ts_list": res["ts_list"],
            "seqs": res["seqs"],
            "exp_list": res["exp_ms_per_frame"],
        }

    def status(self) -> dict:
        with self.lock:
            conn_age = None
            if self.connected and self.connected_at_mono is not None:
                conn_age = round(time.monotonic() - self.connected_at_mono, 1)
                if not self.connected_at_utc:
                    self.connected_at_utc = utc_now_iso()
            elif not self.connected:
                self.connected_at_utc = ""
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
        motors_init = read_motors_readonly(mock=self.camera.mock)
        with self.lock:
            sdir = self.session_dir
            sched = list(self.schedule_s)
            n_frames = self.frames_per_group
            start_mono = self.start_mono or time.monotonic()
            note = self.note
            mode = self.mode
        if sdir is None:
            raise RuntimeError("TimeseriesRecorder session_dir is not initialized")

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


def build_server(app: ViewerApp, host: str = "127.0.0.1", port: int = 8766) -> ThreadingHTTPServer:
    def _post_start(h, body: dict[str, Any]) -> None:
        mode = str(body.get("mode", "30m"))
        n_frames = body.get("frames_per_group", None)
        note = str(body.get("note", ""))
        ok, msg = app.recorder.start(mode=mode, frames_per_group=n_frames, note=note)
        send_json(h, {"ok": ok, "session_dir": msg if ok else "", "error": "" if ok else msg}, code=200 if ok else 409)

    def _post_stop(h, _body: dict[str, Any]) -> None:
        ok, msg = app.recorder.stop()
        send_json(h, {"ok": ok, "message": msg, "error": "" if ok else msg}, code=200 if ok else 409)

    def _post_exposure(h, body: dict[str, Any]) -> None:
        if app.recorder.is_recording():
            send_json(h, {"ok": False, "error": "Cannot change exposure while recording"}, code=409)
            return
        ms = float(body.get("exp_ms", 20.0))
        app.camera.request_exposure(ms)
        send_json(h, {"ok": True, "requested_exp_ms": ms}, code=200)

    def _post_tec(h, body: dict[str, Any]) -> None:
        if app.recorder.is_recording():
            send_json(h, {"ok": False, "error": "Cannot change TEC while recording"}, code=409)
            return
        en = bool(body.get("enable", True))
        tgt = float(body.get("target_c", 0.0))
        app.camera.request_tec(en, tgt)
        send_json(h, {"ok": True, "requested_tec": {"enable": en, "target_c": tgt}}, code=200)

    get_routes = {
        "/": lambda h: send_html(h, HTML_PAGE),
        "/index.html": lambda h: send_html(h, HTML_PAGE),
        "/api/status": lambda h: send_json(h, app.status()),
        "/snap/full.jpg": lambda h: send_jpg(h, app.camera.latest_full_jpg),
        "/snap/crop.jpg": lambda h: send_jpg(h, app.camera.latest_crop_jpg),
    }
    post_routes = {
        "/api/start": _post_start,
        "/api/stop": _post_stop,
        "/api/exposure": _post_exposure,
        "/api/tec": _post_tec,
    }
    # Explicitly NO /api/shutdown on mars_white_timeseries_viewer
    return create_viewer_server(
        host,
        port,
        get_routes,
        post_routes,
        register_shutdown=False,
    )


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

    server = build_server(app, args.host, args.port)
    print(f"MARS-6500 White Thermal Viewer running at http://{args.host}:{args.port} (out_root={out_root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        camera.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
