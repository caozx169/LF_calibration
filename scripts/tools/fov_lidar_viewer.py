"""Interactive Web Viewer for Board 2 Off-Axis FoV + Titan M1-R LiDAR Sync Capture.

Features:
  - Live upright MARS-6500 MJPEG stream with 50% / 70% FoV target ellipses, 10% edge safe margin,
    and center crosshair so the operator can aim Board 2 visually while adjusting yaw/pitch.
  - Live Titan M1-R LiDAR depth/intensity map + 1080P RGB side panels.
  - One-click 'Center Anchor' (3 clean LF + 3 LiDAR at current parked motors, ~5 s) and
    one-click 'Off-Axis FoV Station' (locked 200mm zoom=33738, 7 focus steps around f0=32750,
    3 clean LF frames/step with full-frame + 4x4 tile passerby rejection, synchronized 3-frame
    LiDAR capture at f0, motor-settle frame barrier, automatic return to f0, ~25 s).
  - Atomic station staging, exact lf_lidar_viewer.py lidar_points.npz schema, 4-panel station QA
    images viewable right in the browser, unified fov_lidar_summary.json & capture_note.txt.
"""

from __future__ import annotations

import argparse
import datetime
import http.server
import json
import os
import pathlib
import shutil
import socketserver
import sys
import threading
import time
import types
from typing import Any

import cv2
import numpy as np

if "numpy.compat" not in sys.modules:
    _m = types.ModuleType("numpy.compat")
    _m.long = int
    sys.modules["numpy.compat"] = _m

sys.path.insert(0, r"C:\Users\Thinkpad\zwo_eaf_sdk")
sys.path.insert(0, r"C:\Users\Thinkpad\lidar_tools")
sys.path.insert(0, r"C:\Program Files\Daheng Imaging\GalaxySDK\Development\Samples\Python")

import calibrate_rig_limits as crl  # noqa: E402
import capture_fov_lidar as cfl  # noqa: E402
import capture_white_matrix as cwm  # noqa: E402
import gxipy as gx  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
from rig_control import DualRigController  # noqa: E402


class FovCameraWorker(llv.CameraWorker):
    """CameraWorker enhanced with live color 50%/70% FoV ellipses, 10% safe margin, and TEC temp telemetry."""

    def __init__(self, exp_ms: int = 30, auto_start: bool = True, mla_block: int = 13, flip180: bool = True):
        self.show_fov_guides = True
        self.sensor_temp_c: float | None = None
        self.tec_enable: bool | None = None
        self.mla_block = int(mla_block)
        self._init_flip180 = bool(flip180)
        super().__init__(exp_ms=exp_ms, auto_start=False)
        self.flip180 = self._init_flip180
        if auto_start:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _draw_live_overlay(self, u8: np.ndarray) -> np.ndarray:
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        cx, cy = w // 2, h // 2
        if self.show_fov_guides:
            # 50% FoV ring (cyan) and 70% FoV target ring (bright green)
            cv2.ellipse(bgr, (cx, cy), (int(cx * 0.50), int(cy * 0.50)), 0, 0, 360, (255, 210, 80), 1, cv2.LINE_AA)
            cv2.ellipse(bgr, (cx, cy), (int(cx * 0.70), int(cy * 0.70)), 0, 0, 360, (90, 255, 130), 2, cv2.LINE_AA)
            # 10% safe border box (amber)
            mx, my = int(w * 0.10), int(h * 0.10)
            cv2.rectangle(bgr, (mx, my), (w - mx, h - my), (0, 185, 255), 1)
            cv2.putText(bgr, "70% FoV", (cx + int(cx * 0.70) - 56, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 255, 130), 1, cv2.LINE_AA)
            cv2.putText(bgr, "50%", (cx + int(cx * 0.50) - 28, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 210, 80), 1, cv2.LINE_AA)
        if self.show_crosshair:
            cv2.line(bgr, (0, cy), (w - 1, cy), (95, 95, 105), 1)
            cv2.line(bgr, (cx, 0), (cx, h - 1), (95, 95, 105), 1)
            cv2.line(bgr, (cx - 22, cy), (cx + 22, cy), (60, 70, 255), 2)
            cv2.line(bgr, (cx, cy - 22), (cx, cy + 22), (60, 70, 255), 2)
        return bgr

    def _loop(self) -> None:
        cam = None
        dm = None
        try:
            dm = gx.DeviceManager()
            dev_num, dev_info = dm.update_device_list()
            if dev_num < 1:
                raise RuntimeError("No Daheng MARS-6500 camera detected")
            cam = dm.open_device_by_index(1)
            cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO12)
            cam.BlackLevelAuto.set(0)
            cam.BlackLevel.set(80.0)
            cam.GainAuto.set(0)
            cam.Gain.set(0.0)
            cam.ExposureAuto.set(0)
            cam.TriggerMode.set(0)
            if cam.ReverseX.is_implemented():
                cam.ReverseX.set(False)
            if cam.ReverseY.is_implemented():
                cam.ReverseY.set(False)
            cam.ExposureTime.set(float(self.exp_ms * 1000))
            try:
                ds = cam.data_stream[0]
                ds.set_acquisition_buffer_number(2)
                if hasattr(ds, "StreamBufferHandlingMode"):
                    ds.StreamBufferHandlingMode.set(gx.GxStreamBufferHandlingModeEntry.NEWEST_ONLY)
            except Exception:
                pass
            cam.stream_on()
            sn = dev_info[0].get("sn", "unknown") if dev_info else "unknown"
            temps0 = cwm.read_camera_temps(cam)
            with self.lock:
                self.sn = sn
                self.sensor_temp_c = temps0.get("sensor_temp_c")
                self.tec_enable = temps0.get("tec_enable")
                self.connected = True
                self.last_error = ""

            t_last = time.perf_counter()
            t_temp_last = time.monotonic()
            ema_fps = 0.0
            while not self.stop_event.is_set():
                if self.pending_exp_ms is not None:
                    new_exp = int(self.pending_exp_ms)
                    cam.stream_off()
                    cam.ExposureTime.set(float(new_exp * 1000))
                    with self.lock:
                        self.exp_ms = new_exp
                        if self.pending_exp_ms == new_exp:
                            self.pending_exp_ms = None
                    cam.stream_on()

                with self.lock:
                    cur_exp = int(self.exp_ms)

                raw = cam.data_stream[0].get_image(timeout=2000)
                if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                    continue
                arr = raw.get_numpy_array()
                if arr is None:
                    continue

                self._ingest_raw_frame(arr, cur_exp)

                if self.mla_block == 9:
                    # SIMD box-average resize eliminates 9x9 moire at full ~7-8 fps
                    small = cv2.resize(arr, (llv.PREVIEW_W, llv.PREVIEW_H), interpolation=cv2.INTER_AREA)
                else:
                    small = cv2.resize(arr, (llv.PREVIEW_W, llv.PREVIEW_H), interpolation=cv2.INTER_LINEAR)
                sub = small[::4, ::4]
                sat_pct = float(np.mean(sub >= 4090) * 100.0)
                p99_adu = int(sub.max())
                mean_adu = float(sub.mean())

                sh = self.gain_shift
                u8 = (small >> 4).astype(np.uint8) if sh == 4 else np.minimum(small >> sh, 255).astype(np.uint8)
                if self.flip180:
                    u8 = cv2.flip(u8, -1)
                bgr = self._draw_live_overlay(u8)

                ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
                now = time.perf_counter()
                inst_fps = 1.0 / max(now - t_last, 1e-4)
                t_last = now
                ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)

                if time.monotonic() - t_temp_last >= 5.0:
                    t_temp_last = time.monotonic()
                    tinfo = cwm.read_camera_temps(cam)
                    with self.lock:
                        self.sensor_temp_c = tinfo.get("sensor_temp_c")
                        self.tec_enable = tinfo.get("tec_enable")

                with self.lock:
                    self.fps = round(ema_fps, 1)
                    self.sat_pct = round(sat_pct, 3)
                    self.p99_adu = p99_adu
                    self.mean_adu = round(mean_adu, 1)
                if ok:
                    with self.cond:
                        self.latest_jpg = jpg.tobytes()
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
                self.latest_jpg = llv.make_placeholder_jpg(llv.PREVIEW_W, llv.PREVIEW_H, f"LF ERR: {e}")
                self.frame_seq += 1
                self.cond.notify_all()
        finally:
            if cam is not None:
                try:
                    cam.close_device()
                except Exception:
                    pass
            del dm

    def wait_fresh_frames(self, n_discard: int = 2, min_delay_s: float = 0.25, timeout_s: float = 4.0) -> None:
        """Barrier after motor motion: guarantee next burst exposure starts strictly after motor settles."""
        time.sleep(min_delay_s)
        with self.lock:
            target_seq = self.raw_frame_seq + max(1, int(n_discard))
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            with self.lock:
                if self.raw_frame_seq >= target_seq or not self.connected:
                    return
            time.sleep(0.03)

    def status(self) -> dict:
        d = super().status()
        with self.lock:
            d["sensor_temp_c"] = self.sensor_temp_c
            d["tec_enable"] = self.tec_enable
            d["fov_guides"] = self.show_fov_guides
            d["sn"] = getattr(self, "sn", "CFR24070004")
        return d


PAIRED_WHITE_FOCUSES = [32920, 32650, 32435, 32310, 31900]
RANGING_9_FOCUSES = [33100, 32920, 32770, 32650, 32540, 32435, 32310, 32150, 31900]
FOCUS_SOFT_MIN = 31900
FOCUS_SOFT_MAX = 36950


class FovLidarViewerApp:
    def __init__(
        self,
        session_dir: pathlib.Path,
        exp_ms: int = 30,
        lidar_power: int = 35,
        zoom_step: int | None = None,
        f0_step: int | None = None,
        lf_frames_per_step: int = 3,
        lidar_frames: int = 3,
        global_mad_thresh: float = 2.5,
        tile_mad_thresh: float = 10.0,
        mode: str = "fov",
        z_min_m: float = 25.0,
        z_max_m: float = 36.0,
        depth_max_m: float = 45.0,
        mla_block: int = 13,
        flip180: bool = True,
        default_focus_list: list[int] | None = None,
    ):
        self.session_dir = pathlib.Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.lf_frames_per_step = int(lf_frames_per_step)
        self.lidar_frames = int(lidar_frames)
        self.global_mad_thresh = float(global_mad_thresh)
        self.tile_mad_thresh = float(tile_mad_thresh)
        self.ui_mode = mode
        self.z_min_m = float(z_min_m)
        self.z_max_m = float(z_max_m)
        self.mla_block = int(mla_block)
        self.flip180 = bool(flip180)

        self.lock = threading.Lock()
        self.motor_lock = threading.Lock()
        self.cap_lock = threading.Lock()

        self.rig = DualRigController()
        self.motors_cache = self.rig.status()
        zc = self.rig.cfg["motors"]["zoom"]
        fc = self.rig.cfg["motors"]["focus"]
        self.focus_soft_min = int(fc["soft_min"])
        self.focus_soft_max = int(fc["soft_max"])
        self.zoom_step = int(zoom_step) if zoom_step is not None else int(zc["soft_min"])
        self.f0_step = int(f0_step) if f0_step is not None else int(round(self.focus_soft_min + 750 * (self.focus_soft_max - self.focus_soft_min) / 5050.0))
        if default_focus_list:
            self.default_focus_list = sorted({int(max(self.focus_soft_min, min(self.focus_soft_max, x))) for x in default_focus_list}, reverse=True)
        else:
            # Build 9-step symmetric default scaled from calibrated focus_soft_min..focus_soft_max
            span = max(1, self.focus_soft_max - self.focus_soft_min)
            offs = [1200, 1020, 870, 750, 640, 535, 410, 250, 0]
            self.default_focus_list = sorted({int(max(self.focus_soft_min, min(self.focus_soft_max, round(self.focus_soft_min + o * span / 5050.0)))) for o in offs}, reverse=True)

        self.cam = FovCameraWorker(exp_ms=exp_ms, auto_start=True, mla_block=self.mla_block, flip180=self.flip180)
        self.lidar = llv.LidarWorker(init_power=lidar_power, depth_max_m=depth_max_m, auto_start=True)
        self.lidar.display_mode = "depth"

        self.job: dict[str, Any] = {
            "running": False,
            "station": "",
            "mode": "",
            "step_idx": 0,
            "total_steps": 0,
            "phase": "idle",
            "message": "就绪：请先核对中心站位或调整台车后点击采集",
            "error": "",
            "started_at": None,
            "finished_at": None,
        }
        self._load_or_init_summary()

    def _load_or_init_summary(self) -> dict[str, Any]:
        sum_path = self.session_dir / "fov_lidar_summary.json"
        if sum_path.exists():
            return json.loads(sum_path.read_text(encoding="utf-8"))
        summary = {
            "session_dir": str(self.session_dir),
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "camera_sn": self.cam.status().get("sn", "unknown"),
            "mla_block": self.mla_block,
            "flip180": self.flip180,
            "exposure_ms": float(self.cam.exp_ms),
            "zoom_step": self.zoom_step,
            "f0_step": self.f0_step,
            "lidar_power_pct": int(self.lidar.init_power),
            "stations": [],
        }
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        cfl.write_session_capture_note(self.session_dir, summary)
        return summary

    def _set_job(self, **kwargs: Any) -> None:
        with self.lock:
            self.job.update(kwargs)

    def _grab_clean_burst(self, n_frames: int, step_label: str) -> tuple[list[np.ndarray], list[np.ndarray], list[float], float, float, int]:
        last_raw: list[np.ndarray] = []
        last_mac: list[np.ndarray] = []
        last_ts: list[float] = []
        last_g, last_t = 999.0, 999.0
        max_retries = 6
        for attempt in range(max_retries):
            res = self.cam.grab_raw_burst(n_frames=n_frames, timeout=max(8.0, n_frames * 2.5 + 3.0))
            if not res["ok"]:
                raise RuntimeError(f"MARS-6500 burst failed: {res['error']}")
            raws = res["frames"]
            ts_list = res["t_frames_unix"]
            macs = [cwm.macro_upright(f, p=self.mla_block, flip180=self.flip180) for f in raws]
            g_mad, t_mad = cfl.full_frame_motion_metrics(macs)
            last_raw, last_mac, last_ts, last_g, last_t = raws, macs, ts_list, g_mad, t_mad
            if g_mad <= self.global_mad_thresh and t_mad <= self.tile_mad_thresh:
                return raws, macs, ts_list, g_mad, t_mad, attempt
            self._set_job(
                phase="motion_retry",
                message=f"{step_label}: 检测到走廊运动 (gMAD={g_mad:.2f}, tMAD={t_mad:.2f})，重试 {attempt + 1}/{max_retries}...",
            )
            time.sleep(1.2)
        return last_raw, last_mac, last_ts, last_g, last_t, max_retries

    def start_capture(
        self,
        station: str,
        anchor_only: bool = False,
        overwrite: bool = False,
        note: str = "",
        capture_mode: str = "",
        focus_steps: list[int] | None = None,
    ) -> dict[str, Any]:
        safe_st = "".join(c for c in station.strip().lower() if c.isalnum() or c in ("-", "_"))[:28]
        if not safe_st:
            return {"ok": False, "error": "站位名称不能为空"}
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "当前正在采集中，请等待本轮完成"}

        cam_st = self.cam.status()
        lid_st = self.lidar.status()
        if not cam_st["connected"]:
            self.cap_lock.release()
            return {"ok": False, "error": f"光场相机未连接: {cam_st.get('error', '')}"}
        if not lid_st["scanning"] or self.lidar.latest_raw_seq < 1:
            self.cap_lock.release()
            return {"ok": False, "error": "Titan M1-R 雷达尚未出流，请稍等 3 秒再试"}
        if self.cam.has_pending_cmd() or self.lidar.has_pending_cmd():
            self.cap_lock.release()
            return {"ok": False, "error": "相机或雷达参数正在切换，请 1 秒后再试"}

        st_root = self.session_dir / safe_st
        if st_root.exists() and not overwrite:
            self.cap_lock.release()
            return {"ok": False, "error": f"站位 '{safe_st}' 已存在，如需重拍请勾选「覆盖重拍」"}

        mode_key = capture_mode.strip().lower() if capture_mode else ("anchor_only" if anchor_only else "fov_7step")
        if mode_key not in ("anchor_only", "fixed", "paired_3focus", "multi_focus", "fov_7step"):
            self.cap_lock.release()
            return {"ok": False, "error": f"未知采集模式: {mode_key}"}

        custom_steps: list[int] | None = None
        if mode_key == "multi_focus":
            if not focus_steps or not isinstance(focus_steps, list):
                self.cap_lock.release()
                return {"ok": False, "error": "自定义多焦步列表不能为空"}
            parsed: list[int] = []
            for v in focus_steps:
                iv = int(v)
                if not (self.focus_soft_min <= iv <= self.focus_soft_max):
                    self.cap_lock.release()
                    return {"ok": False, "error": f"焦步 {iv} 超出软限位 [{self.focus_soft_min}, {self.focus_soft_max}]"}
                if iv not in parsed:
                    parsed.append(iv)
            custom_steps = sorted(parsed, reverse=True)

        total_steps = (
            1
            if mode_key in ("anchor_only", "fixed")
            else (
                len(custom_steps)
                if custom_steps is not None
                else (len(PAIRED_WHITE_FOCUSES) if mode_key == "paired_3focus" else len(cfl.DEFAULT_OFFAXIS_OFFSETS))
            )
        )
        mode_desc = {
            "anchor_only": "中心锚点 1步+雷达",
            "fixed": "固定当前焦步 1步+雷达",
            "paired_3focus": f"{len(PAIRED_WHITE_FOCUSES)}步全白场配对+雷达",
            "multi_focus": f"{total_steps}步多焦扫+雷达",
            "fov_7step": "7步对焦+雷达",
        }[mode_key]
        self._set_job(
            running=True,
            station=safe_st,
            mode=mode_key,
            step_idx=0,
            total_steps=total_steps,
            phase="starting",
            message=f"开始采集站位 {safe_st} ({mode_desc})...",
            error="",
            started_at=datetime.datetime.now().isoformat(timespec="seconds"),
            finished_at=None,
        )

        th = threading.Thread(
            target=self._run_capture_worker,
            args=(safe_st, mode_key, overwrite, note.strip(), custom_steps),
            daemon=True,
        )
        th.start()
        return {"ok": True, "station": safe_st, "mode": mode_key, "total_steps": total_steps}

    def _run_capture_worker(
        self,
        station_name: str,
        mode_key: str,
        overwrite: bool,
        note: str,
        custom_steps: list[int] | None = None,
    ) -> None:
        tmp_dir: pathlib.Path | None = None
        t_start = time.time()
        try:
            st_root = self.session_dir / station_name
            tmp_dir = self.session_dir / f"_tmp_{station_name}_{int(time.monotonic_ns() % 1000000)}"
            tmp_dir.mkdir(parents=True, exist_ok=False)

            is_single = mode_key in ("anchor_only", "fixed")
            with self.motor_lock:
                mst0 = self.rig.status()
                self.motors_cache = mst0
                z_cur = int(mst0["zoom"]["pos"])
                f_cur = int(mst0["focus"]["pos"])
                f_return = f_cur if mode_key in ("paired_3focus", "multi_focus") else self.f0_step

                if mode_key == "fixed":
                    focus_steps = [f_cur]
                elif mode_key == "anchor_only":
                    focus_steps = [self.f0_step]
                    if f_cur != self.f0_step:
                        self.rig.move_safe("focus", self.f0_step)
                        self.cam.wait_fresh_frames(2, 0.25)
                    if z_cur != self.zoom_step:
                        self.rig.move_safe("zoom", self.zoom_step)
                        self.cam.wait_fresh_frames(2, 0.25)
                elif mode_key == "multi_focus" and custom_steps:
                    focus_steps = list(custom_steps)
                    if z_cur != self.zoom_step:
                        self._set_job(phase="moving_zoom", message=f"归位 200mm 变焦 ({self.zoom_step})...")
                        self.rig.move_safe("focus", focus_steps[0])
                        self.rig.move_safe("zoom", self.zoom_step)
                        self.cam.wait_fresh_frames(2, 0.25)
                elif mode_key == "paired_3focus":
                    focus_steps = list(PAIRED_WHITE_FOCUSES)
                    if z_cur != self.zoom_step:
                        self._set_job(phase="moving_zoom", message=f"归位 200mm 变焦 ({self.zoom_step})...")
                        self.rig.move_safe("focus", focus_steps[0])
                        self.rig.move_safe("zoom", self.zoom_step)
                        self.cam.wait_fresh_frames(2, 0.25)
                else:
                    focus_steps = [self.f0_step + off for off in cfl.DEFAULT_OFFAXIS_OFFSETS]
                    if z_cur != self.zoom_step:
                        self._set_job(phase="moving_zoom", message=f"归位 200mm 变焦 ({self.zoom_step})...")
                        self.rig.move_safe("focus", focus_steps[0])
                        self.rig.move_safe("zoom", self.zoom_step)
                        self.cam.wait_fresh_frames(2, 0.25)

            lf_step_records: list[dict[str, Any]] = []
            f0_macro_for_qa: np.ndarray | None = None
            f0_raw_stats: dict[str, Any] = {}
            f0_lf_t0: float | None = None
            f_qa_step = focus_steps[0]
            lidar_res: dict[str, Any] | None = None
            lidar_rgb: np.ndarray | None = None
            lidar_st_cap: dict[str, Any] = {}

            if is_single:
                sync_idx = 1
            elif self.f0_step in focus_steps:
                sync_idx = focus_steps.index(self.f0_step) + 1
            elif 32650 in focus_steps:
                sync_idx = focus_steps.index(32650) + 1
            else:
                sync_idx = max(1, (len(focus_steps) + 1) // 2)

            for idx, f_tgt in enumerate(focus_steps, 1):
                step_label = f"{station_name} [{idx}/{len(focus_steps)}] f={f_tgt}"
                self._set_job(step_idx=idx, phase="moving_focus", message=f"{step_label}: 移动对焦并稳定...")
                with self.motor_lock:
                    if mode_key == "fixed" or (mode_key == "anchor_only" and f_cur == f_tgt and z_cur == self.zoom_step):
                        pf, pz, moved = f_cur, z_cur, False
                    else:
                        pf, ef = self.rig.move_safe("focus", f_tgt)
                        if ef != "E0":
                            raise RuntimeError(f"对焦电机报错 f={f_tgt}: {ef}")
                        pz = int(self.rig.get_pos("zoom"))
                        self.motors_cache["focus"]["pos"] = int(pf)
                        self.motors_cache["zoom"]["pos"] = int(pz)
                        moved = True

                if moved:
                    self.cam.wait_fresh_frames(n_discard=2, min_delay_s=0.25)

                is_sync_step = (idx == sync_idx)
                self._set_job(
                    phase="capturing_sync" if is_sync_step else "capturing_lf",
                    message=f"{step_label}: 采集 3 帧光场" + (" + 同步 3 帧雷达..." if is_sync_step else "..."),
                )

                lid_box: dict[str, Any] = {}
                lid_thread: threading.Thread | None = None
                if is_sync_step:
                    def _grab_lid():
                        lid_box["res"] = self.lidar.collect_frames(n_frames=self.lidar_frames, timeout=16.0)
                        lid_box["rgb"] = self.lidar.get_latest_rgb()
                        lid_box["status"] = self.lidar.status()
                    lid_thread = threading.Thread(target=_grab_lid, daemon=True)
                    lid_thread.start()

                raws, macs, ts_list, g_mad, t_mad, retries = self._grab_clean_burst(self.lf_frames_per_step, step_label)

                if lid_thread is not None:
                    lid_thread.join(timeout=18.0)
                    lidar_res = lid_box.get("res")
                    lidar_rgb = lid_box.get("rgb")
                    lidar_st_cap = lid_box.get("status", {})
                    if not lidar_res or not lidar_res.get("ok"):
                        raise RuntimeError(f"雷达同步采集失败: {lidar_res}")

                step_tag = {
                    "fixed": "fixed",
                    "anchor_only": "anchor",
                    "paired_3focus": "paired5",
                    "multi_focus": "mfocus",
                    "fov_7step": "offaxis",
                }.get(mode_key, "step")
                step_dir = tmp_dir / f"s{idx:03d}_z{pz:05d}_f{pf:05d}_{step_tag}"
                step_dir.mkdir(parents=True, exist_ok=True)
                for fi, arr in enumerate(raws):
                    fp = step_dir / f"frame_{fi:02d}.tiff"
                    exp_bytes = llv.write_tiff_u16(fp, arr)
                    if fp.stat().st_size != exp_bytes:
                        raise IOError(f"TIFF 写入长度校验失败: {fp.name}")

                full_stats = llv.compute_exact_u16_stats(raws[0])
                master_m = np.mean(macs, axis=0)
                ten, lap = crl.sharpness(master_m)
                cam_st_now = self.cam.status()

                if is_sync_step:
                    f0_macro_for_qa = master_m
                    f0_raw_stats = full_stats
                    f0_lf_t0 = ts_list[0]
                    f_qa_step = int(pf)

                step_rec = {
                    "index": idx,
                    "dir": step_dir.name,
                    "tag": step_tag,
                    "zoom_step": int(pz),
                    "focus_step": int(pf),
                    "focus_offset_from_f0": int(pf - self.f0_step),
                    "n_frames": self.lf_frames_per_step,
                    "exposure_ms": float(cam_st_now["exp_ms"]),
                    "t_frames_unix": [round(t, 4) for t in ts_list],
                    "global_mad_dn": round(g_mad, 3),
                    "worst_tile_mad_dn": round(t_mad, 3),
                    "passerby_retries": int(retries),
                    "full_tenengrad": round(float(ten), 2),
                    "full_lap_var": round(float(lap), 2),
                    "sensor_temp_c": cam_st_now.get("sensor_temp_c"),
                    "tec_enable": cam_st_now.get("tec_enable"),
                    **full_stats,
                }
                lf_step_records.append(step_rec)

            # Park focus back to sharp reference step after multi-step sweeps
            with self.motor_lock:
                if not is_single:
                    self._set_job(phase="parking", message=f"{station_name}: 保存点云与 QA，对焦回停 {f_return}...")
                    self.rig.move_safe("focus", f_return)
                    self.motors_cache = self.rig.status()
                else:
                    self.motors_cache = self.rig.status()
                z_temp = self.rig.get_temp("zoom")
                f_temp = self.rig.get_temp("focus")

            assert lidar_res is not None and f0_macro_for_qa is not None
            pts, fidx, per_frame_counts = cfl.pack_lidar_frames(lidar_res["frames"])
            cfl.save_lidar_npz(tmp_dir / "lidar_points.npz", pts, fidx)
            c30 = cfl.summarize_corridor_30m_lidar(pts, z_min_m=self.z_min_m, z_max_m=self.z_max_m)
            inten_map, depth_map = cfl.render_lidar_maps(pts, z_lo=self.z_min_m, z_hi=self.z_max_m)
            cv2.imwrite(str(tmp_dir / "lidar_map_intensity.jpg"), inten_map, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            cv2.imwrite(str(tmp_dir / "lidar_map_depth.jpg"), depth_map, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if lidar_rgb is not None:
                cv2.imwrite(str(tmp_dir / "lidar_rgb.png"), lidar_rgb)

            cam_st_end = self.cam.status()
            lf_title = (
                f"{station_name} | z={self.zoom_step} f={f_qa_step} | max={f0_raw_stats['max_adu_full']} "
                f"sat={f0_raw_stats['sat_pct_full']:.4f}% T={cam_st_end.get('sensor_temp_c')}C"
            )
            lf_ov = cfl.render_lf_fov_overlay(f0_macro_for_qa, lf_title)
            cv2.imwrite(str(tmp_dir / "lf_preview_fov.jpg"), lf_ov, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            qa_quad_path = tmp_dir / f"qa_station_{station_name}.jpg"
            cfl.save_station_qa_quad(
                qa_quad_path,
                lf_ov,
                inten_map,
                depth_map,
                lidar_rgb,
                f"Depth {self.z_min_m:.0f}-{self.z_max_m:.0f}m | z_apd2={c30.get('z_apd2_med_m')}m apd2={c30.get('apd2_pct')}% pts={c30.get('mode_cluster_pts')}",
                f"Intensity | pwr={lidar_st_cap.get('power_pct')}% valid={len(pts)} ({per_frame_counts})",
            )

            lidar_t0 = lidar_res["t_frames_unix"][0] if lidar_res["t_frames_unix"] else None
            dt_ms = round((f0_lf_t0 - lidar_t0) * 1000.0, 1) if (f0_lf_t0 is not None and lidar_t0 is not None) else None

            station_meta = {
                "station": station_name,
                "mode": mode_key,
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "elapsed_s": round(time.time() - t_start, 1),
                "note": note,
                "camera_sn": cam_st_end.get("sn", "CFR24070004"),
                "exposure_ms": float(cam_st_end["exp_ms"]),
                "sensor_temp_c": cam_st_end.get("sensor_temp_c"),
                "tec_enable": cam_st_end.get("tec_enable"),
                "zoom_motor_temp_c": z_temp,
                "focus_motor_temp_c": f_temp,
                "motors_end": self.motors_cache,
                "dt_lf_minus_lidar0_ms": dt_ms,
                "lf_steps": lf_step_records,
                "lidar": {
                    "file": "lidar_points.npz",
                    "frames_requested": self.lidar_frames,
                    "frames_kept": len(lidar_res["frames"]),
                    "frame_seqs": lidar_res["frame_seqs"],
                    "frame_ids": lidar_res["frame_ids"],
                    "t_frames_unix": [round(t, 4) for t in lidar_res["t_frames_unix"]],
                    "per_frame_valid_counts": per_frame_counts,
                    "total_valid_points": int(len(pts)),
                    "power_pct": lidar_st_cap.get("power_pct"),
                    "laser_status": lidar_st_cap.get("laser_status", {}),
                    "rgb_saved": lidar_rgb is not None,
                    "corridor_30m": c30,
                },
            }
            (tmp_dir / "station_meta.json").write_text(json.dumps(station_meta, indent=2, ensure_ascii=False), encoding="utf-8")

            # Atomic publish
            if st_root.exists():
                shutil.rmtree(st_root)
            tmp_dir.rename(st_root)
            tmp_dir = None

            with self.lock:
                sum_path = self.session_dir / "fov_lidar_summary.json"
                summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else self._load_or_init_summary()
                summary["exposure_ms"] = float(cam_st_end["exp_ms"])
                summary["stations"] = [s for s in summary.get("stations", []) if s.get("station") != station_name]
                summary["stations"].append(station_meta)
                summary["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                cfl.write_session_capture_note(self.session_dir, summary)

            worst_g = max(s["global_mad_dn"] for s in lf_step_records)
            worst_t = max(s["worst_tile_mad_dn"] for s in lf_step_records)
            tot_r = sum(s["passerby_retries"] for s in lf_step_records)
            self._set_job(
                running=False,
                phase="done",
                message=(
                    f"完成站位 {station_name} ({station_meta['elapsed_s']}s) | "
                    f"z_apd2={c30.get('z_apd2_med_m')}m, 点数={len(pts)}, "
                    f"gMAD<={worst_g:.2f}, tMAD<={worst_t:.2f}, 重试={tot_r}"
                ),
                error="",
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            )
            print(f"[DONE] {station_name}: {self.job['message']}", flush=True)
        except Exception as e:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            self._set_job(
                running=False,
                phase="error",
                message=f"站位 {station_name} 采集失败: {e}",
                error=str(e),
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            )
            print(f"[ERROR] {station_name}: {e}", flush=True)
        finally:
            self.cap_lock.release()

    def park_f0(self) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中不可移动电机"}
        try:
            with self.motor_lock:
                pf, ef = self.rig.move_safe("focus", self.f0_step)
                pz, ez = self.rig.move_safe("zoom", self.zoom_step)
                self.motors_cache = self.rig.status()
            return {"ok": ef == "E0" and ez == "E0", "zoom": pz, "focus": pf, "err": f"{ez}/{ef}"}
        finally:
            self.cap_lock.release()

    def move_focus(self, target: int) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中不可移动电机"}
        try:
            tgt = int(target)
            with self.motor_lock:
                pf, ef = self.rig.move_safe("focus", tgt)
                self.motors_cache = self.rig.status()
            if ef == "E0":
                self.f0_step = int(pf)
            return {"ok": ef == "E0", "focus": pf, "err": ef}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            self.cap_lock.release()

    def status(self) -> dict[str, Any]:
        sum_path = self.session_dir / "fov_lidar_summary.json"
        stations_brief = []
        if sum_path.exists():
            try:
                summary = json.loads(sum_path.read_text(encoding="utf-8"))
                for s in summary.get("stations", []):
                    lid = s.get("lidar", {})
                    c30 = lid.get("corridor_30m", {})
                    steps = s.get("lf_steps", [])
                    stations_brief.append({
                        "station": s["station"],
                        "mode": s["mode"],
                        "captured_at": s["captured_at"],
                        "elapsed_s": s["elapsed_s"],
                        "n_steps": len(steps),
                        "focus_list": [x.get("focus_step") for x in steps],
                        "max_adu": max((x.get("max_adu_full", 0) for x in steps), default=0),
                        "max_sat_pct": max((x.get("sat_pct_full", 0.0) for x in steps), default=0.0),
                        "worst_gmad": max((x.get("global_mad_dn", 0.0) for x in steps), default=0.0),
                        "worst_tmad": max((x.get("worst_tile_mad_dn", 0.0) for x in steps), default=0.0),
                        "total_retries": sum(int(x.get("passerby_retries", 0)) for x in steps),
                        "lidar_pts": lid.get("total_valid_points", 0),
                        "z_apd2_med_m": c30.get("z_apd2_med_m"),
                        "apd2_pct": c30.get("apd2_pct"),
                        "dt_ms": s.get("dt_lf_minus_lidar0_ms"),
                        "qa_url": f"/qa/{s['station']}?t={int(time.time())}",
                    })
            except Exception:
                pass
        with self.lock:
            job_cp = dict(self.job)
            mot_cp = dict(self.motors_cache)
        return {
            "ui_mode": self.ui_mode,
            "session_dir": str(self.session_dir),
            "zoom_target": self.zoom_step,
            "f0_target": self.f0_step,
            "mla_block": self.mla_block,
            "flip180": self.flip180,
            "default_focus_list": self.default_focus_list,
            "z_band_m": [self.z_min_m, self.z_max_m],
            "focus_offsets": cfl.DEFAULT_OFFAXIS_OFFSETS,
            "job": job_cp,
            "camera": self.cam.status(),
            "lidar": self.lidar.status(),
            "motors": {
                "zoom": mot_cp.get("zoom", {}).get("pos"),
                "focus": mot_cp.get("focus", {}).get("pos"),
                "zoom_temp_c": mot_cp.get("zoom", {}).get("temp_c"),
                "focus_temp_c": mot_cp.get("focus", {}).get("temp_c"),
            },
            "stations": stations_brief,
        }

    def shutdown(self) -> None:
        self.cam.shutdown()
        self.lidar.shutdown()
        with self.motor_lock:
            try:
                self.rig.close()
            except Exception:
                pass


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>FoV + Titan M1-R 同步采集台</title>
<style>
  :root {
    --bg: #0f1217; --card: #171c24; --border: #2a3342; --text: #e6edf3;
    --muted: #8b949e; --green: #2ea043; --blue: #1f6feb; --amber: #d29922; --red: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 12px 16px; background: var(--bg); color: var(--text); font: 14px/1.45 "Segoe UI", "Microsoft YaHei", sans-serif; }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding-bottom: 10px; border-bottom: 1px solid var(--border); margin-bottom: 12px; }
  .title { font-size: 17px; font-weight: 600; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }
  .pill { padding: 3px 9px; border-radius: 999px; background: #1e2633; border: 1px solid var(--border); color: var(--muted); }
  .pill.ok { border-color: #2ea04388; color: #7ee787; }
  .pill.warn { border-color: #d2992288; color: #f2cc60; }
  .pill.err { border-color: #f8514988; color: #ff7b72; }

  .layout { display: grid; grid-template-columns: 1.55fr 1fr; gap: 12px; align-items: start; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 13px; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; align-items: center; }
  .imgbox { width: 100%; background: #090b0e; border-radius: 6px; overflow: hidden; border: 1px solid #222936; }
  .imgbox img { width: 100%; display: block; height: auto; }
  .subgrid { display: grid; grid-template-columns: 1fr; gap: 10px; }

  .ctrl-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; }
  button { cursor: pointer; border: 1px solid var(--border); background: #212836; color: var(--text); padding: 7px 12px; border-radius: 7px; font-size: 13px; font-weight: 500; transition: 0.12s; }
  button:hover:not(:disabled) { background: #2d374a; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--green); border-color: #3fb950; color: #fff; font-weight: 600; padding: 9px 16px; }
  button.primary:hover:not(:disabled) { background: #3fb950; }
  button.anchor { background: var(--blue); border-color: #388bfd; color: #fff; font-weight: 600; padding: 9px 16px; }
  button.anchor:hover:not(:disabled) { background: #388bfd; }
  button.preset.active { background: #1f6feb33; border-color: #58a6ff; color: #79c0ff; }
  input[type=text] { background: #0f131a; border: 1px solid var(--border); color: var(--text); padding: 7px 10px; border-radius: 6px; width: 130px; font-size: 13px; }
  label.chk { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--muted); cursor: pointer; }

  .banner { margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: #141b26; border: 1px solid var(--border); font-size: 13px; }
  .banner.running { border-color: #388bfd; background: #122138; color: #a5d6ff; }
  .banner.done { border-color: #2ea043; background: #11261b; color: #7ee787; }
  .banner.error { border-color: #f85149; background: #2d1416; color: #ffa198; }
  .progress { height: 6px; background: #222a36; border-radius: 3px; overflow: hidden; margin-top: 6px; }
  .progress-bar { height: 100%; background: #388bfd; width: 0%; transition: width 0.25s; }

  table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }
  th, td { padding: 6px 8px; text-align: left; border-bottom: 1px solid #232b38; }
  th { color: var(--muted); font-weight: 600; }
  a.qalink { color: #58a6ff; text-decoration: none; }
  a.qalink:hover { text-decoration: underline; }
  .hint { font-size: 12px; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
  <div class="topbar">
    <div id="page_title" class="title">光场 + Titan M1-R 雷达一键同步采集台</div>
    <div class="pills">
      <span id="p_cam" class="pill">LF: 连接中...</span>
      <span id="p_lid" class="pill">LiDAR: 连接中...</span>
      <span id="p_mot" class="pill">Motors: --</span>
      <span id="p_dir" class="pill">Session: --</span>
    </div>
  </div>

  <div class="layout">
    <!-- Left: Live LF Preview + One-Click Controls -->
    <div>
      <div class="card">
        <h3>
          <span>MARS-6500 正立实时预览（绿圈=70% FoV / 蓝圈=50% / 橙框=10%安全边距）</span>
          <span id="lf_stat" style="font-weight:400;">--</span>
        </h3>
        <div class="imgbox"><img id="img_lf" src="/stream/lf.mjpg" alt="LF Live" /></div>
        <div class="ctrl-row">
          <button onclick="setCam({gain_mult:1})">亮度 1x</button>
          <button onclick="setCam({gain_mult:2})">亮度 2x</button>
          <button onclick="setCam({exp_ms:20})">20ms</button>
          <button onclick="setCam({exp_ms:30})">30ms</button>
          <button onclick="setCam({exp_ms:40})">40ms</button>
          <button onclick="setCam({exp_ms:50})">50ms</button>
          <button onclick="toggleGuides()">显隐辅助圈</button>
        </div>
        <div class="ctrl-row" id="focus_preset_row">
          <span style="font-size:12px; color:var(--muted);">对焦预设(配对白场):</span>
          <span id="focus_preset_btns"></span>
        </div>
      </div>

      <div class="card" style="margin-top: 12px;">
        <h3 id="cap_hdr"><span>一键同步采集（锁 200mm / 33738，带走廊行人自动剔除）</span></h3>
        <div class="ctrl-row">
          <span style="font-size:12px; color:var(--muted);">站位名:</span>
          <input id="st_input" type="text" value="pos_01" placeholder="站位名" />
          <input id="note_input" type="text" value="" placeholder="备注(如 45m)" style="width:110px;" />
          <label class="chk"><input id="chk_ow" type="checkbox" /> 覆盖重拍</label>
        </div>
        <div class="ctrl-row">
          <span style="font-size:12px; color:var(--muted);">多焦步列表:</span>
          <button class="fbtn" id="btn_preset9" onclick="applyPreset('9')">9步双翼全覆盖(推荐)</button>
          <button class="fbtn" id="btn_preset5" onclick="applyPreset('5')">5步全白场配对</button>
        </div>
        <div class="ctrl-row">
          <input id="focus_list_input" type="text" value="33100,32920,32770,32650,32540,32435,32310,32150,31900" style="width:100%; font-family:Consolas,monospace; font-size:12px;" />
        </div>
        <div class="ctrl-row" style="margin-top: 10px;">
          <button id="btn_multi" class="primary" onclick="triggerMultiFocus()">
            1. 一键按上方焦步列表拍本站（每步 3 LF + 同步 3 雷达）
          </button>
          <button id="btn_fixed" class="anchor" onclick="triggerCapture('fixed')">
            2. 固定当前单焦步快拍（不动电机: 3 LF + 3 雷达, ~6s）
          </button>
        </div>
        <div class="hint" id="mode_hint">
          默认 9 步 [33100..31900]（约 55 秒/站）横跨 40–45 m 负视差翼、零视差/低斜率过渡区、正视差工作翼直至无穷远，并命中今晚 5 个精确白场步位（32920/32650/32435/32310/31900）；可在输入框随时增删焦步。拍完自动递增 pos_01 → pos_02。
        </div>
        <div id="job_banner" class="banner">
          <div id="job_msg">就绪</div>
          <div class="progress"><div id="job_bar" class="progress-bar"></div></div>
        </div>
      </div>
    </div>

    <!-- Right: LiDAR Live + Completed Stations Table -->
    <div class="subgrid">
      <div class="card">
        <h3>
          <span>Titan M1-R 实时点云图（绿线=APD2 中央区）</span>
          <span id="lid_stat" style="font-weight:400;">--</span>
        </h3>
        <div class="imgbox"><img src="/stream/lidar.mjpg" alt="LiDAR Map" /></div>
        <div class="ctrl-row">
          <button onclick="setLid({mode:'depth'})">深度图</button>
          <button onclick="setLid({mode:'intensity'})">反射强度</button>
          <button onclick="setLid({mode:'apd'})">APD分区</button>
          <span style="font-size:12px; color:var(--muted); margin-left:6px;">功率:</span>
          <button onclick="setLid({power_pct:35})">35%</button>
          <button onclick="setLid({power_pct:40})">40%</button>
          <button onclick="setLid({power_pct:45})">45%</button>
        </div>
      </div>

      <div class="card">
        <h3><span>Titan M1-R 1080P RGB</span></h3>
        <div class="imgbox"><img src="/stream/lidar_rgb.mjpg" alt="LiDAR RGB" /></div>
      </div>

      <div class="card">
        <h3><span>已采集站位记录（点击 QA 查看 4 联核验图）</span></h3>
        <table>
          <thead>
            <tr><th>站位</th><th>模式(焦步)</th><th>z_apd2(m)</th><th>点数</th><th>maxADU</th><th>g/tMAD</th><th>QA</th></tr>
          </thead>
          <tbody id="st_tbody">
            <tr><td colspan="7" style="color:var(--muted);">尚无已采站位</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

<script>
let guidesOn = true;
let polling = false;
let lastStationCount = -1;
let initFocusLoaded = false;

async function postJson(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  });
  return await r.json();
}

async function setCam(obj) { await postJson('/api/camera', obj); }
async function setLid(obj) { await postJson('/api/lidar', obj); }
async function toggleGuides() { guidesOn = !guidesOn; await setCam({fov_guides: guidesOn}); }
async function moveFocus(f) {
  document.getElementById('job_msg').textContent = '正在移动对焦到 ' + f + '（含+250步过冲回位）...';
  const res = await postJson('/api/move_focus', {focus: f});
  if (!res.ok) alert('移动对焦失败: ' + (res.error || res.err));
  pollStatus();
}

let defaultFocusList = [];
function applyPreset(kind) {
  if (!defaultFocusList.length) return;
  if (kind === '9') {
    document.getElementById('focus_list_input').value = defaultFocusList.join(',');
  } else if (kind === '5' && defaultFocusList.length >= 9) {
    // 5 exact white-field paired steps (indices 1, 3, 5, 6, 8)
    const p5 = [defaultFocusList[1], defaultFocusList[3], defaultFocusList[5], defaultFocusList[6], defaultFocusList[8]];
    document.getElementById('focus_list_input').value = p5.join(',');
  }
}

async function triggerMultiFocus() {
  const raw = document.getElementById('focus_list_input').value.trim();
  const parts = raw.split(/[,\s]+/).filter(Boolean).map(x => parseInt(x, 10)).filter(x => !Number.isNaN(x));
  if (parts.length === 0) { alert('请填写有效的焦步列表'); return; }
  const st = document.getElementById('st_input').value.trim();
  const note = document.getElementById('note_input').value.trim();
  const ow = document.getElementById('chk_ow').checked;
  const res = await postJson('/api/capture', {station: st, capture_mode: 'multi_focus', focus_steps: parts, overwrite: ow, note: note});
  if (!res.ok) {
    alert(res.error || '启动采集失败');
  } else {
    document.getElementById('chk_ow').checked = false;
  }
  pollStatus();
}

async function triggerCapture(modeKey) {
  const st = document.getElementById('st_input').value.trim();
  const note = document.getElementById('note_input').value.trim();
  const ow = document.getElementById('chk_ow').checked;
  const res = await postJson('/api/capture', {station: st, capture_mode: modeKey, overwrite: ow, note: note});
  if (!res.ok) {
    alert(res.error || '启动采集失败');
  } else {
    document.getElementById('chk_ow').checked = false;
  }
  pollStatus();
}

function nextPosName(sts) {
  let mx = 0;
  for (const s of sts) {
    const m = /^pos_(\d+)/.exec(s.station);
    if (m) mx = Math.max(mx, parseInt(m[1], 10));
  }
  return 'pos_' + String(mx + 1).padStart(2, '0');
}

async function pollStatus() {
  if (polling) return;
  polling = true;
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    const d = await r.json();

    const cam = d.camera || {};
    const pCam = document.getElementById('p_cam');
    pCam.textContent = cam.connected ? `LF: ${cam.fps}fps | ${cam.exp_ms}ms | TEC ${cam.sensor_temp_c ?? '--'}C` : `LF: 未连接 (${cam.error || ''})`;
    pCam.className = 'pill ' + (cam.connected ? 'ok' : 'err');
    document.getElementById('lf_stat').textContent = `预览 max=${cam.p99_adu ?? '--'} | sat=${cam.sat_pct ?? '--'}% | mean=${cam.mean_adu ?? '--'}`;

    const lid = d.lidar || {};
    const pLid = document.getElementById('p_lid');
    pLid.textContent = lid.scanning ? `LiDAR: ${lid.fps}fps | ${lid.power_pct}%` : `LiDAR: ${lid.connected ? '待机' : '连接中'}`;
    pLid.className = 'pill ' + (lid.scanning ? 'ok' : 'warn');
    const ls = lid.laser_status || {};
    document.getElementById('lid_stat').textContent = `T_laser=${ls.laser_temp_c ?? '--'}C | T_board=${ls.board_temp_c ?? '--'}C`;

    const m = d.motors || {};
    const pMot = document.getElementById('p_mot');
    pMot.textContent = `Zoom=${m.zoom ?? '--'} | Focus=${m.focus ?? '--'}`;
    pMot.className = 'pill ok';

    const dirParts = (d.session_dir || '').split(/[/\\]/);
    document.getElementById('p_dir').textContent = dirParts[dirParts.length - 1] || '--';

    const j = d.job || {};
    const banner = document.getElementById('job_banner');
    banner.className = 'banner ' + (j.running ? 'running' : (j.phase === 'done' ? 'done' : (j.phase === 'error' ? 'error' : '')));
    document.getElementById('job_msg').textContent = j.message || '就绪';
    const pct = j.total_steps > 0 ? Math.round((j.step_idx / j.total_steps) * 100) : (j.phase === 'done' ? 100 : 0);
    document.getElementById('job_bar').style.width = (j.running ? Math.max(8, pct) : (j.phase === 'done' ? 100 : 0)) + '%';

    const busy = !!j.running;
    document.getElementById('btn_multi').disabled = busy;
    document.getElementById('btn_fixed').disabled = busy;
    document.querySelectorAll('button.fbtn').forEach(b => b.disabled = busy);

    const sts = d.stations || [];
    if (!initFocusLoaded && Array.isArray(d.default_focus_list) && d.default_focus_list.length > 0) {
      initFocusLoaded = true;
      defaultFocusList = d.default_focus_list;
      document.getElementById('focus_list_input').value = defaultFocusList.join(',');
      const lbls = ['近翼', '25m白场', '近过渡', '45m白场', '过渡', '远焦白场', '百米白场', '远翼', '无穷远白场'];
      const picks = defaultFocusList.length >= 9 ? [1, 3, 5, 6, 8] : defaultFocusList.map((_, i) => i);
      document.getElementById('focus_preset_btns').innerHTML = picks.map(i =>
        `<button class="fbtn" onclick="moveFocus(${defaultFocusList[i]})">${defaultFocusList[i]} (${lbls[i] || ''})</button>`
      ).join(' ');
    }
    if (d.ui_mode === 'ranging' && sts.length !== lastStationCount && !busy) {
      lastStationCount = sts.length;
      document.getElementById('st_input').value = nextPosName(sts);
      document.getElementById('note_input').value = '';
    }

    const tb = document.getElementById('st_tbody');
    if (sts.length === 0) {
      tb.innerHTML = '<tr><td colspan="7" style="color:var(--muted);">尚无已采站位</td></tr>';
    } else {
      tb.innerHTML = sts.map(s => {
        const fl = (s.focus_list || []).length === 1 ? `f=${s.focus_list[0]}` : `${s.n_steps}步`;
        return `
        <tr>
          <td><b>${s.station}</b></td>
          <td>${s.mode} (${fl})</td>
          <td>${s.z_apd2_med_m ?? '--'}</td>
          <td>${s.lidar_pts}</td>
          <td>${s.max_adu}</td>
          <td>${s.worst_gmad}/${s.worst_tmad}${s.total_retries > 0 ? ' (r' + s.total_retries + ')' : ''}</td>
          <td><a class="qalink" href="${s.qa_url}" target="_blank">看QA</a></td>
        </tr>`;
      }).join('');
    }
  } catch (e) {
    document.getElementById('job_msg').textContent = '状态轮询异常: ' + e;
  } finally {
    polling = false;
  }
}

setInterval(pollStatus, 600);
pollStatus();
</script>
</body>
</html>
"""


app_inst: FovLidarViewerApp | None = None
httpd_inst: http.server.HTTPServer | None = None


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_jpg(self, jpg: bytes | None) -> None:
        if not jpg:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(jpg)))
        self.end_headers()
        self.wfile.write(jpg)

    def _stream_mjpg(self, get_cond_and_frame) -> None:
        self.send_response(200)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last_seq = -1
        try:
            while True:
                cond, seq_fn, jpg_fn, stop_ev = get_cond_and_frame()
                with cond:
                    cond.wait_for(lambda: seq_fn() != last_seq or stop_ev.is_set(), timeout=1.0)
                    if stop_ev.is_set():
                        break
                    cur_seq = seq_fn()
                    jpg = jpg_fn()
                    if cur_seq == last_seq or not jpg:
                        continue
                    last_seq = cur_seq
                hdr = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(hdr)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_GET(self) -> None:
        assert app_inst is not None
        p = self.path.split("?", 1)[0]
        if p == "/":
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif p == "/stream/lf.mjpg":
            self._stream_mjpg(lambda: (app_inst.cam.cond, lambda: app_inst.cam.frame_seq, lambda: app_inst.cam.latest_jpg, app_inst.cam.stop_event))
        elif p == "/stream/lidar.mjpg":
            self._stream_mjpg(lambda: (app_inst.lidar.map_cond, lambda: app_inst.lidar.map_seq, lambda: app_inst.lidar.latest_map_jpg, app_inst.lidar.stop_event))
        elif p == "/stream/lidar_rgb.mjpg":
            self._stream_mjpg(lambda: (app_inst.lidar.rgb_cond, lambda: app_inst.lidar.rgb_seq, lambda: app_inst.lidar.latest_rgb_jpg, app_inst.lidar.stop_event))
        elif p == "/snap/lf.jpg":
            self._send_jpg(app_inst.cam.latest_jpg)
        elif p == "/snap/lidar.jpg":
            self._send_jpg(app_inst.lidar.latest_map_jpg)
        elif p == "/snap/lidar_rgb.jpg":
            self._send_jpg(app_inst.lidar.latest_rgb_jpg)
        elif p == "/api/status":
            self._send_json(app_inst.status())
        elif p.startswith("/qa/"):
            st = "".join(c for c in p[4:] if c.isalnum() or c in ("-", "_"))
            qa_p = app_inst.session_dir / st / f"qa_station_{st}.jpg"
            if qa_p.exists():
                self._send_jpg(qa_p.read_bytes())
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        assert app_inst is not None
        ln = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}"
        try:
            payload = json.loads(body) if body else {}
        except Exception:
            payload = {}

        if self.path == "/api/capture":
            res = app_inst.start_capture(
                station=str(payload.get("station", "")),
                anchor_only=bool(payload.get("anchor_only", False)),
                overwrite=bool(payload.get("overwrite", False)),
                note=str(payload.get("note", "")),
                capture_mode=str(payload.get("capture_mode", "")),
                focus_steps=payload.get("focus_steps"),
            )
            self._send_json(res, code=200 if res.get("ok") else 409)
        elif self.path == "/api/park_f0":
            res = app_inst.park_f0()
            self._send_json(res, code=200 if res.get("ok") else 409)
        elif self.path == "/api/move_focus":
            res = app_inst.move_focus(int(payload.get("focus", app_inst.f0_step)))
            self._send_json(res, code=200 if res.get("ok") else 409)
        elif self.path in ("/api/camera", "/api/lidar"):
            if app_inst.cap_lock.locked():
                self._send_json({"ok": False, "error": "采集中锁定参数"}, code=409)
                return
            if self.path == "/api/camera":
                if "exp_ms" in payload:
                    ms = int(payload["exp_ms"])
                    if ms in (10, 20, 30, 40, 50, 80, 100):
                        with app_inst.cam.lock:
                            app_inst.cam.pending_exp_ms = ms
                if "gain_mult" in payload:
                    gm = int(payload["gain_mult"])
                    if gm in (1, 2, 4):
                        app_inst.cam.gain_shift = {1: 4, 2: 3, 4: 2}[gm]
                if "fov_guides" in payload:
                    app_inst.cam.show_fov_guides = bool(payload["fov_guides"])
                self._send_json({"ok": True})
            elif self.path == "/api/lidar":
                if "mode" in payload and payload["mode"] in ("intensity", "depth", "apd"):
                    app_inst.lidar.display_mode = payload["mode"]
                if "power_pct" in payload:
                    app_inst.lidar.set_power(int(payload["power_pct"]))
                self._send_json({"ok": True})
        elif self.path == "/api/shutdown":
            self._send_json({"ok": True})

            def _stop():
                time.sleep(0.15)
                app_inst.shutdown()
                if httpd_inst is not None:
                    httpd_inst.shutdown()

            threading.Thread(target=_stop, daemon=True).start()
        else:
            self.send_error(404)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    global app_inst, httpd_inst
    parser = argparse.ArgumentParser(description="Interactive FoV / Corridor Ranging + LiDAR Sync Capture Web Viewer")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--session-dir", type=str, default="")
    parser.add_argument("--mode", type=str, default="fov", choices=["fov", "ranging"])
    parser.add_argument("--mla-block", type=int, default=13, choices=[9, 13])
    parser.add_argument("--no-flip180", action="store_true")
    parser.add_argument("--exp-ms", type=int, default=30)
    parser.add_argument("--lidar-power", type=int, default=35)
    parser.add_argument("--zoom", type=int, default=None)
    parser.add_argument("--f0", type=int, default=None)
    parser.add_argument("--default-focuses", type=str, default="", help="Comma-separated default multi-focus list")
    parser.add_argument("--z-min", type=float, default=25.0)
    parser.add_argument("--z-max", type=float, default=36.0)
    parser.add_argument("--depth-max", type=float, default=45.0)
    args = parser.parse_args()

    default_flist = [int(x) for x in args.default_focuses.split(",") if x.strip()] if args.default_focuses else None
    if args.session_dir:
        sdir = pathlib.Path(args.session_dir)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"corridor_range_45m_{args.mla_block}x{args.mla_block}" if args.mode == "ranging" else f"board2_fov_lidar_30m_{args.mla_block}x{args.mla_block}"
        sdir = pathlib.Path(rf"D:\20261130\{prefix}_{ts}")

    app_inst = FovLidarViewerApp(
        session_dir=sdir,
        exp_ms=args.exp_ms,
        lidar_power=args.lidar_power,
        zoom_step=args.zoom,
        f0_step=args.f0,
        mode=args.mode,
        z_min_m=args.z_min,
        z_max_m=args.z_max,
        depth_max_m=args.depth_max,
        mla_block=args.mla_block,
        flip180=(not args.no_flip180),
        default_focus_list=default_flist,
    )
    httpd_inst = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Sync Viewer READY ({args.mode}, {args.mla_block}x{args.mla_block}, flip180={not args.no_flip180}) at http://127.0.0.1:{args.port} | session={sdir}", flush=True)
    try:
        httpd_inst.serve_forever()
    finally:
        app_inst.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
