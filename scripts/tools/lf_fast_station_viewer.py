"""Minimalist capture-only multi-station fast Viewer for MARS-6500 (9x9 / 13x13) + Titan M1-R LiDAR.

Designed specifically for rapid multi-station corridor sweeps (e.g. 100 m -> 30 m):
  - ZERO heavy offline ECC / plotting during capture: flashes green immediately once flushed (~1-2 s).
  - One-click per-station capture (auto-incrementing ST01, ST02, ...):
      * 15 s (configurable 5-60 s) lossless uint16 Far & Near ROI RAW stacks (roi_far_u16.npz, roi_near_u16.npz)
      * 3 full-frame 65MP Mono12 reference TIFFs (start / mid / end, atomic write)
      * 3 fresh Titan M1-R LiDAR frames (lidar_frames.npz in RH meters + lidar_rgb.jpg)
      * Motor steps & housing temperatures + camera TEC temperature + timestamps (station_meta.json + capture_note.txt)
  - Minimalist fool-proof live UI:
      * Draggable red FAR ROI & blue NEAR ROI on upright center view
      * Live green/red saturation guards (Far sat = 0, Near sat = 0)
      * Live camera fps / exp / TEC temp / motors & LiDAR map + APD2 point count
      * One-click Capture (or Spacebar), Undo Last Station, and station ledger table

Usage (P16Gen2):
  python lf_fast_station_viewer.py --port 8769 --exp-ms 30 --out-dir D:\\20261202\\4f_fast_sweep

Usage (local mock verification):
  python lf_fast_station_viewer.py --mock --port 8779 --out-dir runs\\_mock_fast_viewer
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import shutil
import sys
import threading
import time
import traceback
from typing import Any

import cv2
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

import lf_turbulence_core as core  # noqa: E402
from lf_common.io import (  # noqa: E402
    write_capture_note,
    write_json_atomic,
    write_tiff_u16_atomic,
)
from lf_common.rig import read_motors_readonly  # noqa: E402
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg,
    send_html,
    send_json,
    stream_mjpg,
)
from lf_turbulence_viewer import (  # noqa: E402
    DEFAULT_ASSETS,
    PREVIEW_H,
    PREVIEW_W,
    TurbulenceSourceWorker,
    _encode_jpg,
    _find_best_dark,
)


# =============================================================================
# 1. LiDAR Adapter (Real Titan M1-R via lf_lidar_viewer.LidarWorker or Mock)
# =============================================================================
def _placeholder_jpg(w: int, h: int, text: str) -> bytes:
    return make_placeholder_jpg(w, h, text)


class MockLidarWorker:
    """Deterministic mock LiDAR worker for local end-to-end verification."""

    def __init__(self, init_power: int = 45, depth_max_m: float = 125.0):
        self.lock = threading.Lock()
        self.raw_cond = threading.Condition()
        self.map_cond = threading.Condition()
        self.rgb_cond = threading.Condition()
        self.stop_event = threading.Event()
        self.connected = True
        self.scanning = True
        self.fps = 5.0
        self.power_pct = init_power
        self.last_error = ""
        self.latest_raw_seq = 0
        self.latest_raw_buf = None
        self.latest_map_jpg = _placeholder_jpg(480, 240, "MOCK Titan M1-R (5 Hz)")
        self.latest_rgb_jpg = _placeholder_jpg(480, 270, "MOCK LiDAR RGB")
        self.map_seq = 1
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        rng = np.random.default_rng(1234)
        while not self.stop_event.is_set():
            time.sleep(0.2)
            # Generate 400 synthetic APD2 points at ~100 m
            n = 400
            x = rng.normal(0.0, 0.25, n)
            y = rng.normal(0.0, 0.25, n)
            z = rng.normal(100.0, 0.03, n)
            apd = np.full(n, 2, dtype=np.uint8)
            inten = rng.integers(80, 160, n, dtype=np.uint8)
            row = rng.integers(300, 420, n, dtype=np.uint16)
            col = rng.integers(850, 980, n, dtype=np.uint16)
            pkt = {"x": x, "y": y, "z": z, "apd": apd, "intensity": inten, "row": row, "col": col, "t_unix": time.time()}
            with self.raw_cond:
                self.latest_raw_seq += 1
                self.latest_raw_buf = pkt
                self.raw_cond.notify_all()
            img = np.full((240, 480, 3), 20, dtype=np.uint8)
            cv2.putText(img, f"MOCK LIDAR APD2={n} pts Z~100.0m seq={self.latest_raw_seq}", (14, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 230, 140), 1, cv2.LINE_AA)
            with self.map_cond:
                self.latest_map_jpg = _encode_jpg(img, quality=80)
                self.map_seq += 1
                self.map_cond.notify_all()

    def grab_fresh_frames(self, n_frames: int = 3, timeout_s: float = 10.0) -> tuple[list[dict[str, Any]], bytes | None]:
        out: list[dict[str, Any]] = []
        deadline = time.time() + timeout_s
        with self.raw_cond:
            last_seq = self.latest_raw_seq
        while len(out) < n_frames and time.time() < deadline:
            with self.raw_cond:
                if self.latest_raw_seq == last_seq:
                    self.raw_cond.wait(timeout=max(0.05, deadline - time.time()))
                if self.latest_raw_seq > last_seq and self.latest_raw_buf is not None:
                    last_seq = self.latest_raw_seq
                    out.append(self.latest_raw_buf)
        with self.rgb_cond:
            rgb = self.latest_rgb_jpg
        return out, rgb

    def status(self) -> dict[str, Any]:
        with self.raw_cond:
            seq = self.latest_raw_seq
            n_apd2 = int(len(self.latest_raw_buf["z"])) if self.latest_raw_buf is not None else 0
        return {
            "enabled": True,
            "connected": self.connected,
            "scanning": self.scanning,
            "fps": self.fps,
            "power_pct": self.power_pct,
            "seq": seq,
            "apd2_pts": n_apd2,
            "error": self.last_error,
        }

    def shutdown(self) -> None:
        self.stop_event.set()
        with self.raw_cond:
            self.raw_cond.notify_all()
        with self.map_cond:
            self.map_cond.notify_all()


class RealLidarAdapter:
    """Thin wrapper over lf_lidar_viewer.LidarWorker for fast 3-frame RH point cloud capture."""

    def __init__(self, init_power: int = 45, depth_max_m: float = 125.0):
        import lf_lidar_viewer as lv  # type: ignore

        self._lv = lv
        self._w = lv.LidarWorker(init_power=init_power, depth_max_m=depth_max_m, auto_start=True)
        self._last_apd2_pts = 0
        self._last_seq_checked = -1

    def _decode_buf(self, buf: bytes, ts: float) -> dict[str, Any]:
        pts = np.frombuffer(buf, dtype=self._lv.NEUV_DTYPE)
        return {
            "x": -pts["x"].astype(np.float64) / 1000.0,
            "y": pts["y"].astype(np.float64) / 1000.0,
            "z": pts["z"].astype(np.float64) / 1000.0,
            "apd": pts["apd_id"].copy(),
            "intensity": pts["intensity"].copy(),
            "row": pts["row"].copy(),
            "col": pts["col"].copy(),
            "t_unix": float(ts),
        }

    def grab_fresh_frames(self, n_frames: int = 3, timeout_s: float = 12.0) -> tuple[list[dict[str, Any]], bytes | None]:
        out: list[dict[str, Any]] = []
        deadline = time.time() + timeout_s
        with self._w.raw_cond:
            last_seq = self._w.latest_raw_seq
        while len(out) < n_frames and time.time() < deadline:
            with self._w.raw_cond:
                if self._w.latest_raw_seq == last_seq:
                    self._w.raw_cond.wait(timeout=max(0.05, deadline - time.time()))
                if self._w.latest_raw_seq > last_seq and self._w.latest_raw_buf is not None:
                    last_seq = self._w.latest_raw_seq
                    buf = self._w.latest_raw_buf
                    ts = self._w.latest_raw_ts or time.time()
                    out.append(self._decode_buf(buf, ts))
        with self._w.rgb_cond:
            rgb = self._w.latest_rgb_jpg
        return out, rgb

    def iter_map_mjpeg(self, stop_event: threading.Event):
        last_seq = -1
        while not stop_event.is_set():
            with self._w.map_cond:
                while self._w.map_seq == last_seq and not stop_event.is_set():
                    self._w.map_cond.wait(timeout=1.0)
                last_seq = self._w.map_seq
                jpg = self._w.latest_map_jpg
            if jpg:
                yield jpg

    def status(self) -> dict[str, Any]:
        with self._w.raw_cond:
            seq = self._w.latest_raw_seq
            buf = self._w.latest_raw_buf
        if seq != self._last_seq_checked and buf is not None:
            pts = np.frombuffer(buf, dtype=self._lv.NEUV_DTYPE)
            m2 = (pts["apd_id"] == 2) & (pts["z"] > 1000) & (pts["z"] < 130000)
            self._last_apd2_pts = int(np.count_nonzero(m2))
            self._last_seq_checked = seq
        with self._w.lock:
            return {
                "enabled": True,
                "connected": self._w.connected,
                "scanning": self._w.scanning,
                "fps": self._w.fps,
                "power_pct": self._w.power_pct,
                "seq": seq,
                "apd2_pts": self._last_apd2_pts,
                "error": self._w.last_error,
            }

    def shutdown(self) -> None:
        self._w.shutdown()


def read_motors_snapshot(mock: bool = False) -> dict[str, Any]:
    if mock:
        res = read_motors_readonly(mock=True)
        if res.get("ok"):
            m = res.get("motors") or {}
            zm = m.get("zoom") or {}
            fm = m.get("focus") or {}
            return {
                "zoom_pos": zm.get("pos", 23900),
                "focus_pos": fm.get("pos", 32850),
                "zoom_temp_c": zm.get("temp_c", 24.4),
                "focus_temp_c": fm.get("temp_c", 26.6),
            }
        return {"zoom_pos": 23900, "focus_pos": 32850, "zoom_temp_c": 24.4, "focus_temp_c": 26.6}
    res = read_motors_readonly(mock=False)
    if not res.get("ok"):
        return {}
    m = res.get("motors") or {}
    zm = m.get("zoom") or {}
    fm = m.get("focus") or {}
    return {
        "zoom_pos": zm.get("pos"),
        "focus_pos": fm.get("pos"),
        "zoom_temp_c": zm.get("temp_c"),
        "focus_temp_c": fm.get("temp_c"),
    }


# =============================================================================
# 2. Fast Station Capture App (Zero Heavy Offline Processing)
# =============================================================================
class FastStationApp:
    def __init__(
        self,
        out_root: pathlib.Path,
        exp_ms: int = 30,
        duration_s: float = 15.0,
        lidar_frames: int = 3,
        lidar_power: int = 45,
        enable_lidar: bool = True,
        mock: bool = False,
        init_far_roi: tuple[int, int, int, int] | None = None,
        init_near_roi: tuple[int, int, int, int] | None = None,
    ):
        self.out_root = out_root
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.mock = bool(mock)

        self.cam = TurbulenceSourceWorker(exp_ms=exp_ms, mock=mock, mock_mode="turbulence")
        self.lidar: Any = None
        if enable_lidar:
            if mock:
                self.lidar = MockLidarWorker(init_power=lidar_power)
            else:
                try:
                    self.lidar = RealLidarAdapter(init_power=lidar_power, depth_max_m=125.0)
                except Exception as ex:
                    print(f"[WARN] LiDAR init failed, continuing LF-only: {ex}", flush=True)
                    self.lidar = None

        self.lat: core.UnifiedLattice | None = None
        self.white_net_f32: np.ndarray | None = None
        self.white_src = "none"
        self.dark_f32: np.ndarray | float = 94.5
        self.dark_src = "scalar"
        self._dark_loaded_exp = -1
        self.dark_dir_active: pathlib.Path | None = None

        self.init_far_roi = init_far_roi
        self.init_near_roi = init_near_roi
        self.far_roi: tuple[int, int, int, int] | None = None
        self.near_roi: tuple[int, int, int, int] | None = None
        self.default_duration_s = float(duration_s)
        self.lidar_frames_n = int(lidar_frames)

        # Live preview state
        self._jpg_cond = threading.Condition()
        self._live_jpg: bytes | None = make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting camera...")
        self._jpg_seq = 0
        self._far_sat_now = 0
        self._near_sat_now = 0
        self._far_max_adu = 0
        self._near_max_adu = 0
        self._motors_cache: dict[str, Any] = read_motors_snapshot(mock=mock)

        # Capture state & station ledger
        self.cap_state = "idle"  # idle | capturing | saving
        self.cap_progress: dict[str, Any] = {}
        self.cap_error = ""
        self.last_saved_msg = ""
        self.stations: list[dict[str, Any]] = []
        self.next_station_idx = 1
        self._scan_existing_stations()

        self._live_thread = threading.Thread(target=self._live_loop, daemon=True)
        self._live_thread.start()

    def _scan_existing_stations(self) -> None:
        max_idx = 0
        found: list[dict[str, Any]] = []
        for p in sorted(self.out_root.iterdir()):
            if not p.is_dir() or p.name.startswith("_"):
                continue
            meta_p = p / "station_meta.json"
            if meta_p.is_file():
                try:
                    m = json.loads(meta_p.read_text(encoding="utf-8"))
                    sid = str(m.get("station_id", ""))
                    if sid.startswith("ST") and sid[2:].isdigit():
                        max_idx = max(max_idx, int(sid[2:]))
                    found.append({
                        "folder": p.name,
                        "station_id": sid or p.name[:4],
                        "created_at": m.get("created_at", ""),
                        "note": m.get("note", ""),
                        "n_lf_frames": m.get("n_lf_frames", 0),
                        "duration_s": m.get("duration_s", 0.0),
                        "far_sat_max": m.get("far_sat_px_max", 0),
                        "near_sat_max": m.get("near_sat_px_max", 0),
                        "lidar_frames": m.get("lidar_n_frames", 0),
                        "lidar_apd2_pts": m.get("lidar_apd2_pts_total", 0),
                        "sensor_temp_c": m.get("sensor_temp_c_start_end", [None, None])[-1],
                        "motors": m.get("motors", {}),
                    })
                except Exception:
                    pass
        self.stations = found[-40:]
        self.next_station_idx = max_idx + 1

    def _ensure_assets(self, raw_hw: tuple[int, int]) -> None:
        cam_st = self.cam.status()
        prof = core.profile_for_sn(cam_st["sn"], fallback_mla=cam_st["mla_n"])
        exp_now = int(cam_st["exp_ms"])

        if self.lat is None:
            defaults = DEFAULT_ASSETS.get(prof.sn, {})
            if not self.cam.mock:
                for cand in defaults.get("centers", []):
                    cp = pathlib.Path(cand)
                    if cp.is_file():
                        try:
                            lc = core.UnifiedLattice(np.load(cp), prof, source_label=cp.name)
                            if float(lc.cy.max()) < raw_hw[0] and float(lc.cx.max()) < raw_hw[1]:
                                self.lat = lc
                                break
                        except Exception:
                            pass
                for cand in defaults.get("white", []):
                    wp = pathlib.Path(cand)
                    if wp.is_file():
                        try:
                            w_arr = np.load(wp).astype(np.float32)
                            if w_arr.shape == raw_hw:
                                self.white_net_f32 = w_arr
                                self.white_src = wp.name
                                break
                        except Exception:
                            pass
                for cand in defaults.get("dark_dir", []):
                    if pathlib.Path(cand).exists():
                        self.dark_dir_active = pathlib.Path(cand)
                        break
            if self.lat is None:
                self.lat = core.UnifiedLattice.nominal(raw_hw, prof)

            if self.init_far_roi is not None:
                self.far_roi = self.lat.clamp_roi(self.init_far_roi)
            else:
                cy, cx = self.lat.nr // 2, self.lat.nc // 2
                self.far_roi = self.lat.clamp_roi((cy - 55, cy + 55, cx - 55, cx + 55))
            if self.init_near_roi is not None:
                self.near_roi = self.lat.clamp_roi(self.init_near_roi)

        if self._dark_loaded_exp != exp_now:
            df, dsrc = _find_best_dark(self.dark_dir_active, exp_now, prof.default_dark_adu)
            if isinstance(df, np.ndarray) and df.shape != raw_hw:
                df, dsrc = float(prof.default_dark_adu), f"scalar_{prof.default_dark_adu:.1f}"
            self.dark_f32 = df
            self.dark_src = dsrc
            self._dark_loaded_exp = exp_now

    def _live_loop(self) -> None:
        last_id = 0
        while not self.stop_event.is_set():
            raw, ts, fid = self.cam.wait_next_frame(last_id, timeout=1.0)
            if raw is None:
                continue
            last_id = fid
            try:
                self._ensure_assets((raw.shape[0], raw.shape[1]))
                lat = self.lat
                if lat is None:
                    continue
                with self.lock:
                    far_roi = self.far_roi
                    near_roi = self.near_roi
                    dark_f32 = self.dark_f32

                # Lightweight center-view preview only (zero ECC!)
                ctr = lat.decode_center_view_full(raw, dark_f32=dark_f32)
                p_lo = float(np.percentile(ctr, 1.0))
                p_hi = max(float(np.percentile(ctr, 99.5)), p_lo + 50.0)
                u8 = np.clip((ctr - p_lo) / (p_hi - p_lo) * 255.0, 0, 255).astype(np.uint8)
                disp = cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)

                sx = PREVIEW_W / float(lat.nc)
                sy = PREVIEW_H / float(lat.nr)
                far_sat = near_sat = far_max = near_max = 0
                if far_roi is not None:
                    rb = lat.roi_raw_box(far_roi, (raw.shape[0], raw.shape[1]))
                    rc = raw[rb[0] : rb[1], rb[2] : rb[3]]
                    far_sat = int(np.count_nonzero(rc >= 4090))
                    far_max = int(rc.max()) if rc.size else 0
                    y0, y1, x0, x1 = far_roi
                    col = (45, 45, 235) if far_sat == 0 else (0, 0, 255)
                    cv2.rectangle(disp, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), col, 2)
                    cv2.putText(disp, f"FAR {x1-x0}x{y1-y0} max={far_max}", (int(x0 * sx) + 3, max(16, int(y0 * sy) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
                if near_roi is not None:
                    rb = lat.roi_raw_box(near_roi, (raw.shape[0], raw.shape[1]))
                    rc = raw[rb[0] : rb[1], rb[2] : rb[3]]
                    near_sat = int(np.count_nonzero(rc >= 4090))
                    near_max = int(rc.max()) if rc.size else 0
                    y0, y1, x0, x1 = near_roi
                    col = (235, 115, 30) if near_sat == 0 else (0, 0, 255)
                    cv2.rectangle(disp, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), col, 2)
                    cv2.putText(disp, f"NEAR {x1-x0}x{y1-y0} max={near_max}", (int(x0 * sx) + 3, max(16, int(y0 * sy) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)

                jpg = encode_jpg(disp, quality=84)
                with self._jpg_cond:
                    self._live_jpg = jpg
                    self._far_sat_now = far_sat
                    self._near_sat_now = near_sat
                    self._far_max_adu = far_max
                    self._near_max_adu = near_max
                    self._jpg_seq += 1
                    self._jpg_cond.notify_all()
            except Exception:
                traceback.print_exc()
                time.sleep(0.2)

    def set_roi(self, which: str, box: list[int] | None) -> dict[str, Any]:
        with self.lock:
            if self.cap_state != "idle":
                return {"ok": False, "error": "采集中锁定 ROI"}
            if self.lat is None:
                return {"ok": False, "error": "相机未就绪"}
            if which == "far":
                if not box or len(box) != 4:
                    return {"ok": False, "error": "far ROI 需 4 坐标"}
                self.far_roi = self.lat.clamp_roi(tuple(int(v) for v in box))
            elif which == "near":
                self.near_roi = None if box is None else self.lat.clamp_roi(tuple(int(v) for v in box))
            else:
                return {"ok": False, "error": f"未知 ROI: {which}"}
            return {"ok": True, "far_roi": list(self.far_roi) if self.far_roi else None, "near_roi": list(self.near_roi) if self.near_roi else None}

    def set_config(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.cap_state != "idle":
                return {"ok": False, "error": "采集中锁定配置"}
        if "exp_ms" in body:
            self.cam.request_exposure(int(body["exp_ms"]))
        if "duration_s" in body:
            with self.lock:
                self.default_duration_s = max(2.0, min(120.0, float(body["duration_s"])))
        if "lidar_frames" in body:
            with self.lock:
                self.lidar_frames_n = max(0, min(10, int(body["lidar_frames"])))
        return {"ok": True}

    def start_capture(self, duration_s: float | None = None, note: str = "") -> dict[str, Any]:
        with self.lock:
            if self.cap_state != "idle":
                return {"ok": False, "error": f"当前忙: {self.cap_state}"}
            if self.lat is None or self.far_roi is None:
                return {"ok": False, "error": "相机或 Far ROI 未就绪"}
            dur = max(2.0, min(120.0, float(duration_s if duration_s is not None else self.default_duration_s)))
            sid = f"ST{self.next_station_idx:02d}"
            clean_note = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in (note or "").strip())[:32]
            self.cap_state = "capturing"
            self.cap_error = ""
            self.cap_progress = {"station_id": sid, "captured": 0, "elapsed_s": 0.0, "target_s": dur, "note": clean_note}

        th = threading.Thread(target=self._capture_worker, args=(sid, dur, clean_note), daemon=True)
        th.start()
        return {"ok": True, "station_id": sid}

    def _capture_worker(self, sid: str, duration_s: float, clean_note: str) -> None:
        tmp_dir: pathlib.Path | None = None
        try:
            with self.lock:
                lat = self.lat
                far_roi = self.far_roi
                near_roi = self.near_roi
                white_src = self.white_src
                dark_src = self.dark_src
                lidar_n = self.lidar_frames_n
            if lat is None or far_roi is None:
                raise RuntimeError("Lattice or Far ROI is not initialized")

            cam_st = self.cam.status()
            raw_hw = tuple(int(v) for v in cam_st["raw_hw"])
            far_rbox = lat.roi_raw_box(far_roi, raw_hw)
            near_rbox = lat.roi_raw_box(near_roi, raw_hw) if near_roi is not None else None

            # Launch concurrent LiDAR 3-frame grab so zero extra wait time!
            lidar_box: dict[str, Any] = {"frames": [], "rgb": None, "err": ""}
            lidar_th: threading.Thread | None = None
            if self.lidar is not None and lidar_n > 0:
                def _grab_l():
                    try:
                        fr, rgb = self.lidar.grab_fresh_frames(n_frames=lidar_n, timeout_s=max(10.0, duration_s))
                        lidar_box["frames"] = fr
                        lidar_box["rgb"] = rgb
                    except Exception as ex:
                        lidar_box["err"] = str(ex)
                lidar_th = threading.Thread(target=_grab_l, daemon=True)
                lidar_th.start()

            ref_start: np.ndarray | None = None
            ref_mid: np.ndarray | None = None
            ref_end: np.ndarray | None = None
            far_crops: list[np.ndarray] = []
            near_crops: list[np.ndarray] = []
            t_list: list[float] = []
            temp_list: list[float | None] = []
            far_sat_max = 0
            near_sat_max = 0

            t0 = time.time()
            with self.cam.lock:
                last_fid = self.cam._latest_id
            while (time.time() - t0) < duration_s and not self.stop_event.is_set():
                raw, ts, fid = self.cam.wait_next_frame(last_fid, timeout=2.0)
                if raw is None:
                    continue
                last_fid = fid
                el = time.time() - t0
                if ref_start is None:
                    ref_start = raw.copy()
                if ref_mid is None and el >= 0.48 * duration_s:
                    ref_mid = raw.copy()
                ref_end = raw

                fc = raw[far_rbox[0] : far_rbox[1], far_rbox[2] : far_rbox[3]].copy()
                far_crops.append(fc)
                far_sat_max = max(far_sat_max, int(np.count_nonzero(fc >= 4090)))
                if near_rbox is not None:
                    nc = raw[near_rbox[0] : near_rbox[1], near_rbox[2] : near_rbox[3]].copy()
                    near_crops.append(nc)
                    near_sat_max = max(near_sat_max, int(np.count_nonzero(nc >= 4090)))
                t_list.append(ts)
                temp_list.append(self.cam.sensor_temp_c)
                with self.lock:
                    self.cap_progress["captured"] = len(far_crops)
                    self.cap_progress["elapsed_s"] = round(el, 1)

            if len(far_crops) < 3 or ref_start is None or ref_end is None:
                raise RuntimeError(f"有效帧数不足 ({len(far_crops)})")
            ref_end_copy = ref_end.copy()
            ref_fulls = [ref_start, ref_mid if ref_mid is not None else ref_start, ref_end_copy]

            with self.lock:
                self.cap_state = "saving"

            if lidar_th is not None:
                lidar_th.join(timeout=6.0)

            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = f"_{clean_note}" if clean_note else ""
            final_name = f"{sid}_{stamp}{suffix}"
            tmp_dir = self.out_root / f"_tmp_{final_name}"
            final_dir = self.out_root / final_name
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            # 1. Write 3 full 65MP reference TIFFs (start / mid / end)
            for i, rf in enumerate(ref_fulls):
                write_tiff_u16_atomic(tmp_dir / f"ref_full_{i:02d}.tiff", rf)

            # 2. Write lossless 16-bit Far & Near ROI stacks
            t_arr = np.asarray(t_list, dtype=np.float64)
            np.savez(
                tmp_dir / "roi_far_u16.npz",
                roi_u16=np.stack(far_crops, axis=0),
                raw_box=np.asarray(far_rbox, dtype=np.int32),
                roi_box=np.asarray(far_roi, dtype=np.int32),
                t_unix=t_arr,
            )
            if near_crops and near_roi is not None and near_rbox is not None:
                np.savez(
                    tmp_dir / "roi_near_u16.npz",
                    roi_u16=np.stack(near_crops, axis=0),
                    raw_box=np.asarray(near_rbox, dtype=np.int32),
                    roi_box=np.asarray(near_roi, dtype=np.int32),
                    t_unix=t_arr,
                )

            # 3. Write 3 LiDAR frames (RH meters) + RGB snapshot
            lframes = lidar_box["frames"]
            lidar_apd2_total = 0
            if lframes:
                xs, ys, zs, apds, intens, rows, cols, fidx, lts = [], [], [], [], [], [], [], [], []
                for k, lf in enumerate(lframes):
                    n_p = len(lf["z"])
                    xs.append(lf["x"]); ys.append(lf["y"]); zs.append(lf["z"])
                    apds.append(lf["apd"]); intens.append(lf["intensity"])
                    rows.append(lf["row"]); cols.append(lf["col"])
                    fidx.append(np.full(n_p, k, dtype=np.uint8))
                    lts.append(lf["t_unix"])
                X = np.concatenate(xs); Y = np.concatenate(ys); Z = np.concatenate(zs)
                APD = np.concatenate(apds)
                lidar_apd2_total = int(np.count_nonzero((APD == 2) & (Z > 1.0) & (Z < 130.0)))
                np.savez_compressed(
                    tmp_dir / "lidar_frames.npz",
                    x=X, y=Y, z=Z, apd=APD,
                    intensity=np.concatenate(intens),
                    row=np.concatenate(rows),
                    col=np.concatenate(cols),
                    frame_idx=np.concatenate(fidx),
                    frame_t_unix=np.asarray(lts, dtype=np.float64),
                )
            if lidar_box["rgb"]:
                (tmp_dir / "lidar_rgb.jpg").write_bytes(lidar_box["rgb"])

            # 4. Read motors once at station end
            motors = read_motors_snapshot(mock=self.mock)
            with self.lock:
                self._motors_cache = motors

            dur_actual = round(float(t_arr[-1] - t_arr[0]), 2)
            meta = {
                "station_id": sid,
                "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "note": clean_note,
                "camera_sn": lat.profile.sn,
                "camera_name": lat.profile.name,
                "mla_n": lat.profile.mla_n,
                "flip180": lat.profile.flip180,
                "exposure_ms": cam_st["exp_ms"],
                "black_level": 80.0,
                "gain_db": 0.0,
                "sensor_temp_c_start_end": [temp_list[0], temp_list[-1]],
                "n_lf_frames": len(far_crops),
                "duration_s": dur_actual,
                "far_roi_box": list(far_roi),
                "far_raw_box": list(far_rbox),
                "near_roi_box": list(near_roi) if near_roi else None,
                "near_raw_box": list(near_rbox) if near_rbox else None,
                "far_sat_px_max": far_sat_max,
                "near_sat_px_max": near_sat_max,
                "lidar_n_frames": len(lframes),
                "lidar_apd2_pts_total": lidar_apd2_total,
                "lidar_error": lidar_box["err"],
                "motors": motors,
                "lattice_source": lat.source_label,
                "white_src": white_src,
                "dark_src": dark_src,
                "mock": self.mock,
            }
            write_json_atomic(tmp_dir / "station_meta.json", meta, allow_nan=False)
            note_lines = [
                f"Station: {sid} ({final_name})",
                f"Note: {clean_note or 'none'} | flip180={lat.profile.flip180} | ReverseXY: False",
                f"SensorTemp: {temp_list[0]} -> {temp_list[-1]} C",
                f"Motors: {motors}",
                f"LF Burst: {len(far_crops)} frames in {dur_actual} s (3 full ref TIFFs + lossless uint16 Far/Near ROI)",
                f"Saturation max (Far/Near): {far_sat_max} / {near_sat_max} px",
                f"Far ROI: {far_roi} | Near ROI: {near_roi}",
                f"LiDAR: {len(lframes)} frames, APD2 valid pts={lidar_apd2_total}, err={lidar_box['err'] or 'none'}",
                f"Assets: lattice={lat.source_label}, white={white_src}, dark={dark_src}",
            ]
            write_capture_note(
                tmp_dir / "capture_note.txt",
                session=final_name,
                camera_model=lat.profile.name,
                camera_sn=lat.profile.sn,
                pixel_format="Mono12",
                exposure_ms=float(meta["exposure_ms"]),
                gain_db=0.0,
                black_level_sdk_units=80.0,
                lens_mla_moved="unchanged",
                extra_lines=note_lines,
                timestamp_local=meta["created_at"],
            )

            # Atomic publish
            tmp_dir.rename(final_dir)
            tmp_dir = None

            entry = {
                "folder": final_dir.name,
                "station_id": sid,
                "created_at": meta["created_at"],
                "note": clean_note,
                "n_lf_frames": len(far_crops),
                "duration_s": dur_actual,
                "far_sat_max": far_sat_max,
                "near_sat_max": near_sat_max,
                "lidar_frames": len(lframes),
                "lidar_apd2_pts": lidar_apd2_total,
                "sensor_temp_c": temp_list[-1],
                "motors": motors,
            }
            with self.lock:
                self.stations.append(entry)
                self.stations = self.stations[-40:]
                self.next_station_idx += 1
                self.last_saved_msg = f"{sid} 已落盘（{len(far_crops)}帧 / 雷达{len(lframes)}帧 / 过曝 {far_sat_max}/{near_sat_max}），可移下一站"
        except Exception as ex:
            traceback.print_exc()
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            with self.lock:
                self.cap_error = str(ex)
        finally:
            with self.lock:
                self.cap_state = "idle"

    def undo_last(self) -> dict[str, Any]:
        with self.lock:
            if self.cap_state != "idle":
                return {"ok": False, "error": "采集中不可撤销"}
            if not self.stations:
                return {"ok": False, "error": "没有可撤销的站点"}
            last = self.stations.pop()
            folder = self.out_root / last["folder"]
        trash = self.out_root / "_trash_undo"
        trash.mkdir(parents=True, exist_ok=True)
        try:
            if folder.exists():
                shutil.move(str(folder), str(trash / folder.name))
        except Exception as ex:
            with self.lock:
                self.stations.append(last)
            return {"ok": False, "error": f"撤销移动失败: {ex}"}
        with self.lock:
            self.last_saved_msg = f"已撤销 {last['station_id']}（移入 _trash_undo）"
        return {"ok": True, "undone": last["station_id"]}

    def status_payload(self) -> dict[str, Any]:
        cam_st = self.cam.status()
        lid_st = self.lidar.status() if self.lidar is not None else {"enabled": False, "connected": False, "scanning": False, "apd2_pts": 0, "error": "disabled"}
        with self._jpg_cond:
            fsat, nsat = self._far_sat_now, self._near_sat_now
            fmax, nmax = self._far_max_adu, self._near_max_adu
        with self.lock:
            lat = self.lat
            return {
                "cam": cam_st,
                "lidar": lid_st,
                "grid_hw": [lat.nr, lat.nc] if lat else None,
                "lattice_source": lat.source_label if lat else None,
                "white_src": self.white_src,
                "dark_src": self.dark_src,
                "far_roi": list(self.far_roi) if self.far_roi else None,
                "near_roi": list(self.near_roi) if self.near_roi else None,
                "far_sat_px": fsat,
                "near_sat_px": nsat,
                "far_max_adu": fmax,
                "near_max_adu": nmax,
                "default_duration_s": self.default_duration_s,
                "lidar_frames_n": self.lidar_frames_n,
                "motors": self._motors_cache,
                "cap_state": self.cap_state,
                "cap_progress": dict(self.cap_progress),
                "cap_error": self.cap_error,
                "last_saved_msg": self.last_saved_msg,
                "next_station_id": f"ST{self.next_station_idx:02d}",
                "stations": list(reversed(self.stations)),
                "out_root": str(self.out_root),
            }

    def iter_live_mjpeg(self):
        last_seq = -1
        while not self.stop_event.is_set():
            with self._jpg_cond:
                while self._jpg_seq == last_seq and not self.stop_event.is_set():
                    self._jpg_cond.wait(timeout=1.0)
                last_seq = self._jpg_seq
                jpg = self._live_jpg
            if jpg:
                yield jpg

    def iter_lidar_mjpeg(self):
        if self.lidar is None:
            ph = _placeholder_jpg(480, 240, "LiDAR disabled")
            while not self.stop_event.is_set():
                yield ph
                time.sleep(1.0)
            return
        if isinstance(self.lidar, MockLidarWorker):
            last_seq = -1
            while not self.stop_event.is_set():
                with self.lidar.map_cond:
                    while self.lidar.map_seq == last_seq and not self.stop_event.is_set():
                        self.lidar.map_cond.wait(timeout=1.0)
                    last_seq = self.lidar.map_seq
                    jpg = self.lidar.latest_map_jpg
                yield jpg
            return
        yield from self.lidar.iter_map_mjpeg(self.stop_event)

    def shutdown(self) -> None:
        self.stop_event.set()
        with self._jpg_cond:
            self._jpg_cond.notify_all()
        self.cam.stop()
        if self.lidar is not None:
            self.lidar.shutdown()


# =============================================================================
# 3. Minimalist Green-Light Web UI
# =============================================================================
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>光场 + 雷达多站快采 Viewer（只采不算）</title>
<style>
:root{--bg:#f8fafc;--card:#fff;--bd:#cbd5e1;--tx:#0f172a;--mut:#64748b;--ok:#16a34a;--bad:#dc2626;--blue:#2563eb;--amb:#d97706}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif;background:var(--bg);color:var(--tx)}
header{background:#0f172a;color:#f8fafc;padding:10px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header h1{margin:0;font-size:16px;font-weight:600}
.sub{font-size:12px;color:#94a3b8}
.pill{padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700}
.pill.ok{background:#16a34a;color:#fff}.pill.warn{background:#d97706;color:#fff}.pill.bad{background:#dc2626;color:#fff}.pill.busy{background:#2563eb;color:#fff}
.banner{margin:10px 16px 0;padding:10px 16px;border-radius:10px;font-size:14px;font-weight:600;display:none}
.banner.ok{display:block;background:#dcfce7;border:1px solid #86efac;color:#166534}
.banner.bad{display:block;background:#fee2e2;border:1px solid #fca5a5;color:#991b1b}
main{max-width:1460px;margin:12px auto;padding:0 16px 24px;display:grid;grid-template-columns:1.25fr 1fr;gap:14px}
@media(max-width:1080px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.ctop{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.ctitle{font-size:13px;font-weight:700;color:#1e293b}
.meta{font-size:12px;color:var(--mut)}
.live-wrap{position:relative;width:100%;user-select:none;cursor:crosshair;background:#111;border-radius:8px;overflow:hidden}
.live-wrap img{display:block;width:100%;height:auto;pointer-events:none}
#dragBox{position:absolute;border:2px dashed #ef4444;background:rgba(239,68,68,.12);display:none;pointer-events:none}
.lights{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}
.lbox{padding:8px;border-radius:8px;border:1px solid var(--bd);text-align:center}
.lbox.ok{background:#f0fdf4;border-color:#86efac}.lbox.bad{background:#fef2f2;border-color:#fca5a5}.lbox.warn{background:#fffbeb;border-color:#fcd34d}
.llab{font-size:11px;color:var(--mut)}.lval{font-size:15px;font-weight:700;margin-top:2px}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}
button,select,input{font:inherit;font-size:13px;padding:6px 10px;border-radius:7px;border:1px solid var(--bd);background:#fff;color:var(--tx)}
button{cursor:pointer;font-weight:600}
button:hover:not(:disabled){background:#f1f5f9}
button:disabled{opacity:.45;cursor:not-allowed}
.active-far{background:#fef2f2;border-color:#dc2626;color:#dc2626}
.active-near{background:#eff6ff;border-color:#2563eb;color:#2563eb}
.btn-go{background:#16a34a;border-color:#15803d;color:#fff;font-size:15px;padding:10px 20px;flex:1}
.btn-go:hover:not(:disabled){background:#15803d}
.btn-warn{background:#fffbeb;border-color:#d97706;color:#b45309}
.lidar-img{width:100%;height:auto;border-radius:8px;background:#111;display:block}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th,td{padding:5px 6px;border-bottom:1px solid #e2e8f0;text-align:left}
th{color:var(--mut);font-weight:600}
.scroll{max-height:240px;overflow-y:auto}
</style>
</head>
<body>
<header>
  <div>
    <h1>光场 + 雷达多站快采 Viewer（只采不算）</h1>
    <div id="hdrSub" class="sub">连接硬件中…</div>
  </div>
  <div style="display:flex;align-items:center;gap:10px">
    <span id="pill" class="pill warn">初始化</span>
    <button id="btnQuit" style="background:#334155;color:#fff;border-color:#475569;font-size:12px">退出</button>
  </div>
</header>
<div id="banner" class="banner"></div>

<main>
  <section class="card">
    <div class="ctop">
      <span class="ctitle">实时中心视角（拖拽框选远/近 ROI，不跑重算）</span>
      <div style="display:flex;gap:6px">
        <button id="btnFar" class="active-far">画远 ROI (红)</button>
        <button id="btnNear">画近 ROI (蓝)</button>
        <button id="btnClrNear">清近 ROI</button>
      </div>
    </div>
    <div id="liveWrap" class="live-wrap">
      <img src="/stream/live.mjpg" alt="live">
      <div id="dragBox"></div>
    </div>
    <div class="lights">
      <div id="lFarSat" class="lbox"><div class="llab">远 ROI 过曝</div><div class="lval">—</div></div>
      <div id="lNearSat" class="lbox"><div class="llab">近 ROI 过曝</div><div class="lval">—</div></div>
      <div id="lLidar" class="lbox"><div class="llab">雷达 APD2</div><div class="lval">—</div></div>
      <div id="lTemp" class="lbox"><div class="llab">TEC / 电机温度</div><div class="lval">—</div></div>
    </div>
  </section>

  <section style="display:flex;flex-direction:column;gap:12px">
    <div class="card">
      <div class="ctop">
        <span class="ctitle">一键快采控制（拍完亮绿灯即挪下一站）</span>
        <span id="outDir" class="meta"></span>
      </div>
      <div class="row">
        <label>曝光</label>
        <select id="expSel">
          <option value="10">10 ms</option><option value="20">20 ms</option>
          <option value="30" selected>30 ms</option><option value="40">40 ms</option>
          <option value="50">50 ms</option><option value="80">80 ms</option>
        </select>
        <label>连拍</label>
        <select id="durSel">
          <option value="10">10 s</option><option value="15" selected>15 s (~140帧)</option>
          <option value="30">30 s</option><option value="60">60 s</option>
        </select>
        <label>备注</label>
        <input id="noteInp" type="text" placeholder="如 100m / anchor" style="width:130px">
      </div>
      <div class="row">
        <button id="btnCap" class="btn-go">一键采本站 (ST01) [空格]</button>
        <button id="btnUndo" class="btn-warn">撤销末站</button>
      </div>
    </div>

    <div class="card">
      <div class="ctop">
        <span class="ctitle">Titan M1-R 雷达实时简图</span>
        <span id="lidMeta" class="meta">—</span>
      </div>
      <img class="lidar-img" src="/stream/lidar.mjpg" alt="lidar">
    </div>

    <div class="card">
      <div class="ctop">
        <span class="ctitle">已落盘站点台账（倒序）</span>
        <span id="stCnt" class="meta">0 站</span>
      </div>
      <div class="scroll">
        <table>
          <thead><tr><th>站号</th><th>时间</th><th>LF帧/秒</th><th>过曝F/N</th><th>雷达帧/APD2</th><th>备注</th></tr></thead>
          <tbody id="stBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const $=id=>document.getElementById(id);
let st=null, dragMode='far', dragging=false, dStart=null;
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});return await r.json();}

function setMode(m){dragMode=m;$('btnFar').className=m==='far'?'active-far':'';$('btnNear').className=m==='near'?'active-near':'';}
$('btnFar').onclick=()=>setMode('far');
$('btnNear').onclick=()=>setMode('near');
$('btnClrNear').onclick=()=>post('/api/roi',{which:'near',box:null});
$('expSel').onchange=()=>post('/api/config',{exp_ms:parseInt($('expSel').value,10)});
$('durSel').onchange=()=>post('/api/config',{duration_s:parseFloat($('durSel').value)});
$('btnCap').onclick=async()=>{
  if(!st || st.cap_state!=='idle') return;
  await post('/api/capture',{duration_s:parseFloat($('durSel').value), note:$('noteInp').value.trim()});
  $('noteInp').value='';
};
$('btnUndo').onclick=async()=>{if(confirm('将最后一站移入 _trash_undo？')) await post('/api/undo',{});};
$('btnQuit').onclick=async()=>{if(confirm('退出快采 Viewer？')) await post('/api/shutdown',{});};
window.addEventListener('keydown', e=>{
  if(e.code==='Space' && document.activeElement.tagName!=='INPUT' && document.activeElement.tagName!=='SELECT'){
    e.preventDefault(); $('btnCap').click();
  }
});

const wrap=$('liveWrap'), dbox=$('dragBox');
wrap.addEventListener('mousedown', e=>{
  if(!st||!st.grid_hw||st.cap_state!=='idle') return;
  const r=wrap.getBoundingClientRect(); dragging=true;
  dStart={x:e.clientX-r.left,y:e.clientY-r.top};
  dbox.style.display='block';
  dbox.style.borderColor=dragMode==='far'?'#dc2626':'#2563eb';
  dbox.style.left=dStart.x+'px'; dbox.style.top=dStart.y+'px'; dbox.style.width='0px'; dbox.style.height='0px';
});
window.addEventListener('mousemove', e=>{
  if(!dragging||!dStart) return;
  const r=wrap.getBoundingClientRect();
  const x=Math.max(0,Math.min(r.width,e.clientX-r.left)), y=Math.max(0,Math.min(r.height,e.clientY-r.top));
  dbox.style.left=Math.min(dStart.x,x)+'px'; dbox.style.top=Math.min(dStart.y,y)+'px';
  dbox.style.width=Math.abs(x-dStart.x)+'px'; dbox.style.height=Math.abs(y-dStart.y)+'px';
});
window.addEventListener('mouseup', async e=>{
  if(!dragging||!dStart) return; dragging=false; dbox.style.display='none';
  const r=wrap.getBoundingClientRect();
  const x=Math.max(0,Math.min(r.width,e.clientX-r.left)), y=Math.max(0,Math.min(r.height,e.clientY-r.top));
  if(Math.abs(x-dStart.x)<12||Math.abs(y-dStart.y)<12) return;
  const [nr,nc]=st.grid_hw;
  await post('/api/roi',{which:dragMode,box:[
    Math.round(Math.min(dStart.y,y)/r.height*nr), Math.round(Math.max(dStart.y,y)/r.height*nr),
    Math.round(Math.min(dStart.x,x)/r.width*nc),  Math.round(Math.max(dStart.x,x)/r.width*nc)
  ]});
});

function setLight(id, cls, val){const el=$(id); el.className='lbox '+cls; el.querySelector('.lval').textContent=val;}

function render(){
  if(!st) return;
  const c=st.cam, l=st.lidar, m=st.motors||{};
  const pill=$('pill');
  if(st.cap_state==='capturing'){pill.textContent=`采集中 ${st.cap_progress.station_id} (${st.cap_progress.elapsed_s}/${st.cap_progress.target_s}s, ${st.cap_progress.captured}帧)`;pill.className='pill busy';}
  else if(st.cap_state==='saving'){pill.textContent='无损写盘中…';pill.className='pill busy';}
  else if(!c.fresh){pill.textContent='相机未就绪';pill.className='pill warn';}
  else if(st.far_sat_px>0||st.near_sat_px>0){pill.textContent=`存在过曝 F:${st.far_sat_px} N:${st.near_sat_px}`;pill.className='pill bad';}
  else{pill.textContent=`就绪 · 下一站 ${st.next_station_id}`;pill.className='pill ok';}

  $('hdrSub').textContent=`${c.name} (${c.sn}) | ${c.fps} fps | ${c.exp_ms} ms | zoom=${m.zoom_pos??'—'} focus=${m.focus_pos??'—'} | 暗场:${(st.dark_src||'').split('\\').pop()}`;
  $('outDir').textContent=st.out_root||'';
  if(!c.exp_pending && document.activeElement!==$('expSel')) $('expSel').value=String(c.exp_ms);

  setLight('lFarSat', st.far_sat_px===0?'ok':'bad', `${st.far_sat_px} px (${st.far_max_adu})`);
  setLight('lNearSat', !st.near_roi?'warn':(st.near_sat_px===0?'ok':'bad'), st.near_roi?`${st.near_sat_px} px (${st.near_max_adu})`:'未设');
  setLight('lLidar', l.connected&&l.scanning&&l.apd2_pts>100?'ok':'warn', l.connected?`${l.apd2_pts} pts`:'离线');
  setLight('lTemp', 'ok', `${c.sensor_temp_c??'—'}°C / ${m.zoom_temp_c??'—'}°C`);
  $('lidMeta').textContent=l.connected?`在线 · ${l.fps} fps · 功率 ${l.power_pct}% · APD2=${l.apd2_pts}`:(l.error||'未连接');

  const busy=st.cap_state!=='idle';
  $('btnCap').disabled=busy||!c.fresh||!st.far_roi;
  $('btnCap').textContent=busy?`采集中 (${st.cap_progress.station_id})…`:`一键采本站 (${st.next_station_id}) [空格]`;
  $('btnUndo').disabled=busy||!st.stations.length;
  $('expSel').disabled=busy; $('durSel').disabled=busy;

  const bn=$('banner');
  if(st.cap_error){bn.className='banner bad';bn.textContent='采集失败: '+st.cap_error;}
  else if(st.last_saved_msg){bn.className='banner ok';bn.textContent=st.last_saved_msg;}
  else{bn.className='banner';}

  $('stCnt').textContent=`${st.stations.length} 站`;
  $('stBody').innerHTML=st.stations.map(s=>`<tr>
    <td><b>${s.station_id}</b></td><td>${(s.created_at||'').slice(11)}</td>
    <td>${s.n_lf_frames}f / ${s.duration_s}s</td>
    <td style="color:${(s.far_sat_max||s.near_sat_max)?'#dc2626':'#16a34a'}">${s.far_sat_max}/${s.near_sat_max}</td>
    <td>${s.lidar_frames}f / ${s.lidar_apd2_pts}</td><td>${s.note||'—'}</td>
  </tr>`).join('');
}
async function poll(){try{const r=await fetch('/api/status',{cache:'no-store'});st=await r.json();render();}catch(e){} setTimeout(poll,600);}
poll();
</script>
</body>
</html>
"""


# =============================================================================
# 4. Threaded HTTP Server (via lf_common.viewer)
# =============================================================================
def create_http_server(
    app: FastStationApp,
    host: str = "127.0.0.1",
    port: int = 8769,
) -> ThreadingHTTPServer:
    disabled_lid_jpg = make_placeholder_jpg(480, 240, "LiDAR disabled")

    def _stream_lidar(h) -> None:
        if app.lidar is None:
            stream_mjpg(h, app._jpg_cond, lambda: 1, lambda: disabled_lid_jpg, app.stop_event)
            return
        if isinstance(app.lidar, MockLidarWorker):
            stream_mjpg(
                h,
                app.lidar.map_cond,
                lambda: app.lidar.map_seq,
                lambda: app.lidar.latest_map_jpg,
                app.stop_event,
            )
            return
        stream_mjpg(
            h,
            app.lidar._w.map_cond,
            lambda: app.lidar._w.map_seq,
            lambda: app.lidar._w.latest_map_jpg,
            app.stop_event,
        )

    def _post_roi(h, body: dict[str, Any]) -> None:
        res = app.set_roi(str(body.get("which", "")), body.get("box"))
        code = 409 if (not res.get("ok") and app.cap_state != "idle") else 200
        send_json(h, res, code=code)

    def _post_config(h, body: dict[str, Any]) -> None:
        try:
            res = app.set_config(body)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        code = 409 if (not res.get("ok") and app.cap_state != "idle") else 200
        send_json(h, res, code=code)

    def _post_capture(h, body: dict[str, Any]) -> None:
        try:
            dur = body.get("duration_s")
            note = str(body.get("note", ""))
            res = app.start_capture(duration_s=dur, note=note)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        code = 409 if (not res.get("ok") and app.cap_state != "idle") else 200
        send_json(h, res, code=code)

    def _post_undo(h, _body: dict[str, Any]) -> None:
        res = app.undo_last()
        code = 409 if (not res.get("ok") and app.cap_state != "idle") else 200
        send_json(h, res, code=code)

    get_routes = {
        "/": lambda h: send_html(h, INDEX_HTML),
        "/index.html": lambda h: send_html(h, INDEX_HTML),
        "/api/status": lambda h: send_json(h, app.status_payload()),
        "/stream/live.mjpg": lambda h: stream_mjpg(
            h, app._jpg_cond, lambda: app._jpg_seq, lambda: app._live_jpg, app.stop_event
        ),
        "/stream/lidar.mjpg": _stream_lidar,
    }
    post_routes = {
        "/api/roi": _post_roi,
        "/api/config": _post_config,
        "/api/capture": _post_capture,
        "/api/undo": _post_undo,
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


def _parse_box(s: str | None) -> tuple[int, int, int, int] | None:
    if not s:
        return None
    parts = [int(v.strip()) for v in s.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI box must be y0,y1,x0,x1")
    return (parts[0], parts[1], parts[2], parts[3])


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture-only multi-station fast Viewer (MARS-6500 + Titan M1-R)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--exp-ms", type=int, default=30)
    ap.add_argument("--duration-s", type=float, default=15.0)
    ap.add_argument("--lidar-frames", type=int, default=3)
    ap.add_argument("--lidar-power", type=int, default=45)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--far-roi", type=str, default="318,404,476,568")
    ap.add_argument("--near-roi", type=str, default="300,460,680,820")
    ap.add_argument("--out-dir", type=str, default=r"D:\20261202_m9_4f_fast_sweep")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    app = FastStationApp(
        out_root=pathlib.Path(args.out_dir),
        exp_ms=args.exp_ms,
        duration_s=args.duration_s,
        lidar_frames=args.lidar_frames,
        lidar_power=args.lidar_power,
        enable_lidar=not args.no_lidar,
        mock=args.mock,
        init_far_roi=_parse_box(args.far_roi),
        init_near_roi=_parse_box(args.near_roi),
    )
    srv = create_http_server(app, args.host, int(args.port))
    print(f"LF_FAST_STATION_VIEWER_READY http://{args.host}:{args.port} out_dir={app.out_root} mock={args.mock}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
