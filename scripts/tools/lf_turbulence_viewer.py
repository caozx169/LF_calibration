"""Minimalist Standalone Light-Field Turbulence & Vibration Observer Web Viewer.

Designed specifically for focused turbulence observation & static-sequence recording
on MARS-6500 9x9 (CFR24070002) and 13x13 (CFR24070004), independent of LiDAR or Board 1:
  - Auto-detects connected MARS-6500 camera (Mono12, BL=80, Gain=0 dB) or runs in --mock mode.
  - Interactive dual-ROI drag selection on live upright center view:
      * Far ROI (red): target under observation (Board 1, checkerboard, corridor doorframe, building edge)
      * Near ROI (blue, optional): near high-contrast reference edge to separate camera/VR/focus drift
  - Live 10x enhanced diverging-colormap frame-diff panel (I(t) - I_ref) side-by-side for Far & Near ROIs.
  - Live rolling 4-view orthogonal ECC & DIMM monitor (dD_far, dD_near, corr(Far,Near), r0 estimate).
  - One-click 15s / 30s / 60s / 90s static recording:
      * Zero-drop in-RAM capture of lossless uint16 RAW ROI crops + 3 full 65MP reference TIFFs
      * Atomic write of ref_full_00..02.tiff, roi_far_u16.npz, roi_near_u16.npz, timeseries.csv,
        summary.json, capture_note.txt, and auto-generated 6-panel turbulence_report.png.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import pathlib
import shutil
import sys
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import urlparse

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
from lf_common.camera import (  # noqa: E402
    CameraBackend,
    DahengCameraBackend,
    configure_mars_mono12,
    read_camera_temps as _lf_read_camera_temps,
)
from lf_common.capture_store import CaptureStore  # noqa: E402
from lf_common.io import (  # noqa: E402
    write_capture_note,
    write_json_atomic,
)
from lf_common.rig import read_motors_readonly  # noqa: E402
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg,
    send_bytes,
    send_html,
    send_json,
    stream_mjpg,
)

PREVIEW_W, PREVIEW_H = 828, 620
DEFAULT_PORT = 8769
THERMAL_SCHEDULE_S = tuple(range(0, 601, 60)) + tuple(range(720, 1801, 120)) + tuple(range(2100, 5401, 300))
THERMAL_BURST_S = 15.0


def thermal_occlusion_qa(crops: list[np.ndarray], reference: np.ndarray) -> dict[str, Any]:
    """Flag local brightness changes against a clear, fixed reference crop."""
    ref = reference[::4, ::4].astype(np.float32)
    bh, bw = ref.shape[0] // 6, ref.shape[1] // 6
    h, w = bh * 6, bw * 6
    scores = []
    for crop in crops:
        delta = np.abs(crop[:4*h:4, :4*w:4] - ref[:h, :w])
        scores.append(float(delta.reshape(6, bh, 6, bw).mean(axis=(1, 3)).max()))
    # Fixed floor from the previous 4F analysis. Do not recenter on this burst:
    # a stationary occluder can otherwise become the new background.
    suspect = [i for i, score in enumerate(scores) if score > 55.0]
    return {"threshold_dn": 55.0, "max_tile_mae_dn": [round(s, 2) for s in scores], "suspect_indices": suspect}

DEFAULT_ASSETS = {
    "CFR24070002": {
        "centers": [
            r"D:\20261201_m9_4f_100m_b1\analysis\refs\mla_centers_refined.npy",
            r"D:\20261201_m9_4f_100m_b1\analysis\refs\mla_centers_9x9_20261201.npy",
            r"D:\20261201\b1_9x9_4f_campaign\white_paired\mla_centers_refined.npy",
            r"D:\20261201\_4f_bringup\mla_centers_9x9_20261201.npy",
        ],
        "white": [
            r"D:\20261201_m9_4f_100m_b1\analysis\refs\white_net_f32.npy",
            r"D:\20261201\b1_9x9_4f_campaign\white_paired\white_net_f32.npy",
        ],
        "dark_dir": [
            r"D:\20261201_m9_dark_pla_cap\analysis\bare\masters",
            r"D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters",
        ],
    },
    "CFR24070004": {
        "centers": [
            r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
            r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
        ],
        "white": [],
        "dark_dir": [
            r"D:\20261125_m13_200mm_calib\analysis\dark\masters",
            r"D:\20261125_70_200_mono12\dark\masters",
        ],
    },
}


def _encode_jpg(bgr: np.ndarray, quality: int = 86) -> bytes:
    return encode_jpg(bgr, quality=quality)


def _dark_exposure_ms(path: pathlib.Path) -> int | None:
    digits = "".join(ch for ch in path.stem.split("ms")[0] if ch.isdigit())
    return int(digits) if digits else None


def _find_best_dark(dark_dir: pathlib.Path | None, exp_ms: int, fallback: float) -> tuple[np.ndarray | float, str]:
    if dark_dir is not None and dark_dir.is_file() and dark_dir.suffix.lower() == ".npy":
        return np.load(dark_dir).astype(np.float32), str(dark_dir)
    if dark_dir is not None and dark_dir.is_dir():
        for pat in (f"master_dark_{int(exp_ms):04d}ms.npy", f"master_dark_exp{int(exp_ms):03d}ms_mean_f32.npy"):
            p = dark_dir / pat
            if p.is_file():
                return np.load(p).astype(np.float32), str(p)
        cands = sorted(dark_dir.glob("master_dark*ms*.npy"))
        if cands:
            best = min(cands, key=lambda p: abs((_dark_exposure_ms(p) or 999999) - int(exp_ms)))
            return np.load(best).astype(np.float32), str(best)
    return float(fallback), f"scalar_{fallback:.1f}"


def _read_camera_temps(cam: Any) -> dict[str, Any]:
    return _lf_read_camera_temps(cam)


# =============================================================================
# 1. Camera / Mock Source Worker
# =============================================================================
class TurbulenceSourceWorker:
    """Continuous frame producer for real Daheng MARS-6500 or --mock synthetic generator."""

    def __init__(
        self,
        exp_ms: int = 80,
        target_sn: str = "",
        mock: bool = False,
        mock_mode: str = "turbulence",
        backend_factory: Callable[[], CameraBackend] | None = None,
    ):
        self.exp_ms = int(exp_ms)
        self.target_sn = target_sn.strip()
        self.mock = bool(mock)
        self.mock_mode = str(mock_mode)
        self._backend_factory: Callable[[], CameraBackend] = (
            backend_factory if backend_factory is not None else (lambda: DahengCameraBackend())
        )

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.stop_event = threading.Event()

        self.connected = False
        self.sn = "MOCK_9X9" if mock else ""
        self.profile: core.CameraProfile = core.PROFILE_9X9
        self.raw_hw: tuple[int, int] = (0, 0)
        self.sensor_temp_c: float | None = 5.0 if mock else None
        self.mainboard_temp_c: float | None = None
        self.error_msg = ""

        self._exp_req: int | None = None
        self._latest_raw: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._latest_id: int = 0
        self._fps_ts: collections.deque[float] = collections.deque(maxlen=20)

        self.mock_gen: core.SyntheticTurbulenceGenerator | None = None
        if self.mock:
            self.mock_gen = core.SyntheticTurbulenceGenerator(mode=self.mock_mode)
            self.profile = self.mock_gen.profile
            self.raw_hw = (self.mock_gen.raw_h, self.mock_gen.raw_w)
            self.connected = True

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def request_exposure(self, exp_ms: int) -> None:
        with self.lock:
            self._exp_req = max(5, min(500, int(exp_ms)))
            if self.mock:
                self.exp_ms = self._exp_req
                self._exp_req = None

    def set_mock_mode(self, mode: str) -> None:
        if not self.mock or self.mock_gen is None:
            return
        with self.lock:
            if mode in ("turbulence", "shake", "vr_defocus"):
                self.mock_mode = mode
                self.mock_gen.mode = mode

    def wait_next_frame(self, last_id: int, timeout: float = 2.0) -> tuple[np.ndarray | None, float, int]:
        deadline = time.time() + timeout
        with self.cond:
            while self._latest_id <= last_id and not self.stop_event.is_set():
                rem = deadline - time.time()
                if rem <= 0:
                    break
                self.cond.wait(timeout=rem)
            if self._latest_id > last_id and self._latest_raw is not None:
                return self._latest_raw, self._latest_ts, self._latest_id
            return None, 0.0, last_id

    def status(self) -> dict[str, Any]:
        with self.lock:
            fps = 0.0
            if len(self._fps_ts) >= 2:
                dt = self._fps_ts[-1] - self._fps_ts[0]
                if dt > 0:
                    fps = (len(self._fps_ts) - 1) / dt
            fresh = (time.time() - self._latest_ts) < 3.0 if self._latest_ts > 0 else False
            return {
                "connected": self.connected,
                "fresh": fresh,
                "mock": self.mock,
                "mock_mode": self.mock_mode if self.mock else None,
                "sn": self.sn,
                "name": self.profile.name,
                "mla_n": self.profile.mla_n,
                "exp_ms": self.exp_ms,
                "exp_pending": self._exp_req is not None,
                "fps": round(fps, 2),
                "sensor_temp_c": self.sensor_temp_c,
                "mainboard_temp_c": self.mainboard_temp_c,
                "raw_hw": list(self.raw_hw),
                "error": self.error_msg,
            }

    def stop(self) -> None:
        self.stop_event.set()
        with self.cond:
            self.cond.notify_all()
        self._thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        if self.mock:
            while not self.stop_event.is_set():
                t0 = time.time()
                if self.mock_gen is None:
                    raise RuntimeError("SyntheticTurbulenceGenerator is not initialized in mock mode")
                arr, _ = self.mock_gen.next_frame()
                ts = time.time()
                with self.cond:
                    self._latest_raw = arr
                    self._latest_ts = ts
                    self._latest_id += 1
                    self._fps_ts.append(ts)
                    self.cond.notify_all()
                dt = time.time() - t0
                sleep_s = max(0.05, 0.22 - dt)  # ~4.5 Hz mock stream
                self.stop_event.wait(sleep_s)
            return

        while not self.stop_event.is_set():
            backend: CameraBackend | None = None
            try:
                backend = self._backend_factory()
                has_sn = bool(self.target_sn)
                info = backend.open(
                    serial=self.target_sn if has_sn else None,
                    allow_index_fallback=not has_sn,
                )
                sn = str(info.get("sn", "")).strip()
                configure_mars_mono12(
                    backend,
                    exp_ms=float(self.exp_ms),
                    black_level=80.0,
                    gain_db=0.0,
                    reverse_xy=False,
                    newest_only=True,
                    buffer_count=2,
                    disable_frame_rate_limit=True,
                )
                backend.stream_on()

                prof = core.profile_for_sn(sn)
                with self.lock:
                    self.connected = True
                    self.sn = sn
                    self.profile = prof
                    self.error_msg = ""

                last_temp_t = 0.0
                consecutive_misses = 0
                while not self.stop_event.is_set():
                    with self.lock:
                        req_e = self._exp_req
                    if req_e is not None:
                        try:
                            backend.set_feature("ExposureTime", float(req_e) * 1000.0)
                            with self.lock:
                                self.exp_ms = int(req_e)
                                self._exp_req = None
                        except Exception as ex:
                            with self.lock:
                                self.error_msg = f"曝光设置失败: {ex}"
                                self._exp_req = None

                    frame = backend.get_image(timeout_ms=2500)
                    if frame.is_timeout or frame.is_incomplete or frame.data is None:
                        consecutive_misses += 1
                        if consecutive_misses >= 5:
                            raise RuntimeError("Camera stream timed out (5 consecutive missed frames)")
                        continue
                    consecutive_misses = 0
                    arr_c = np.ascontiguousarray(frame.data, dtype=np.uint16)
                    ts = frame.host_wall_s

                    if ts - last_temp_t > 5.0:
                        td = backend.read_temps()
                        last_temp_t = ts
                        with self.lock:
                            self.sensor_temp_c = td.get("sensor_temp_c")
                            self.mainboard_temp_c = td.get("mainboard_temp_c")

                    with self.cond:
                        self._latest_raw = arr_c
                        self._latest_ts = ts
                        self._latest_id += 1
                        self.raw_hw = (int(arr_c.shape[0]), int(arr_c.shape[1]))
                        self._fps_ts.append(ts)
                        self.cond.notify_all()
            except Exception as ex:
                with self.lock:
                    self.connected = False
                    self.error_msg = f"相机连接异常: {ex}"
                self.stop_event.wait(1.5)
            finally:
                if backend is not None:
                    try:
                        backend.close()
                    except Exception:
                        pass


# =============================================================================
# 2. Main Turbulence Observer App (Live Pipeline + Zero-Drop Recorder)
# =============================================================================
class TurbulenceObserverApp:
    def __init__(
        self,
        out_root: pathlib.Path,
        exp_ms: int = 80,
        target_sn: str = "",
        centers_path: pathlib.Path | None = None,
        white_path: pathlib.Path | None = None,
        dark_dir: pathlib.Path | None = None,
        mock: bool = False,
        mock_mode: str = "turbulence",
        topic_dir: pathlib.Path | None = None,
        white_exp_ms: int = 80,
    ):
        self.out_root = pathlib.Path(out_root)
        self.topic_store = CaptureStore(topic_dir) if topic_dir is not None else None
        if not 5 <= white_exp_ms <= 500:
            raise ValueError("White exposure must be in 5–500 ms")
        self.white_exp_ms = white_exp_ms
        if self.topic_store is None:
            self.out_root.mkdir(parents=True, exist_ok=True)
        self.user_centers_path = centers_path
        self.user_white_path = white_path
        self.user_dark_dir = dark_dir

        self.cam = TurbulenceSourceWorker(exp_ms=exp_ms, target_sn=target_sn, mock=mock, mock_mode=mock_mode)

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.lat: core.UnifiedLattice | None = None
        self.white_net_f32: np.ndarray | None = None
        self.white_src = "none"
        self.dark_dir_active: pathlib.Path | None = None
        self.dark_f32: np.ndarray | float | None = None
        self.dark_src = "scalar"
        self._dark_loaded_exp: int = -1

        # Dual ROI in upright microlens coordinates (y0, y1, x0, x1)
        self.far_roi: tuple[int, int, int, int] | None = None
        self.near_roi: tuple[int, int, int, int] | None = None
        self.vmax_pct: float = 10.0
        self.z_est_m: float | None = None

        # Reference center views for live frame-diff & shift
        self._ref_far_ctr: np.ndarray | None = None
        self._ref_near_ctr: np.ndarray | None = None
        self._need_ref_reset = True

        # Live MJPEG JPEG buffers
        self._live_jpg: bytes = make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting camera...")
        self._diff_jpg: bytes = make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Waiting for diff...")
        self._jpg_cond = threading.Condition(self.lock)
        self._jpg_seq = 0

        # Rolling real-time trace (last 180 frames ~ 30-50 s)
        self.trace: collections.deque[dict[str, Any]] = collections.deque(maxlen=180)
        self._far_sat_now = 0
        self._near_sat_now = 0

        # Recording state
        self.rec_state = "idle"  # "idle" | "recording" | "analyzing"
        self.rec_progress = {"captured": 0, "elapsed_s": 0.0, "target_s": 0.0, "tag": ""}
        self.rec_error = ""
        self.thermal_status: dict[str, Any] = {}
        self.white_status: dict[str, Any] = {}
        if self.topic_store is not None:
            for path in sorted(self.topic_store.analysis_dir.glob("thermal_*.json"), reverse=True):
                try:
                    series = json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    continue
                if series.get("status") == "finished" and "schedule_s" in series:
                    self.thermal_status = {
                        "status": "finished", "series_id": path.stem, "directory": str(self.topic_store.experiment_dir),
                        "completed": len(series["groups"]), "total": len(series["schedule_s"]),
                    }
                    break
        self.sessions: list[dict[str, Any]] = []
        self._load_existing_sessions()

        self._proc_thread = threading.Thread(target=self._live_process_loop, daemon=True)
        self._proc_thread.start()

    def _load_existing_sessions(self) -> None:
        items = []
        for p in sorted(self.out_root.glob("turb_*")):
            sp = p / "summary.json"
            if sp.is_file():
                try:
                    s = json.loads(sp.read_text(encoding="utf-8"))
                    items.append({
                        "id": p.name,
                        "tag": s.get("tag", ""),
                        "z_est_m": s.get("z_est_m"),
                        "n_frames": s.get("n_frames"),
                        "duration_s": s.get("duration_s"),
                        "std_D_far": (s.get("far_disparity") or {}).get("std_D_iso"),
                        "equiv_sigma_z_m": (s.get("far_disparity") or {}).get("equiv_sigma_z_m"),
                        "corr_D": (s.get("near_control") or {}).get("corr_D_far_vs_near"),
                        "r0_cm": (s.get("dimm_far") or {}).get("r0_cm"),
                        "has_report": (p / "turbulence_report.png").is_file(),
                    })
                except Exception:
                    pass
        self.sessions = items[-25:]

    def _ensure_assets(self, raw_hw: tuple[int, int]) -> None:
        prof = self.cam.profile
        exp_now = self.cam.exp_ms

        if self.lat is None:
            if self.cam.mock and self.cam.mock_gen is not None:
                self.lat = self.cam.mock_gen.lat
                self.white_net_f32 = None
                self.white_src = "none_mock"
                self.dark_f32 = prof.default_dark_adu
                self.dark_src = f"scalar_{prof.default_dark_adu:.1f}"
                self._dark_loaded_exp = exp_now
                # Default Far & Near ROIs matching synthetic targets
                self.far_roi = (30, 130, 110, 200)
                self.near_roi = (30, 130, 15, 85)
                return

            defaults = DEFAULT_ASSETS.get(prof.sn, {})
            # 1. Centers
            cpath = self.user_centers_path
            if cpath is None:
                for cand in defaults.get("centers", []):
                    if pathlib.Path(cand).is_file():
                        cpath = pathlib.Path(cand)
                        break
            if cpath is not None and cpath.is_file():
                try:
                    centers = np.load(cpath)
                    lat_cand = core.UnifiedLattice(centers, prof, source_label=cpath.name)
                    if float(lat_cand.cy.max()) < raw_hw[0] and float(lat_cand.cx.max()) < raw_hw[1]:
                        self.lat = lat_cand
                except Exception:
                    self.lat = None
            if self.lat is None:
                self.lat = core.UnifiedLattice.nominal(raw_hw, prof)

            # 2. Optional white_net (only if exact shape matches)
            wpath = self.user_white_path
            if wpath is None:
                for cand in defaults.get("white", []):
                    if pathlib.Path(cand).is_file():
                        wpath = pathlib.Path(cand)
                        break
            if wpath is not None and wpath.is_file():
                try:
                    w_arr = np.load(wpath).astype(np.float32)
                    if w_arr.shape == raw_hw:
                        self.white_net_f32 = w_arr
                        self.white_src = wpath.name
                except Exception:
                    self.white_net_f32 = None

            # 3. Dark dir
            ddir = self.user_dark_dir
            if ddir is None:
                for cand in defaults.get("dark_dir", []):
                    if pathlib.Path(cand).exists():
                        ddir = pathlib.Path(cand)
                        break
            self.dark_dir_active = ddir

            # Default central Far ROI
            cy, cx = self.lat.nr // 2, self.lat.nc // 2
            hs = 70 if prof.mla_n == 9 else 50
            self.far_roi = self.lat.clamp_roi((cy - hs, cy + hs, cx - hs, cx + hs))
            self.near_roi = None

        if self._dark_loaded_exp != exp_now:
            df, dsrc = _find_best_dark(self.dark_dir_active, exp_now, prof.default_dark_adu)
            if isinstance(df, np.ndarray) and df.shape != raw_hw:
                df, dsrc = float(prof.default_dark_adu), f"scalar_{prof.default_dark_adu:.1f}"
            self.dark_f32 = df
            self.dark_src = dsrc
            self._dark_loaded_exp = exp_now

    def _live_process_loop(self) -> None:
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
                    vmax_pct = self.vmax_pct
                    reset_ref = self._need_ref_reset
                    if reset_ref:
                        self._need_ref_reset = False
                    dark_f32 = self.dark_f32
                    white_f32 = self.white_net_f32

                # 1. Live upright center view
                ctr_full = lat.decode_center_view_full(raw, dark_f32=dark_f32)
                u8 = np.clip(ctr_full * (255.0 / 4095.0), 0, 255).astype(np.uint8)
                live_bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
                live_disp = cv2.resize(live_bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)

                sx = PREVIEW_W / float(lat.nc)
                sy = PREVIEW_H / float(lat.nr)
                if far_roi is not None:
                    y0, y1, x0, x1 = far_roi
                    cv2.rectangle(live_disp, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (45, 45, 230), 2)
                    cv2.putText(live_disp, f"FAR {x1-x0}x{y1-y0}", (int(x0 * sx) + 4, max(16, int(y0 * sy) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 45, 230), 2, cv2.LINE_AA)
                if near_roi is not None:
                    y0, y1, x0, x1 = near_roi
                    cv2.rectangle(live_disp, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (230, 110, 30), 2)
                    cv2.putText(live_disp, f"NEAR {x1-x0}x{y1-y0}", (int(x0 * sx) + 4, max(16, int(y0 * sy) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 110, 30), 2, cv2.LINE_AA)

                # 2. Fast 4-view metrics & frame-diff on Far & Near ROIs
                far_m: dict[str, float] | None = None
                near_m: dict[str, float] | None = None
                far_cur = near_cur = None
                far_sat = near_sat = 0

                if far_roi is not None:
                    rbox = lat.roi_raw_box(far_roi, (raw.shape[0], raw.shape[1]))
                    rcrop = raw[rbox[0] : rbox[1], rbox[2] : rbox[3]]
                    far_sat = int(np.count_nonzero(rcrop >= 4090))
                    v5, _ = lat.decode_views_from_raw_crop(rcrop, rbox, far_roi, lat.fast_offsets, dark_f32, white_f32)
                    far_cur = v5[0]
                    if reset_ref or self._ref_far_ctr is None or self._ref_far_ctr.shape != far_cur.shape:
                        self._ref_far_ctr = far_cur.copy()
                    far_m = core.measure_fast_4view_roi(v5, lat.fast_ring, self._ref_far_ctr)

                if near_roi is not None:
                    rbox_n = lat.roi_raw_box(near_roi, (raw.shape[0], raw.shape[1]))
                    rcrop_n = raw[rbox_n[0] : rbox_n[1], rbox_n[2] : rbox_n[3]]
                    near_sat = int(np.count_nonzero(rcrop_n >= 4090))
                    v5_n, _ = lat.decode_views_from_raw_crop(rcrop_n, rbox_n, near_roi, lat.fast_offsets, dark_f32, white_f32)
                    near_cur = v5_n[0]
                    if reset_ref or self._ref_near_ctr is None or self._ref_near_ctr.shape != near_cur.shape:
                        self._ref_near_ctr = near_cur.copy()
                    near_m = core.measure_fast_4view_roi(v5_n, lat.fast_ring, self._ref_near_ctr)

                diff_bgr = core.render_diff_pair_bgr(
                    far_cur, self._ref_far_ctr, near_cur, self._ref_near_ctr,
                    vmax_pct=vmax_pct, far_sat=far_sat, near_sat=near_sat,
                )

                live_jpg = _encode_jpg(live_disp, quality=85)
                diff_jpg = _encode_jpg(diff_bgr, quality=88)

                pt = {
                    "t": ts,
                    "D_far": core._safe_float(far_m["D_iso"]) if far_m else None,
                    "D_near": core._safe_float(near_m["D_iso"]) if near_m else None,
                    "far_dx": core._safe_float(far_m["global_dx"]) if far_m else None,
                    "far_dy": core._safe_float(far_m["global_dy"]) if far_m else None,
                    "dimm_lx": core._safe_float(far_m["dimm_lon_x"]) if far_m else None,
                    "dimm_tx": core._safe_float(far_m["dimm_trn_x"]) if far_m else None,
                    "dimm_ly": core._safe_float(far_m["dimm_lon_y"]) if far_m else None,
                    "dimm_ty": core._safe_float(far_m["dimm_trn_y"]) if far_m else None,
                }
                with self._jpg_cond:
                    self._live_jpg = live_jpg
                    self._diff_jpg = diff_jpg
                    self._far_sat_now = far_sat
                    self._near_sat_now = near_sat
                    if reset_ref:
                        self.trace.clear()
                    self.trace.append(pt)
                    self._jpg_seq += 1
                    self._jpg_cond.notify_all()
            except Exception:
                traceback.print_exc()
                time.sleep(0.2)

    def set_roi(self, which: str, box: list[int] | None) -> dict[str, Any]:
        with self.lock:
            if self.rec_state != "idle":
                return {"ok": False, "error": "录制/分析中已锁定 ROI"}
            if self.lat is None:
                return {"ok": False, "error": "相机尚未就绪"}
            if which == "far":
                if box is None or len(box) != 4:
                    return {"ok": False, "error": "far ROI 需 4 个坐标"}
                self.far_roi = self.lat.clamp_roi(tuple(int(v) for v in box))
            elif which == "near":
                if box is None:
                    self.near_roi = None
                    self._ref_near_ctr = None
                elif len(box) == 4:
                    self.near_roi = self.lat.clamp_roi(tuple(int(v) for v in box))
                else:
                    return {"ok": False, "error": "near ROI 需 4 个坐标或 null"}
            else:
                return {"ok": False, "error": f"未知 ROI 类型: {which}"}
            self._need_ref_reset = True
            return {"ok": True, "far_roi": list(self.far_roi) if self.far_roi else None, "near_roi": list(self.near_roi) if self.near_roi else None}

    def reset_reference(self) -> dict[str, Any]:
        with self.lock:
            self._need_ref_reset = True
        return {"ok": True}

    def set_config(self, body: dict[str, Any]) -> dict[str, Any]:
        if "exp_ms" in body:
            with self.lock:
                if self.rec_state != "idle":
                    return {"ok": False, "error": "录制中锁定曝光"}
                self.cam.request_exposure(int(body["exp_ms"]))
        if "vmax_pct" in body:
            with self.lock:
                self.vmax_pct = max(2.0, min(50.0, float(body["vmax_pct"])))
        if "z_est_m" in body:
            v = body["z_est_m"]
            with self.lock:
                self.z_est_m = float(v) if (v not in (None, "") and float(v) > 0) else None
        if "mock_mode" in body and self.cam.mock:
            self.cam.set_mock_mode(str(body["mock_mode"]))
            self.reset_reference()
        return {"ok": True}

    def start_recording(self, duration_s: float = 60.0, tag: str = "", z_est_m: float | None = None) -> dict[str, Any]:
        with self.lock:
            if self.rec_state != "idle":
                return {"ok": False, "error": f"当前状态为 {self.rec_state}"}
            if self.lat is None or self.far_roi is None:
                return {"ok": False, "error": "相机或 Far ROI 未就绪"}
            dur = max(5.0, min(180.0, float(duration_s)))
            clean_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in (tag or "").strip())[:32]
            if z_est_m is not None and float(z_est_m) > 0:
                self.z_est_m = float(z_est_m)
            self.rec_state = "recording"
            self.rec_error = ""
            self.rec_progress = {"captured": 0, "elapsed_s": 0.0, "target_s": dur, "tag": clean_tag}

        th = threading.Thread(target=self._record_worker, args=(dur, clean_tag), daemon=True)
        th.start()
        return {"ok": True}

    def start_thermal(self, note: str, smoke: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.rec_state != "idle" or self.lat is None or self.far_roi is None or self.near_roi is None:
                return {"ok": False, "error": "需要空闲 Viewer，并框好远靶和近靶"}
            cam = self.cam.status()
            if not cam["fresh"] or cam["exp_pending"] or cam["sn"] not in ("CFR24070002", "MOCK_9X9"):
                return {"ok": False, "error": "等待 9×9 相机图像和曝光设置就绪"}
            if smoke and not self.cam.mock:
                return {"ok": False, "error": "短跑仅用于模拟相机"}
            with self.cam.lock:
                raw = self.cam._latest_raw
                ref_time = self.cam._latest_ts
            refs = []
            for roi in (self.far_roi, self.near_roi):
                y0, y1, x0, x1 = self.lat.roi_raw_box(roi, raw.shape)
                refs.append(raw[y0:y1, x0:x1].copy())
            if any(min(ref.shape) < 24 for ref in refs):
                return {"ok": False, "error": "近靶或远靶框太小"}
            schedule = (0, 8) if smoke else THERMAL_SCHEDULE_S
            duration = 5.0 if smoke else THERMAL_BURST_S
            # Reserve space for one makeup burst per planned time point.
            bytes_per_burst = 3 * raw.nbytes + math.ceil(duration * max(cam["fps"], 10)) * sum(r.nbytes for r in refs)
            needed = math.ceil(2 * len(schedule) * bytes_per_burst * 1.15)
            store = self.topic_store or CaptureStore(self.out_root)
            disk_path = store.experiment_dir
            while not disk_path.exists() and disk_path != disk_path.parent:
                disk_path = disk_path.parent
            if shutil.disk_usage(disk_path).free < needed:
                return {"ok": False, "error": f"按当前框和补拍预算需要 {needed / 1e9:.1f} GB 空间"}
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            run_id = f"thermal_{stamp}"
            self.rec_state = "thermal"
            self.rec_error = ""
            self.z_est_m = self.z_est_m or 115.0
            self.thermal_status = {
                "directory": str(store.experiment_dir), "completed": 0, "total": len(schedule),
                "series_id": run_id, "status": "running", "head_white": self.white_status.get("head"),
            }
            self.white_status.pop("tail", None)
        threading.Thread(
            target=self._thermal_worker, args=(store, run_id, refs, ref_time, cam, note, schedule, duration, smoke),
            daemon=True,
        ).start()
        return {"ok": True, "directory": str(store.experiment_dir), "series": f"{run_id}.json"}

    def _thermal_worker(self, store, run_id, refs, ref_time, cam, note, schedule, duration, smoke) -> None:
        start = time.monotonic()
        series_path = store.analysis_dir / f"{run_id}.json"
        manifest = {
            "start_unix": time.time(), "reference_unix": ref_time, "note": note,
            "schedule_s": schedule, "burst_s": duration, "status": "running", "groups": [],
            "head_white_capture_id": (self.thermal_status["head_white"] or {}).get("capture_id"),
        }
        try:
            ref = store.allocate_capture(
                "bringup", camera_sn=cam["sn"], captured_at=datetime.datetime.fromtimestamp(ref_time, datetime.timezone.utc),
                parts=[("occlusion_ref", ".npz")],
            )
            np.savez(ref.paths[0], far=refs[0], near=refs[1],
                     far_roi_box=self.far_roi, near_roi_box=self.near_roi, t_unix=ref_time)
            store.append_capture(
                role=ref.role, files=ref.files, capture_id=ref.capture_id, seq=ref.seq,
                captured_at=ref.captured_at_utc, camera_sn=ref.camera_sn, exp_ms=cam["exp_ms"],
                gain_db=0.0, black_level=80.0, pixel_format="Mono12",
                temp_sensor_c=cam["sensor_temp_c"], temp_mainboard_c=cam["mainboard_temp_c"],
                tag="occlusion_reference", extra={"series_id": run_id, "mock": cam["mock"]},
            )
            manifest["reference_capture_id"] = ref.capture_id
            if note:
                store.append_event("note", note, camera_sn=cam["sn"])
            store.analysis_dir.mkdir(exist_ok=True)
            write_json_atomic(series_path, manifest, allow_nan=False)
            for index, due in enumerate(schedule):
                if self.stop_event.wait(max(0, start + due - time.monotonic())):
                    break
                group = {"scheduled_s": due, "attempts": []}
                manifest["groups"].append(group)
                for attempt in (1, 2):
                    elapsed = time.monotonic() - start
                    result = {"attempt": attempt, "actual_start_s": round(elapsed, 3)}
                    tag = f"t{due:04d}s_a{attempt}"
                    try:
                        if not self.cam.status()["fresh"]:
                            raise RuntimeError("相机没有新帧")
                        result.update(self._record_worker(
                            duration, tag, store=store, series_id=run_id, references=refs,
                        ))
                    except Exception as ex:
                        result["error"] = str(ex)
                    group["attempts"].append(result)
                    write_json_atomic(series_path, manifest, allow_nan=False)
                    # Keep original time points even when an attempted burst was blocked.
                    next_due = schedule[index + 1] if index + 1 < len(schedule) else float("inf")
                    if (result.get("usable_overlap") or smoke or self.stop_event.is_set()
                            or time.monotonic() - start + duration + 10 >= next_due):
                        break
                    if attempt == 1 and self.stop_event.wait(5):
                        break
                with self.lock:
                    self.thermal_status["completed"] = index + 1
                    self.thermal_status["usable_overlap"] = sum(
                        any(a.get("usable_overlap") for a in g["attempts"]) for g in manifest["groups"]
                    )
            manifest["status"] = "stopped" if self.stop_event.is_set() else "finished"
        except Exception as ex:
            manifest["status"] = "failed"
            with self.lock:
                self.rec_error = str(ex)
        finally:
            try:
                if series_path.parent.is_dir():
                    write_json_atomic(series_path, manifest, allow_nan=False)
            finally:
                with self.lock:
                    self.thermal_status["status"] = manifest["status"]
                    self.rec_state = "idle"

    def start_white(self, phase: str) -> dict[str, Any]:
        with self.lock:
            cam = self.cam.status()
            if self.rec_state != "idle" or not cam["fresh"] or cam["exp_pending"]:
                return {"ok": False, "error": "相机或 Viewer 尚未空闲"}
            if self.topic_store is None or cam["sn"] not in ("CFR24070002", "MOCK_9X9"):
                return {"ok": False, "error": "请使用四楼 9×9 主题采集入口"}
            if phase not in ("head", "tail"):
                return {"ok": False, "error": "请选择开头或结尾白场"}
            if phase == "tail" and self.thermal_status.get("status") != "finished":
                return {"ok": False, "error": "等双靶时序完成再拍结尾白场"}
            self.rec_error = ""
            self.rec_state = "white"
        threading.Thread(target=self._white_worker, args=(phase, cam), daemon=True).start()
        return {"ok": True}

    def _settle_exposure(self, exp_ms: int) -> tuple[np.ndarray, int]:
        self.cam.request_exposure(exp_ms)
        deadline = time.monotonic() + 8.0
        while not self.stop_event.is_set() and time.monotonic() < deadline:
            status = self.cam.status()
            if status["fresh"] and not status["exp_pending"] and status["exp_ms"] == exp_ms:
                break
            self.stop_event.wait(0.05)
        else:
            raise RuntimeError(f"相机未确认 {exp_ms} ms 曝光")
        with self.cam.lock:
            fid = self.cam._latest_id
        # SDK acknowledgement can precede the last frames queued at the previous exposure.
        for _ in range(3):
            frame, _, fid = self.cam.wait_next_frame(fid)
            if frame is None:
                raise RuntimeError("等待曝光稳定时缺少新帧")
        return frame, fid

    def _white_worker(self, phase: str, scene_cam: dict[str, Any]) -> None:
        store = self.topic_store
        head = self.thermal_status.get("head_white") if phase == "tail" else None
        scene_ms = int(scene_cam["exp_ms"])
        white_ms = self.white_exp_ms
        result = None
        error = ""
        try:
            _, fid = self._settle_exposure(white_ms)

            frames = []
            timestamps = []
            for _ in range(5):
                raw, stamp, fid = self.cam.wait_next_frame(fid, timeout=3.0)
                if raw is None:
                    raise RuntimeError("白场未取满 5 帧")
                frames.append(raw.copy())
                timestamps.append(stamp)
            white_cam = self.cam.status()
            stats = [{
                "mean_dn": round(float(raw.mean()), 2),
                "p99_dn": round(float(np.percentile(raw[::7, ::7], 99)), 2),
                "sat_px": int(np.count_nonzero(raw >= 4090)),
            } for raw in frames]
            usable = all(s["p99_dn"] >= 1000 and s["sat_px"] < 0.001 * frames[0].size for s in stats)
            capture = store.allocate_capture(
                "white", camera_sn=white_cam["sn"],
                captured_at=datetime.datetime.fromtimestamp(timestamps[0], datetime.timezone.utc),
                parts=[(f"lf{i}", ".tiff") for i in range(len(frames))],
            )
            for path, raw in zip(capture.paths, frames):
                core.write_tiff_u16_atomic(path, raw)
            motors: dict[str, Any] = {}
            if not self.cam.mock:
                motors = (read_motors_readonly(mock=False).get("motors") or {})
            store.append_capture(
                role=capture.role, files=capture.files, capture_id=capture.capture_id, seq=capture.seq,
                captured_at=capture.captured_at_utc, camera_sn=capture.camera_sn,
                lens="Nikon AF-S 70-200mm f/2.8E FL ED VR", exp_ms=white_ms,
                gain_db=0.0, black_level=80.0, pixel_format="Mono12", aperture=2.8,
                temp_sensor_c=white_cam["sensor_temp_c"], temp_mainboard_c=white_cam["mainboard_temp_c"],
                zoom_pos=(motors.get("zoom") or {}).get("pos"), focus_pos=(motors.get("focus") or {}).get("pos"),
                tag=f"thermal_white_{phase}",
                extra={"frame_unix": timestamps, "frame_stats": stats, "brightness_qa_pass": usable,
                       "mock": white_cam["mock"],
                       "series_id": self.thermal_status.get("series_id") if phase == "tail" else None,
                       "head_white_capture_id": head["capture_id"] if head and head["exposure_ms"] == white_ms else None},
            )
            if not usable:
                store.invalidate(capture.capture_id, "White-field brightness QA failed (too dark or clipped)")
                error = "白场太暗或过曝，已保留原图并标记作废。检查白屏再拍"
            else:
                result = {"capture_id": capture.capture_id, "exposure_ms": white_ms, "p99_dn": stats[0]["p99_dn"]}
        except Exception as ex:
            error = str(ex)
        finally:
            try:
                self._settle_exposure(scene_ms)
            except Exception as ex:
                error = f"{error} · " if error else ""
                error += f"双靶曝光恢复失败：{ex}"
            with self.lock:
                if result:
                    self.white_status[phase] = result
                self.rec_error = error
                self.rec_state = "idle"

    def _record_worker(
        self, duration_s: float, clean_tag: str, *,
        store: CaptureStore | None = None, series_id: str | None = None,
        references: list[np.ndarray] | None = None,
    ) -> dict[str, Any] | None:
        try:
            store = store or self.topic_store
            with self.lock:
                lat = self.lat
                far_roi = self.far_roi
                near_roi = self.near_roi
                z_est_m = self.z_est_m
                dark_f32 = self.dark_f32
                dark_src = self.dark_src
                white_f32 = self.white_net_f32
                white_src = self.white_src
            if lat is None or far_roi is None:
                raise RuntimeError("Lattice or Far ROI is not initialized")

            cam_st = self.cam.status()
            raw_hw = tuple(int(v) for v in cam_st["raw_hw"])
            far_rbox = lat.roi_raw_box(far_roi, raw_hw)
            near_rbox = lat.roi_raw_box(near_roi, raw_hw) if near_roi is not None else None

            ref_fulls: list[np.ndarray] = []
            far_crops: list[np.ndarray] = []
            near_crops: list[np.ndarray] = []
            t_list: list[float] = []
            temp_list: list[float | None] = []

            t_start = time.time()
            with self.cam.lock:
                last_fid = self.cam._latest_id
            while (time.time() - t_start) < duration_s and not self.stop_event.is_set():
                raw, ts, fid = self.cam.wait_next_frame(last_fid, timeout=2.0)
                if raw is None:
                    continue
                last_fid = fid
                if len(ref_fulls) < 3:
                    ref_fulls.append(raw.copy())
                far_crops.append(raw[far_rbox[0] : far_rbox[1], far_rbox[2] : far_rbox[3]].copy())
                if near_rbox is not None:
                    near_crops.append(raw[near_rbox[0] : near_rbox[1], near_rbox[2] : near_rbox[3]].copy())
                t_list.append(ts)
                temp_list.append(self.cam.sensor_temp_c)
                with self.lock:
                    self.rec_progress["captured"] = len(far_crops)
                    self.rec_progress["elapsed_s"] = round(time.time() - t_start, 1)

            if len(far_crops) < 4:
                raise RuntimeError(f"有效帧数不足 ({len(far_crops)})")

            if series_id is None:
                with self.lock:
                    self.rec_state = "analyzing"

            capture = None
            if store is not None:
                parts = [(f"lf{i}", ".tiff") for i in range(len(ref_fulls))] + [("far", ".npz")]
                if near_crops:
                    parts.append(("near", ".npz"))
                capture = store.allocate_capture(
                    "data" if series_id else "bringup", camera_sn=cam_st["sn"],
                    captured_at=datetime.datetime.fromtimestamp(t_list[0], datetime.timezone.utc), parts=parts,
                )
                paths = capture.paths
                full_paths = paths[:len(ref_fulls)]
                far_path = paths[len(ref_fulls)]
                near_path = paths[-1] if near_crops else None
            else:
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                suffix = f"_{clean_tag}" if clean_tag else ""
                sdir = self.out_root / f"turb_{stamp}{suffix}_{lat.profile.sn}"
                sdir.mkdir(parents=True, exist_ok=True)
                full_paths = [sdir / f"ref_full_{i:02d}.tiff" for i in range(len(ref_fulls))]
                far_path = sdir / "roi_far_u16.npz"
                near_path = sdir / "roi_near_u16.npz"

            for path, rfull in zip(full_paths, ref_fulls):
                core.write_tiff_u16_atomic(path, rfull)

            # Save lossless 16-bit ROI stacks
            t_arr = np.asarray(t_list, dtype=np.float64)
            np.savez(
                far_path,
                roi_u16=np.stack(far_crops, axis=0),
                raw_box=np.asarray(far_rbox, dtype=np.int32),
                roi_box=np.asarray(far_roi, dtype=np.int32),
                t_unix=t_arr,
            )
            if near_crops and near_roi is not None and near_rbox is not None:
                np.savez(
                    near_path,
                    roi_u16=np.stack(near_crops, axis=0),
                    raw_box=np.asarray(near_rbox, dtype=np.int32),
                    roi_box=np.asarray(near_roi, dtype=np.int32),
                    t_unix=t_arr,
                )

            # Read motor steps best-effort (never fail recording if motors disconnected)
            motors_snap: dict[str, Any] = {}
            if not self.cam.mock:
                mres = read_motors_readonly(mock=False)
                if mres.get("ok"):
                    m_dict = mres.get("motors") or {}
                    zm = m_dict.get("zoom") or {}
                    fm = m_dict.get("focus") or {}
                    motors_snap = {
                        "zoom_pos": zm.get("pos"),
                        "focus_pos": fm.get("pos"),
                        "zoom_temp_c": zm.get("temp_c"),
                        "focus_temp_c": fm.get("temp_c"),
                    }

            meta = {
                "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "tag": clean_tag,
                "camera_sn": lat.profile.sn,
                "camera_name": lat.profile.name,
                "mla_n": lat.profile.mla_n,
                "flip180": lat.profile.flip180,
                "exposure_ms": cam_st["exp_ms"],
                "black_level": 80.0,
                "gain_db": 0.0,
                "sensor_temp_c_start_end": [temp_list[0], temp_list[-1]],
                "mainboard_temp_c_start_end": [cam_st["mainboard_temp_c"], self.cam.status()["mainboard_temp_c"]],
                "z_est_m": z_est_m,
                "n_frames": len(far_crops),
                "duration_s": round(float(t_arr[-1] - t_arr[0]), 2),
                "far_roi_box": list(far_roi),
                "far_raw_box": list(far_rbox),
                "near_roi_box": list(near_roi) if near_roi else None,
                "near_raw_box": list(near_rbox) if near_rbox else None,
                "lattice_source": lat.source_label,
                "white_src": white_src,
                "dark_src": dark_src,
                "motors": motors_snap,
                "mock": self.cam.mock,
                "mock_mode": self.cam.mock_mode if self.cam.mock else None,
            }
            if capture is None:
                write_json_atomic(sdir / "session_meta.json", meta, allow_nan=False)

            # Write AGENTS.md-compliant capture_note.txt
            note_lines = [
                f"Tag: {clean_tag or 'none'} | Estimated Z: {z_est_m if z_est_m else 'unspecified'} m",
                f"flip180={lat.profile.flip180} | ReverseXY: False",
                f"SensorTemp: {temp_list[0]} -> {temp_list[-1]} C",
                f"Lens/Motors: Nikon AF-S 70-200mm f/2.8E locked F2.8 (VR unpowered) | motors={motors_snap}",
                f"Frames: {len(far_crops)} in {meta['duration_s']} s (3 full ref TIFFs + lossless uint16 Far/Near ROI crops)",
                f"Far ROI (ml y0,y1,x0,x1): {far_roi} | Near ROI: {near_roi}",
                f"Assets: lattice={lat.source_label}, white={white_src}, dark={dark_src}",
            ]
            note_path = (store.experiment_dir if store is not None else sdir) / "capture_note.txt"
            if not note_path.exists() or capture is None:
                write_capture_note(
                    note_path,
                    session=capture.capture_id if capture is not None else sdir.name,
                    camera_model=lat.profile.name,
                    camera_sn=cam_st["sn"],
                    pixel_format="Mono12",
                    exposure_ms=float(meta["exposure_ms"]),
                    gain_db=0.0,
                    black_level_sdk_units=80.0,
                    lens_mla_moved="unchanged",
                    aperture_note="Nikon 70-200E F2.8 fixed open",
                    extra_lines=note_lines,
                    timestamp_local=meta["created_at"],
                )

            qc = {"n_frames": len(far_crops), "first_frame_unix": float(t_arr[0]), "last_frame_unix": float(t_arr[-1])}
            if references is not None:
                far_qa = thermal_occlusion_qa(far_crops, references[0])
                near_qa = thermal_occlusion_qa(near_crops, references[1])
                both_clear = len(far_crops) - len(set(far_qa["suspect_indices"]) | set(near_qa["suspect_indices"]))
                qc.update({
                    "near_suspect": len(near_qa["suspect_indices"]), "far_suspect": len(far_qa["suspect_indices"]),
                    "both_clear": both_clear, "usable_overlap": both_clear >= 20,
                })
                write_json_atomic(
                    store.analysis_dir / f"{capture.capture_id}_occlusion_qa.json",
                    {"far": far_qa, "near": near_qa, **qc}, allow_nan=False,
                )
            if capture is not None:
                store.append_capture(
                    role=capture.role, files=capture.files, capture_id=capture.capture_id, seq=capture.seq,
                    captured_at=capture.captured_at_utc, camera_sn=capture.camera_sn, tag=clean_tag,
                    lens="Nikon AF-S 70-200mm f/2.8E FL ED VR", exp_ms=meta["exposure_ms"],
                    gain_db=0.0, black_level=80.0, pixel_format="Mono12", aperture=2.8,
                    temp_sensor_c=temp_list[0], temp_mainboard_c=cam_st["mainboard_temp_c"],
                    zoom_pos=motors_snap.get("zoom_pos"), focus_pos=motors_snap.get("focus_pos"),
                    extra={**meta, **qc, "camera_sn": capture.camera_sn, "series_id": series_id},
                )
                return {**qc, "capture_id": capture.capture_id}

            # Run full-pupil analysis & 6-panel figure
            summary = core.analyze_turbulence_session(sdir, lat, dark_f32=dark_f32, white_net_f32=white_f32)

            entry = {
                "id": sdir.name,
                "tag": clean_tag,
                "z_est_m": z_est_m,
                "n_frames": summary["n_frames"],
                "duration_s": summary["duration_s"],
                "std_D_far": summary["far_disparity"]["std_D_iso"],
                "equiv_sigma_z_m": summary["far_disparity"]["equiv_sigma_z_m"],
                "corr_D": summary["near_control"]["corr_D_far_vs_near"],
                "r0_cm": summary["dimm_far"]["r0_cm"],
                "has_report": (sdir / "turbulence_report.png").is_file(),
            }
            with self.lock:
                self.sessions.append(entry)
                self.sessions = self.sessions[-25:]
        except Exception as ex:
            if series_id is not None:
                raise
            traceback.print_exc()
            with self.lock:
                self.rec_error = str(ex)
        finally:
            if series_id is None:
                with self.lock:
                    self.rec_state = "idle"

    def status_payload(self) -> dict[str, Any]:
        cam_st = self.cam.status()
        with self.lock:
            lat = self.lat
            tr = list(self.trace)
            z_est = self.z_est_m
            far_roi = list(self.far_roi) if self.far_roi else None
            near_roi = list(self.near_roi) if self.near_roi else None
            vmax_pct = self.vmax_pct
            rec_state = self.rec_state
            rec_prog = dict(self.rec_progress)
            rec_err = self.rec_error
            thermal_status = dict(self.thermal_status)
            white_status = dict(self.white_status)
            sessions = list(self.sessions)
            far_sat = self._far_sat_now
            near_sat = self._near_sat_now
            white_src = self.white_src
            dark_src = self.dark_src

        # Compute rolling last-15s live stats
        t_now = tr[-1]["t"] if tr else 0.0
        win_tr = [p for p in tr if (t_now - p["t"]) <= 15.0]
        d_far = np.array([p["D_far"] if p["D_far"] is not None else np.nan for p in win_tr], dtype=np.float64)
        d_near = np.array([p["D_near"] if p["D_near"] is not None else np.nan for p in win_tr], dtype=np.float64)
        g_dx = np.array([p["far_dx"] if p["far_dx"] is not None else np.nan for p in win_tr], dtype=np.float64)
        g_dy = np.array([p["far_dy"] if p["far_dy"] is not None else np.nan for p in win_tr], dtype=np.float64)

        def _rstd(a: np.ndarray) -> float | None:
            v = a[np.isfinite(a)]
            return core._safe_float(float(np.std(v, ddof=1))) if v.size >= 4 else None

        sig_df = _rstd(d_far)
        sig_dn = _rstd(d_near)
        sig_xy = None
        sx_v, sy_v = _rstd(g_dx), _rstd(g_dy)
        if sx_v is not None and sy_v is not None:
            sig_xy = round(math.hypot(sx_v, sy_v), 4)
        corr_dn = core._pearson(d_far, d_near)

        r0_live = None
        eq_z_live = None
        if lat is not None and len(win_tr) >= 5:
            lx = np.array([p["dimm_lx"] if p["dimm_lx"] is not None else np.nan for p in win_tr], dtype=np.float64)
            tx = np.array([p["dimm_tx"] if p["dimm_tx"] is not None else np.nan for p in win_tr], dtype=np.float64)
            ly = np.array([p["dimm_ly"] if p["dimm_ly"] is not None else np.nan for p in win_tr], dtype=np.float64)
            ty = np.array([p["dimm_ty"] if p["dimm_ty"] is not None else np.nan for p in win_tr], dtype=np.float64)
            dm = core.compute_dimm_metrics(lx, tx, ly, ty, lat.profile, lat.fast_ring, z_est_m=z_est)
            r0_live = dm["r0_cm"]
            if sig_df is not None and z_est is not None and z_est > 0:
                eq_z_live = round(sig_df * (z_est**2) / lat.profile.nominal_A_px_m, 3)

        # Compact trace for live SVG (centered around median)
        t0_tr = tr[0]["t"] if tr else 0.0
        f_med = float(np.nanmedian([p["D_far"] if p["D_far"] is not None else np.nan for p in tr])) if tr else 0.0
        n_vals = [p["D_near"] for p in tr if p["D_near"] is not None]
        n_med = float(np.median(n_vals)) if n_vals else 0.0
        if not math.isfinite(f_med):
            f_med = 0.0
        svg_pts = []
        for p in tr[-120:]:
            svg_pts.append([
                round(p["t"] - t0_tr, 2),
                round((p["D_far"] - f_med) * 1e3, 3) if p["D_far"] is not None else None,
                round((p["D_near"] - n_med) * 1e3, 3) if p["D_near"] is not None else None,
            ])

        return {
            "cam": cam_st,
            "grid_hw": [lat.nr, lat.nc] if lat else None,
            "lattice_source": lat.source_label if lat else None,
            "white_src": white_src,
            "dark_src": dark_src,
            "far_roi": far_roi,
            "near_roi": near_roi,
            "far_sat_px": far_sat,
            "near_sat_px": near_sat,
            "vmax_pct": vmax_pct,
            "z_est_m": z_est,
            "rec_state": rec_state,
            "rec_progress": rec_prog,
            "rec_error": rec_err,
            "thermal": thermal_status,
            "white_field": white_status,
            "white_exp_ms": self.white_exp_ms,
            "topic_mode": self.topic_store is not None,
            "live_metrics": {
                "std_D_far_e3": round(sig_df * 1e3, 3) if sig_df is not None else None,
                "std_D_near_e3": round(sig_dn * 1e3, 3) if sig_dn is not None else None,
                "corr_far_near": corr_dn,
                "shift_xy_vpx": sig_xy,
                "r0_cm": r0_live,
                "equiv_sigma_z_m": eq_z_live,
            },
            "trace": svg_pts,
            "sessions": sessions,
        }

    def iter_mjpeg(self, kind: str):
        last_seq = -1
        while not self.stop_event.is_set():
            with self._jpg_cond:
                while self._jpg_seq == last_seq and not self.stop_event.is_set():
                    self._jpg_cond.wait(timeout=1.0)
                last_seq = self._jpg_seq
                jpg = self._live_jpg if kind == "live" else self._diff_jpg
            if jpg:
                yield jpg

    def shutdown(self) -> None:
        self.stop_event.set()
        with self._jpg_cond:
            self._jpg_cond.notify_all()
        self.cam.stop()


# =============================================================================
# 3. Minimalist Light-Theme Web UI
# =============================================================================
INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>光场湍流观测 Viewer</title>
<style>
  :root{--bg:#f8fafc;--card:#ffffff;--bd:#e2e8f0;--tx:#0f172a;--mut:#64748b;--red:#dc2626;--blue:#2563eb;--ok:#15803d;--warn:#b45309;}
  *{box-sizing:border-box;margin:0;padding:0;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;}
  body{background:var(--bg);color:var(--tx);padding:14px 18px;}
  main{max-width:1520px;margin:0 auto;display:flex;flex-direction:column;gap:12px;}
  header{display:flex;align-items:center;justify-content:space-between;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;gap:10px;flex-wrap:wrap;}
  .hl,.hr{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
  h1{font-size:18px;font-weight:700;}
  .pill{padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#e2e8f0;color:#334155;}
  .pill.ok{background:#dcfce7;color:#166534;} .pill.busy{background:#dbeafe;color:#1d4ed8;} .pill.bad{background:#fee2e2;color:#991b1b;} .pill.warn{background:#fef3c7;color:#92400e;}
  .meta{font-size:12px;color:var(--mut);}
  select,input,button{font-size:13px;border:1px solid #cbd5e1;border-radius:7px;padding:6px 10px;background:#fff;color:var(--tx);}
  button{cursor:pointer;font-weight:600;} button:hover:not(:disabled){background:#f1f5f9;} button:disabled{opacity:.45;cursor:not-allowed;}
  button.primary{background:#0f172a;color:#fff;border-color:#0f172a;} button.primary:hover:not(:disabled){background:#1e293b;}
  button.active-far{background:#fef2f2;border-color:var(--red);color:var(--red);}
  button.active-near{background:#eff6ff;border-color:var(--blue);color:var(--blue);}
  button.danger{color:#b91c1c;border-color:#fecaca;}
  .views{display:grid;grid-template-columns:1.18fr 1fr;gap:12px;}
  .card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px;display:flex;flex-direction:column;gap:8px;}
  .ctop{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;}
  .ctitle{font-size:13px;font-weight:700;color:#334155;}
  .frame-wrap{position:relative;width:100%;background:#0f172a;border-radius:7px;overflow:hidden;user-select:none;}
  .frame-wrap img{display:block;width:100%;height:auto;pointer-events:none;}
  #dragBox{position:absolute;display:none;border:2px dashed #facc15;background:rgba(250,204,21,.15);pointer-events:none;}
  .bar{display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;flex-wrap:wrap;}
  .metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;}
  .mcard{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 12px;}
  .mlabel{font-size:12px;color:var(--mut);margin-bottom:4px;}
  .mval{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums;}
  .munit{font-size:12px;color:var(--mut);margin-left:4px;}
  .mval.far{color:var(--red);} .mval.near{color:var(--blue);} .mval.warn{color:var(--warn);} .mval.ok{color:var(--ok);}
  .bottom{display:grid;grid-template-columns:1.35fr 1fr;gap:12px;}
  #plot{width:100%;height:210px;display:block;}
  table{width:100%;border-collapse:collapse;font-size:12.5px;}
  th,td{padding:6px 8px;border-bottom:1px solid #f1f5f9;text-align:left;}
  th{color:var(--mut);font-weight:600;}
  tbody tr{cursor:pointer;} tbody tr:hover{background:#f8fafc;} tbody tr.sel{background:#eff6ff;}
  .report-card img{width:100%;height:auto;border-radius:7px;border:1px solid var(--bd);}
  .hidden{display:none;}
</style>
</head>
<body>
<main>
<header>
  <div class="hl">
    <h1>光场湍流观测</h1>
    <span id="pill" class="pill">连接中</span>
    <span id="camInfo" class="meta">—</span>
  </div>
  <div class="hr">
    <select id="mockSel" class="hidden" title="仿真模式">
      <option value="turbulence">仿真: 空气湍流</option>
      <option value="shake">仿真: 脚架刚体晃动</option>
      <option value="vr_defocus">仿真: 镜头VR共模离焦</option>
    </select>
    <select id="expSel" title="曝光时间">
      <option value="10">10 ms</option><option value="20">20 ms</option><option value="30">30 ms</option>
      <option value="40">40 ms</option><option value="50">50 ms</option><option value="80">80 ms</option><option value="120">120 ms</option>
    </select>
    <button id="btnQuit" class="danger">退出</button>
  </div>
</header>

<section class="views">
  <div class="card">
    <div class="ctop">
      <span class="ctitle">中心视角（拖拽框选 ROI）</span>
      <div class="hr">
        <button id="btnModeFar" class="active-far">框远目标 (红)</button>
        <button id="btnModeNear">框近参考 (蓝)</button>
        <button id="btnClearNear">清近框</button>
      </div>
    </div>
    <div class="frame-wrap" id="liveWrap">
      <img id="liveImg" src="/stream/live.mjpg" alt="">
      <div id="dragBox"></div>
    </div>
  </div>
  <div class="card">
    <div class="ctop">
      <span class="ctitle">实时增强帧差 I(t) - I_ref</span>
      <div class="hr">
        <select id="vmaxSel" title="伪彩色阶">
          <option value="5">±5% (20×)</option>
          <option value="10" selected>±10% (10×)</option>
          <option value="20">±20% (5×)</option>
        </select>
        <button id="btnResetRef">重置参考帧</button>
      </div>
    </div>
    <div class="frame-wrap" style="background:#f1f5f9;">
      <img id="diffImg" src="/stream/diff.mjpg" alt="">
    </div>
  </div>
</section>

<section class="bar">
  <button id="btnRec" class="primary" disabled>开始录制</button>
  <select id="durSel">
    <option value="15">15 s</option>
    <option value="30">30 s</option>
    <option value="60" selected>60 s</option>
    <option value="90">90 s</option>
  </select>
  <input id="tagInp" type="text" placeholder="场景标签 (如 3F_12m_base / 4F_100m)" style="width:230px;">
  <input id="zInp" type="number" step="0.5" min="1" max="500" placeholder="估距 Z (m, 可选)" style="width:140px;">
  <button id="btnThermal" disabled title="两靶无遮挡时开始，按当前画面记录遮挡参考">开始 90 分钟双靶采集</button>
  <input id="thermalNote" type="text" placeholder="进四楼 / 上电时间 (可选)" style="width:210px;">
  <span id="recStat" class="meta"></span>
</section>
<section class="bar hidden" id="whiteBar">
  <button id="btnWhiteHead" disabled>拍开头白场</button>
  <button id="btnWhiteTail" disabled>拍结尾白场</button>
  <span class="meta" id="whiteStat">白屏遮满镜头视场后按键，等页面提示拍完再移开</span>
</section>

<section class="metrics">
  <div class="mcard"><div class="mlabel">远端 σ_D (近15s)</div><span id="mDf" class="mval far">—</span><span class="munit">10⁻³ vpx</span></div>
  <div class="mcard"><div class="mlabel">近端 σ_D (近15s)</div><span id="mDn" class="mval near">—</span><span class="munit">10⁻³ vpx</span></div>
  <div class="mcard"><div class="mlabel">远近视差相关 r</div><span id="mCorr" class="mval">—</span><span class="munit">(检 VR/焦漂)</span></div>
  <div class="mcard"><div class="mlabel">中心平移 σ_xy</div><span id="mShift" class="mval">—</span><span class="munit">vpx (检晃动)</span></div>
  <div class="mcard"><div class="mlabel">DIMM r₀ / 等效 σ_Z</div><span id="mR0" class="mval ok">—</span><span id="mR0u" class="munit">cm</span></div>
</section>

<section class="bottom">
  <div class="card">
    <div class="ctop"><span class="ctitle">实时 ΔD(t) 曲线（红=远目标，蓝=近参考，单位 10⁻³ vpx/step）</span></div>
    <svg id="plot" viewBox="0 0 760 210"></svg>
  </div>
  <div class="card">
    <div class="ctop"><span class="ctitle">历史录制（点击查看 6 联诊断图）</span></div>
    <div style="max-height:210px;overflow:auto;">
      <table>
        <thead><tr><th>标签 / 会话</th><th>Z</th><th>σ_D(e-3)</th><th>r(F,N)</th><th>r₀(cm)</th></tr></thead>
        <tbody id="sessBody"></tbody>
      </table>
    </div>
  </div>
</section>

<section id="reportCard" class="card report-card hidden">
  <div class="ctop">
    <span id="reportTitle" class="ctitle">离线全瞳 6 联诊断报告</span>
    <a id="reportJsonLink" class="meta" href="#" target="_blank">下载 summary.json</a>
  </div>
  <img id="reportImg" alt="">
</section>
</main>
<script>
const $=id=>document.getElementById(id);
let st=null, dragMode='far', dragging=false, dStart=null, selSess=null, lastAutoSess=null;

async function post(url, body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  return await r.json();
}

function setDragMode(m){
  dragMode=m;
  $('btnModeFar').className=(m==='far')?'active-far':'';
  $('btnModeNear').className=(m==='near')?'active-near':'';
}
$('btnModeFar').onclick=()=>setDragMode('far');
$('btnModeNear').onclick=()=>setDragMode('near');
$('btnClearNear').onclick=async()=>{await post('/api/roi',{which:'near',box:null});};
$('btnResetRef').onclick=async()=>{await post('/api/reset_ref',{});};
$('vmaxSel').onchange=async()=>{await post('/api/config',{vmax_pct:parseFloat($('vmaxSel').value)});};
$('expSel').onchange=async()=>{await post('/api/config',{exp_ms:parseInt($('expSel').value,10)});};
$('zInp').onchange=async()=>{await post('/api/config',{z_est_m:$('zInp').value?parseFloat($('zInp').value):null});};
$('mockSel').onchange=async()=>{await post('/api/config',{mock_mode:$('mockSel').value});};
$('btnRec').onclick=async()=>{
  const dur=parseFloat($('durSel').value);
  const tag=$('tagInp').value.trim();
  const z=$('zInp').value?parseFloat($('zInp').value):null;
  await post('/api/record',{duration_s:dur,tag,z_est_m:z});
};
$('btnThermal').onclick=async()=>{
  $('btnThermal').disabled=true;
  const r=await post('/api/thermal',{note:$('thermalNote').value.trim()});
  if(!r.ok) alert(r.error);
};
for(const [id,phase] of [['btnWhiteHead','head'],['btnWhiteTail','tail']]){
  $(id).onclick=async()=>{
    $(id).disabled=true;
    const r=await post('/api/white',{phase});
    if(!r.ok) alert(r.error);
  };
}
$('btnQuit').onclick=async()=>{if(confirm('退出湍流观测 Viewer？')) await post('/api/shutdown',{});};

// Interactive ROI drag on live preview
const wrap=$('liveWrap'), dbox=$('dragBox');
wrap.addEventListener('mousedown', e=>{
  if(!st || !st.grid_hw || st.rec_state!=='idle') return;
  const r=wrap.getBoundingClientRect();
  dragging=true;
  dStart={x:e.clientX-r.left, y:e.clientY-r.top, w:r.width, h:r.height};
  dbox.style.display='block';
  dbox.style.borderColor=(dragMode==='far')?'#dc2626':'#2563eb';
  dbox.style.left=dStart.x+'px'; dbox.style.top=dStart.y+'px';
  dbox.style.width='0px'; dbox.style.height='0px';
});
window.addEventListener('mousemove', e=>{
  if(!dragging || !dStart) return;
  const r=wrap.getBoundingClientRect();
  const x=Math.max(0,Math.min(r.width, e.clientX-r.left));
  const y=Math.max(0,Math.min(r.height, e.clientY-r.top));
  dbox.style.left=Math.min(dStart.x,x)+'px';
  dbox.style.top=Math.min(dStart.y,y)+'px';
  dbox.style.width=Math.abs(x-dStart.x)+'px';
  dbox.style.height=Math.abs(y-dStart.y)+'px';
});
window.addEventListener('mouseup', async e=>{
  if(!dragging || !dStart) return;
  dragging=false;
  dbox.style.display='none';
  const r=wrap.getBoundingClientRect();
  const x=Math.max(0,Math.min(r.width, e.clientX-r.left));
  const y=Math.max(0,Math.min(r.height, e.clientY-r.top));
  if(Math.abs(x-dStart.x)<12 || Math.abs(y-dStart.y)<12) return;
  const [nr, nc]=st.grid_hw;
  const x0=Math.round(Math.min(dStart.x,x)/r.width*nc);
  const x1=Math.round(Math.max(dStart.x,x)/r.width*nc);
  const y0=Math.round(Math.min(dStart.y,y)/r.height*nr);
  const y1=Math.round(Math.max(dStart.y,y)/r.height*nr);
  await post('/api/roi',{which:dragMode, box:[y0,y1,x0,x1]});
});

function drawTrace(pts){
  const svg=$('plot');
  const W=760,H=210,L=48,R=16,T=14,B=26,pw=W-L-R,ph=H-T-B;
  if(!pts || pts.length<2){svg.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#94a3b8" font-size="13">等待帧流…</text>`;return;}
  const tmin=pts[0][0], tmax=Math.max(pts[pts.length-1][0], tmin+5);
  let ymax=5.0;
  for(const p of pts){
    if(p[1]!==null) ymax=Math.max(ymax, Math.abs(p[1])*1.25);
    if(p[2]!==null) ymax=Math.max(ymax, Math.abs(p[2])*1.25);
  }
  const sx=t=>L+(t-tmin)/(tmax-tmin)*pw;
  const sy=v=>T+(ymax-v)/(2*ymax)*ph;
  let out=`<line x1="${L}" y1="${sy(0)}" x2="${W-R}" y2="${sy(0)}" stroke="#cbd5e1" stroke-dasharray="4,4"/>`;
  out+=`<line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="#94a3b8"/><line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#94a3b8"/>`;
  for(const yv of [-ymax,0,ymax]){
    out+=`<text x="${L-6}" y="${sy(yv)+4}" text-anchor="end" font-size="11" fill="#64748b">${yv===0?'0':yv.toFixed(1)}</text>`;
  }
  const poly=(idx,col)=>{
    let d='';
    for(const p of pts){
      if(p[idx]===null) continue;
      d+=(d?' L':'M')+sx(p[0]).toFixed(1)+','+sy(p[idx]).toFixed(1);
    }
    return d?`<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>`:'';
  };
  out+=poly(2,'#2563eb')+poly(1,'#dc2626');
  out+=`<text x="${W-R}" y="${H-6}" text-anchor="end" font-size="11" fill="#64748b">${(tmax-tmin).toFixed(1)} s 窗口</text>`;
  svg.innerHTML=out;
}

function showSession(id){
  selSess=id;
  $('reportCard').classList.remove('hidden');
  $('reportTitle').textContent=`离线全瞳 6 联诊断报告 — ${id}`;
  $('reportImg').src=`/session/${id}/turbulence_report.png?t=${Date.now()}`;
  $('reportJsonLink').href=`/session/${id}/summary.json`;
}

function render(){
  if(!st) return;
  const c=st.cam;
  const pill=$('pill');
  if(st.rec_state==='recording'){pill.textContent=`录制中 ${st.rec_progress.elapsed_s}/${st.rec_progress.target_s}s (${st.rec_progress.captured}帧)`;pill.className='pill busy';}
  else if(st.rec_state==='thermal'){pill.textContent='定时双靶采集中';pill.className='pill busy';}
  else if(st.rec_state==='white'){pill.textContent='正在拍白场，请保持白屏位置';pill.className='pill busy';}
  else if(st.rec_state==='analyzing'){pill.textContent='全瞳离线精算中…';pill.className='pill busy';}
  else if(!c.fresh){pill.textContent=c.error||'连接中';pill.className='pill warn';}
  else if(st.far_sat_px>0){pill.textContent=`远ROI过曝 ${st.far_sat_px}px`;pill.className='pill bad';}
  else {pill.textContent='就绪';pill.className='pill ok';}

  $('camInfo').textContent=`${c.name} (${c.sn}) | ${c.fps} fps | T=${c.sensor_temp_c!==null?c.sensor_temp_c+'°C':'—'} | 格点:${st.lattice_source||'—'} | 白场:${st.white_src}`;
  $('mockSel').classList.toggle('hidden', !c.mock);
  if(c.mock && document.activeElement!==$('mockSel')) $('mockSel').value=c.mock_mode||'turbulence';
  if(!c.exp_pending && document.activeElement!==$('expSel')) $('expSel').value=String(c.exp_ms);

  const busy=(st.rec_state!=='idle');
  $('btnRec').disabled=busy||!c.fresh||!st.far_roi;
  $('btnThermal').disabled=busy||!c.fresh||c.exp_pending||!st.far_roi||!st.near_roi||(!c.mock&&c.sn!=='CFR24070002');
  $('thermalNote').disabled=busy;
  $('expSel').disabled=busy||!c.fresh;
  $('btnModeFar').disabled=busy; $('btnModeNear').disabled=busy; $('btnClearNear').disabled=busy;
  const th=st.thermal;
  const white=st.white_field;
  $('whiteBar').classList.toggle('hidden', !st.topic_mode);
  const whiteReady=!busy&&c.fresh&&!c.exp_pending&&(c.mock||c.sn==='CFR24070002');
  $('btnWhiteHead').disabled=!whiteReady;
  $('btnWhiteTail').disabled=!whiteReady||th.status!=='finished';
  $('btnWhiteHead').textContent=`拍开头白场（${st.white_exp_ms} ms）`;
  $('btnWhiteTail').textContent=`拍结尾白场（${st.white_exp_ms} ms）`;
  $('whiteStat').textContent=st.rec_state==='white'?'请保持白屏位置':
    [white.head?`开头 5 帧已保存（${white.head.exposure_ms} ms）`:'',
     white.tail?`结尾 5 帧已保存（${white.tail.exposure_ms} ms）`:''].filter(Boolean).join(' · ')||
    '白屏遮满镜头视场后按键，等页面提示拍完再移开';
  $('recStat').textContent=st.rec_error?('错误: '+st.rec_error):(th.total?
    `${th.completed}/${th.total} 组 · 双靶有效帧达标 ${th.usable_overlap||0} 组 · ${th.directory}`:'');

  const m=st.live_metrics;
  $('mDf').textContent=m.std_D_far_e3!==null?m.std_D_far_e3.toFixed(2):'—';
  $('mDn').textContent=m.std_D_near_e3!==null?m.std_D_near_e3.toFixed(2):'—';
  const cr=$('mCorr');
  cr.textContent=m.corr_far_near!==null?((m.corr_far_near>=0?'+':'')+m.corr_far_near.toFixed(2)):'—';
  cr.className='mval '+(m.corr_far_near!==null && Math.abs(m.corr_far_near)>=0.55?'warn':'');
  $('mShift').textContent=m.shift_xy_vpx!==null?m.shift_xy_vpx.toFixed(3):'—';
  if(m.r0_cm!==null){
    $('mR0').textContent=m.r0_cm.toFixed(1)+(m.equiv_sigma_z_m!==null?` / ${m.equiv_sigma_z_m.toFixed(2)}`:'');
    $('mR0u').textContent=m.equiv_sigma_z_m!==null?'cm / m':'cm';
  }else{$('mR0').textContent='—';$('mR0u').textContent='cm';}

  drawTrace(st.trace);

  const tb=$('sessBody'); tb.innerHTML='';
  const ss=st.sessions||[];
  for(let i=ss.length-1;i>=0;i--){
    const s=ss[i];
    const tr=document.createElement('tr');
    if(s.id===selSess) tr.className='sel';
    tr.innerHTML=`<td>${s.tag||s.id}</td><td>${s.z_est_m?s.z_est_m+'m':'—'}</td><td>${s.std_D_far!==null?(s.std_D_far*1e3).toFixed(2):'—'}</td><td>${s.corr_D!==null?s.corr_D.toFixed(2):'—'}</td><td>${s.r0_cm!==null?s.r0_cm.toFixed(1):'—'}</td>`;
    tr.onclick=()=>showSession(s.id);
    tb.appendChild(tr);
  }
  if(ss.length){
    const newest=ss[ss.length-1].id;
    if(newest!==lastAutoSess){lastAutoSess=newest; if(ss[ss.length-1].has_report) showSession(newest);}
  }
}

async function poll(){
  try{const r=await fetch('/api/status'); st=await r.json(); render();}catch(e){}
  setTimeout(poll, 450);
}
poll();
</script>
</body>
</html>
"""


def create_http_server(
    app: TurbulenceObserverApp,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    def _get_session_file(h) -> None:
        path = urlparse(h.path).path
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[2] in ("turbulence_report.png", "summary.json", "timeseries.csv"):
            sid = pathlib.Path(parts[1]).name
            fpath = app.out_root / sid / parts[2]
            if fpath.is_file():
                data = fpath.read_bytes()
                ctype = "image/png" if parts[2].endswith(".png") else ("application/json" if parts[2].endswith(".json") else "text/csv")
                send_bytes(h, 200, ctype, data)
                return
        h.send_error(404)

    def _post_roi(h, body: dict[str, Any]) -> None:
        res = app.set_roi(str(body.get("which", "")), body.get("box"))
        code = 409 if (not res.get("ok") and app.rec_state != "idle") else 200
        send_json(h, res, code=code)

    def _post_config(h, body: dict[str, Any]) -> None:
        try:
            res = app.set_config(body)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        code = 409 if (not res.get("ok") and app.rec_state != "idle") else 200
        send_json(h, res, code=code)

    def _post_record(h, body: dict[str, Any]) -> None:
        try:
            dur = float(body.get("duration_s", 60.0))
            tag = str(body.get("tag", ""))
            z_est_m = body.get("z_est_m")
            res = app.start_recording(duration_s=dur, tag=tag, z_est_m=z_est_m)
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        code = 409 if (not res.get("ok") and app.rec_state != "idle") else 200
        send_json(h, res, code=code)

    get_routes = {
        "/": lambda h: send_html(h, INDEX_HTML),
        "/index.html": lambda h: send_html(h, INDEX_HTML),
        "/api/status": lambda h: send_json(h, app.status_payload()),
        "/stream/live.mjpg": lambda h: stream_mjpg(
            h, app._jpg_cond, lambda: app._jpg_seq, lambda: app._live_jpg, app.stop_event
        ),
        "/stream/diff.mjpg": lambda h: stream_mjpg(
            h, app._jpg_cond, lambda: app._jpg_seq, lambda: app._diff_jpg, app.stop_event
        ),
        "/session/": _get_session_file,
    }
    post_routes = {
        "/api/roi": _post_roi,
        "/api/reset_ref": lambda h, _body: send_json(h, app.reset_reference()),
        "/api/config": _post_config,
        "/api/record": _post_record,
        "/api/thermal": lambda h, body: send_json(
            h, app.start_thermal(str(body.get("note", ""))[:500], smoke=body.get("smoke") is True),
        ),
        "/api/white": lambda h, body: send_json(h, app.start_white(str(body.get("phase", "")))),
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
    today = datetime.datetime.now().strftime("%Y%m%d")
    ap = argparse.ArgumentParser(description="Minimalist Light-Field Turbulence Observer Viewer")
    ap.add_argument("--out-dir", type=str, default=rf"D:\{today}_turbulence")
    ap.add_argument("--topic-dir", type=pathlib.Path, help="Experiment root with flat raw/ and captures.jsonl")
    ap.add_argument("--white-exp-ms", type=int, default=80)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--exp-ms", type=int, default=80)
    ap.add_argument("--sn", type=str, default="", help="Optional target camera serial number")
    ap.add_argument("--centers", type=str, default="")
    ap.add_argument("--white", type=str, default="")
    ap.add_argument("--dark-dir", type=str, default="")
    ap.add_argument("--mock", action="store_true", help="Run with synthetic 9x9 light-field stream")
    ap.add_argument("--mock-mode", type=str, default="turbulence", choices=["turbulence", "shake", "vr_defocus"])
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    app = TurbulenceObserverApp(
        out_root=out_dir,
        exp_ms=args.exp_ms,
        target_sn=args.sn,
        centers_path=pathlib.Path(args.centers) if args.centers else None,
        white_path=pathlib.Path(args.white) if args.white else None,
        dark_dir=pathlib.Path(args.dark_dir) if args.dark_dir else None,
        mock=args.mock,
        mock_mode=args.mock_mode,
        topic_dir=args.topic_dir,
        white_exp_ms=args.white_exp_ms,
    )
    srv = create_http_server(app, "127.0.0.1", int(args.port))
    print(f"LF_TURBULENCE_VIEWER_READY http://127.0.0.1:{args.port} out_dir={out_dir} mock={args.mock}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
