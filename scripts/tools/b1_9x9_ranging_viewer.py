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
import collections
import copy
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import queue
import shutil
import sys
import threading
import time
import traceback
import uuid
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

import b1_9x9_core as core  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
from lf_common.camera import (  # noqa: E402
    CameraBackend,
    CameraStreamWorker,
    MockCameraBackend,
)
from lf_common.capture_store import CaptureStore, resolve_topic_asset  # noqa: E402
from lf_common.io import (  # noqa: E402
    write_capture_note,
    write_json_atomic,
)
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    send_bytes,
    send_html,
    send_jpg,
    send_json,
    stream_mjpg,
)

CAM_SN = "CFR24070002"
CAM_IP = "192.168.102.12"
CAM_MASK = "255.255.255.0"
PREVIEW_W, PREVIEW_H = 828, 620  # Clean 4:3 display scaled from upright 9x9 (1038x777)

DEFAULT_OUT_DIR = pathlib.Path(r"D:\20261201_m9_4f_100m_b1")
DEFAULT_DARK_DIR = resolve_topic_asset(
    r"D:\20261201_m9_dark_pla_cap\analysis\bare\masters",
    r"D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters",
)
DEFAULT_CENTERS_PATH = resolve_topic_asset(
    r"D:\20261201_m9_4f_100m_b1\analysis\refs\mla_centers_9x9_20261201.npy",
    r"D:\20261201\_4f_bringup\mla_centers_9x9_20261201.npy",
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    write_json_atomic(path, obj, allow_nan=False)


def _encode_jpg(bgr: np.ndarray, quality: int = 86) -> bytes:
    return encode_jpg(bgr, quality=quality)


def _array_sha256(arr: np.ndarray | float | None) -> str:
    if arr is None:
        return ""
    if isinstance(arr, (int, float)):
        return f"scalar:{float(arr):.6g}"
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.shape}|{a.dtype.str}|".encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


MAX_LIDAR_LF_TIME_GAP_S = 3.0
MAX_CLEAN_LIDAR_SAMPLES = 128
SUPPORTED_RANGING_MODES = ("smart_steady", "steady5", "steady10", "steady15", "fast")


def parse_strict_bool(body: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise ValueError(f"{key} must be a JSON boolean")
    return val


def parse_strict_int(body: dict[str, Any], key: str, default: int) -> int:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer")
    return val


def parse_strict_float(body: dict[str, Any], key: str, default: float | None = None) -> float | None:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{key} out of float range") from exc
    if not math.isfinite(f):
        raise ValueError(f"{key} must be finite")
    return f


def parse_anchor_start_body(
    body: Any,
    *,
    default_mode: str = "smart_steady",
    default_adaptive: bool = False,
    default_n_shots: int = 5,
    default_interval_s: float = 15.0,
    default_max_se_mpx: float | None = None,
) -> dict[str, Any]:
    """Strict shared validator for both standalone and unified anchor_start HTTP endpoints."""
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    adaptive = parse_strict_bool(body, "adaptive", default_adaptive)
    eff_default_n = (4 if adaptive else default_n_shots) if default_adaptive != adaptive else default_n_shots
    n_shots = parse_strict_int(body, "n_shots", eff_default_n)
    interval_s = parse_strict_float(body, "interval_s", default_interval_s)
    assert interval_s is not None
    raw_mode = body.get("mode", "smart_steady" if (adaptive and "mode" not in body) else default_mode)
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        raise ValueError("mode must be a non-empty string")
    mode = raw_mode.strip()
    mref_val = parse_strict_float(body, "manual_ref_m", None)
    allow_ne = parse_strict_bool(body, "allow_nonempty", False)
    reuse_recent = parse_strict_bool(body, "reuse_recent", True)
    max_se = parse_strict_float(body, "max_se_mpx", default_max_se_mpx if adaptive else None)
    max_blocks = (
        parse_strict_int(body, "max_blocks", max(n_shots + 8, 16))
        if "max_blocks" in body and body["max_blocks"] is not None
        else None
    )
    max_wall_s = parse_strict_float(body, "max_wall_s", 240.0)
    assert max_wall_s is not None
    if n_shots < 3 or n_shots > 10:
        raise ValueError(f"n_shots must be in 3..10 (got {n_shots})")
    if interval_s < 0.0 or interval_s > 60.0:
        raise ValueError(f"interval_s must be in 0..60 (got {interval_s})")
    if mode not in SUPPORTED_RANGING_MODES:
        raise ValueError(f"unsupported mode: {mode}")
    if mref_val is not None and (mref_val <= 0.5 or mref_val > 500.0):
        raise ValueError(f"manual_ref_m must be in (0.5, 500.0] (got {mref_val})")
    if max_se is not None and (max_se <= 0.05 or max_se > 5.0):
        raise ValueError(f"max_se_mpx must be in (0.05, 5.0] (got {max_se})")
    if max_blocks is not None and (max_blocks < n_shots or max_blocks > 20):
        raise ValueError(f"max_blocks must be in [{n_shots}, 20] (got {max_blocks})")
    if max_wall_s < 15.0 or max_wall_s > 600.0:
        raise ValueError(f"max_wall_s must be in [15, 600] (got {max_wall_s})")
    return {
        "n_shots": n_shots,
        "mode": mode,
        "interval_s": interval_s,
        "manual_ref_m": mref_val,
        "allow_nonempty": allow_ne,
        "adaptive": adaptive,
        "max_se_mpx": max_se,
        "max_blocks": max_blocks,
        "max_wall_s": max_wall_s,
        "reuse_recent": reuse_recent,
    }


def parse_capture_body(body: Any, *, default_mode: str = "smart_steady") -> tuple[float | None, str]:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    mref_val = parse_strict_float(body, "manual_ref_m", None)
    if mref_val is not None and (mref_val <= 0.5 or mref_val > 500.0):
        raise ValueError(f"manual_ref_m must be in (0.5, 500.0] (got {mref_val})")
    raw_mode = body.get("mode", default_mode)
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        raise ValueError("mode must be a non-empty string")
    mode = raw_mode.strip()
    if mode not in SUPPORTED_RANGING_MODES:
        raise ValueError(f"unsupported mode: {mode}")
    return mref_val, mode


def _finite_unix_list(ts_seq: Any) -> list[float]:
    if ts_seq is None:
        return []
    return [float(v) for v in ts_seq if v is not None and math.isfinite(float(v)) and float(v) > 0.0]


def _lidar_to_lf_gap_s(
    lid_ts: list[float] | None,
    lf_ts: list[float] | None,
) -> float | None:
    """Worst-case nearest-frame time gap (s) from each LiDAR frame to actual kept LF frames.

    Unlike a [min, max] convex-hull overlap check, this rejects a LiDAR burst that falls inside an
    empty mid-burst pedestrian gap between LF frames (e.g. LF at 100/120 s, LiDAR at 110 s -> 9.8 s gap).
    """
    if not lid_ts or not lf_ts:
        return None
    worst = 0.0
    for tl in lid_ts:
        d_min = min(abs(tl - tf) for tf in lf_ts)
        if d_min > worst:
            worst = d_min
    return worst


def _lidar_lf_interval_sep_s(
    lid_ts: list[float] | None,
    lf_ts: list[float] | None,
) -> float | None:
    """Gap (s) separating [min(lid), max(lid)] and [min(lf), max(lf)]; 0.0 means the two bursts overlap."""
    if not lid_ts or not lf_ts:
        return None
    lid_lo, lid_hi = min(lid_ts), max(lid_ts)
    lf_lo, lf_hi = min(lf_ts), max(lf_ts)
    if lid_hi < lf_lo:
        return lf_lo - lid_hi
    if lid_lo > lf_hi:
        return lid_lo - lf_hi
    return 0.0


def _is_lidar_time_associated(
    lid_ts: list[float] | None,
    lf_ts: list[float] | None,
    *,
    require_overlap: bool | None = None,
) -> tuple[bool, float | None, float | None, str]:
    """Verify both interval overlap and worst-frame proximity against actual kept LF frames.

    Non-fast modes (e.g. smart_steady, steady5/10/15) ALWAYS enforce strict temporal overlap (sep_s == 0.0)
    even if final-stage outlier filtering trims the surviving LF timestamps below 1.0 s, so a completely
    post-LF LiDAR burst can never silently enter formal error. Only explicit fast bursts (require_overlap=False)
    allow <= 0.5 s start skew while still enforcing worst-frame gap <= 3.0 s.
    """
    gap_s = _lidar_to_lf_gap_s(lid_ts, lf_ts)
    sep_s = _lidar_lf_interval_sep_s(lid_ts, lf_ts)
    if gap_s is None or sep_s is None:
        return False, gap_s, sep_s, "lidar_time_missing"
    lf_span = (max(lf_ts) - min(lf_ts)) if lf_ts else 0.0
    need_overlap = (lf_span >= 1.0) if require_overlap is None else bool(require_overlap)
    max_sep = 0.0 if need_overlap else 0.5
    if sep_s > max_sep + 1e-9:
        return False, gap_s, sep_s, f"lidar_time_desync(non_overlapping,sep={sep_s:.2f}s,gap={gap_s:.2f}s)"
    if gap_s > MAX_LIDAR_LF_TIME_GAP_S:
        return False, gap_s, sep_s, f"lidar_time_desync(gap={gap_s:.2f}s>{MAX_LIDAR_LF_TIME_GAP_S:.1f}s)"
    return True, gap_s, sep_s, ""


def _effective_lf_timestamps(ts_frames: Any, lf_res: dict[str, Any] | None) -> list[float]:
    """Return Unix timestamps of the exact LF frames that participated in the final estimate."""
    raw_list = list(ts_frames) if ts_frames is not None else []
    if not raw_list:
        return []
    temp = lf_res.get("temporal") if isinstance(lf_res, dict) and isinstance(lf_res.get("temporal"), dict) else {}
    keep_idx = temp.get("keep_indices")
    if isinstance(keep_idx, list) and keep_idx:
        out: list[float] = []
        for idx in keep_idx:
            ii = int(idx)
            if 0 <= ii < len(raw_list):
                v = raw_list[ii]
                if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                    out.append(float(v))
        if out:
            return out
    return _finite_unix_list(raw_list)


def _evaluate_lidar_cleanliness(
    met: dict[str, Any],
    *,
    expected_frames: int,
    strict_smart: bool,
) -> tuple[bool, str]:
    """Validate pure-APD2 LiDAR board metrics before allowing them to serve as formal z_ref_m."""
    if not isinstance(met, dict) or not met.get("ok"):
        return False, str((met or {}).get("reason") or "lidar_missing")
    if bool(met.get("ambiguous")):
        return False, f"lidar_ambiguous:{met.get('ambiguous_reason') or 'multiple_candidates'}"
    if bool(met.get("occluded")):
        return False, "lidar_occluded"
    n_valid = int(met.get("n_valid_frames") if met.get("n_valid_frames") is not None else len(met.get("per_frame_z_m") or []))
    n_total = int(met.get("n_total_frames") or expected_frames or 0)
    if strict_smart:
        min_req = min(3, max(2, n_total if n_total >= 2 else max(2, int(expected_frames))))
        if n_valid < min_req:
            return False, f"lidar_insufficient_frames({n_valid}<{min_req})"
        spread = met.get("frame_spread_mm")
        if spread is None or not math.isfinite(float(spread)) or float(spread) > 25.0:
            return False, f"lidar_spread_high({spread})"
        rms = met.get("plane_rms_mm")
        if rms is None or not math.isfinite(float(rms)) or float(rms) > 20.0:
            return False, f"lidar_rms_high({rms})"
    else:
        if n_total >= 2 and n_valid < 2:
            return False, f"lidar_insufficient_frames({n_valid}<2)"
        spread = met.get("frame_spread_mm")
        if n_total >= 2 and (spread is None or not math.isfinite(float(spread)) or float(spread) > 50.0):
            return False, f"lidar_spread_high({spread})"
        rms = met.get("plane_rms_mm")
        if rms is None or not math.isfinite(float(rms)) or float(rms) > 25.0:
            return False, f"lidar_rms_high({rms})"
    return True, ""


def _find_best_dark_master(dark_dir: pathlib.Path | None, exp_ms: int) -> tuple[np.ndarray | float, str]:
    """Load exact-exposure 9x9 real master dark if available, else nearest exposure, else scalar 94.5."""
    if dark_dir is None:
        return 94.5, "scalar_94.5_fallback"
    if dark_dir and dark_dir.is_file() and dark_dir.suffix.lower() == ".npy":
        if dark_dir.name.startswith("master_dark_"):
            sib = dark_dir.parent / f"master_dark_{int(exp_ms):04d}ms.npy"
            if sib.is_file():
                return np.load(sib).astype(np.float32), str(sib)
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


# Fixed 12-bit -> 8-bit preview Gamma LUT (gamma = 1 / 1.8 on fixed [80, 4095], NO per-frame AGC).
# Strictly visual preview only; never alters 12-bit RAW frames or ranging/MTF/depth inputs.
PREVIEW_BLACK_LEVEL: float = 80.0
PREVIEW_GAMMA_EXP: float = 1.0 / 1.8
_PREVIEW_GAMMA_LUT_U8: np.ndarray = np.clip(
    np.rint(
        (
            np.clip(
                (np.arange(4096, dtype=np.float32) - PREVIEW_BLACK_LEVEL) / (4095.0 - PREVIEW_BLACK_LEVEL),
                0.0,
                1.0,
            )
            ** PREVIEW_GAMMA_EXP
        )
        * 255.0
    ),
    0.0,
    255.0,
).astype(np.uint8)


# =============================================================================
# Camera Worker (SN CFR24070002, upright 9x9, auto GigE Force IP)
# =============================================================================
class Camera9x9Worker(CameraStreamWorker):
    def __init__(
        self,
        exp_ms: int = 30,
        sn: str = CAM_SN,
        auto_start: bool = True,
        *,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
        force_ip: str | None = CAM_IP,
        reconnect: bool = False,
        preview_maps: tuple[np.ndarray, np.ndarray] | None = None,
        on_raw_frame: Callable[[np.ndarray], None] | None = None,
        show_guide_box: bool = True,
    ):
        self._preview_lock = threading.Lock()
        self._preview_maps: tuple[np.ndarray, np.ndarray] | None = preview_maps
        self._on_raw_frame: Callable[[np.ndarray], None] | None = on_raw_frame
        self._show_guide_box: bool = bool(show_guide_box)
        sn_clean = str(sn or "").strip()
        if backend_factory is None and mock:
            mock_sn = sn_clean or CAM_SN
            backend_factory = lambda: MockCameraBackend(
                devices=[{"index": 1, "sn": mock_sn, "model_name": "MARS-6500-18GTM-TF (MOCK)"}],
                pixel_format="Mono12",
                shape=(540, 720),
                frame_delay_s=0.03,
            )
        super().__init__(
            backend_factory=backend_factory,
            mock=mock,
            serial=sn_clean or None,
            model_contains=None,
            allow_index_fallback=not bool(sn_clean),
            force_ip=force_ip,
            exp_ms=float(exp_ms),
            black_level=80.0,
            gain_db=0.0,
            reverse_xy=False,
            newest_only=True,
            buffer_count=4,
            disable_frame_rate_limit=True,
            flush_after_exp_change=1,
            preview_builder=self._build_b1_preview,
            placeholders={"main": llv.make_placeholder_jpg(PREVIEW_W, PREVIEW_H, "Connecting 9x9...")},
            poll_temps=True,
            temp_poll_interval_s=5.0,
            reconnect=reconnect,
            auto_start=auto_start,
            async_preview=True,
            preview_min_interval_s=0.08,
            burst_preview_interval_s=0.30,
        )

    def set_preview_maps(self, cx: np.ndarray, cy: np.ndarray) -> None:
        with self._preview_lock:
            self._preview_maps = (np.asarray(cx, dtype=np.float32), np.asarray(cy, dtype=np.float32))

    def set_on_raw_frame(self, cb: Callable[[np.ndarray], None] | None) -> None:
        with self._preview_lock:
            self._on_raw_frame = cb

    def set_show_guide_box(self, show: bool) -> None:
        with self._preview_lock:
            self._show_guide_box = bool(show)

    def get_show_guide_box(self) -> bool:
        with self._preview_lock:
            return bool(self._show_guide_box)

    def _build_b1_preview(self, arr: np.ndarray, _worker: CameraStreamWorker) -> bytes:
        with self._preview_lock:
            pmaps = self._preview_maps
            raw_cb = self._on_raw_frame
            show_box = self._show_guide_box
        if raw_cb is not None:
            try:
                raw_cb(arr)
            except Exception:
                pass
        if pmaps is not None and arr.shape[0] >= 6000 and arr.shape[1] >= 8000:
            # Exact lattice-locked nearest-neighbor remap (~0.9 ms): eliminates 9 vs 9.0085 px chrome moire band
            sub = cv2.remap(arr, pmaps[0], pmaps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        else:
            sub = arr[4::9, 4::9]
        if sub.dtype == np.uint16:
            u8 = _PREVIEW_GAMMA_LUT_U8[np.minimum(sub, 4095)]
        else:
            u8 = _PREVIEW_GAMMA_LUT_U8[np.clip(sub.astype(np.int32, copy=False), 0, 4095)]
        bgr = cv2.cvtColor(cv2.resize(u8, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

        cx, cy = PREVIEW_W // 2, PREVIEW_H // 2
        arm = 28 if show_box else 16
        cv2.line(bgr, (cx - arm, cy), (cx + arm, cy), (34, 197, 94), 1, cv2.LINE_AA)
        cv2.line(bgr, (cx, cy - arm), (cx, cy + arm), (34, 197, 94), 1, cv2.LINE_AA)
        if show_box:
            cv2.rectangle(bgr, (cx - 64, cy - 64), (cx + 64, cy + 64), (34, 197, 94), 1)
        return _encode_jpg(bgr, quality=78)

    def set_exposure_ms(self, exp_ms: int) -> None:
        exp_val = max(5, min(500, int(exp_ms)))
        if int(round(self.exp_ms)) != exp_val:
            self.request_exposure(float(exp_val))

    def has_pending_cmd(self) -> bool:
        with self.lock:
            return self.pending_exp_ms is not None

    def capture_progress(self) -> tuple[int, int]:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None and not req.cancelled:
                cur = int(req.kept_count) if req.stream_queue is not None else len(req.frames)
                return cur, int(req.target_n)
        return 0, 0

    def capture_stream_info(self) -> dict[str, Any]:
        with self.cap_req_lock:
            req = self._active_req
            if req is not None and not req.cancelled:
                cur = int(req.kept_count) if req.stream_queue is not None else len(req.frames)
                return {
                    "cur": cur,
                    "tot": int(req.target_n),
                    "skipped": int(req.skipped_count),
                    "state": str(req.stream_state or ("collecting" if req.stream_queue is None else "acquiring")),
                    "streaming": req.stream_queue is not None,
                }
        return {"cur": 0, "tot": 0, "skipped": 0, "state": "", "streaming": False}

    def grab_raw_burst(
        self,
        n_frames: int = 3,
        timeout: float | None = None,
        min_interval_s: float = 0.0,
        on_frame: Callable[[int, np.ndarray, float], None] | None = None,
    ) -> dict:
        res = super().grab_raw_burst(
            n_frames=n_frames, timeout=timeout, min_interval_s=min_interval_s, on_frame=on_frame
        )
        if not res["ok"]:
            return {"ok": False, "error": res["error"], "frames": res["frames"]}
        exp_val = int(round(res["exp_ms_per_frame"][0])) if res.get("exp_ms_per_frame") else int(round(self.exp_ms))
        return {
            "ok": True,
            "frames": res["frames"],
            "t_frames_unix": res["ts_list"],
            "exp_ms": exp_val,
            "error": "",
        }

    def grab_filtered_burst(
        self,
        target_n: int,
        accept_fn: Callable[[np.ndarray, float], tuple[str, str]],
        timeout: float = 45.0,
        *,
        min_interval_s: float = 0.18,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        res = super().grab_filtered_burst(
            target_n=target_n,
            accept_fn=accept_fn,
            timeout=timeout,
            min_interval_s=min_interval_s,
            cancel_event=cancel_event,
        )
        if not res["ok"]:
            return {
                "ok": False,
                "error": res["error"],
                "frames": res["frames"],
                "skipped": int(res.get("skipped", 0)),
                "evaluated": int(res.get("evaluated", 0)),
                "reason_counts": dict(res.get("reason_counts") or {}),
                "cancelled": bool(res.get("cancelled", False)),
            }
        exp_val = int(round(res["exp_ms_per_frame"][0])) if res.get("exp_ms_per_frame") else int(round(self.exp_ms))
        return {
            "ok": True,
            "frames": res["frames"],
            "t_frames_unix": res["ts_list"],
            "exp_ms": exp_val,
            "skipped": int(res.get("skipped", 0)),
            "evaluated": int(res.get("evaluated", 0)),
            "reason_counts": dict(res.get("reason_counts") or {}),
            "cancelled": False,
            "error": "",
        }

    def status(self) -> dict:
        st = super().status()
        age = st["frame_age_s"]
        return {
            "connected": st["connected"],
            "fresh": bool(st["connected"] and age is not None and age < 3.0),
            "exp_ms": int(round(st["exp_ms"])),
            "exp_pending": st["exp_pending"],
            "fps": st["fps"],
            "sensor_temp_c": st["temps"].get("sensor_temp_c"),
            "error": st["error"],
        }


class _AsyncStationWriter:
    """Bounded single-thread crash-safe background archival writer for B1 stations.

    Eliminates ~350-980 ms of synchronous TIFF/NPZ write blocking after burst completion while
    preserving strict two-phase commit (directory rename -> on_commit records.json/CSV), bounded
    RAM (maxsize=2), explicit flush() barriers that propagate timeouts and write errors, and
    clean on_fail rollback so failed stations never enter committed records or acceptance summaries.
    """

    def __init__(
        self,
        out_dir: pathlib.Path,
        on_commit: Callable[[str, dict[str, Any]], None],
        on_fail: Callable[[str, str], None],
        max_pending: int = 2,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self._on_commit = on_commit
        self._on_fail = on_fail
        self._max_pending = max(1, int(max_pending))
        self._state_lock = threading.Lock()
        self._idle_cond = threading.Condition(self._state_lock)
        self._dq: collections.deque[dict[str, Any]] = collections.deque()
        self._pending = 0
        self._pending_ids: set[str] = set()
        self._last_error = ""
        self._errors_since_flush: list[str] = []
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="b1-disk-writer")
        self._thread.start()

    @property
    def pending_count(self) -> int:
        with self._state_lock:
            return int(self._pending)

    @property
    def last_error(self) -> str:
        with self._state_lock:
            return self._last_error

    def clear_error(self) -> None:
        with self._state_lock:
            self._last_error = ""
            self._errors_since_flush.clear()

    def clear_ui_error_if_idle(self) -> None:
        with self._state_lock:
            if self._pending == 0:
                self._last_error = ""

    def pending_ids(self) -> set[str]:
        with self._state_lock:
            return set(self._pending_ids)

    def enqueue(self, job: dict[str, Any]) -> None:
        st_id = str(job["st_id"])
        with self._idle_cond:
            while (not self._stopped) and len(self._dq) >= self._max_pending:
                self._idle_cond.wait()
            if self._stopped:
                raise RuntimeError("Disk writer already shut down")
            self._dq.append(job)
            self._pending += 1
            self._pending_ids.add(st_id)
            self._idle_cond.notify_all()

    def wait_idle(self, timeout: float = 20.0) -> tuple[bool, str]:
        """Wait until queue drains without consuming accumulated flush errors."""
        deadline = time.monotonic() + float(timeout)
        with self._idle_cond:
            while self._pending > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False, f"disk_flush_timeout(pending={self._pending})"
                self._idle_cond.wait(timeout=rem)
            return True, ""

    def flush(self, timeout: float = 20.0) -> tuple[bool, str]:
        """Wait until all queued writes finish. Returns (idle_and_no_error, error_msg)."""
        deadline = time.monotonic() + float(timeout)
        with self._idle_cond:
            while self._pending > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False, f"disk_flush_timeout(pending={self._pending})"
                self._idle_cond.wait(timeout=rem)
            if self._errors_since_flush:
                err_out = "; ".join(self._errors_since_flush)
                self._errors_since_flush.clear()
                return False, err_out
            return True, ""

    def shutdown(self, timeout: float = 20.0) -> tuple[bool, str]:
        deadline = time.monotonic() + float(timeout)
        with self._idle_cond:
            self._stopped = True
            self._idle_cond.notify_all()
            while self._pending > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False, f"disk_flush_timeout(pending={self._pending})"
                self._idle_cond.wait(timeout=rem)
            errs = list(self._errors_since_flush)
            self._errors_since_flush.clear()
        self._thread.join(timeout=max(2.0, min(5.0, float(timeout))))
        if self._thread.is_alive():
            return False, "; ".join(errs) if errs else "disk_writer_thread_alive"
        if errs:
            return False, "; ".join(errs)
        return True, ""

    def _run(self) -> None:
        while True:
            with self._idle_cond:
                while (not self._dq) and (not self._stopped):
                    self._idle_cond.wait()
                if (not self._dq) and self._stopped:
                    return
                job = self._dq.popleft()
                self._idle_cond.notify_all()
            st_id = str(job["st_id"])
            tmp_dir: pathlib.Path | None = self.out_dir / f"_tmp_{st_id}"
            final_dir: pathlib.Path | None = None
            try:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)

                for oi, fr in enumerate(job["save_frames"]):
                    llv.write_tiff_u16(tmp_dir / f"lf_{oi:02d}.tiff", fr)
                roi_payload = job.get("roi_payload")
                if roi_payload is not None:
                    np.savez(
                        tmp_dir / "roi_stack.npz",
                        roi_u16=roi_payload["roi_u16"],
                        roi_raw_box=roi_payload["roi_raw_box"],
                        t_frames_unix=roi_payload["t_frames_unix"],
                    )
                pts_dict = job.get("pts_dict")
                if pts_dict is not None:
                    np.savez(tmp_dir / "lidar_points.npz", **pts_dict)

                (tmp_dir / "shot_overlay.jpg").write_bytes(job["overlay_jpg"])
                _atomic_write_json(tmp_dir / "meta.json", job["rec"])
                dest_dir = self.out_dir / st_id
                tmp_dir.rename(dest_dir)
                tmp_dir = None
                final_dir = dest_dir
                self._on_commit(st_id, job["rec"])
            except Exception as exc:
                traceback.print_exc()
                if tmp_dir is not None and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                if final_dir is not None and final_dir.exists():
                    failed_dir = self.out_dir / f"_failed_{st_id}_{time.time_ns()}"
                    try:
                        final_dir.rename(failed_dir)
                        shutil.rmtree(failed_dir, ignore_errors=True)
                    except Exception:
                        shutil.rmtree(final_dir, ignore_errors=True)
                err_msg = f"disk_write({st_id}): {exc}"
                with self._state_lock:
                    self._last_error = err_msg
                    self._errors_since_flush.append(err_msg)
                try:
                    self._on_fail(st_id, err_msg)
                except Exception:
                    traceback.print_exc()
            finally:
                with self._idle_cond:
                    self._pending = max(0, self._pending - 1)
                    self._pending_ids.discard(st_id)
                    self._idle_cond.notify_all()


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
        default_mode: str = "steady5",
        capture_only: bool = False,
        all_estimators: bool = False,
        use_lidar: bool = True,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
        shared_cam: Camera9x9Worker | None = None,
        shared_lidar: llv.LidarWorker | None = None,
        shared_cap_lock: threading.Lock | None = None,
        on_shot_complete: Callable[[str, list[np.ndarray], dict[str, Any]], None] | None = None,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lf_frames = int(lf_frames)
        self.lidar_frames = int(lidar_frames)
        self.eval_mode = bool(eval_mode)
        self.default_mode = str(default_mode or "steady5")
        self.capture_only = bool(capture_only)
        self.all_estimators = bool(all_estimators)
        self.use_lidar = bool(use_lidar)
        self.mock = bool(mock)
        self._owns_cam = shared_cam is None
        self._owns_lidar = shared_lidar is None
        self._on_shot_complete = on_shot_complete

        self.lock = threading.Lock()
        self.cap_lock = shared_cap_lock if shared_cap_lock is not None else threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._shutdown_result: tuple[bool, str] | None = None
        self.busy = False
        self.last_error = ""
        self._last_circle: tuple[float, float, float] | None = None
        self._overlay_cache: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._pending_records: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self.records: list[dict[str, Any]] = []
        self.cam: Camera9x9Worker | None = None  # initialized after assets load
        self._disk_writer = _AsyncStationWriter(
            self.out_dir,
            on_commit=self._commit_archived_station,
            on_fail=self._rollback_failed_station,
            max_pending=2,
        )

        # Auto-discover existing frozen calib, paired white, and refined centers inside out_dir
        auto_calib = resolve_topic_asset(
            self.out_dir / "analysis" / "b1_campaign" / "calib_9x9_b1_frozen.json",
            self.out_dir / "calib_9x9_b1_frozen.json",
        )
        auto_white = resolve_topic_asset(
            self.out_dir / "white_paired" / "white_net_f32.npy",
            self.out_dir / "analysis" / "refs" / "white_net_f32.npy",
        )
        auto_centers = resolve_topic_asset(
            self.out_dir / "white_paired" / "mla_centers_refined.npy",
            self.out_dir / "analysis" / "refs" / "mla_centers_refined.npy",
            self.out_dir / "analysis" / "refs" / "mla_centers_9x9_20261201.npy",
        )

        self.calib_path: pathlib.Path | None = (
            pathlib.Path(calib_path) if calib_path else (auto_calib if auto_calib.is_file() else None)
        )
        self._base_calib_path: pathlib.Path | None = None
        self._base_calib_sha256: str = ""
        self._base_calib_lineage_error: str = ""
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
        self._dark_cache: dict[int, tuple[np.ndarray | float, str]] = {}
        self.white_net_f32: np.ndarray | None = None
        self.white_src: str = ""
        self._white_sha_pair: tuple[int, str] = (0, "")
        self._centers_sha_pair: tuple[int, str] = (0, "")
        self._dark_sha_pair: tuple[int, str] = (0, "")
        self._max_station_num: int = 0
        self._anchor_session: dict[str, Any] | None = None
        self._ended_anchor_cids: collections.deque[str] = collections.deque(maxlen=256)
        self._anchor_job_lock = threading.Lock()
        self._anchor_job_thread: threading.Thread | None = None
        self._anchor_cancel_event = threading.Event()
        self._active_cap_lock = threading.Lock()
        self._active_cap_id: str | None = None
        self._active_cap_cancel: threading.Event | None = None
        self._active_cap_committing: bool = False
        self._active_cap_is_anchor: bool = False
        self._recent_anchor_blocks: collections.deque[dict[str, Any]] = collections.deque(maxlen=32)
        self._anchor_commit_started: bool = False
        self._shutting_down: bool = False
        self._anchor_job_state: dict[str, Any] = {
            "state": "idle",
            "phase": "",
            "shot_cur": 0,
            "shot_tot": 0,
            "wait_rem_s": 0,
            "n_valid": 0,
            "n_kept": 0,
            "skipped_blocks": 0,
            "reused_blocks": 0,
            "adaptive": False,
            "target_se_mpx": None,
            "z_anchor_m": None,
            "delta_mpx": {},
            "std_mpx": {},
            "se_mpx": {},
            "ptp_mpx": {},
            "self_verify_mean_err_m": None,
            "self_verify_max_abs_err_m": None,
            "reload_committed": False,
            "out_calib_path": "",
            "out_calib_sha256": "",
            "final_live_calib_sha256": "",
            "report_path": "",
            "anchor_run_dir": "",
            "error": "",
            "message": "",
            "started_at": "",
            "finished_at": "",
        }
        self._reload_state: dict[str, Any] = {
            "in_progress": False,
            "target_sha256": "",
            "target_path": "",
            "last_ok": None,
            "last_sha256": "",
            "last_error": "",
            "seq": 0,
        }

        if self.calib_path and self.calib_path.is_file():
            res_cal = self.load_calib_file(self.calib_path, _init=True)
            if not res_cal.get("ok"):
                raise RuntimeError(f"Failed to load calib {self.calib_path}: {res_cal.get('error')}")
        else:
            self._load_optical_assets(exp_ms)

        self.motors_info = llv.read_motors_readonly(mock=self.mock)
        self._load_existing_records()
        self._write_capture_note()

        if shared_cam is not None:
            self.cam = shared_cam
            if self.lat is not None:
                self.cam.set_preview_maps(self.lat.cx, self.lat.cy)
        else:
            self.cam = Camera9x9Worker(
                exp_ms=exp_ms,
                sn=CAM_SN,
                auto_start=True,
                mock=self.mock,
                backend_factory=backend_factory,
                preview_maps=(self.lat.cx, self.lat.cy) if self.lat is not None else None,
            )
        if shared_lidar is not None:
            self.lidar = shared_lidar
        else:
            self.lidar = (
                llv.LidarWorker(init_power=lidar_power, depth_max_m=125.0, auto_start=True, mock=self.mock)
                if self.use_lidar
                else None
            )

    @staticmethod
    def _freeze_array(arr: np.ndarray | float | None) -> np.ndarray | float | None:
        if isinstance(arr, np.ndarray):
            arr.setflags(write=False)
        return arr

    def _cached_array_sha(self, arr: np.ndarray | float | None, cache_attr: str) -> str:
        if arr is None:
            return ""
        if isinstance(arr, (int, float)):
            return _array_sha256(arr)
        # Recompute directly for small test/mock arrays so even in-place edits are caught; cache 65MP frozen arrays by id
        if arr.size <= 2_000_000:
            return _array_sha256(arr)
        pair = getattr(self, cache_attr, None)
        aid = id(arr)
        if pair is not None and pair[0] == aid and pair[1]:
            return pair[1]
        sha = _array_sha256(arr)
        setattr(self, cache_attr, (aid, sha))
        return sha

    def _check_anchor_guard_locked(
        self,
        anchor_token: str | None,
        *,
        require_phase: str | None = None,
    ) -> str | None:
        sess = getattr(self, "_anchor_session", None)
        if sess is not None and time.monotonic() > float(sess.get("expires_at", 0.0)):
            self._anchor_session = None
            sess = None
        if anchor_token is not None:
            tok = str(anchor_token).strip()
            if sess is None or str(sess.get("token", "")) != tok:
                return "anchor_session_inactive_or_expired"
            if require_phase is not None and str(sess.get("phase", "")) != require_phase:
                return f"anchor_session_wrong_phase(got={sess.get('phase')},need={require_phase})"
            ttl_s = float(sess.get("ttl_s", 300.0))
            sess["expires_at"] = max(float(sess.get("expires_at", 0.0)), time.monotonic() + ttl_s)
            return None
        if sess is not None:
            return f"锚定会话进行中(phase={sess.get('phase')})，禁止正式采集或修改"
        return None

    def begin_anchor_session(
        self,
        *,
        ttl_s: float = 300.0,
        allow_nonempty: bool = False,
        client_session_id: str | None = None,
        _owner: str = "external",
    ) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中，无法开启锚定会话"}
        try:
            dw = getattr(self, "_disk_writer", None)
            if dw is not None:
                ok_fl, err_fl = dw.wait_idle(timeout=15.0)
                if not ok_fl:
                    return {"ok": False, "error": f"后台落盘未完成: {err_fl}"}
            ttl_val = max(30.0, min(1800.0, float(ttl_s)))
            cid = str(client_session_id).strip() if client_session_id is not None and str(client_session_id).strip() else ""
            owner_str = "ui_job" if str(_owner) == "ui_job" else "external"
            with self.lock:
                if getattr(self, "_shutting_down", False):
                    return {"ok": False, "error": "viewer_shutting_down"}
                ended_cids = getattr(self, "_ended_anchor_cids", None)
                if cid and ended_cids is not None and cid in ended_cids:
                    return {"ok": False, "error": "anchor_client_session_id_already_ended"}
                sess = getattr(self, "_anchor_session", None)
                if sess is not None and time.monotonic() > float(sess.get("expires_at", 0.0)):
                    self._anchor_session = None
                    sess = None
                if sess is not None:
                    if cid and str(sess.get("client_session_id", "")) == cid and str(sess.get("owner", "external")) == owner_str:
                        sess["expires_at"] = max(float(sess.get("expires_at", 0.0)), time.monotonic() + ttl_val)
                        return {
                            "ok": True,
                            "anchor_token": str(sess["token"]),
                            "session_id": str(sess["session_id"]),
                            "client_session_id": cid,
                            "phase": str(sess["phase"]),
                            "initial_records_count": int(sess.get("initial_records_count", len(self.records))),
                            "out_dir": str(self.out_dir.resolve()),
                            "anchor_run_dir": str((self.out_dir / "_anchor_runs" / str(sess["session_id"])).resolve()),
                            "idempotent_replay": True,
                        }
                    return {"ok": False, "error": "anchor_session_already_active"}
                if self.records and not allow_nonempty:
                    return {
                        "ok": False,
                        "error": f"viewer_has_existing_records(n={len(self.records)})",
                    }
                tok = uuid.uuid4().hex
                sess_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{tok[:8]}"
                cid_use = cid or tok
                self._anchor_session = {
                    "token": tok,
                    "session_id": sess_id,
                    "client_session_id": cid_use,
                    "owner": owner_str,
                    "phase": "capturing",
                    "ttl_s": ttl_val,
                    "expires_at": time.monotonic() + ttl_val,
                    "started_at": time.time(),
                    "initial_records_count": len(self.records),
                    "shot_seq": 0,
                }
                init_rc = len(self.records)
            return {
                "ok": True,
                "anchor_token": tok,
                "session_id": sess_id,
                "client_session_id": cid_use,
                "phase": "capturing",
                "initial_records_count": init_rc,
                "out_dir": str(self.out_dir.resolve()),
                "anchor_run_dir": str((self.out_dir / "_anchor_runs" / sess_id).resolve()),
            }
        finally:
            self.cap_lock.release()

    def seal_anchor_session(
        self,
        anchor_token: str,
        *,
        timeout_s: float = 25.0,
        deadline_monotonic: float | None = None,
        allow_ui_owner: bool = False,
    ) -> dict[str, Any]:
        dl = time.monotonic() + max(0.0, float(timeout_s))
        if deadline_monotonic is not None:
            dl = min(dl, float(deadline_monotonic))
        rem_lock = dl - time.monotonic()
        if rem_lock <= 0.0 or (not self.cap_lock.acquire(timeout=rem_lock)):
            return {"ok": False, "error": "anchor_seal_lock_timeout"}
        try:
            dw = getattr(self, "_disk_writer", None)
            if dw is not None:
                rem_flush = dl - time.monotonic()
                if rem_flush <= 0.0:
                    return {"ok": False, "error": "anchor_seal_flush_timeout: deadline_exceeded"}
                ok_fl, err_fl = dw.wait_idle(timeout=rem_flush)
                if not ok_fl:
                    return {"ok": False, "error": f"anchor_seal_flush_timeout: {err_fl}"}
            tok = str(anchor_token or "").strip()
            with self.lock:
                sess = getattr(self, "_anchor_session", None)
                if sess is None or str(sess.get("token", "")) != tok:
                    return {"ok": False, "error": "anchor_session_inactive_or_expired"}
                if str(sess.get("owner", "external")) == "ui_job" and not allow_ui_owner:
                    return {"ok": False, "error": "ui_anchor_job_owns_session_use_cancel"}
                sess["phase"] = "cleanup_and_reload"
                sess["expires_at"] = max(
                    float(sess.get("expires_at", 0.0)),
                    time.monotonic() + max(60.0, float(sess.get("ttl_s", 300.0))),
                )
                rc = len(self.records)
            return {"ok": True, "phase": "cleanup_and_reload", "records_count": rc}
        finally:
            self.cap_lock.release()

    def end_anchor_session(
        self,
        anchor_token: str | None = None,
        *,
        client_session_id: str | None = None,
        timeout_s: float = 25.0,
        deadline_monotonic: float | None = None,
        allow_ui_owner: bool = False,
    ) -> dict[str, Any]:
        tok = str(anchor_token or "").strip()
        cid = str(client_session_id or "").strip()
        if not tok and not cid:
            return {"ok": False, "error": "anchor_token_or_client_session_id_required"}
        dl = time.monotonic() + max(0.0, float(timeout_s))
        if deadline_monotonic is not None:
            dl = min(dl, float(deadline_monotonic))
        rem_lock = dl - time.monotonic()
        if rem_lock <= 0.0 or (not self.cap_lock.acquire(timeout=rem_lock)):
            return {"ok": False, "error": "anchor_end_lock_timeout"}
        try:
            dw = getattr(self, "_disk_writer", None)
            if dw is not None:
                rem_flush = dl - time.monotonic()
                if rem_flush > 0.0:
                    dw.wait_idle(timeout=rem_flush)
            with self.lock:
                sess = getattr(self, "_anchor_session", None)
                ended_cids = getattr(self, "_ended_anchor_cids", None)
                if ended_cids is None:
                    ended_cids = collections.deque(maxlen=256)
                    self._ended_anchor_cids = ended_cids
                if sess is None:
                    if cid and cid not in ended_cids:
                        ended_cids.append(cid)
                    return {"ok": True, "already_ended": True}
                tok_ok = bool(tok) and str(sess.get("token", "")) == tok
                cid_ok = bool(cid) and str(sess.get("client_session_id", "")) == cid
                if str(sess.get("owner", "external")) == "ui_job" and not allow_ui_owner:
                    if tok_ok or cid_ok:
                        return {"ok": False, "error": "ui_anchor_job_owns_session_use_cancel"}
                    if cid and cid not in ended_cids:
                        ended_cids.append(cid)
                    return {"ok": False, "error": "anchor_token_mismatch"}
                if cid and cid not in ended_cids:
                    ended_cids.append(cid)
                if not (tok_ok or cid_ok):
                    return {"ok": False, "error": "anchor_token_mismatch"}
                sess_cid = str(sess.get("client_session_id", "")).strip()
                if sess_cid and sess_cid not in ended_cids:
                    ended_cids.append(sess_cid)
                self._anchor_session = None
            return {"ok": True}
        finally:
            self.cap_lock.release()

    @staticmethod
    def _resolve_base_calib_lineage(
        p: pathlib.Path,
        cfg: dict[str, Any],
        file_sha: str,
    ) -> tuple[pathlib.Path | None, str, str]:
        """Resolve traceable non-anchored base calibration path and verify its on-disk SHA256."""
        za_meta = cfg.get("zero_anchor")
        if not isinstance(za_meta, dict):
            return p.resolve(), str(file_sha), ""
        bp_raw = str(za_meta.get("base_calib_path") or "").strip()
        bsha_raw = str(za_meta.get("base_calib_sha256") or "").strip()
        if not bp_raw:
            return None, "", "已锚定标定缺少 base_calib_path，无法追溯原始底座"
        if not bsha_raw:
            return None, "", "已锚定标定缺少 base_calib_sha256，无法核验原始底座完整性"
        bp = pathlib.Path(bp_raw)
        if not bp.is_file():
            return None, "", f"原始底座标定文件不存在: {bp}"
        try:
            bp_res = bp.resolve()
            bp_bytes = bp_res.read_bytes()
            bp_sha = hashlib.sha256(bp_bytes).hexdigest()
            bp_cfg = json.loads(bp_bytes.decode("utf-8"))
        except Exception as exc:
            return None, "", f"读取原始底座标定失败: {exc}"
        if not isinstance(bp_cfg, dict):
            return None, "", "原始底座标定 JSON 结构无效"
        if isinstance(bp_cfg.get("zero_anchor"), dict):
            return None, "", "原始底座文件已含 zero_anchor，禁止链式叠加锚定"
        try:
            core.validate_calib_model(bp_cfg)
        except ValueError as exc:
            return None, "", f"原始底座标定模型无效: {exc}"
        if bp_sha != bsha_raw:
            return None, "", f"原始底座标定文件内容已变更(got={bp_sha[:12]},expected={bsha_raw[:12]})"
        return bp_res, bp_sha, ""

    @staticmethod
    def _format_anchor_error_cn(reason: str) -> str:
        r = str(reason or "").strip()
        if not r:
            return "锚定失败"
        if "anchor_target_moved" in r:
            return f"锚定期间目标移动，请固定靶标后重试（{r}）"
        if "sensor_temp_drifting" in r:
            return f"传感器温度仍在漂移，请等待预热稳定后重试（{r}）"
        if "jump=" in r:
            return f"零点跳变超限，请检查 TEC 温度与镜头变焦/对焦（{r}）"
        if "std=" in r or "ptp=" in r or "se=" in r:
            return f"离散超限，疑似有人走动或强湍流，清场后重试（{r}）"
        if "insufficient_clean_shots" in r or "insufficient_inliers_after_mad" in r:
            return f"有效稳定组数不足（遮挡/过曝/扰动），清场后重试（{r}）"
        if "camera_exp_ms_mismatch" in r or "exp_ms_mismatch" in r:
            return f"相机曝光与标定不一致（{r}）"
        if "lidar_not_scanning" in r:
            return "激光雷达未扫描且未填手输距离"
        if "viewer_missing_real_white_field" in r or "uniform_fallback_white" in r:
            return "缺少实拍白场，请先拍白场或加载含白场的标定"
        if "final_live_white" in r:
            return f"交接复核发现白场已变更，请核对白场后重新锚定（{r}）"
        if "final_live_dark" in r:
            return f"交接复核发现暗场已变更，请核对暗场后重新锚定（{r}）"
        if "final_live_centers" in r:
            return f"交接复核发现格点已变更，请核对格点后重新锚定（{r}）"
        if "final_live_calib_sha_mismatch" in r:
            return f"交接复核发现在线标定 SHA 已变更，请核对标定（{r}）"
        if "final_live_records_count_mismatch" in r or "final_live_pending_records_present" in r:
            return f"交接复核发现正式记录数变化，请核对数据目录（{r}）"
        if "anchor_session_not_released" in r or "viewer_busy_at_handoff" in r or "anchor_session_inactive_at_handoff" in r:
            return f"交接状态未就绪，请检查采集状态（{r}）"
        return r

    def is_anchor_job_running(self) -> bool:
        job_lock = getattr(self, "_anchor_job_lock", None)
        if job_lock is None:
            return False
        with job_lock:
            th = getattr(self, "_anchor_job_thread", None)
            return bool(th is not None and th.is_alive())

    def _set_anchor_job_fields(self, **kwargs: Any) -> None:
        with self.lock:
            st = getattr(self, "_anchor_job_state", None)
            if isinstance(st, dict):
                st.update(kwargs)

    def _allocate_anchor_output_paths(self, base_p: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
        import anchor_b1_9x9_zero as anz

        ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cand_dir = base_p.parent
        if anz._is_within_dir(cand_dir, self.out_dir):
            cand_dir = self.out_dir.parent / f"{self.out_dir.name}_anchor_calibs"
        out_p = (cand_dir / f"{base_p.stem}_anchored_{ts_tag}.json").resolve()
        rep_p = out_p.with_name(f"{out_p.stem}_report.json").resolve()
        if out_p.exists() or rep_p.exists():
            sfx = uuid.uuid4().hex[:6]
            out_p = (cand_dir / f"{base_p.stem}_anchored_{ts_tag}_{sfx}.json").resolve()
            rep_p = out_p.with_name(f"{out_p.stem}_report.json").resolve()
        return out_p, rep_p

    def start_anchor_job(
        self,
        *,
        n_shots: int = 5,
        mode: str | None = None,
        interval_s: float = 15.0,
        manual_ref_m: float | None = None,
        allow_nonempty: bool = False,
        adaptive: bool = False,
        max_se_mpx: float | None = None,
        max_blocks: int | None = None,
        max_wall_s: float = 180.0,
        reuse_recent: bool = True,
    ) -> dict[str, Any]:
        """Start an isolated background zero-point anchor job using anchor_b1_9x9_zero's audited logic."""
        import anchor_b1_9x9_zero as anz

        if isinstance(allow_nonempty, bool) is False:
            return {"ok": False, "error": "allow_nonempty 必须为布尔值", "http_status": 400}
        if isinstance(adaptive, bool) is False:
            return {"ok": False, "error": "adaptive 必须为布尔值", "http_status": 400}
        if isinstance(reuse_recent, bool) is False:
            return {"ok": False, "error": "reuse_recent 必须为布尔值", "http_status": 400}
        if isinstance(n_shots, bool) or not isinstance(n_shots, int):
            return {"ok": False, "error": "n_shots 必须为整数", "http_status": 400}
        n_req = int(n_shots)
        if n_req < 3 or n_req > 10:
            return {"ok": False, "error": f"n_shots 必须在 3..10 之间（收到 {n_req}）", "http_status": 400}
        if isinstance(interval_s, bool):
            return {"ok": False, "error": "interval_s 必须为数值", "http_status": 400}
        try:
            iv_s = float(interval_s)
        except (TypeError, ValueError, OverflowError):
            return {"ok": False, "error": f"无效 interval_s: {interval_s}", "http_status": 400}
        if (not math.isfinite(iv_s)) or iv_s < 0.0 or iv_s > 60.0:
            return {"ok": False, "error": f"interval_s 必须在 0..60 秒之间（收到 {interval_s}）", "http_status": 400}
        mode_k = str(mode or self.default_mode or "steady5")
        if mode_k not in ("smart_steady", "steady5", "steady10", "steady15", "fast"):
            return {"ok": False, "error": f"不支持的采集模式: {mode_k}", "http_status": 400}
        eff_se: float | None = None
        if max_se_mpx is not None:
            if isinstance(max_se_mpx, bool):
                return {"ok": False, "error": "max_se_mpx 必须为数值", "http_status": 400}
            try:
                eff_se = float(max_se_mpx)
            except (TypeError, ValueError, OverflowError):
                return {"ok": False, "error": f"无效 max_se_mpx: {max_se_mpx}", "http_status": 400}
            if (not math.isfinite(eff_se)) or eff_se <= 0.05 or eff_se > 5.0:
                return {"ok": False, "error": f"max_se_mpx 必须在 (0.05, 5.0] 之间（收到 {max_se_mpx}）", "http_status": 400}
        elif adaptive:
            eff_se = 0.65
        eff_max_blocks = int(max_blocks) if max_blocks is not None else max(n_req + 8, 16)
        if eff_max_blocks < n_req or eff_max_blocks > 20:
            return {"ok": False, "error": f"max_blocks 必须在 [{n_req}, 20] 之间", "http_status": 400}
        if isinstance(max_wall_s, bool) or not math.isfinite(float(max_wall_s)) or float(max_wall_s) < 15.0 or float(max_wall_s) > 600.0:
            return {"ok": False, "error": f"max_wall_s 必须在 15..600 秒之间", "http_status": 400}
        wall_lim_s = float(max_wall_s)
        mref_val: float | None = None
        if manual_ref_m is not None:
            if isinstance(manual_ref_m, bool):
                return {"ok": False, "error": "manual_ref_m 必须为数值", "http_status": 400}
            try:
                mref_val = float(manual_ref_m)
            except (TypeError, ValueError, OverflowError):
                return {"ok": False, "error": f"无效手输距离: {manual_ref_m}", "http_status": 400}
            if (not math.isfinite(mref_val)) or mref_val <= 0.5 or mref_val > 500.0:
                return {"ok": False, "error": f"无效手输距离: {manual_ref_m}", "http_status": 400}

        if self.capture_only:
            return {"ok": False, "error": "capture_only 模式下不可执行零点锚定", "http_status": 409}

        with self._anchor_job_lock:
            if getattr(self, "_shutting_down", False):
                return {"ok": False, "error": "服务正在退出，无法启动锚定", "http_status": 409}
            if self._anchor_job_thread is not None and self._anchor_job_thread.is_alive():
                return {"ok": False, "error": "锚定任务已在运行中", "http_status": 409}

            with self.lock:
                base_p = self._base_calib_path
                expected_base_sha = str(getattr(self, "_base_calib_sha256", "") or "")
                lineage_err = str(getattr(self, "_base_calib_lineage_error", "") or "")
                pre_live_sha = str(self.calib_sha256 or "")
            if lineage_err:
                return {"ok": False, "error": lineage_err, "http_status": 409}
            if base_p is None or not expected_base_sha or not base_p.is_file():
                return {"ok": False, "error": "未加载可追溯的原始底座标定 JSON，无法锚定", "http_status": 409}

            try:
                base_bytes = base_p.read_bytes()
                base_sha = hashlib.sha256(base_bytes).hexdigest()
                if base_sha != expected_base_sha:
                    return {
                        "ok": False,
                        "error": f"底座标定文件内容已变更(got={base_sha[:12]},expected={expected_base_sha[:12]})，请先重新加载底座标定",
                        "http_status": 409,
                    }
                base_calib = json.loads(base_bytes.decode("utf-8"))
                if not isinstance(base_calib, dict) or isinstance(base_calib.get("zero_anchor"), dict):
                    return {"ok": False, "error": "底座标定文件无效或已含 zero_anchor，禁止链式叠加锚定", "http_status": 409}
                est_name = str(base_calib.get("estimator") or "").strip()
                is_blend = bool(est_name in ("blend_esf_jf49", "blend_fftbp_jf49") or base_calib.get("blend_components"))
                req_ests = anz._required_component_estimators(base_calib)
            except Exception as exc:
                return {"ok": False, "error": f"读取底座标定失败: {exc}", "http_status": 409}

            # Fast pre-flight BEFORE locking session
            st0 = self.status()
            cam0 = st0.get("cam") or {}
            if not bool(cam0.get("fresh")):
                return {"ok": False, "error": "相机未就绪", "http_status": 409}
            if mref_val is None and not bool((st0.get("lidar") or {}).get("scanning")):
                return {"ok": False, "error": "激光雷达未扫描且未填手输距离", "http_status": 409}
            if (st0.get("records") or []) and not allow_nonempty:
                return {"ok": False, "error": "已有正式记录，请新建目录或清空后再锚定", "http_status": 409}
            if not st0.get("has_white") or str(st0.get("white_src") or "") in ("", "uniform_fallback"):
                return {"ok": False, "error": "缺少实拍白场，请先拍白场", "http_status": 409}
            if bool(cam0.get("exp_pending")):
                return {"ok": False, "error": "曝光切换中，请稍候再锚定", "http_status": 409}
            if st0.get("has_calib"):
                live_sha = str(st0.get("calib_sha256") or "")
                live_est = str(st0.get("calib_estimator") or "")
                live_blend = [str(c) for c in (st0.get("calib_blend_components") or [])]
                live_za = st0.get("calib_zero_anchor")
                compatible = (live_sha == base_sha) or (
                    isinstance(live_za, dict)
                    and str(live_za.get("base_calib_sha256") or "") == base_sha
                    and live_est == est_name
                    and ((not is_blend) or (live_blend == req_ests))
                )
                if not compatible:
                    return {"ok": False, "error": f"当前标定({live_est})与底座标定({est_name})谱系不一致", "http_status": 409}

            # Open isolated server anchor session SYNCHRONOUSLY before returning HTTP 200 (zero race window!)
            client_session_id = f"ui_{uuid.uuid4().hex}"
            session_ttl_s = max(120.0, (wall_lim_s + 90.0) if adaptive else (float(n_req) * (iv_s + 50.0) + 90.0))
            bg = self.begin_anchor_session(
                ttl_s=session_ttl_s,
                allow_nonempty=bool(allow_nonempty),
                client_session_id=client_session_id,
                _owner="ui_job",
            )
            if not bg.get("ok") or not bg.get("anchor_token"):
                return {"ok": False, "error": str(bg.get("error") or "无法开启锚定会话"), "http_status": 409}

            anchor_token = str(bg["anchor_token"])
            anchor_run_dir = str(bg.get("anchor_run_dir") or "")

            try:
                # Re-verify base lineage, on-disk SHA, and live calib identity AFTER holding session lock!
                with self.lock:
                    if getattr(self, "_shutting_down", False):
                        raise RuntimeError("viewer_shutting_down")
                    base_p_lk = self._base_calib_path
                    expected_base_sha_lk = str(getattr(self, "_base_calib_sha256", "") or "")
                    lineage_err_lk = str(getattr(self, "_base_calib_lineage_error", "") or "")
                    live_sha_lk = str(self.calib_sha256 or "")
                if lineage_err_lk:
                    raise RuntimeError(lineage_err_lk)
                if (
                    base_p_lk is None
                    or base_p_lk != base_p
                    or expected_base_sha_lk != expected_base_sha
                    or live_sha_lk != pre_live_sha
                ):
                    raise RuntimeError("锚定启动期间在线标定或底座已变更，请重试")
                if not base_p_lk.is_file():
                    raise RuntimeError(f"原始底座标定文件不存在: {base_p_lk}")
                base_bytes_lk = base_p_lk.read_bytes()
                base_sha_lk = hashlib.sha256(base_bytes_lk).hexdigest()
                if base_sha_lk != expected_base_sha_lk:
                    raise RuntimeError(f"底座标定文件内容已变更(got={base_sha_lk[:12]},expected={expected_base_sha_lk[:12]})")
                base_calib_lk = json.loads(base_bytes_lk.decode("utf-8"))
                if not isinstance(base_calib_lk, dict) or isinstance(base_calib_lk.get("zero_anchor"), dict):
                    raise RuntimeError("底座标定文件无效或已含 zero_anchor，禁止链式叠加锚定")
                est_name_lk = str(base_calib_lk.get("estimator") or "").strip()
                is_blend_lk = bool(
                    est_name_lk in ("blend_esf_jf49", "blend_fftbp_jf49") or base_calib_lk.get("blend_components")
                )
                req_ests_lk = anz._required_component_estimators(base_calib_lk)
                base_exp_lk = base_calib_lk.get("exp_ms")

                out_p, rep_p = self._allocate_anchor_output_paths(base_p_lk)
                st_locked = self.status()
                p_files, p_dirs = anz._collect_live_protected_paths(st_locked)
                anz._validate_distinct_paths(
                    base_p=base_p_lk, out_p=out_p, rep_p=rep_p, input_paths=p_files, protected_dirs=p_dirs
                )
                # Re-check locked exposure, white, lidar, and calib compatibility after holding session lock
                cam_lk = st_locked.get("cam") or {}
                if not bool(cam_lk.get("fresh")):
                    raise RuntimeError("相机未就绪")
                if mref_val is None and not bool((st_locked.get("lidar") or {}).get("scanning")):
                    raise RuntimeError("激光雷达未扫描且未填手输距离")
                if not st_locked.get("has_white") or str(st_locked.get("white_src") or "") in ("", "uniform_fallback"):
                    raise RuntimeError("缺少实拍白场")
                if bool(cam_lk.get("exp_pending")):
                    raise RuntimeError("曝光切换中，请稍候再锚定")
                target_exp_ms = (
                    int(round(float(cam_lk["exp_ms"])))
                    if cam_lk.get("exp_ms") is not None and math.isfinite(float(cam_lk["exp_ms"]))
                    else (int(round(float(base_exp_lk))) if base_exp_lk is not None else 30)
                )
                if st_locked.get("has_calib"):
                    lk_sha = str(st_locked.get("calib_sha256") or "")
                    lk_est = str(st_locked.get("calib_estimator") or "")
                    lk_blend = [str(c) for c in (st_locked.get("calib_blend_components") or [])]
                    lk_za = st_locked.get("calib_zero_anchor")
                    lk_compat = (lk_sha == base_sha_lk) or (
                        isinstance(lk_za, dict)
                        and str(lk_za.get("base_calib_sha256") or "") == base_sha_lk
                        and lk_est == est_name_lk
                        and ((not is_blend_lk) or (lk_blend == req_ests_lk))
                    )
                    if not lk_compat:
                        raise RuntimeError(f"当前标定({lk_est})与底座标定({est_name_lk})谱系不一致")

                initial_rc = len(st_locked.get("records") or [])
                d_arr_tgt, d_src_tgt = self._get_dark_cached(target_exp_ms)
                d_sha_tgt = _array_sha256(d_arr_tgt)
                live_assets = {
                    "white_src": str(st_locked.get("white_src") or "").strip(),
                    "white_sha256": str(st_locked.get("white_sha256") or "").strip(),
                    "centers_path": str(st_locked.get("centers_path") or "").strip(),
                    "centers_sha256": str(st_locked.get("centers_sha256") or "").strip(),
                    "dark_src": str(d_src_tgt or "").strip(),
                    "dark_sha256": str(d_sha_tgt or "").strip(),
                }

                self._anchor_cancel_event.clear()
                self._anchor_commit_started = False
                started_at = datetime.datetime.now().isoformat(timespec="seconds")
                self._set_anchor_job_fields(
                    state="running",
                    phase="capturing",
                    shot_cur=0,
                    shot_tot=n_req,
                    wait_rem_s=0,
                    n_valid=0,
                    n_kept=0,
                    skipped_blocks=0,
                    reused_blocks=0,
                    adaptive=bool(adaptive),
                    target_se_mpx=eff_se,
                    z_anchor_m=None,
                    delta_mpx={},
                    std_mpx={},
                    se_mpx={},
                    ptp_mpx={},
                    self_verify_mean_err_m=None,
                    self_verify_max_abs_err_m=None,
                    reload_committed=False,
                    out_calib_path="",
                    out_calib_sha256="",
                    final_live_calib_sha256="",
                    report_path=str(rep_p),
                    anchor_run_dir=anchor_run_dir,
                    error="",
                    message=(f"自适应流式锚定准备中（目标 ≥{n_req} 组 · SE ≤ {eff_se:.2f} mpx）" if adaptive and eff_se else f"准备第 1/{n_req} 组采集"),
                    started_at=started_at,
                    finished_at="",
                )
                th = threading.Thread(
                    target=self._run_anchor_job_worker,
                    kwargs={
                        "anchor_token": anchor_token,
                        "client_session_id": client_session_id,
                        "base_p": base_p_lk,
                        "base_calib": base_calib_lk,
                        "base_sha": base_sha_lk,
                        "out_p": out_p,
                        "rep_p": rep_p,
                        "anchor_run_dir": anchor_run_dir,
                        "initial_rc": initial_rc,
                        "live_assets": live_assets,
                        "target_exp_ms": target_exp_ms,
                        "n_shots": n_req,
                        "mode": mode_k,
                        "interval_s": iv_s,
                        "manual_ref_m": mref_val,
                        "adaptive": bool(adaptive),
                        "max_se_mpx": eff_se,
                        "max_blocks": eff_max_blocks,
                        "max_wall_s": wall_lim_s,
                        "reuse_recent": bool(reuse_recent),
                    },
                    daemon=True,
                    name="b1-anchor-job",
                )
                self._anchor_job_thread = th
                th.start()
                return {
                    "ok": True,
                    "state": "running",
                    "shot_tot": n_req,
                    "anchor_run_dir": anchor_run_dir,
                    "report_path": str(rep_p),
                }
            except Exception as exc:
                self.end_anchor_session(anchor_token, client_session_id=client_session_id, allow_ui_owner=True)
                self._set_anchor_job_fields(
                    state="failed",
                    phase="done",
                    reload_committed=False,
                    out_calib_path="",
                    out_calib_sha256="",
                    final_live_calib_sha256="",
                    error=str(exc),
                    message=self._format_anchor_error_cn(str(exc)),
                    finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                )
                return {"ok": False, "error": str(exc), "http_status": 409}

    def cancel_active_capture_shot(self) -> dict[str, Any]:
        """Request immediate cancellation of an active non-anchor single-shot capture (409 if already committing).

        Calls self.cam.cancel_active_capture INSIDE self._active_cap_lock so the current capture cannot
        release ownership (cap_lock / _active_cap_id) and start a subsequent capture B before A's camera
        cancellation finishes — preventing cross-capture cancellation races.
        """
        if self.is_anchor_job_running():
            return {"ok": False, "error": "锚定任务进行中，请使用取消锚定", "http_status": 409}
        with self._active_cap_lock:
            cap_id = self._active_cap_id
            cap_ev = self._active_cap_cancel
            committing = self._active_cap_committing
            is_anc = self._active_cap_is_anchor
            if cap_id is None or cap_ev is None:
                return {"ok": False, "error": "当前无进行中的采集", "http_status": 409}
            if is_anc:
                return {"ok": False, "error": "锚定采集进行中，请使用取消锚定", "http_status": 409}
            if committing:
                return {"ok": False, "error": "已进入结果提交阶段，无法取消", "http_status": 409}
            cap_ev.set()
            if self.cam is not None:
                self.cam.cancel_active_capture(reason="user_cancelled")
            return {"ok": True, "capture_id": cap_id}

    def cancel_anchor_job(self) -> dict[str, Any]:
        """Request immediate cancellation of a running in-Viewer anchor job (rejected once commit started)."""
        with self._anchor_job_lock:
            th = self._anchor_job_thread
            if th is None or not th.is_alive():
                return {"ok": False, "error": "当前无进行中的锚定任务"}
            if self._anchor_commit_started:
                return {"ok": False, "error": "已进入标定写入与热载提交阶段，无法取消"}
            self._anchor_cancel_event.set()
            self._set_anchor_job_fields(message="正在取消锚定")
            with self.lock:
                is_busy = bool(self.busy)
            if is_busy and self.cam is not None:
                self.cam.cancel_active_capture(reason="anchor_cancelled")
            return {"ok": True}

    def _finalize_ui_anchor_handoff(
        self,
        *,
        anchor_token: str,
        client_session_id: str,
        out_p: pathlib.Path,
        out_sha: str,
        out_cal: dict[str, Any],
        rep_p: pathlib.Path,
        report: dict[str, Any],
        initial_rc: int,
        n_shots: int,
        timeout_s: float = 25.0,
    ) -> bool:
        """Atomically verify handoff invariants (including formal/pending records), write report, release session, and publish UI job state under cap_lock."""
        import anchor_b1_9x9_zero as anz

        if not self.cap_lock.acquire(timeout=float(timeout_s)):
            live_sha_now = str(self.calib_sha256 or "")
            handoff_err = "anchor_session_not_released"
            report["session_released"] = False
            report["reload_status"] = "committed_handoff_failed"
            report["handoff_status"] = "failed"
            report["final_live_calib_sha256"] = live_sha_now
            report["fail_reason"] = handoff_err
            anz._atomic_write_json(rep_p, report)
            self._set_anchor_job_fields(
                state="failed",
                phase="done",
                wait_rem_s=0,
                reload_committed=True,
                out_calib_path=str(out_p),
                out_calib_sha256=out_sha,
                final_live_calib_sha256=live_sha_now,
                error=handoff_err,
                message=self._format_anchor_error_cn(handoff_err),
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            )
            return False

        try:
            dw = getattr(self, "_disk_writer", None)
            if dw is not None:
                dw.wait_idle(timeout=float(timeout_s))

            def _eval_handoff_locked(cam_fin: dict[str, Any]) -> tuple[str, str]:
                sess = getattr(self, "_anchor_session", None)
                rs_fin = getattr(self, "_reload_state", {})
                live_sha = str(self.calib_sha256 or "")
                has_w = self.white_net_f32 is not None
                w_sha = self._cached_array_sha(self.white_net_f32, "_white_sha_pair") if has_w else ""
                c_sha = self._cached_array_sha(self.lat.centers_native if self.lat is not None else None, "_centers_sha_pair")
                d_sha = self._cached_array_sha(self.dark_f32, "_dark_sha_pair")
                d_src = str(self.dark_src or "")

                err_h = ""
                if sess is None or str(sess.get("token", "")) != str(anchor_token):
                    err_h = "anchor_session_inactive_at_handoff"
                elif len(self.records) != int(initial_rc):
                    err_h = f"final_live_records_count_mismatch(got={len(self.records)},expected={int(initial_rc)})"
                elif len(self._pending_records) > 0:
                    err_h = f"final_live_pending_records_present(n={len(self._pending_records)})"
                elif bool(rs_fin.get("in_progress")) or bool(self.busy) or bool(cam_fin.get("exp_pending")):
                    err_h = "viewer_busy_at_handoff"
                elif live_sha != out_sha:
                    err_h = "final_live_calib_sha_mismatch"
                elif out_cal.get("white_mode") == "uniform_fallback" and has_w:
                    err_h = "final_live_white_mismatch"
                elif out_cal.get("white_sha256") and (not has_w or w_sha != str(out_cal["white_sha256"])):
                    err_h = "final_live_white_sha_mismatch"
                elif out_cal.get("centers_sha256") and c_sha != str(out_cal["centers_sha256"]):
                    err_h = "final_live_centers_sha_mismatch"
                elif out_cal.get("dark_mode") == "scalar_94.5_fallback" and d_src != "scalar_94.5_fallback":
                    err_h = "final_live_dark_mode_mismatch"
                elif out_cal.get("dark_sha256") and d_sha != str(out_cal["dark_sha256"]):
                    err_h = "final_live_dark_sha_mismatch"
                elif out_cal.get("exp_ms") is not None and (
                    cam_fin.get("exp_ms") is None
                    or not math.isfinite(float(cam_fin["exp_ms"]))
                    or int(round(float(cam_fin["exp_ms"]))) != int(round(float(out_cal["exp_ms"])))
                ):
                    err_h = "final_live_exp_ms_mismatch"
                return err_h, live_sha

            def _apply_report(err_h: str, live_sha: str) -> None:
                report["session_released"] = True
                report["final_live_calib_sha256"] = live_sha
                if err_h:
                    report["reload_status"] = "committed_handoff_failed"
                    report["handoff_status"] = "failed"
                    report["fail_reason"] = err_h
                else:
                    report["reload_status"] = "ok"
                    report["handoff_status"] = "ok"
                    report.pop("fail_reason", None)
                anz._atomic_write_json(rep_p, report)

            cam_fin1 = self.cam.status() if self.cam is not None else {}
            with self.lock:
                handoff_err1, live_sha1 = _eval_handoff_locked(cam_fin1)
            _apply_report(handoff_err1, live_sha1)

            cam_fin2 = self.cam.status() if self.cam is not None else {}
            per_est = (report.get("gates") or {}).get("per_estimator") or {}
            delta_map = {k: v.get("delta_d_mpx") for k, v in per_est.items()}
            std_map = {k: v.get("std_mpx") for k, v in per_est.items()}
            se_map = {k: v.get("se_mpx") for k, v in per_est.items()}
            ptp_map = {k: v.get("ptp_mpx") for k, v in per_est.items()}
            z_anc = report.get("z_anchor_mean_m")
            n_kept = len(report.get("kept_ids") or [])
            fin_ts = datetime.datetime.now().isoformat(timespec="seconds")

            with self.lock:
                handoff_err2, live_sha2 = _eval_handoff_locked(cam_fin2)
                ended_cids = getattr(self, "_ended_anchor_cids", None)
                if ended_cids is None:
                    ended_cids = collections.deque(maxlen=256)
                    self._ended_anchor_cids = ended_cids
                if client_session_id and client_session_id not in ended_cids:
                    ended_cids.append(client_session_id)
                sess = getattr(self, "_anchor_session", None)
                if sess is not None and str(sess.get("token", "")) == str(anchor_token):
                    sess_cid = str(sess.get("client_session_id", "")).strip()
                    if sess_cid and sess_cid not in ended_cids:
                        ended_cids.append(sess_cid)
                    self._anchor_session = None
                aj_st = getattr(self, "_anchor_job_state", None)
                if isinstance(aj_st, dict):
                    if handoff_err2:
                        aj_st.update(
                            state="failed",
                            phase="done",
                            wait_rem_s=0,
                            reload_committed=True,
                            out_calib_path=str(out_p),
                            out_calib_sha256=out_sha,
                            final_live_calib_sha256=live_sha2,
                            error=handoff_err2,
                            message=self._format_anchor_error_cn(handoff_err2),
                            finished_at=fin_ts,
                        )
                    else:
                        aj_st.update(
                            state="ok",
                            phase="done",
                            wait_rem_s=0,
                            reload_committed=True,
                            n_valid=int(report.get("n_stage1_valid") or 0),
                            n_kept=n_kept,
                            z_anchor_m=z_anc,
                            delta_mpx=delta_map,
                            std_mpx=std_map,
                            se_mpx=se_map,
                            ptp_mpx=ptp_map,
                            self_verify_mean_err_m=report.get("self_verify_mean_err_m"),
                            self_verify_max_abs_err_m=report.get("self_verify_max_abs_err_m"),
                            out_calib_path=str(out_p),
                            out_calib_sha256=out_sha,
                            final_live_calib_sha256=out_sha,
                            error="",
                            message=f"零点已锚定 · {float(z_anc):.2f} m · 有效 {n_kept}/{n_shots}",
                            finished_at=fin_ts,
                        )

            if handoff_err2 != handoff_err1 or live_sha2 != live_sha1:
                _apply_report(handoff_err2, live_sha2)
            return True
        finally:
            self.cap_lock.release()

    def _run_anchor_job_worker(
        self,
        *,
        anchor_token: str,
        client_session_id: str,
        base_p: pathlib.Path,
        base_calib: dict[str, Any],
        base_sha: str,
        out_p: pathlib.Path,
        rep_p: pathlib.Path,
        anchor_run_dir: str,
        initial_rc: int,
        live_assets: dict[str, str],
        target_exp_ms: int | None = None,
        n_shots: int,
        mode: str,
        interval_s: float,
        manual_ref_m: float | None,
        adaptive: bool = False,
        max_se_mpx: float | None = None,
        max_blocks: int = 12,
        max_wall_s: float = 180.0,
        reuse_recent: bool = True,
    ) -> None:
        import anchor_b1_9x9_zero as anz

        shots: list[dict[str, Any]] = []
        capture_errors: list[str] = []
        skipped_blocks = 0
        reused_blocks = 0
        session_ended = False
        reload_did_commit = False
        out_sha = ""

        def _finish_cancelled(aborted_stage: str) -> None:
            nonlocal session_ended
            end_res = self.end_anchor_session(
                anchor_token, client_session_id=client_session_id, timeout_s=25.0, allow_ui_owner=True
            )
            session_ended = bool(end_res.get("ok"))
            try:
                anz._atomic_write_json(rep_p, {
                    "aborted_by": "viewer_shutdown" if getattr(self, "_shutting_down", False) else "user_cancelled",
                    "aborted_stage": aborted_stage,
                    "n_shots_captured": len(shots),
                    "skipped_blocks": skipped_blocks,
                    "reused_blocks": reused_blocks,
                    "capture_errors": capture_errors,
                    "anchor_run_dir": anchor_run_dir,
                    "session_released": session_ended,
                    "reload_status": "aborted",
                })
            except Exception:
                pass
            self._set_anchor_job_fields(
                state="cancelled",
                phase="done",
                wait_rem_s=0,
                reload_committed=False,
                out_calib_path="",
                out_calib_sha256="",
                final_live_calib_sha256="",
                message="锚定已取消（仍保持原标定）",
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            )

        def _is_single_block_clean(rec: dict[str, Any]) -> tuple[bool, str]:
            if rec.get("lf_ok") is False or rec.get("ok") is False:
                return False, "lf_not_ok"
            lid = rec.get("lidar") if isinstance(rec.get("lidar"), dict) else {}
            if bool(rec.get("occluded")) or bool(lid.get("occluded")):
                return False, "occluded"
            if int(rec.get("roi_sat_px") or 0) > 0:
                return False, "saturated"
            tmp_d = rec.get("temporal") if isinstance(rec.get("temporal"), dict) else {}
            if bool(tmp_d.get("degraded_gate")):
                return False, "degraded_gate"
            nf_b = int(tmp_d.get("n_frames") or rec.get("n_lf_frames") or 0)
            nc_b = tmp_d.get("n_clean_strict")
            if nf_b >= 4 and (nc_b is None or float(nc_b) / float(nf_b) < 0.80 - 1e-9):
                return False, "low_clean_frac"
            circ_b = rec.get("circle") if isinstance(rec.get("circle"), dict) else {}
            if circ_b.get("cx") is None or not math.isfinite(float(circ_b["cx"])):
                return False, "missing_cx"
            if manual_ref_m is None:
                zr_b = rec.get("z_ref_m")
                if zr_b is None or not math.isfinite(float(zr_b)) or float(zr_b) <= 0.5:
                    return False, "missing_lidar_z"
                if str(rec.get("ref_source") or "") != "lidar_apd2" or not bool(lid.get("ok", False)):
                    return False, "lidar_not_ok"
                if rec.get("lidar_ref_valid") is False:
                    return False, str(rec.get("lidar_ref_reason") or "lidar_ref_invalid")
                rms_b = lid.get("plane_rms_mm")
                if rms_b is None or float(rms_b) > 25.0:
                    return False, "high_lidar_rms"
            ws_b = str(rec.get("white_src") or "").strip()
            if ws_b == "uniform_fallback":
                return False, "uniform_fallback_white"
            exp_expected = (
                int(target_exp_ms)
                if target_exp_ms is not None
                else (int(round(float(base_calib["exp_ms"]))) if base_calib.get("exp_ms") is not None else None)
            )
            exp_b = rec.get("exp_ms")
            if exp_expected is not None and exp_b is not None and int(round(float(exp_b))) != exp_expected:
                return False, "exp_ms_mismatch"
            return True, ""

        req_ests_anchor = anz._required_component_estimators(base_calib)
        is_blend_anchor = bool(
            str(base_calib.get("estimator") or "").strip() in ("blend_esf_jf49", "blend_fftbp_jf49")
            or base_calib.get("blend_components")
        )
        req_models_anchor = {e: anz._get_submodel(base_calib, e, is_blend_anchor) for e in req_ests_anchor}

        def _block_deltas_mpx(rec: dict[str, Any], z_val: float) -> dict[str, float] | None:
            disps = rec.get("disparities") if isinstance(rec.get("disparities"), dict) else {}
            circ = rec.get("circle") if isinstance(rec.get("circle"), dict) else {}
            if circ.get("cx") is None or not math.isfinite(float(circ["cx"])):
                return None
            cx_v = float(circ["cx"])
            out_d: dict[str, float] = {}
            for e in req_ests_anchor:
                dv = disps.get(e)
                if dv is None or not math.isfinite(float(dv)):
                    return None
                try:
                    d_corr_e = anz._d_corr_for_model(req_models_anchor[e], float(dv), cx_v)
                    d_pred_e = anz._expected_d_corr(req_models_anchor[e], float(z_val), d_corr_e)
                except Exception:
                    return None
                out_d[e] = (float(d_corr_e) - float(d_pred_e)) * 1000.0
            return out_d

        try:
            wall_deadline: float | None = None
            if adaptive:
                min_blocks = int(n_shots)
                eff_se = float(max_se_mpx) if max_se_mpx is not None else 0.65
                max_attempts = max(int(max_blocks) * 2, 24)
                wall_deadline = time.monotonic() + float(max_wall_s)
                did_reuse = False
                consecutive_moved = 0
                hard_abort_reason = ""
                cur_se_map: dict[str, Any] = {}

                def _prune_reused_shots(shots_in: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
                    """Re-verify total z/temp span (<=0.05 m / <=0.30 C) and delta agreement for all reused blocks."""
                    reused_cur = [s for s in shots_in if s.get("reused_from_session")]
                    if not reused_cur:
                        return shots_in, 0
                    live_cur = [s for s in shots_in if not s.get("reused_from_session")]
                    if manual_ref_m is not None or not live_cur:
                        return live_cur, 0
                    live_zs_c = [float(s["z_ref_m"]) for s in live_cur]
                    live_ts_c = [
                        float(s["sensor_temp_c"])
                        for s in live_cur
                        if s.get("sensor_temp_c") is not None and math.isfinite(float(s["sensor_temp_c"]))
                    ]
                    if (
                        len(live_ts_c) != len(live_cur)
                        or (max(live_zs_c) - min(live_zs_c)) > 0.05 + 1e-9
                        or (max(live_ts_c) - min(live_ts_c)) > 0.30 + 1e-9
                    ):
                        return live_cur, 0
                    live_d_c = [_block_deltas_mpx(s, float(s["z_ref_m"])) for s in live_cur]
                    if any(d is None for d in live_d_c):
                        return live_cur, 0
                    live_d_mean_c = {e: float(np.mean([d[e] for d in live_d_c if d is not None])) for e in req_ests_anchor}
                    kept_reused: list[dict[str, Any]] = []
                    comb_zs_c = list(live_zs_c)
                    comb_ts_c = list(live_ts_c)
                    for rs in reversed(reused_cur):
                        z_r = float(rs["z_ref_m"])
                        t_r_raw = rs.get("sensor_temp_c")
                        if (not math.isfinite(z_r)) or t_r_raw is None or (not math.isfinite(float(t_r_raw))):
                            continue
                        t_r = float(t_r_raw)
                        if (max(comb_zs_c + [z_r]) - min(comb_zs_c + [z_r])) > 0.05 + 1e-9:
                            continue
                        if (max(comb_ts_c + [t_r]) - min(comb_ts_c + [t_r])) > 0.30 + 1e-9:
                            continue
                        d_r = _block_deltas_mpx(rs, z_r)
                        if d_r is None or any(abs(d_r[e] - live_d_mean_c[e]) > 1.8 for e in req_ests_anchor):
                            continue
                        kept_reused.append(rs)
                        comb_zs_c.append(z_r)
                        comb_ts_c.append(t_r)
                    kept_reused.reverse()
                    return kept_reused + live_cur, len(kept_reused)

                tail_reserve_s = min(8.0, 0.15 * float(max_wall_s))
                min_block_need_s = 10.0 if (mode == "smart_steady" and float(max_wall_s) >= 40.0) else 2.5

                for attempt in range(max_attempts):
                    if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                        break
                    rem_wall = wall_deadline - time.monotonic()
                    if (rem_wall - tail_reserve_s) < min_block_need_s:
                        capture_errors.append("adaptive_wall_timeout")
                        break
                    if attempt > 0 and float(interval_s) > 0.0:
                        wait_s = min(float(interval_s), max(0.0, rem_wall - tail_reserve_s - min_block_need_s))
                        if wait_s > 0.0:
                            w_end = time.monotonic() + wait_s
                            while True:
                                rem_w = w_end - time.monotonic()
                                if rem_w <= 0.0:
                                    break
                                self._set_anchor_job_fields(
                                    phase="waiting",
                                    wait_rem_s=int(math.ceil(rem_w)),
                                    shot_cur=len(shots),
                                    shot_tot=min_blocks,
                                    n_valid=len(shots),
                                    skipped_blocks=skipped_blocks,
                                    reused_blocks=reused_blocks,
                                    se_mpx=cur_se_map,
                                )
                                if self._anchor_cancel_event.wait(timeout=min(0.25, rem_w)):
                                    break
                    if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                        break

                    # Re-check shared wall budget right before launching a new block (never inflate past wall_deadline!)
                    rem_wall_now = wall_deadline - time.monotonic()
                    avail_block_s = rem_wall_now - tail_reserve_s
                    if avail_block_s < min_block_need_s:
                        capture_errors.append("adaptive_wall_timeout")
                        break

                    se_txt = ""
                    if cur_se_map:
                        vals_se = [float(v) for v in cur_se_map.values() if v is not None and math.isfinite(float(v))]
                        if vals_se:
                            se_txt = f" · SE {max(vals_se):.2f} mpx"
                    skip_txt = f" · 已跳过 {skipped_blocks}" if skipped_blocks > 0 else ""
                    prog_lbl = (
                        f"已攒 {len(shots)}/{min_blocks} 组"
                        if len(shots) < min_blocks
                        else f"已攒 {len(shots)} 组（目标≤{eff_se:.2f}）"
                    )
                    self._set_anchor_job_fields(
                        phase="capturing",
                        shot_cur=len(shots),
                        shot_tot=min_blocks,
                        n_valid=len(shots),
                        skipped_blocks=skipped_blocks,
                        reused_blocks=reused_blocks,
                        se_mpx=cur_se_map,
                        wait_rem_s=0,
                        message=f"{prog_lbl}{se_txt}{skip_txt} · 正在采集",
                    )

                    shot_uuid = uuid.uuid4().hex
                    block_deadline = min(time.monotonic() + min(55.0, avail_block_s), wall_deadline - max(1.0, tail_reserve_s * 0.5))
                    rem_cap = min(55.0, max(1.0, block_deadline - time.monotonic() - 4.5))
                    res = self.capture_and_measure(
                        manual_ref_m=manual_ref_m,
                        mode=mode,
                        capture_uuid=shot_uuid,
                        anchor_token=anchor_token,
                        target_clean_override=18 if mode == "smart_steady" else None,
                        max_wait_s_override=rem_cap if mode == "smart_steady" else None,
                        deadline_monotonic=block_deadline,
                    )
                    if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                        break
                    if not res.get("ok") or not isinstance(res.get("record"), dict):
                        skipped_blocks += 1
                        capture_errors.append(f"attempt_{attempt + 1}:{res.get('error', '')}")
                        self._set_anchor_job_fields(
                            skipped_blocks=skipped_blocks,
                            message=f"{prog_lbl} · 等待清场重试（跳过 {skipped_blocks}）",
                        )
                        continue

                    rec_b = res["record"]
                    ok_blk, blk_why = _is_single_block_clean(rec_b)
                    if not ok_blk:
                        skipped_blocks += 1
                        capture_errors.append(f"attempt_{attempt + 1}:skip_{blk_why}")
                        self._set_anchor_job_fields(
                            skipped_blocks=skipped_blocks,
                            message=f"{prog_lbl} · 跳过干扰组({blk_why})，继续重试",
                        )
                        continue

                    # Distance consistency check against already-accepted clean blocks
                    z_this = float(manual_ref_m) if manual_ref_m is not None else float(rec_b["z_ref_m"])
                    if shots:
                        z_prev = [float(manual_ref_m) if manual_ref_m is not None else float(s["z_ref_m"]) for s in shots]
                        z_med_p = float(np.median(z_prev))
                        if abs(z_this - z_med_p) > 0.14:
                            consecutive_moved += 1
                            skipped_blocks += 1
                            capture_errors.append(f"attempt_{attempt + 1}:z_jump({z_this:.3f}_vs_{z_med_p:.3f})")
                            if consecutive_moved >= 2:
                                hard_abort_reason = f"anchor_target_moved(z={z_this:.3f}m_vs_{z_med_p:.3f}m)"
                                break
                            continue
                    consecutive_moved = 0
                    blk_deltas = _block_deltas_mpx(rec_b, z_this)
                    if blk_deltas is None:
                        skipped_blocks += 1
                        capture_errors.append(f"attempt_{attempt + 1}:missing_disparities")
                        continue
                    shots.append(rec_b)

                    # Store verified clean block in bounded session ring buffer ONLY when backed by independent
                    # clean LiDAR depth AND finite sensor temperature (never cache manual-only or un-thermometered blocks)
                    now_m = time.monotonic()
                    t_this_raw = rec_b.get("sensor_temp_c")
                    t_this = float(t_this_raw) if (t_this_raw is not None and math.isfinite(float(t_this_raw))) else None
                    has_independent_lidar = (
                        manual_ref_m is None
                        and str(rec_b.get("ref_source") or "") == "lidar_apd2"
                        and rec_b.get("lidar_ref_valid") is not False
                    )
                    if has_independent_lidar and t_this is not None:
                        with self.lock:
                            self._recent_anchor_blocks.append({
                                "mono": now_m,
                                "base_sha": base_sha,
                                "white_sha256": str(rec_b.get("white_sha256") or ""),
                                "dark_sha256": str(rec_b.get("dark_sha256") or ""),
                                "centers_sha256": str(rec_b.get("centers_sha256") or ""),
                                "exp_ms": rec_b.get("exp_ms"),
                                "z_ref_m": z_this,
                                "sensor_temp_c": t_this,
                                "deltas_mpx": dict(blk_deltas),
                                "record": copy.deepcopy(rec_b),
                            })

                    # Same-position session reuse:
                    #   - Requires >= 2 fresh live blocks first so live stability & delta agreement are verified
                    #   - Strictly disabled without independent clean LiDAR (+-5 cm) AND finite sensor temperature (+-0.30 C)
                    #   - Rejects cached blocks whose mean delta diverges > 1.8 mpx from current live blocks
                    n_live_now = len(shots) - reused_blocks
                    if reuse_recent and (not did_reuse) and n_live_now >= 2 and has_independent_lidar and t_this is not None:
                        did_reuse = True
                        max_reuse = max(0, min_blocks - 2)
                        if max_reuse > 0:
                            live_only = [s for s in shots if not s.get("reused_from_session")]
                            live_zs = [float(s["z_ref_m"]) for s in live_only]
                            live_temps = [
                                float(s["sensor_temp_c"])
                                for s in live_only
                                if s.get("sensor_temp_c") is not None and math.isfinite(float(s["sensor_temp_c"]))
                            ]
                            if (
                                len(live_temps) == len(live_only)
                                and (max(live_zs) - min(live_zs)) <= 0.05 + 1e-9
                                and (max(live_temps) - min(live_temps)) <= 0.30 + 1e-9
                            ):
                                live_d_list = [_block_deltas_mpx(s, float(s["z_ref_m"])) for s in live_only]
                                live_d_valid = [d for d in live_d_list if d is not None]
                                if len(live_d_valid) == len(live_only):
                                    live_d_mean = {
                                        e: float(np.mean([d[e] for d in live_d_valid])) for e in req_ests_anchor
                                    }
                                    used_uuids = {str(s.get("capture_uuid") or "") for s in shots if s.get("capture_uuid")}
                                    with self.lock:
                                        pool = list(self._recent_anchor_blocks)
                                    reused_list: list[dict[str, Any]] = []
                                    comb_zs = list(live_zs)
                                    comb_ts = list(live_temps)
                                    for ent in reversed(pool):
                                        if len(reused_list) >= max_reuse:
                                            break
                                        u_c = str((ent.get("record") or {}).get("capture_uuid") or "")
                                        if u_c and u_c in used_uuids:
                                            continue
                                        if (now_m - float(ent.get("mono", 0.0))) > 1200.0:
                                            continue
                                        if ent.get("base_sha") != base_sha:
                                            continue
                                        if (
                                            ent.get("white_sha256") != str(rec_b.get("white_sha256") or "")
                                            or ent.get("dark_sha256") != str(rec_b.get("dark_sha256") or "")
                                            or ent.get("centers_sha256") != str(rec_b.get("centers_sha256") or "")
                                            or ent.get("exp_ms") != rec_b.get("exp_ms")
                                        ):
                                            continue
                                        z_ent = float(ent.get("z_ref_m", -999.0))
                                        if not math.isfinite(z_ent):
                                            continue
                                        if (max(comb_zs + [z_ent]) - min(comb_zs + [z_ent])) > 0.05 + 1e-9:
                                            continue
                                        t_ent_raw = ent.get("sensor_temp_c")
                                        if t_ent_raw is None or not math.isfinite(float(t_ent_raw)):
                                            continue
                                        t_ent = float(t_ent_raw)
                                        if (max(comb_ts + [t_ent]) - min(comb_ts + [t_ent])) > 0.30 + 1e-9:
                                            continue
                                        ent_d = ent.get("deltas_mpx") if isinstance(ent.get("deltas_mpx"), dict) else None
                                        if ent_d is None or any(
                                            (e not in ent_d) or abs(float(ent_d[e]) - live_d_mean[e]) > 1.8
                                            for e in req_ests_anchor
                                        ):
                                            continue
                                        r_copy = copy.deepcopy(ent["record"])
                                        if u_c:
                                            used_uuids.add(u_c)
                                        r_copy["id"] = f"reuse_{len(reused_list) + 1:03d}"
                                        r_copy["reused_from_session"] = True
                                        reused_list.append(r_copy)
                                        comb_zs.append(z_ent)
                                        comb_ts.append(t_ent)
                                    if reused_list:
                                        shots = list(reversed(reused_list)) + shots
                                        reused_blocks = len(reused_list)

                    # Re-check combined z/temp/delta spans on EVERY newly appended live block (evict stale reused blocks if live drifted)
                    shots, reused_blocks = _prune_reused_shots(shots)
                    n_live_blocks = len(shots) - reused_blocks
                    if len(shots) >= min_blocks and n_live_blocks >= 2:
                        probe = anz.compute_anchored_calib(
                            base_calib,
                            shots,
                            base_calib_path=str(base_p),
                            base_calib_sha256=base_sha,
                            manual_ref_m=manual_ref_m,
                            min_valid_shots=min_blocks,
                            max_cx_offset_px=80.0,
                            max_se_mpx=eff_se,
                            max_std_mpx=3.5,
                            max_ptp_mpx=12.0,
                            allow_exp_change=True,
                            live_assets=live_assets,
                        )
                        pe_p = (probe.get("report", {}).get("gates") or {}).get("per_estimator") or {}
                        cur_se_map = {k: v.get("se_mpx") for k, v in pe_p.items()}
                        self._set_anchor_job_fields(
                            shot_cur=len(shots),
                            shot_tot=min_blocks,
                            n_valid=int(probe.get("report", {}).get("n_stage1_valid") or len(shots)),
                            se_mpx=cur_se_map,
                            reused_blocks=reused_blocks,
                            skipped_blocks=skipped_blocks,
                        )
                        if probe.get("ok"):
                            break
                        pr_reason = str(probe.get("reason") or "")
                        # Stop immediately on hard hardware/setup violations instead of retrying fruitlessly
                        if any(
                            tok in pr_reason
                            for tok in (
                                "jump=",
                                "anchor_target_moved",
                                "sensor_temp_drifting",
                                "exp_ms_mismatch",
                                "mixed_",
                                "uniform_fallback_white",
                                "shifted_model_invalid",
                            )
                        ):
                            hard_abort_reason = pr_reason
                            break
                    if len(shots) >= int(max_blocks):
                        break
            else:
                for i in range(int(n_shots)):
                    if i > 0 and float(interval_s) > 0.0:
                        deadline = time.monotonic() + float(interval_s)
                        while True:
                            rem = deadline - time.monotonic()
                            if rem <= 0.0:
                                break
                            self._set_anchor_job_fields(
                                phase="waiting",
                                wait_rem_s=int(math.ceil(rem)),
                                message=f"第 {i}/{n_shots} 组完成，{int(math.ceil(rem))} s 后采下一组",
                            )
                            if self._anchor_cancel_event.wait(timeout=min(0.25, rem)):
                                break
                    if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                        break
                    self._set_anchor_job_fields(
                        phase="capturing",
                        shot_cur=i + 1,
                        wait_rem_s=0,
                        message=f"第 {i + 1}/{n_shots} 组采集中",
                    )
                    shot_uuid = uuid.uuid4().hex
                    res = self.capture_and_measure(
                        manual_ref_m=manual_ref_m,
                        mode=mode,
                        capture_uuid=shot_uuid,
                        anchor_token=anchor_token,
                    )
                    if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                        break
                    if res.get("ok") and isinstance(res.get("record"), dict):
                        shots.append(res["record"])
                    else:
                        capture_errors.append(f"shot_{i + 1}:{res.get('error', '')}")

            seal_res = self.seal_anchor_session(
                anchor_token,
                timeout_s=25.0,
                deadline_monotonic=wall_deadline,
                allow_ui_owner=True,
            )
            if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                _finish_cancelled("capturing")
                return

            if not seal_res.get("ok"):
                if wall_deadline is not None and time.monotonic() >= wall_deadline:
                    capture_errors.append("adaptive_wall_timeout")
                    calc = {
                        "ok": False,
                        "reason": "adaptive_wall_timeout",
                        "calib": None,
                        "report": {
                            "n_shots_total": len(shots),
                            "n_stage1_valid": len(shots),
                            "kept_ids": [],
                            "fail_reason": "adaptive_wall_timeout",
                            "seal_error": str(seal_res.get("error", "")),
                        },
                    }
                else:
                    raise RuntimeError(f"anchor_seal_failed:{seal_res.get('error', '')}")
            else:
                self._set_anchor_job_fields(phase="solving", wait_rem_s=0, message="正在验稳并计算零点偏移")
                if adaptive:
                    shots, reused_blocks = _prune_reused_shots(shots)
                    self._set_anchor_job_fields(reused_blocks=reused_blocks)
                    eff_se_final = float(max_se_mpx) if max_se_mpx is not None else 0.65
                    if hard_abort_reason.startswith("anchor_target_moved"):
                        calc = {
                            "ok": False,
                            "reason": hard_abort_reason,
                            "calib": None,
                            "report": {
                                "n_shots_total": len(shots),
                                "n_stage1_valid": len(shots),
                                "kept_ids": [],
                                "fail_reason": hard_abort_reason,
                            },
                        }
                    else:
                        calc = anz.compute_anchored_calib(
                            base_calib,
                            shots,
                            base_calib_path=str(base_p),
                            base_calib_sha256=base_sha,
                            manual_ref_m=manual_ref_m,
                            min_valid_shots=int(n_shots),
                            max_cx_offset_px=80.0,
                            max_se_mpx=eff_se_final,
                            max_std_mpx=3.5,
                            max_ptp_mpx=12.0,
                            allow_exp_change=True,
                            live_assets=live_assets,
                        )
                        if (not calc.get("ok")) and hard_abort_reason:
                            calc["reason"] = hard_abort_reason
                            calc["report"]["fail_reason"] = hard_abort_reason
                        elif (
                            (not calc.get("ok"))
                            and ("adaptive_wall_timeout" in capture_errors)
                            and ("adaptive_wall_timeout" not in str(calc.get("reason") or ""))
                        ):
                            calc["reason"] = f"{calc.get('reason') or 'failed'};adaptive_wall_timeout"
                            calc["report"]["fail_reason"] = calc["reason"]
                else:
                    calc = anz.compute_anchored_calib(
                        base_calib,
                        shots,
                        base_calib_path=str(base_p),
                        base_calib_sha256=base_sha,
                        manual_ref_m=manual_ref_m,
                        max_cx_offset_px=80.0,
                        allow_exp_change=True,
                        live_assets=live_assets,
                    )
            calc["report"]["capture_errors"] = capture_errors
            calc["report"]["skipped_blocks"] = skipped_blocks
            calc["report"]["reused_blocks"] = reused_blocks
            calc["report"]["adaptive"] = bool(adaptive)
            calc["report"]["anchor_run_dir"] = anchor_run_dir
            calc["report"]["source"] = "viewer_ui"

            # Atomic cancel / wall-deadline / commit boundary:
            #   - cancel before this lock aborts cleanly; cancel after gets HTTP 409;
            #   - if the shared adaptive wall_deadline has already expired before commit starts,
            #     refuse to write or hot-reload calibration and fail cleanly with adaptive_wall_timeout.
            wall_expired_before_commit = False
            with self._anchor_job_lock:
                if self._anchor_cancel_event.is_set() or getattr(self, "_shutting_down", False):
                    abort_now = True
                elif wall_deadline is not None and time.monotonic() > wall_deadline:
                    abort_now = False
                    wall_expired_before_commit = True
                elif not calc["ok"] or calc["calib"] is None:
                    abort_now = False
                else:
                    abort_now = False
                    self._anchor_commit_started = True

            if abort_now:
                _finish_cancelled("solving")
                return

            if wall_expired_before_commit:
                calc["ok"] = False
                calc["calib"] = None
                if "adaptive_wall_timeout" not in str(calc.get("reason") or ""):
                    prev_r = str(calc.get("reason") or "").strip()
                    calc["reason"] = f"{prev_r};adaptive_wall_timeout" if prev_r else "adaptive_wall_timeout"
                calc["report"]["fail_reason"] = calc["reason"]

            if not calc["ok"] or calc["calib"] is None:
                end_to = min(25.0, max(1.0, wall_deadline - time.monotonic())) if wall_deadline is not None else 25.0
                end_res = self.end_anchor_session(
                    anchor_token, client_session_id=client_session_id, timeout_s=end_to, allow_ui_owner=True
                )
                session_ended = bool(end_res.get("ok"))
                calc["report"]["session_released"] = session_ended
                calc["report"]["reload_status"] = "skipped_gate_failed"
                anz._atomic_write_json(rep_p, calc["report"])
                reason = str(calc.get("reason") or "anchor_gate_failed")
                self._set_anchor_job_fields(
                    state="failed",
                    phase="done",
                    reload_committed=False,
                    out_calib_path="",
                    out_calib_sha256="",
                    final_live_calib_sha256="",
                    n_valid=int(calc["report"].get("n_stage1_valid") or 0),
                    n_kept=len(calc["report"].get("kept_ids") or []),
                    error=reason,
                    message=self._format_anchor_error_cn(reason),
                    finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                )
                return

            self._set_anchor_job_fields(phase="reloading", message="正在写入并热载冻结标定")
            anz._atomic_write_json(out_p, calc["calib"])
            out_sha = anz._sha256_file(out_p)
            calc["report"]["out_calib_path"] = str(out_p)
            calc["report"]["out_calib_sha256"] = out_sha
            calc["report"]["reload_status"] = "pending"
            anz._atomic_write_json(rep_p, calc["report"])

            rl = self.load_calib_file(
                out_p,
                expected_sha256=out_sha,
                anchor_token=anchor_token,
                expected_records_count=initial_rc,
            )
            if rl.get("ok") and str(rl.get("sha256") or "") == out_sha:
                reload_did_commit = True
                calc["report"]["reload_status"] = "committed_pending_handoff"
                calc["report"]["reloaded_calib_sha256"] = out_sha

            if not reload_did_commit:
                end_res = self.end_anchor_session(
                    anchor_token, client_session_id=client_session_id, timeout_s=25.0, allow_ui_owner=True
                )
                session_ended = bool(end_res.get("ok"))
                calc["report"]["session_released"] = session_ended
                reason = f"reload_anchored_calib_failed:{rl.get('error', '')}"
                calc["report"]["reload_status"] = "failed"
                calc["report"]["fail_reason"] = reason
                anz._atomic_write_json(rep_p, calc["report"])
                self._set_anchor_job_fields(
                    state="failed",
                    phase="done",
                    reload_committed=False,
                    out_calib_path=str(out_p),
                    out_calib_sha256=out_sha,
                    final_live_calib_sha256=str(self.status().get("calib_sha256") or ""),
                    error=reason,
                    message=self._format_anchor_error_cn(reason),
                    finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                )
                return

            session_ended = self._finalize_ui_anchor_handoff(
                anchor_token=anchor_token,
                client_session_id=client_session_id,
                out_p=out_p,
                out_sha=out_sha,
                out_cal=calc["calib"],
                rep_p=rep_p,
                report=calc["report"],
                initial_rc=initial_rc,
                n_shots=n_shots,
                timeout_s=25.0,
            )
            return
        except Exception as exc:
            traceback.print_exc()
            if not session_ended:
                end_res = self.end_anchor_session(
                    anchor_token, client_session_id=client_session_id, timeout_s=25.0, allow_ui_owner=True
                )
                session_ended = bool(end_res.get("ok"))
            live_sha_exc = str(self.calib_sha256 or "")
            try:
                anz._atomic_write_json(rep_p, {
                    "fail_reason": f"worker_exception:{type(exc).__name__}:{exc}",
                    "capture_errors": capture_errors,
                    "anchor_run_dir": anchor_run_dir,
                    "session_released": session_ended,
                    "reload_status": "committed_exception" if reload_did_commit else "failed",
                    "out_calib_path": str(out_p) if reload_did_commit else "",
                    "out_calib_sha256": out_sha if reload_did_commit else "",
                    "final_live_calib_sha256": live_sha_exc,
                })
            except Exception:
                pass
            self._set_anchor_job_fields(
                state="failed",
                phase="done",
                wait_rem_s=0,
                reload_committed=reload_did_commit,
                out_calib_path=str(out_p) if reload_did_commit else "",
                out_calib_sha256=out_sha if reload_did_commit else "",
                final_live_calib_sha256=live_sha_exc,
                error=f"{type(exc).__name__}:{exc}",
                message=self._format_anchor_error_cn(str(exc)),
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
            )
        finally:
            with self._anchor_job_lock:
                self._anchor_commit_started = False
            if not session_ended:
                self.end_anchor_session(
                    anchor_token, client_session_id=client_session_id, timeout_s=25.0, allow_ui_owner=True
                )

    def _get_dark_cached(self, exp_ms: int) -> tuple[np.ndarray | float, str]:
        k = int(exp_ms)
        with self.lock:
            if k in self._dark_cache:
                return self._dark_cache[k]
            d_dir = self.dark_dir
        d_arr, d_src = _find_best_dark_master(d_dir, k)
        self._freeze_array(d_arr)
        with self.lock:
            if self.dark_dir == d_dir:
                self._dark_cache[k] = (d_arr, d_src)
        return d_arr, d_src

    def _build_optical_assets(
        self,
        centers_path: pathlib.Path | None,
        dark_dir: pathlib.Path | None,
        white_path: pathlib.Path | None,
        exp_ms: int,
    ) -> tuple[core.Lattice9x9, np.ndarray | float, str, np.ndarray | None, str, dict[int, tuple[np.ndarray | float, str]]]:
        if centers_path and centers_path.is_file():
            lat = core.Lattice9x9(np.load(centers_path), flip180=False)
        else:
            ys = np.arange(10.5, 6985.0, 9.0085, dtype=np.float32)
            xs = np.arange(14.5, 9330.0, 9.0085, dtype=np.float32)
            gy, gx_a = np.meshgrid(ys, xs, indexing="ij")
            lat = core.Lattice9x9(np.stack([gy, gx_a], axis=-1), flip180=False)

        dark_f32, dark_src = _find_best_dark_master(dark_dir, int(exp_ms))
        self._freeze_array(dark_f32)
        dark_cache: dict[int, tuple[np.ndarray | float, str]] = {int(exp_ms): (dark_f32, dark_src)}

        white_net: np.ndarray | None = None
        white_src = ""
        if white_path and white_path.is_file():
            if white_path.suffix.lower() == ".npy":
                white_net = np.load(white_path).astype(np.float32)
            else:
                im = cv2.imread(str(white_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
                white_net = np.maximum(im - dark_f32, 1.0)
            self._freeze_array(white_net)
            white_src = str(white_path)
        return lat, dark_f32, dark_src, white_net, white_src, dark_cache

    def _load_optical_assets(self, exp_ms: int) -> None:
        lat, dark_f32, dark_src, white_net, white_src, dark_cache = self._build_optical_assets(
            self.centers_path, self.dark_dir, self.white_path, exp_ms
        )
        with self.lock:
            self.lat = lat
            self.dark_f32 = dark_f32
            self.dark_src = dark_src
            self._dark_cache = dark_cache
            self.white_net_f32 = white_net
            self.white_src = white_src
            self._last_circle = None

    def load_calib_file(
        self,
        path: pathlib.Path,
        *,
        expected_sha256: str | None = None,
        anchor_token: str | None = None,
        expected_records_count: int | None = None,
        _init: bool = False,
    ) -> dict[str, Any]:
        """Atomically load calibration + optical assets (serialized with cap_lock when live)."""
        acquired = False
        if not _init:
            if not self.cap_lock.acquire(blocking=False):
                return {"ok": False, "error": "采集中，禁止重载标定"}
            acquired = True
        reload_tracked = False
        reload_committed = False
        err_msg = ""
        try:
            if not _init:
                ok_fl, err_fl = self._disk_writer.wait_idle(timeout=15.0)
                if not ok_fl:
                    return {"ok": False, "error": f"后台落盘未完成: {err_fl}"}
                with self.lock:
                    if getattr(self, "_shutting_down", False):
                        return {"ok": False, "error": "viewer_shutting_down"}
                    g_err = self._check_anchor_guard_locked(anchor_token)
                    if g_err is not None:
                        return {"ok": False, "error": g_err}
                    if expected_records_count is not None:
                        if len(self.records) != int(expected_records_count) or len(self._pending_records) > 0:
                            return {
                                "ok": False,
                                "error": (
                                    f"records_count_mismatch(got={len(self.records)},"
                                    f"pending={len(self._pending_records)},expected={int(expected_records_count)})"
                                ),
                            }
                    rs = getattr(self, "_reload_state", None)
                    if isinstance(rs, dict):
                        rs["in_progress"] = True
                        rs["target_sha256"] = str(expected_sha256 or "")
                        rs["target_path"] = str(path)
                        rs["seq"] = int(rs.get("seq", 0)) + 1
                        reload_tracked = True
            p = pathlib.Path(path)
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if expected_sha256 is not None and sha != str(expected_sha256):
                err_msg = f"calib_sha256_mismatch(got={sha[:12]},expected={str(expected_sha256)[:12]})"
                return {
                    "ok": False,
                    "error": err_msg,
                    "sha256": sha,
                }
            cfg = json.loads(raw_bytes.decode("utf-8"))
            core.validate_calib_model(cfg)
            with self.lock:
                new_centers = self.centers_path
                new_dark_dir: pathlib.Path | None = self.dark_dir
                new_white = self.white_path
            if cfg.get("centers_path"):
                cp_c = pathlib.Path(cfg["centers_path"])
                if not cp_c.is_file():
                    raise FileNotFoundError(f"centers_path not found: {cp_c}")
                new_centers = cp_c
            if cfg.get("dark_mode") == "scalar_94.5_fallback":
                new_dark_dir = None
            elif cfg.get("dark_path"):
                dp_c = pathlib.Path(cfg["dark_path"])
                if not dp_c.exists():
                    raise FileNotFoundError(f"dark_path not found: {dp_c}")
                new_dark_dir = dp_c
            if cfg.get("white_mode") == "uniform_fallback":
                new_white = None
            elif cfg.get("white_path"):
                wp_c = pathlib.Path(cfg["white_path"])
                if not wp_c.is_file():
                    raise FileNotFoundError(f"white_path not found: {wp_c}")
                new_white = wp_c
            exp_ms = int(cfg.get("exp_ms", 30))

            # Build complete replacement asset bundle BEFORE mutating any live state
            new_lat, new_dark, new_dark_src, new_white_net, new_white_src, new_dark_cache = (
                self._build_optical_assets(new_centers, new_dark_dir, new_white, exp_ms)
            )
            new_w_sha = _array_sha256(new_white_net)
            new_c_sha = _array_sha256(new_lat.centers_native) if new_lat is not None else ""
            new_d_sha = _array_sha256(new_dark)
            if cfg.get("white_sha256") and cfg["white_sha256"] != "uniform_fallback" and new_w_sha != str(cfg["white_sha256"]):
                raise ValueError(f"white_sha256_mismatch(got={new_w_sha[:12]},expected={str(cfg['white_sha256'])[:12]})")
            if cfg.get("centers_sha256") and new_c_sha != str(cfg["centers_sha256"]):
                raise ValueError(f"centers_sha256_mismatch(got={new_c_sha[:12]},expected={str(cfg['centers_sha256'])[:12]})")
            if cfg.get("dark_sha256") and not str(cfg["dark_sha256"]).startswith("scalar:") and new_d_sha != str(cfg["dark_sha256"]):
                raise ValueError(f"dark_sha256_mismatch(got={new_d_sha[:12]},expected={str(cfg['dark_sha256'])[:12]})")
            # Resolve traceable original non-anchored base calib path & SHA256 (never chain anchor-on-anchor)
            next_base_p, next_base_sha, next_base_err = self._resolve_base_calib_lineage(p, cfg, sha)

            # Apply preview maps and enforce shutdown barrier inside the single atomic commit lock!
            if not _init and getattr(self, "_shutting_down", False):
                err_msg = "viewer_shutting_down"
                return {"ok": False, "error": err_msg}
            if self.cam is not None:
                self.cam.set_preview_maps(new_lat.cx, new_lat.cy)
            with self.lock:
                if not _init and getattr(self, "_shutting_down", False):
                    err_msg = "viewer_shutting_down"
                    return {"ok": False, "error": err_msg}
                self.centers_path = new_centers
                self.dark_dir = new_dark_dir
                self.white_path = new_white
                self.lat = new_lat
                self.dark_f32 = new_dark
                self.dark_src = new_dark_src
                self._dark_cache = new_dark_cache
                self.white_net_f32 = new_white_net
                self.white_src = new_white_src
                self._white_sha_pair = (id(new_white_net), new_w_sha) if new_white_net is not None else (0, "")
                self._centers_sha_pair = (id(new_lat.centers_native), new_c_sha) if new_lat is not None else (0, "")
                self._dark_sha_pair = (id(new_dark), new_d_sha) if isinstance(new_dark, np.ndarray) else (0, new_d_sha)
                self.calib_path = p
                self._base_calib_path = next_base_p
                self._base_calib_sha256 = next_base_sha
                self._base_calib_lineage_error = next_base_err
                self.calib = cfg
                self.calib_sha256 = sha
                self._last_circle = None
                if reload_tracked:
                    rs = getattr(self, "_reload_state", None)
                    if isinstance(rs, dict):
                        rs["in_progress"] = False
                        rs["last_ok"] = True
                        rs["last_sha256"] = sha
                        rs["last_error"] = ""
                    reload_committed = True
                aj_st = getattr(self, "_anchor_job_state", None)
                if isinstance(aj_st, dict) and aj_st.get("state") != "running":
                    aj_st["state"] = "idle"
                    aj_st["reload_committed"] = False
                    aj_st["out_calib_sha256"] = ""
                    aj_st["final_live_calib_sha256"] = ""
                    aj_st["error"] = ""
                    aj_st["message"] = ""
            return {"ok": True, "calib": cfg, "sha256": sha}
        except Exception as exc:
            err_msg = str(exc)
            return {"ok": False, "error": err_msg}
        finally:
            if reload_tracked and not reload_committed:
                with self.lock:
                    rs = getattr(self, "_reload_state", None)
                    if isinstance(rs, dict):
                        rs["in_progress"] = False
                        rs["last_ok"] = False
                        rs["last_sha256"] = str(self.calib_sha256 or "")
                        rs["last_error"] = err_msg
            if acquired:
                self.cap_lock.release()

    def _load_existing_records(self) -> None:
        store = CaptureStore(self.out_dir)
        self._archived_stations = {
            st.name: st for st in store.iter_legacy_stations(legacy_source="b1_campaign", include_invalid=True)
            if st.name.startswith("pos_") and st.name[4:].isdigit()
        }
        rp = resolve_topic_asset(self.out_dir / "records.json", self.out_dir / "analysis/b1_campaign/records.json")
        reconciled = False
        undone_dir = self.out_dir / "_undone"
        if rp.is_file():
            records = json.loads(rp.read_text(encoding="utf-8-sig"))
            kept: list[dict[str, Any]] = []
            for r in records:
                sid = str(r.get("id", ""))
                if sid in self._archived_stations and not self._archived_stations[sid].record["valid"]:
                    reconciled = True
                    continue
                if (
                    sid not in self._archived_stations
                    and sid.startswith("pos_")
                    and sid[4:].isdigit()
                    and not (self.out_dir / sid).is_dir()
                    and undone_dir.is_dir()
                    and any(undone_dir.glob(f"{sid}_*"))
                ):
                    # Durable undo completed (folder moved to _undone) before crash prior to records.json update
                    reconciled = True
                    continue
                kept.append(r)
            self.records = kept
        # Crash-recovery for interrupted migrated/archived station undo (_pending_undo.json WAL)
        wal_path = self.out_dir / "_pending_undo.json"
        wal_resolved = False
        if wal_path.is_file():
            try:
                wal = json.loads(wal_path.read_text(encoding="utf-8"))
                wal_sid = str(wal.get("id", ""))
                wal_cap = str(wal.get("capture_id", ""))
                in_recs = any(str(r.get("id", "")) == wal_sid for r in self.records)
                arch_st = self._archived_stations.get(wal_sid)
                if arch_st is not None and bool(arch_st.record["valid"]) and (not in_recs):
                    # Indexes already committed undo before hard crash prior to CaptureStore.invalidate -> roll forward
                    CaptureStore(self.out_dir).invalidate(wal_cap or arch_st.capture_id, "B1 Viewer undo (recovery)")
                    self._archived_stations = {
                        st.name: st for st in store.iter_legacy_stations(legacy_source="b1_campaign", include_invalid=True)
                        if st.name.startswith("pos_") and st.name[4:].isdigit()
                    }
                    if wal_sid in self._archived_stations and not bool(self._archived_stations[wal_sid].record["valid"]):
                        reconciled = True
                        wal_resolved = True
                elif arch_st is not None and not bool(arch_st.record["valid"]) and in_recs:
                    self.records = [r for r in self.records if str(r.get("id", "")) != wal_sid]
                    reconciled = True
                    wal_resolved = True
                else:
                    wal_resolved = True
            except Exception:
                # Keep _pending_undo.json on disk so a subsequent healthy restart retries reconciliation
                wal_resolved = False

        # Crash-recovery: reconcile any committed pos_*/meta.json directories missing from records.json
        seen_ids = {str(r.get("id")) for r in self.records}
        for p in sorted(self.out_dir.iterdir()):
            if not (p.is_dir() and p.name.startswith("pos_") and p.name[4:].isdigit()):
                continue
            if p.name in seen_ids:
                continue
            if p.name in self._archived_stations and not self._archived_stations[p.name].record["valid"]:
                continue
            mp = p / "meta.json"
            if mp.is_file():
                try:
                    rec_m = json.loads(mp.read_text(encoding="utf-8"))
                    if isinstance(rec_m, dict) and rec_m.get("id") == p.name:
                        self.records.append(rec_m)
                        seen_ids.add(p.name)
                        reconciled = True
                except Exception:
                    pass
        csv_stale = False
        if (self.out_dir / "records.json").is_file():
            csv_path = self.out_dir / "measurements.csv"
            if not csv_path.is_file():
                csv_stale = True
            else:
                try:
                    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
                        csv_ids = [str(row.get("id", "")) for row in csv.DictReader(f)]
                    if csv_ids != [str(r.get("id", "")) for r in self.records]:
                        csv_stale = True
                except Exception:
                    csv_stale = True
        if reconciled or csv_stale:
            self.records.sort(key=lambda r: int(str(r.get("id", "pos_0")).replace("pos_", "")) if str(r.get("id", "")).replace("pos_", "").isdigit() else 0)
            self._save_records_and_csv()
        if wal_resolved and wal_path.is_file():
            try:
                wal_path.unlink()
            except OSError:
                pass

    def _commit_archived_station(self, st_id: str, rec: dict[str, Any]) -> None:
        """Promote a station into committed records and persist CSV+records.json atomically with rollback."""
        with self.lock:
            prev_records = list(self.records)
            candidate = prev_records + [rec]
        self._write_records_and_csv_snapshot(candidate, rollback_records=prev_records)
        with self.lock:
            self.records.append(rec)
            self._pending_records.pop(st_id, None)

    def _rollback_failed_station(self, st_id: str, err_msg: str) -> None:
        """Remove failed station from pending state and overlay cache so it never pollutes committed records."""
        with self.lock:
            self._pending_records.pop(st_id, None)
            self._overlay_cache.pop(st_id, None)
            self.last_error = err_msg

    def _write_csv_only(self, records_snapshot: list[dict[str, Any]]) -> None:
        csv_path = self.out_dir / "measurements.csv"
        tmp = csv_path.with_suffix(".csv.tmp")
        fields = [
            "id", "time_local", "z_lf_m", "z_ref_m", "error_m", "ref_source",
            "status_tag", "D_fft_bp_45v", "D_2d_ecc", "D_esf_cent", "D_lsf_peak", "D_disk_cent",
            "cx_px", "cy_px", "r_in_px", "roi_sat_px", "lidar_rms_mm", "lidar_pts", "occluded",
            "D_jf49", "D_esf_fixed", "sensor_temp_c",
        ]
        try:
            with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in records_snapshot:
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
                        "D_fft_bp_45v": d.get("D_fft_bp_45v"),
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
                        "D_jf49": d.get("D_jf49"),
                        "D_esf_fixed": d.get("D_esf_fixed"),
                        "sensor_temp_c": r.get("sensor_temp_c"),
                    })
            os.replace(tmp, csv_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _write_records_and_csv_snapshot(
        self,
        records_snapshot: list[dict[str, Any]],
        *,
        rollback_records: list[dict[str, Any]] | None = None,
    ) -> None:
        # Write CSV first so a locked/failing CSV replace leaves records.json untouched;
        # if records.json replace then fails, best-effort restore CSV to rollback_records.
        self._write_csv_only(records_snapshot)
        try:
            _atomic_write_json(self.out_dir / "records.json", records_snapshot)
        except Exception:
            if rollback_records is not None:
                try:
                    self._write_csv_only(rollback_records)
                except Exception:
                    pass
            raise

    def _save_records_and_csv(self) -> None:
        self._write_records_and_csv_snapshot(list(self.records))

    def get_cached_overlay(self, st_id: str) -> bytes | None:
        with self.lock:
            return self._overlay_cache.get(str(st_id))

    def flush_disk_writes(self, timeout: float = 20.0) -> tuple[bool, str]:
        return self._disk_writer.flush(timeout=timeout)

    def _write_capture_note(self) -> None:
        m = self.motors_info.get("motors") or {}
        extra = [
            "MLA: 9x9 (chrome=true, flip180=False)",
            "Lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (EM diaphragm locked open F2.8, VR unpowered)",
            f"Motors_start: {json.dumps(m, ensure_ascii=False)}",
            f"Dark_ref: {self.dark_src}",
            f"White_ref: {self.white_src or 'pending'}",
            f"Centers_ref: {self.centers_path}",
            f"Frozen_calib: {self.calib_path} (sha256={self.calib_sha256[:16]})" if self.calib_path else "Frozen_calib: none (calibration-collection mode)",
        ]
        write_capture_note(
            self.out_dir / "capture_note.txt",
            session=self.out_dir.name,
            camera_model="MARS-6500-18GTM-TF",
            camera_sn=CAM_SN,
            pixel_format="Mono12",
            gain_db=0.0,
            black_level_sdk_units=80.0,
            lens_mla_moved="unchanged",
            extra_lines=extra,
        )

    def _next_station_id(self) -> str:
        mx = max((int(name[4:]) for name in self._archived_stations), default=0)
        for p in self.out_dir.iterdir():
            if p.is_dir() and p.name.startswith("pos_"):
                tok = p.name.split("_")[1]
                if tok.isdigit():
                    mx = max(mx, int(tok))
        undone_dir = self.out_dir / "_undone"
        if undone_dir.is_dir():
            for p in undone_dir.iterdir():
                if p.name.startswith("pos_"):
                    parts = p.name.split("_")
                    if len(parts) >= 2 and parts[1].isdigit():
                        mx = max(mx, int(parts[1]))
        with self.lock:
            mx = max(mx, int(getattr(self, "_max_station_num", 0)))
            rec_ids = [str(r.get("id", "")) for r in self.records]
            pend_recs = getattr(self, "_pending_records", None)
            pend_rec_ids = list(pend_recs.keys()) if pend_recs else []
        dw = getattr(self, "_disk_writer", None)
        dw_ids = list(dw.pending_ids()) if dw is not None else []
        for sid in rec_ids + pend_rec_ids + dw_ids:
            tok = sid.replace("pos_", "")
            if tok.isdigit():
                mx = max(mx, int(tok))
        return f"pos_{mx + 1:03d}"

    def _render_shot_overlay(self, ctr_view: np.ndarray, lf_res: dict[str, Any]) -> bytes:
        p1, p99 = np.percentile(ctr_view[::4, ::4], [1.0, 99.5])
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
                isz = min(220, max(0, min(h, w) - 24))
                if crop.size > 0 and isz >= 48 and h > isz + 12 and w > isz + 12:
                    zoomed = cv2.resize(crop, (isz, isz), interpolation=cv2.INTER_LINEAR)
                    cv2.rectangle(zoomed, (0, 0), (isz - 1, isz - 1), (34, 197, 94), 2)
                    bgr[h - isz - 12 : h - 12, w - isz - 12 : w - 12] = zoomed
        out = cv2.resize(bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        return _encode_jpg(out, quality=88)

    def capture_white_field(
        self,
        n_frames: int = 5,
        *,
        anchor_token: str | None = None,
        allow_overwrite: bool = False,
    ) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中", "http_status": 409}
        try:
            ok_fl, err_fl = self._disk_writer.wait_idle(timeout=15.0)
            if not ok_fl:
                return {"ok": False, "error": f"后台落盘未完成: {err_fl}", "http_status": 409}
            self._disk_writer.clear_ui_error_if_idle()
            with self.lock:
                g_err = self._check_anchor_guard_locked(anchor_token)
                if g_err is not None:
                    return {"ok": False, "error": g_err, "http_status": 409}
                if self.white_net_f32 is not None and not allow_overwrite:
                    return {
                        "ok": False,
                        "error": "已加载配对白场（后端防误触锁定）；如确需重拍请显式传入 allow_overwrite=true",
                        "http_status": 409,
                    }
                self.busy = True
                self.last_error = ""
            if self.cam is None or self.cam.has_pending_cmd():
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

            # Lattice-locked fixed linear grayscale QA preview (0..4095 -> 0..255, zero integer-stride moire)
            if new_lat is not None:
                sub_w = cv2.remap(white_net, new_lat.cx, new_lat.cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                sub_w = mean_f32[4::9, 4::9]
            u8_w = np.clip(sub_w / 16.0, 0, 255).astype(np.uint8)
            qa_bgr = cv2.cvtColor(cv2.resize(u8_w, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
            (tmp / "white_qa_fixed.jpg").write_bytes(_encode_jpg(qa_bgr, quality=88))

            w_meta = {
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "exp_ms": exp_ms,
                "n_frames": int(n_frames),
                "sat_4095_total": sat_cnt,
                "p999_adu": round(p999, 1),
                "dark_src": dark_src,
                "motors": llv.read_motors_readonly(mock=self.mock).get("motors"),
                "sensor_temp_c": self.cam.status().get("sensor_temp_c"),
                "lattice_shift": shift_info,
            }
            _atomic_write_json(tmp / "white_meta.json", w_meta)

            if wdir.exists():
                bak = self.out_dir / f"white_paired_prev_{int(time.time())}"
                wdir.rename(bak)
            tmp.rename(wdir)

            self._freeze_array(dark_f32)
            self._freeze_array(white_net)
            w_sha = _array_sha256(white_net)
            d_sha = _array_sha256(dark_f32)
            c_sha = _array_sha256(new_lat.centers_native) if new_lat is not None else ""
            with self.lock:
                self.dark_f32 = dark_f32
                self.dark_src = dark_src
                self._dark_cache[int(exp_ms)] = (dark_f32, dark_src)
                self._dark_sha_pair = (id(dark_f32), d_sha) if isinstance(dark_f32, np.ndarray) else (0, d_sha)
                self.white_net_f32 = white_net
                self.white_path = wdir / "white_net_f32.npy"
                self.white_src = str(self.white_path)
                self._white_sha_pair = (id(white_net), w_sha)
                self._last_circle = None
                if new_lat is not None:
                    self.lat = new_lat
                    self.centers_path = wdir / "mla_centers_refined.npy"
                    self._centers_sha_pair = (id(new_lat.centers_native), c_sha)
                    if self.cam is not None:
                        self.cam.set_preview_maps(new_lat.cx, new_lat.cy)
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

    def capture_and_measure(
        self,
        manual_ref_m: float | None = None,
        mode: str = "steady5",
        capture_uuid: str | None = None,
        anchor_token: str | None = None,
        target_clean_override: int | None = None,
        max_wait_s_override: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        stream_sess: core.StreamingB1BurstSession | None = None
        t_lf: threading.Thread | None = None
        t_lid: threading.Thread | None = None
        lidar_stop_ev = threading.Event()
        cap_uuid = (
            str(capture_uuid).strip()
            if capture_uuid is not None and str(capture_uuid).strip()
            else uuid.uuid4().hex
        )
        cap_cancel_ev = self._anchor_cancel_event if anchor_token is not None else threading.Event()
        try:
            self._disk_writer.clear_ui_error_if_idle()
            with self._active_cap_lock:
                self._active_cap_id = cap_uuid
                self._active_cap_cancel = cap_cancel_ev
                self._active_cap_committing = False
                self._active_cap_is_anchor = anchor_token is not None
            with self.lock:
                g_err = self._check_anchor_guard_locked(anchor_token, require_phase="capturing")
                if g_err is not None:
                    return {"ok": False, "error": g_err}
                anchor_sess_id = ""
                if anchor_token is not None:
                    sess_cur = getattr(self, "_anchor_session", None)
                    anchor_sess_id = str(sess_cur.get("session_id", "")) if isinstance(sess_cur, dict) else ""
                self.busy = True
                self.last_error = ""
                lat = self.lat
                white_net = self.white_net_f32
                white_src_snap = str(self.white_src or "")
                centers_src_snap = str(self.centers_path) if self.centers_path is not None else ""
                white_sha_snap = self._cached_array_sha(white_net, "_white_sha_pair")
                centers_sha_snap = self._cached_array_sha(lat.centers_native if lat is not None else None, "_centers_sha_pair")
                calib = dict(self.calib) if self.calib is not None else None
                calib_sha = self.calib_sha256
                hint_circle = self._last_circle

            if self.cam is None or self.cam.has_pending_cmd():
                return {"ok": False, "error": "曝光切换中"}
            if lat is None:
                return {"ok": False, "error": "缺少9x9格点"}

            # Temporal anti-turbulence capture modes (in capture_only mode, run full native fps burst!)
            mode_k = str(mode or "steady5")
            is_smart = (mode_k == "smart_steady") and (not self.capture_only)
            if is_smart:
                # Default smart_steady: 36 clean frames @ >=0.43 s (35 * 0.43 = 15.05 s >= 15.0 s strictly
                # guaranteed when unobstructed; automatically extends past occlusions until 36 clean frames).
                n_lf = max(4, min(45, int(target_clean_override))) if target_clean_override is not None else 36
                min_iv = 0.43
                lf_to = max(2.0, float(max_wait_s_override)) if max_wait_s_override is not None else 75.0
            elif mode_k == "steady15":
                n_lf, min_iv, lf_to = 30, (0.0 if self.capture_only else 0.40), 30.0
            elif mode_k == "steady10":
                n_lf, min_iv, lf_to = 20, (0.0 if self.capture_only else 0.40), 22.0
            elif mode_k == "fast":
                n_lf, min_iv, lf_to = self.lf_frames, 0.0, 16.0
            else:
                mode_k = "steady5"
                n_lf, min_iv, lf_to = 12, (0.0 if self.capture_only else 0.36), 16.0

            if deadline_monotonic is not None:
                rem_dl = float(deadline_monotonic) - time.monotonic()
                if rem_dl <= 1.5:
                    return {"ok": False, "error": "预算已耗尽，停止采集"}
                lf_to = min(lf_to, max(1.0, rem_dl - 4.5))

            active_ests = None if (self.all_estimators or calib is None) else core.required_estimators_for_calib(calib)
            expected_exp_ms = int(round(self.cam.exp_ms))
            dark_pre, _ = self._get_dark_cached(expected_exp_ms)
            if (not is_smart) and (not self.capture_only) and (n_lf >= 4) and (white_net is not None):
                stream_sess = core.StreamingB1BurstSession(
                    n_frames=n_lf,
                    lat=lat,
                    dark_f32=dark_pre,
                    white_net_f32=white_net,
                    estimators=active_ests,
                    hint_circle=hint_circle,
                )

            # 1. Parallel synchronized LF (streaming clean-frame gate or fixed burst) + independent clean-LiDAR collector
            lf_box: dict[str, Any] = {}
            lf_done_ev = threading.Event()
            t_cap_start = time.monotonic()

            def _grab_lf():
                try:
                    if is_smart:
                        gate = core.StreamingCleanFrameGate(
                            lat=lat,
                            dark_f32=dark_pre,
                            white_net_f32=white_net,
                            hint_circle=hint_circle,
                        )
                        res_lf = self.cam.grab_filtered_burst(  # type: ignore[union-attr]
                            target_n=n_lf,
                            accept_fn=gate.evaluate,
                            timeout=lf_to,
                            min_interval_s=min_iv,
                            cancel_event=cap_cancel_ev,
                        )
                    else:
                        res_lf = self.cam.grab_raw_burst(  # type: ignore[union-attr]
                            n_frames=n_lf,
                            timeout=lf_to,
                            min_interval_s=min_iv,
                            on_frame=stream_sess.submit_frame if stream_sess is not None else None,
                        )
                    lf_box["res"] = res_lf
                    if res_lf.get("ok"):
                        lf_box["t_frames_unix"] = _finite_unix_list(res_lf.get("t_frames_unix"))
                finally:
                    lf_done_ev.set()

            t_lf = threading.Thread(target=_grab_lf, daemon=True)
            t_lf.start()

            # Strictly isolated parallel LiDAR collector:
            #   - Never reads LF frames, circle, or depth; LF never reads LiDAR frames or depth.
            #   - In smart_steady mode, continuously refreshes clean LiDAR samples while LF waits for clear frames,
            #     then selects (or briefly captures) a clean multi-frame LiDAR sample overlapping/adjacent to LF's
            #     kept timestamp window (<= MAX_LIDAR_LF_TIME_GAP_S).
            lid_box: dict[str, Any] = {
                "pts_dict": None,
                "metrics": {"ok": False, "reason": "lidar_off", "occluded": False},
                "clean_samples": [],
                "attempts": 0,
            }

            def _unpack_lidar_frames(lid_res: dict[str, Any]) -> dict[str, np.ndarray] | None:
                chunks = []
                fidxs = []
                for fi, buf in enumerate(lid_res["frames"]):
                    arr_p = np.frombuffer(buf, dtype=llv.NEUV_DTYPE)
                    v = arr_p["z"] > 0
                    sub_p = arr_p[v]
                    chunks.append(sub_p)
                    fidxs.append(np.full(len(sub_p), fi, dtype=np.int16))
                if not chunks:
                    return None
                all_p = np.concatenate(chunks)
                all_fi = np.concatenate(fidxs)
                return {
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

            def _wait_lid_interruptible(dur_s: float, *, wake_on_lf_done: bool) -> bool:
                """Return True if stopped/cancelled, False if elapsed or LF finished."""
                end_m = time.monotonic() + max(0.0, dur_s)
                while True:
                    if cap_cancel_ev.is_set() or lidar_stop_ev.is_set():
                        return True
                    if wake_on_lf_done and lf_done_ev.is_set():
                        return False
                    rem = end_m - time.monotonic()
                    if rem <= 0.0:
                        return False
                    if cap_cancel_ev.wait(timeout=min(0.10, rem)):
                        return True

            def _collect_lidar():
                if self.lidar is None:
                    return
                try:
                    if not bool(self.lidar.status().get("scanning")):
                        return
                    best_pts: dict[str, np.ndarray] | None = None
                    best_met: dict[str, Any] = {"ok": False, "reason": "lidar_no_frames", "occluded": False}
                    best_rank = -1
                    clean_samples: list[tuple[list[float], dict[str, np.ndarray] | None, dict[str, Any]]] = []
                    hard_deadline = t_cap_start + (lf_to + 1.0 if is_smart else 12.0)
                    if deadline_monotonic is not None:
                        hard_deadline = min(hard_deadline, float(deadline_monotonic) - 1.5)
                    max_tries = MAX_CLEAN_LIDAR_SAMPLES if is_smart else 1

                    for attempt_i in range(max_tries):
                        if cap_cancel_ev.is_set() or lidar_stop_ev.is_set():
                            break
                        # In smart_steady mode, stop launching new post-LF grabs once LF completes:
                        # any in-flight collect_frames started before LF finished is already evaluated,
                        # whereas a newly launched post-LF burst cannot temporally overlap LF anyway.
                        if is_smart and lf_done_ev.is_set():
                            break
                        now_m = time.monotonic()
                        rem_s = hard_deadline - now_m
                        if rem_s <= 0.35:
                            break
                        lid_box["attempts"] = attempt_i + 1
                        lid_res = self.lidar.collect_frames(
                            n_frames=self.lidar_frames,
                            timeout=min(4.5 if is_smart else 12.0, max(1.0, rem_s)),
                        )
                        if cap_cancel_ev.is_set() or lidar_stop_ev.is_set():
                            break
                        if not lid_res.get("ok"):
                            cur_pts = None
                            cur_met = {
                                "ok": False,
                                "reason": f"lidar_collect_failed:{lid_res.get('error', '')}",
                                "occluded": False,
                            }
                        elif lid_res.get("frames"):
                            cur_pts = _unpack_lidar_frames(lid_res)
                            if cur_pts is not None:
                                cur_met = core.extract_b1_lidar_apd2(cur_pts)
                            else:
                                cur_met = {"ok": False, "reason": "lidar_empty", "occluded": False}
                        else:
                            cur_pts = None
                            cur_met = {"ok": False, "reason": "lidar_no_frames", "occluded": False}

                        is_clean_lid, _why_clean = _evaluate_lidar_cleanliness(
                            cur_met,
                            expected_frames=self.lidar_frames,
                            strict_smart=is_smart,
                        )
                        cur_lts = _finite_unix_list(cur_pts.get("frame_timestamps")) if cur_pts is not None else []
                        if is_clean_lid:
                            clean_samples.append((cur_lts, cur_pts, cur_met))
                            if len(clean_samples) > MAX_CLEAN_LIDAR_SAMPLES:
                                clean_samples.pop(0)

                        rank = 3 if is_clean_lid else (2 if (cur_met.get("ok") and not cur_met.get("occluded") and not cur_met.get("ambiguous")) else (1 if cur_met.get("ok") else 0))
                        if rank >= best_rank:
                            best_rank = rank
                            best_pts = cur_pts
                            best_met = cur_met

                        if not is_smart or lf_done_ev.is_set():
                            break
                        # Keep refreshing clean LiDAR samples while LF is still collecting so the two windows overlap
                        wait_s = 1.0 if clean_samples else 0.30
                        if _wait_lid_interruptible(wait_s, wake_on_lf_done=True):
                            break

                    lid_box["clean_samples"] = clean_samples
                    lid_box["pts_dict"] = best_pts
                    lid_box["metrics"] = best_met
                except Exception as lid_exc:
                    lid_box["pts_dict"] = None
                    lid_box["metrics"] = {"ok": False, "reason": f"lidar_err:{lid_exc}", "occluded": False}

            t_lid = threading.Thread(target=_collect_lidar, daemon=True)
            t_lid.start()

            t_lf.join(timeout=lf_to + 1.5)
            if t_lf.is_alive():
                self.cam.cancel_active_capture(reason="lf_join_timeout")
                t_lf.join(timeout=2.0)
            lf_burst = lf_box.get("res") or {"ok": False, "error": "LF timeout", "frames": []}
            if cap_cancel_ev.is_set() or (not lf_burst["ok"]):
                lidar_stop_ev.set()
                lid_abort_to = 5.0
                if deadline_monotonic is not None:
                    lid_abort_to = min(lid_abort_to, max(0.5, float(deadline_monotonic) - time.monotonic()))
                t_lid.join(timeout=lid_abort_to)
                return {
                    "ok": False,
                    "error": "已取消采集" if cap_cancel_ev.is_set() else lf_burst["error"],
                    "cancelled": bool(cap_cancel_ev.is_set() or lf_burst.get("cancelled", False)),
                }

            lid_join_to = 5.5 if is_smart else 12.0
            if deadline_monotonic is not None:
                lid_join_to = min(lid_join_to, max(0.5, float(deadline_monotonic) - time.monotonic() - 0.5))
            t_lid.join(timeout=lid_join_to)
            lidar_stop_ev.set()
            if t_lid.is_alive():
                t_lid.join(timeout=1.5)
            if cap_cancel_ev.is_set():
                return {"ok": False, "error": "已取消采集", "cancelled": True}

            raw_frames = lf_burst["frames"]
            ts_frames = lf_burst.get("t_frames_unix") or []
            clean_samples_all = list(lid_box.get("clean_samples") or [])
            pts_dict = lid_box["pts_dict"]
            lidar_metrics = dict(lid_box["metrics"]) if isinstance(lid_box["metrics"], dict) else {"ok": False, "reason": "lidar_off", "occluded": False}

            t_post_start = time.perf_counter()
            exp_ms = int(lf_burst["exp_ms"])

            # Match exact-exposure 9x9 real dark master (RAM-cached & read-only)
            dark_f32, dark_src = self._get_dark_cached(exp_ms)
            dark_sha_snap = self._cached_array_sha(dark_f32, "_dark_sha_pair")
            if white_net is None:
                white_use = np.full(raw_frames[0].shape, 1000.0, dtype=np.float32)
                white_real = False
            else:
                white_use = white_net
                white_real = True

            # 2. Finalize LF measurement (order-independent streaming overlap; exact batch fallback on any anomaly)
            t0 = time.perf_counter()
            if self.capture_only:
                mid_fr = raw_frames[len(raw_frames) // 2]
                ctr_view = lat.decode_center_view_full(mid_fr, dark_f32, white_use)
                circ = core.detect_board1_circle(ctr_view, search_box=(150, 625, 200, 835), hint_circle=hint_circle)
                H_raw, W_raw = mid_fr.shape[:2]
                if circ.get("ok"):
                    cx_v, cy_v, r_v = float(circ["cx"]), float(circ["cy"]), float(circ["r_in"])
                    pad_v = max(45.0, 2.6 * r_v)
                    ry0 = max(0, int(round((cy_v - pad_v) * 9.0)))
                    ry1 = min(H_raw, int(round((cy_v + pad_v) * 9.0)))
                    rx0 = max(0, int(round((cx_v - pad_v) * 9.0)))
                    rx1 = min(W_raw, int(round((cx_v + pad_v) * 9.0)))
                else:
                    ry0, ry1 = max(0, int(H_raw * 0.30)), min(H_raw, int(H_raw * 0.63))
                    rx0, rx1 = max(0, int(W_raw * 0.36)), min(W_raw, int(W_raw * 0.65))
                roi_sat_cnt = int(sum(int(np.count_nonzero(fr[ry0:ry1, rx0:rx1] >= 4090)) for fr in raw_frames))
                lf_res = {
                    "ok": bool(circ.get("ok")),
                    "reason": "" if circ.get("ok") else str(circ.get("reason", "capture_only")),
                    "circle": circ,
                    "disparities": {},
                    "temporal": {"n_frames": len(raw_frames), "capture_only": True},
                    "roi_raw_box": [ry0, ry1, rx0, rx1],
                    "roi_sat_px": roi_sat_cnt,
                }
            elif stream_sess is not None and exp_ms == expected_exp_ms:
                lf_res, ctr_view = stream_sess.finalize(raw_frames, ts_frames)
            else:
                if stream_sess is not None:
                    stream_sess.close()
                lf_res, ctr_view = core.measure_b1_lf_temporal(
                    raw_frames, ts_frames, lat, dark_f32, white_use,
                    estimators=active_ests, hint_circle=hint_circle,
                )
            dt_lf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            if is_smart and isinstance(lf_res.get("temporal"), dict):
                lf_res["temporal"]["stream_skipped"] = int(lf_burst.get("skipped", 0))
                lf_res["temporal"]["stream_evaluated"] = int(lf_burst.get("evaluated", len(raw_frames)))
                lf_res["temporal"]["stream_reason_counts"] = dict(lf_burst.get("reason_counts") or {})
                lf_res["temporal"]["lidar_attempts"] = int(lid_box.get("attempts", 0))
            if lf_res.get("ok") and isinstance(lf_res.get("circle"), dict) and lf_res["circle"].get("cx") is not None:
                c_ok = lf_res["circle"]
                with self.lock:
                    self._last_circle = (float(c_ok["cx"]), float(c_ok["cy"]), float(c_ok["r_in"]))

            # 4. Frozen LF depth prediction (strictly independent of LiDAR; skipped in capture_only mode)
            z_lf_m: float | None = None
            d_corr: float | None = None
            if (not self.capture_only) and calib is not None and lf_res.get("ok"):
                z_lf_m, d_corr = core.predict_depth_m(
                    calib,
                    lf_res["disparities"],
                    float(lf_res["circle"]["cx"]),
                )
                if z_lf_m is not None:
                    z_lf_m = round(z_lf_m, 3)

            # Reference depth: manual override if typed, else auto pure-APD2 LiDAR
            # Associated against the exact LF frames that survived final-stage selection (rejects empty mid-burst gaps
            # AND completely non-overlapping post-LF LiDAR bursts; non-fast modes strictly require overlap even if
            # outlier trimming leaves < 1.0 s of surviving LF timestamps!).
            need_lid_overlap = mode_k != "fast"
            lf_used_ts = _effective_lf_timestamps(ts_frames, lf_res)
            if clean_samples_all:
                if lf_used_ts:
                    lf_med_t = float(np.median(lf_used_ts))
                    def _sample_key(ent):
                        lts = ent[0]
                        t_ok, g, sep, _why = _is_lidar_time_associated(lts, lf_used_ts, require_overlap=need_lid_overlap)
                        mid_d = abs(float(np.median(lts)) - lf_med_t) if lts else 1e9
                        return (0 if t_ok else 1, sep if sep is not None else 1e9, g if g is not None else 1e9, mid_d)
                    _best_lts, best_sp_pts, best_sp_met = min(clean_samples_all, key=_sample_key)
                    pts_dict = best_sp_pts
                    lidar_metrics = dict(best_sp_met)
                else:
                    pts_dict = clean_samples_all[-1][1]
                    lidar_metrics = dict(clean_samples_all[-1][2])

            lid_used_ts = _finite_unix_list(pts_dict.get("frame_timestamps")) if pts_dict is not None else []
            lid_time_ok, lidar_lf_gap_s, lidar_lf_sep_s, lid_time_why = _is_lidar_time_associated(
                lid_used_ts, lf_used_ts, require_overlap=need_lid_overlap
            )
            lid_clean_ok, lid_clean_why = _evaluate_lidar_cleanliness(
                lidar_metrics,
                expected_frames=self.lidar_frames,
                strict_smart=is_smart,
            )
            lidar_ref_valid = bool(lid_clean_ok and lid_time_ok)
            if lidar_ref_valid:
                lidar_ref_reason = ""
            elif lid_clean_ok and not lid_time_ok:
                lidar_ref_reason = lid_time_why
            else:
                lidar_ref_reason = lid_clean_why

            lidar_metrics["ref_valid"] = lidar_ref_valid
            lidar_metrics["ref_invalid_reason"] = lidar_ref_reason
            lidar_metrics["lidar_lf_gap_s"] = round(lidar_lf_gap_s, 3) if lidar_lf_gap_s is not None else None
            lidar_metrics["lidar_lf_sep_s"] = round(lidar_lf_sep_s, 3) if lidar_lf_sep_s is not None else None
            lidar_metrics["lidar_time_overlap"] = (lidar_lf_sep_s is not None) and (lidar_lf_sep_s <= 1e-9)

            if manual_ref_m is not None and math.isfinite(float(manual_ref_m)) and float(manual_ref_m) > 0:
                z_ref_m = round(float(manual_ref_m), 3)
                ref_source = "manual"
            elif lidar_ref_valid:
                z_ref_m = round(float(lidar_metrics["z_apd2_m"]), 3)
                ref_source = "lidar_apd2"
            else:
                z_ref_m = None
                ref_source = "none"

            error_m = round(z_lf_m - z_ref_m, 3) if (z_lf_m is not None and z_ref_m is not None) else None

            # Minimal status tag (preserves valid LF prediction while flagging invalid/desynced LiDAR ref!)
            roi_sat = int(lf_res.get("roi_sat_px", 0))
            occluded = bool(lidar_metrics.get("occluded", False))
            lf_degraded = bool((lf_res.get("temporal") or {}).get("degraded_gate", False))
            try:
                lidar_active = bool(self.lidar is not None and self.lidar.status().get("scanning"))
            except Exception:
                lidar_active = False
            if not lf_res.get("ok"):
                status_tag = "未检出"
            elif roi_sat > 0:
                status_tag = "过曝"
            elif occluded:
                status_tag = "遮挡"
            elif lf_degraded:
                status_tag = "降级"
            elif ref_source == "none" and manual_ref_m is None and lidar_active:
                if lidar_ref_reason.startswith("lidar_time_desync"):
                    status_tag = "雷达失配"
                elif lidar_ref_reason.startswith("lidar_ambiguous"):
                    status_tag = "雷达歧义"
                else:
                    status_tag = "无参考"
            else:
                status_tag = "正常"

            # Atomic cancel / deadline / commit boundary: once committing starts, late cancel returns 409;
            # if cancelled or past shared deadline_monotonic before commit starts, abort cleanly without
            # allocating a station ID or enqueueing a disk write!
            with self._active_cap_lock:
                if cap_cancel_ev.is_set():
                    return {"ok": False, "error": "已取消采集", "cancelled": True}
                if deadline_monotonic is not None and time.monotonic() > float(deadline_monotonic):
                    return {"ok": False, "error": "采集超出共享截止时间", "deadline_exceeded": True}
                self._active_cap_committing = True

            # 5. Prepare compact archival payload:
            #    - Anchor-session captures archive strictly under _anchor_runs/<session_id>/anchor_NNN/ and NEVER touch
            #      formal self.records, records.json, measurements.csv, or pos_NNN!
            #    - Formal captures enqueue non-blocking two-phase atomic disk write.
            if anchor_token is not None:
                with self.lock:
                    sess_cur = getattr(self, "_anchor_session", None)
                    if isinstance(sess_cur, dict):
                        sess_cur["shot_seq"] = int(sess_cur.get("shot_seq", 0)) + 1
                        a_seq = int(sess_cur["shot_seq"])
                    else:
                        a_seq = 1
                st_id = f"anchor_{a_seq:03d}"
            else:
                st_id = self._next_station_id()
                with self.lock:
                    st_tok = st_id.replace("pos_", "")
                    if st_tok.isdigit():
                        self._max_station_num = max(int(getattr(self, "_max_station_num", 0)), int(st_tok))
            if len(raw_frames) <= 3:
                save_idxs = list(range(len(raw_frames)))
            else:
                save_idxs = [0, len(raw_frames) // 2, len(raw_frames) - 1]
            save_frames = [raw_frames[fi] for fi in save_idxs]

            roi_payload: dict[str, np.ndarray] | None = None
            if len(raw_frames) > 3 and lf_res.get("roi_raw_box"):
                ry0, ry1, rx0, rx1 = [int(v) for v in lf_res["roi_raw_box"]]
                if (
                    stream_sess is not None
                    and stream_sess.stopped_cleanly
                    and stream_sess._box_raw == (ry0, ry1, rx0, rx1)
                    and stream_sess._roi_stack_buf is not None
                    and all(stream_sess._roi_filled_mask)
                    and stream_sess._roi_stack_buf.shape[0] == len(raw_frames)
                ):
                    roi_stack = stream_sess._roi_stack_buf
                elif (
                    stream_sess is not None
                    and stream_sess.stopped_cleanly
                    and stream_sess._box_raw == (ry0, ry1, rx0, rx1)
                    and len(stream_sess._roi_subs) == len(raw_frames)
                ):
                    roi_stack = np.stack([stream_sess._roi_subs[i] for i in range(len(raw_frames))], axis=0)
                else:
                    roi_stack = np.stack([fr[ry0:ry1, rx0:rx1] for fr in raw_frames], axis=0)
                roi_payload = {
                    "roi_u16": roi_stack,
                    "roi_raw_box": np.array([ry0, ry1, rx0, rx1], dtype=np.int32),
                    "t_frames_unix": np.array(ts_frames, dtype=np.float64),
                }

            overlay_jpg = self._render_shot_overlay(ctr_view, lf_res)
            dt_post_ms = round((time.perf_counter() - t_post_start) * 1000.0, 1)

            now_local = datetime.datetime.now().strftime("%H:%M:%S")
            rec = {
                "id": st_id,
                "capture_uuid": cap_uuid,
                "time_local": now_local,
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "exp_ms": exp_ms,
                "capture_mode": mode_k,
                "n_lf_frames": len(raw_frames),
                "sensor_temp_c": self.cam.status().get("sensor_temp_c"),
                "dark_src": dark_src,
                "dark_sha256": dark_sha_snap,
                "white_src": white_src_snap if white_real else "uniform_fallback",
                "white_sha256": white_sha_snap if white_real else "uniform_fallback",
                "centers_src": centers_src_snap,
                "centers_sha256": centers_sha_snap,
                "calib_sha256": calib_sha,
                "estimator": calib.get("estimator") if calib else None,
                "z_lf_m": z_lf_m,
                "z_ref_m": z_ref_m,
                "error_m": error_m,
                "ref_source": ref_source,
                "lidar_ref_valid": lidar_ref_valid if ref_source != "manual" else None,
                "lidar_ref_reason": lidar_ref_reason if ref_source != "manual" else "",
                "lidar_lf_gap_s": round(lidar_lf_gap_s, 3) if lidar_lf_gap_s is not None else None,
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
                "dt_post_ms": dt_post_ms,
            }

            if anchor_token is not None:
                rec["is_anchor_shot"] = True
                rec["anchor_session_id"] = anchor_sess_id
                anchor_root = self.out_dir / "_anchor_runs" / (anchor_sess_id or "anchor")
                anchor_root.mkdir(parents=True, exist_ok=True)
                tmp_adir = anchor_root / f"_tmp_{st_id}_{time.time_ns()}"
                final_adir = anchor_root / st_id
                try:
                    tmp_adir.mkdir(parents=True, exist_ok=False)
                    for fi, fr in enumerate(save_frames):
                        llv.write_tiff_u16(tmp_adir / f"lf_raw_{fi:02d}.tiff", fr)
                    if roi_payload is not None:
                        np.savez(tmp_adir / "lf_roi_stack.npz", **roi_payload)
                    if pts_dict is not None:
                        np.savez(tmp_adir / "lidar_raw.npz", **pts_dict)
                    (tmp_adir / "shot_overlay.jpg").write_bytes(overlay_jpg)
                    _atomic_write_json(tmp_adir / "meta.json", rec)
                    tmp_adir.rename(final_adir)
                except Exception:
                    if tmp_adir.exists():
                        shutil.rmtree(tmp_adir, ignore_errors=True)
                    raise
                return {
                    "ok": True,
                    "record": rec,
                    "archiving": False,
                    "isolated_anchor": True,
                    "anchor_dir": str(final_adir),
                }

            # Register ONLY in pending/overlay preview before enqueue; official self.records waits for disk commit!
            with self.lock:
                self._overlay_cache[st_id] = overlay_jpg
                while len(self._overlay_cache) > 12:
                    self._overlay_cache.popitem(last=False)
                self._pending_records[st_id] = rec

            try:
                self._disk_writer.enqueue({
                    "st_id": st_id,
                    "rec": rec,
                    "save_frames": save_frames,
                    "roi_payload": roi_payload,
                    "pts_dict": pts_dict,
                    "overlay_jpg": overlay_jpg,
                })
            except Exception:
                with self.lock:
                    self._pending_records.pop(st_id, None)
                    self._overlay_cache.pop(st_id, None)
                raise
            if self._on_shot_complete is not None:
                try:
                    self._on_shot_complete(st_id, save_frames, rec)
                except Exception:
                    traceback.print_exc()
            return {"ok": True, "record": rec, "archiving": True}
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.last_error = str(e)
            return {"ok": False, "error": str(e)}
        finally:
            lidar_stop_ev.set()
            if t_lf is not None and t_lf.is_alive():
                if self.cam is not None:
                    self.cam.cancel_active_capture(reason="capture_abort")
                t_lf.join(timeout=5.0)
            if t_lid is not None and t_lid.is_alive():
                t_lid.join(timeout=8.0)
            if stream_sess is not None:
                stream_sess.close()
            with self._active_cap_lock:
                self._active_cap_id = None
                self._active_cap_cancel = None
                self._active_cap_committing = False
                self._active_cap_is_anchor = False
            with self.lock:
                self.busy = False
            self.cap_lock.release()

    def undo_last(
        self,
        expected_id: str | None = None,
        expected_capture_uuid: str | None = None,
        anchor_token: str | None = None,
    ) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        try:
            dw = getattr(self, "_disk_writer", None)
            if dw is not None:
                ok_fl, err_fl = dw.wait_idle(timeout=20.0)
                if not ok_fl:
                    return {"ok": False, "error": f"后台落盘未完成，未执行撤销: {err_fl}"}
            with self.lock:
                g_err = self._check_anchor_guard_locked(anchor_token)
                if g_err is not None:
                    return {"ok": False, "error": g_err}
                if not self.records:
                    return {"ok": False, "error": "无记录"}
                prev_records = list(self.records)
                last = prev_records[-1]
                actual_id = str(last.get("id", ""))
                actual_uuid = str(last.get("capture_uuid") or "")
                if expected_id is not None and actual_id != str(expected_id):
                    return {
                        "ok": False,
                        "error": f"undo_id_mismatch(expected={expected_id},actual={actual_id})",
                        "actual_id": actual_id,
                        "actual_capture_uuid": actual_uuid,
                    }
                if expected_capture_uuid is not None and actual_uuid != str(expected_capture_uuid):
                    return {
                        "ok": False,
                        "error": f"undo_uuid_mismatch(expected={expected_capture_uuid},actual={actual_uuid})",
                        "actual_id": actual_id,
                        "actual_capture_uuid": actual_uuid,
                    }
                candidate = prev_records[:-1]
            st_id = actual_id
            wal_path = self.out_dir / "_pending_undo.json"
            if wal_path.exists():
                return {"ok": False, "error": "存在未完成的归档撤销意图，请重启恢复"}
            archived = self._archived_stations.get(st_id)
            st_dir = self.out_dir / st_id
            if archived is not None:
                # Migrated/archived station: write-ahead intent (_pending_undo.json) so any crash between
                # index rewrite and append-only CaptureStore.invalidate reconciles deterministically on restart.
                try:
                    _atomic_write_json(wal_path, {"id": st_id, "capture_id": archived.capture_id})
                except Exception as exc:
                    return {"ok": False, "error": f"撤销失败(意图记录异常): {exc}"}
                try:
                    self._write_records_and_csv_snapshot(candidate, rollback_records=prev_records)
                except Exception as exc:
                    try:
                        wal_path.unlink()
                    except OSError:
                        pass
                    return {"ok": False, "error": f"撤销失败(索引写入异常): {exc}"}
                try:
                    CaptureStore(self.out_dir).invalidate(archived.capture_id, "B1 Viewer undo")
                except Exception as exc:
                    # Check whether CaptureStore already persisted invalidation before throwing
                    still_valid = True
                    try:
                        store_chk = CaptureStore(self.out_dir)
                        refreshed = {
                            st.name: st for st in store_chk.iter_legacy_stations(legacy_source="b1_campaign", include_invalid=True)
                            if st.name.startswith("pos_") and st.name[4:].isdigit()
                        }
                        self._archived_stations = refreshed
                        still_valid = bool(refreshed[st_id].record["valid"]) if st_id in refreshed else False
                    except Exception:
                        still_valid = True
                    if still_valid:
                        rollback_ok = False
                        try:
                            self._write_records_and_csv_snapshot(prev_records)
                            rollback_ok = True
                        except Exception:
                            rollback_ok = False
                        if rollback_ok:
                            try:
                                wal_path.unlink()
                            except OSError:
                                pass
                        return {"ok": False, "error": f"撤销失败(归档失效写入异常): {exc}"}
                try:
                    wal_path.unlink()
                except OSError:
                    pass
                if st_dir.is_dir():
                    trash = self.out_dir / "_undone"
                    trash.mkdir(exist_ok=True)
                    try:
                        st_dir.rename(trash / f"{st_id}_{time.time_ns()}")
                    except Exception:
                        pass
            else:
                # Normal station: move durable station directory FIRST (single durable commit point);
                # startup _load_existing_records() reconciles _undone/<id>_* if interrupted mid-index write.
                moved_dst: pathlib.Path | None = None
                if st_dir.is_dir():
                    trash = self.out_dir / "_undone"
                    trash.mkdir(exist_ok=True)
                    dst = trash / f"{st_id}_{time.time_ns()}"
                    try:
                        st_dir.rename(dst)
                        moved_dst = dst
                    except Exception as exc:
                        return {"ok": False, "error": f"撤销失败(目录移动异常): {exc}"}
                try:
                    self._write_records_and_csv_snapshot(candidate, rollback_records=prev_records)
                except Exception as exc:
                    if moved_dst is not None and moved_dst.is_dir():
                        try:
                            moved_dst.rename(st_dir)
                        except Exception:
                            pass
                    return {"ok": False, "error": f"撤销失败(索引写入异常): {exc}"}
            with self.lock:
                self.records = candidate
                ov_cache = getattr(self, "_overlay_cache", None)
                if ov_cache is not None:
                    ov_cache.pop(st_id, None)
            return {"ok": True, "removed": st_id, "removed_capture_uuid": actual_uuid}
        finally:
            self.cap_lock.release()

    def run_turb_bench(self, n_frames: int = 40, min_interval_s: float = 0.45) -> dict[str, Any]:
        """Non-destructive live turbulence Allan-deviation benchmark (does not alter records.json)."""
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中"}
        try:
            with self.lock:
                g_err = self._check_anchor_guard_locked(None)
                if g_err is not None:
                    return {"ok": False, "error": g_err}
                self.busy = True
                lat = self.lat
                white_net = self.white_net_f32
                calib = dict(self.calib) if self.calib is not None else None
            if lat is None or white_net is None:
                return {"ok": False, "error": "missing lattice or white"}
            n_req = max(6, min(80, int(n_frames)))
            lf_to = max(15.0, n_req * max(0.35, float(min_interval_s)) + 12.0)
            lid_res = {"ok": False, "frames": []}
            lidar_active = False
            if self.lidar is not None:
                try:
                    lidar_active = bool((self.lidar.status() or {}).get("scanning"))
                    if lidar_active:
                        lid_res = self.lidar.collect_frames(n_frames=3, timeout=10.0)
                except Exception:
                    lidar_active = False
                    lid_res = {"ok": False, "frames": []}
            burst = self.cam.grab_raw_burst(n_frames=n_req, timeout=lf_to, min_interval_s=float(min_interval_s))
            if not burst["ok"]:
                return {"ok": False, "error": burst["error"]}
            dark_f32, _ = self._get_dark_cached(int(burst["exp_ms"]))
            lf_res, _ = core.measure_b1_lf_temporal(
                burst["frames"], burst.get("t_frames_unix"), lat, dark_f32, white_net, per_frame_ecc=True
            )
            z_ref = None
            lres_out: dict[str, Any] | None = None
            if lidar_active and lid_res.get("ok") and lid_res.get("frames"):
                try:
                    chunks, fidxs = [], []
                    for fi, buf in enumerate(lid_res["frames"]):
                        arr_p = np.frombuffer(buf, dtype=llv.NEUV_DTYPE)
                        sub_p = arr_p[arr_p["z"] > 0]
                        chunks.append(sub_p)
                        fidxs.append(np.full(len(sub_p), fi, dtype=np.int16))
                    if chunks:
                        all_p = np.concatenate(chunks)
                        pts_tb: dict[str, Any] = {
                            "x_mm": all_p["x"].astype(np.int32),
                            "y_mm": all_p["y"].astype(np.int32),
                            "z_mm": all_p["z"].astype(np.int32),
                            "apd_id": all_p["apd_id"].astype(np.uint8),
                            "frame_idx": np.concatenate(fidxs),
                        }
                        if lid_res.get("t_frames_unix"):
                            pts_tb["frame_timestamps"] = np.array(lid_res["t_frames_unix"], dtype=np.float64)
                        lres = core.extract_b1_lidar_apd2(pts_tb)
                        ok_l, why_l = _evaluate_lidar_cleanliness(
                            lres,
                            expected_frames=len(lid_res["frames"]),
                            strict_smart=False,
                        )
                        lres["ref_valid"] = ok_l
                        lres["ref_invalid_reason"] = why_l
                        lres_out = lres
                        if ok_l:
                            z_ref = lres["z_apd2_m"]
                except Exception:
                    z_ref = None
            z_lf = None
            z_trace = []
            if calib is not None and lf_res.get("ok"):
                cx = float(lf_res["circle"]["cx"])
                z_lf, _ = core.predict_depth_m(calib, lf_res["disparities"], cx)
                ecc_model = (calib.get("all_estimators_lodo") or {}).get("D_2d_ecc")
                if ecc_model is None and calib.get("estimator") == "D_2d_ecc":
                    ecc_model = calib
                if isinstance(ecc_model, dict):
                    temp = lf_res.get("temporal") or {}
                    keep_raw = temp.get("keep_indices")
                    keep_set = set(int(i) for i in keep_raw) if isinstance(keep_raw, list) else None
                    for fi, dv in enumerate(temp.get("D_ecc_trace", [])):
                        if dv is None or (keep_set is not None and fi not in keep_set):
                            z_trace.append(None)
                        else:
                            zv, _ = core._predict_single_model(ecc_model, dv, cx)
                            z_trace.append(round(zv, 3) if zv is not None else None)
            return {
                "ok": True,
                "z_ref_m": z_ref,
                "z_lf_m": round(z_lf, 3) if z_lf is not None else None,
                "lidar": lres_out,
                "circle": lf_res.get("circle"),
                "temporal": lf_res.get("temporal"),
                "z_trace_m": z_trace,
            }
        finally:
            with self.lock:
                self.busy = False
            self.cap_lock.release()

    def status(self) -> dict[str, Any]:
        if self.cam is not None:
            cam_st = self.cam.status()
            stream_info = self.cam.capture_stream_info()
            prog_cur, prog_tot = int(stream_info["cur"]), int(stream_info["tot"])
            prog_skipped = int(stream_info["skipped"])
            prog_state = str(stream_info["state"])
        else:
            cam_st = {
                "connected": False,
                "fresh": False,
                "exp_ms": 30,
                "exp_pending": False,
                "fps": 0.0,
                "sensor_temp_c": None,
                "error": "",
            }
            prog_cur, prog_tot, prog_skipped, prog_state = 0, 0, 0, ""
        lid_err = ""
        if self.lidar is not None:
            try:
                lid_st = self.lidar.status() or {}
            except Exception as exc:
                lid_st = {"connected": False, "scanning": False}
                lid_err = f"lidar_status_err: {exc}"
        else:
            lid_st = {"connected": False, "scanning": False}
        with self.lock:
            recs = list(self.records)
            pending_recs = list(self._pending_records.values())
            busy = self.busy
            err = self.last_error
            has_calib = self.calib is not None
            has_white = self.white_net_f32 is not None
            calib_est = str(self.calib.get("estimator", "")) if self.calib else ""
            if self.calib:
                try:
                    calib_model = core.normalize_model_type(self.calib)
                except ValueError:
                    calib_model = str(self.calib.get("model_type", ""))
            else:
                calib_model = ""
            raw_zr = self.calib.get("z_range_m") if self.calib else None
            calib_z_range: list[float] | None = None
            if isinstance(raw_zr, (list, tuple)) and len(raw_zr) == 2:
                try:
                    z0_r, z1_r = float(raw_zr[0]), float(raw_zr[1])
                    if math.isfinite(z0_r) and math.isfinite(z1_r) and z0_r > 0.0 and z1_r > 0.0:
                        calib_z_range = [round(z0_r, 1), round(z1_r, 1)]
                except (TypeError, ValueError):
                    calib_z_range = None
            calib_sha = str(self.calib_sha256 or "")
            calib_path_str = str(self.calib_path) if self.calib_path is not None else ""
            calib_blend = list(self.calib.get("blend_components") or []) if self.calib else []
            calib_exp_ms = self.calib.get("exp_ms") if self.calib else None
            white_src_str = str(self.white_src or "") if has_white else ""
            centers_path_str = str(self.centers_path) if self.centers_path is not None else ""
            dark_src_str = str(self.dark_src or "")
            white_sha_str = self._cached_array_sha(self.white_net_f32, "_white_sha_pair") if has_white else ""
            centers_sha_str = self._cached_array_sha(self.lat.centers_native if self.lat is not None else None, "_centers_sha_pair")
            dark_sha_str = self._cached_array_sha(self.dark_f32, "_dark_sha_pair")
            rs_snap = dict(getattr(self, "_reload_state", {}))
            sess = getattr(self, "_anchor_session", None)
            if sess is not None and time.monotonic() > float(sess.get("expires_at", 0.0)):
                self._anchor_session = None
                sess = None
            anchor_active = sess is not None
            anchor_phase = str(sess.get("phase", "")) if sess is not None else ""
            anchor_cid = str(sess.get("client_session_id", "")) if sess is not None else ""
            ended_cids_snap = list(getattr(self, "_ended_anchor_cids", ()))
            anchor_job_snap = copy.deepcopy(getattr(self, "_anchor_job_state", {"state": "idle"}))
            calib_za = (
                copy.deepcopy(self.calib.get("zero_anchor"))
                if (self.calib and isinstance(self.calib.get("zero_anchor"), dict))
                else None
            )
            base_cal_p = getattr(self, "_base_calib_path", None)
            base_cal_sha = str(getattr(self, "_base_calib_sha256", "") or "")
            base_lineage_err = str(getattr(self, "_base_calib_lineage_error", "") or "")
            base_cal_str = str(base_cal_p) if base_cal_p is not None else ""
            can_anchor = bool(
                base_cal_p is not None
                and base_cal_sha
                and not base_lineage_err
                and pathlib.Path(base_cal_p).is_file()
                and not self.capture_only
            )
            calib_w_mode = str(self.calib.get("white_mode") or "") if self.calib else ""
            calib_w_sha = str(self.calib.get("white_sha256") or "") if self.calib else ""
            calib_c_sha = str(self.calib.get("centers_sha256") or "") if self.calib else ""
            calib_d_mode = str(self.calib.get("dark_mode") or "") if self.calib else ""
            calib_d_sha = str(self.calib.get("dark_sha256") or "") if self.calib else ""
            calib_d_path = str(self.calib.get("dark_path") or "") if self.calib else ""

        anchor_drift_warn = ""
        if calib_za is not None:
            if calib_w_mode == "uniform_fallback" and has_white:
                anchor_drift_warn = "白场已变更（启用了实拍白场），建议重新锚定"
            elif calib_w_sha and calib_w_sha != "uniform_fallback" and (not has_white or white_sha_str != calib_w_sha):
                anchor_drift_warn = "白场已变更，建议重新锚定"
            elif calib_c_sha and (not centers_sha_str or centers_sha_str != calib_c_sha):
                anchor_drift_warn = "格点已变更，建议重新锚定"
            elif calib_d_mode == "scalar_94.5_fallback" and dark_src_str != "scalar_94.5_fallback":
                anchor_drift_warn = "暗场已变更（启用了实拍暗场），建议重新锚定"
            elif calib_d_sha and (not dark_sha_str or dark_sha_str != calib_d_sha):
                anchor_drift_warn = "暗场已变更，建议重新锚定"
            elif calib_d_path and not calib_d_sha and dark_src_str == "scalar_94.5_fallback":
                anchor_drift_warn = "暗场已退化为常数回退，建议重新锚定"
            elif calib_exp_ms is not None and cam_st.get("exp_ms") is not None and not cam_st.get("exp_pending"):
                if not math.isfinite(float(cam_st["exp_ms"])) or int(round(float(cam_st["exp_ms"]))) != int(round(float(calib_exp_ms))):
                    anchor_drift_warn = f"曝光已改为 {int(round(float(cam_st['exp_ms'])))} ms，与锚定({int(round(float(calib_exp_ms)))} ms)不一致"

        errs = [
            float(r["error_m"])
            for r in recs
            if r.get("error_m") is not None
            and math.isfinite(float(r["error_m"]))
            and r.get("lf_ok") is not False
            and (
                str(r.get("ref_source") or "") == "manual"
                or (
                    r.get("lidar_ref_valid") is not False
                    and (r.get("lidar") or {}).get("ref_valid") is not False
                    and not bool((r.get("lidar") or {}).get("ambiguous"))
                )
            )
            and not bool((r.get("lidar") or {}).get("occluded"))
            and not r.get("occluded")
            and int(r.get("roi_sat_px") or 0) == 0
            and not bool((r.get("temporal") or {}).get("degraded_gate"))
        ]
        if errs:
            ea = np.asarray(errs, dtype=np.float64)
            summary = {
                "n": int(len(errs)),
                "mae_m": round(float(np.mean(np.abs(ea))), 3),
                "max_abs_m": round(float(np.max(np.abs(ea))), 3),
                "rmse_m": round(float(np.sqrt(np.mean(ea ** 2))), 3),
                "mean_bias_m": round(float(np.mean(ea)), 3),
            }
        else:
            summary = {"n": 0, "mae_m": None, "max_abs_m": None, "rmse_m": None, "mean_bias_m": None}

        return {
            "busy": busy,
            "cap_cur": prog_cur,
            "cap_tot": prog_tot,
            "cap_skipped": prog_skipped,
            "cap_state": prog_state,
            "pending_writes": self._disk_writer.pending_count,
            "pending_records": pending_recs,
            "error": err or self._disk_writer.last_error or cam_st.get("error", ""),
            "cam": cam_st,
            "lidar": {
                "connected": bool(lid_st.get("connected")),
                "scanning": bool(lid_st.get("scanning")),
                "error": lid_err,
            },
            "has_calib": has_calib,
            "has_white": has_white,
            "calib_estimator": calib_est,
            "calib_model_type": calib_model,
            "calib_z_range_m": calib_z_range,
            "calib_sha256": calib_sha,
            "calib_path": calib_path_str,
            "calib_blend_components": calib_blend,
            "calib_exp_ms": calib_exp_ms,
            "out_dir": str(self.out_dir.resolve()),
            "white_src": white_src_str,
            "white_sha256": white_sha_str,
            "centers_path": centers_path_str,
            "centers_sha256": centers_sha_str,
            "dark_src": dark_src_str,
            "dark_sha256": dark_sha_str,
            "reload_state": rs_snap,
            "anchor_session_active": anchor_active,
            "anchor_session_phase": anchor_phase,
            "anchor_client_session_id": anchor_cid,
            "ended_anchor_cids": ended_cids_snap,
            "anchor_job": anchor_job_snap,
            "calib_zero_anchor": calib_za,
            "calib_anchor_drift_warn": anchor_drift_warn,
            "base_calib_path": base_cal_str,
            "base_calib_sha256": base_cal_sha,
            "base_calib_lineage_error": base_lineage_err,
            "can_anchor": can_anchor,
            "default_mode": self.default_mode,
            "eval_mode": self.eval_mode,
            "capture_only": bool(self.capture_only),
            "summary": summary,
            "records": recs,
        }

    def shutdown(self, *, job_join_timeout_s: float = 10.0) -> tuple[bool, str]:
        sd_lock = getattr(self, "_shutdown_lock", None)
        if sd_lock is None:
            self._shutting_down = True
            cancel_ev = getattr(self, "_anchor_cancel_event", None)
            if cancel_ev is not None:
                cancel_ev.set()
            if getattr(self, "_owns_cam", True) and getattr(self, "cam", None) is not None:
                self.cam.shutdown()
            if getattr(self, "_owns_lidar", True) and getattr(self, "lidar", None) is not None:
                self.lidar.shutdown()
            dw = getattr(self, "_disk_writer", None)
            return dw.shutdown() if dw is not None else (True, "")
        with sd_lock:
            if self._shutdown_result is not None:
                return self._shutdown_result
            job_lock = getattr(self, "_anchor_job_lock", None)
            if job_lock is not None:
                with job_lock:
                    self._shutting_down = True
                    cancel_ev = getattr(self, "_anchor_cancel_event", None)
                    if cancel_ev is not None:
                        cancel_ev.set()
                    job_th = getattr(self, "_anchor_job_thread", None)
            else:
                self._shutting_down = True
                cancel_ev = getattr(self, "_anchor_cancel_event", None)
                if cancel_ev is not None:
                    cancel_ev.set()
                job_th = getattr(self, "_anchor_job_thread", None)
            with self.lock:
                self._shutting_down = True
            if job_th is not None and job_th.is_alive():
                if self.cam is not None:
                    self.cam.cancel_active_capture(reason="viewer_shutdown")
                job_th.join(timeout=max(0.1, float(job_join_timeout_s)))
                if job_th.is_alive():
                    return (False, "anchor_job_still_running_at_shutdown")
            if getattr(self, "_owns_cam", True) and self.cam is not None:
                self.cam.shutdown()
            if getattr(self, "_owns_lidar", True) and self.lidar is not None:
                self.lidar.shutdown()
            res = self._disk_writer.shutdown()
            self._shutdown_result = res
            return res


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
body{margin:0;padding:12px 20px}
main{max-width:1480px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
.head-l{display:flex;align-items:center;gap:14px}
h1{margin:0;font-size:24px;font-weight:700;letter-spacing:.3px}
.pill{padding:5px 14px;border-radius:999px;font-size:15px;font-weight:700;background:#e5e7eb;color:#374151}
.pill.ok{background:#dcfce7;color:#15803d}
.pill.busy{background:#dbeafe;color:#1d4ed8}
.pill.bad{background:#fee2e2;color:#b91c1c}
.pill.warn{background:#fef3c7;color:#b45309}
.clock{font-family:Consolas,"Cascadia Mono",monospace;font-size:19px;font-weight:700;color:#1f2937;background:#fff;border:1px solid #d7e0ea;border-radius:10px;padding:5px 12px;letter-spacing:.6px}
.summary{display:flex;align-items:center;justify-content:space-between;gap:18px;background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 20px;margin-top:10px;font-size:19px;font-weight:700;color:#374151}
.sum-items{display:flex;align-items:center;gap:24px;flex-wrap:wrap}
.sum-item span{margin-left:6px;font-size:22px}
.head-r{display:flex;align-items:center;gap:10px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:hidden}
.frame{position:relative;aspect-ratio:4/3;max-height:360px;background:#eef2f7;display:flex;align-items:center;justify-content:center}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.frame img:not([src]){display:none}
.bar{display:flex;align-items:center;gap:12px;margin:10px 0}
button,.btn{font:inherit;font-size:17px;font-weight:600;border-radius:10px;border:1px solid #cbd5e1;background:#fff;color:#1f2937;padding:10px 20px;cursor:pointer;text-decoration:none}
button:hover,.btn:hover{background:#eff6ff}
button:disabled{opacity:.42;cursor:not-allowed}
.primary{background:#2563eb;border-color:#2563eb;color:#fff;font-size:20px;padding:11px 36px}
.primary:hover{background:#1d4ed8}
.accent{color:#0f766e;border-color:#5eead4;background:#f0fdfa}
.accent:hover{background:#ccfbf1}
.danger{color:#b91c1c;border-color:#fecaca}
.anchor-bar{display:flex;align-items:center;justify-content:space-between;gap:14px;border-radius:12px;padding:9px 18px;margin:0 0 10px 0;font-size:16px;font-weight:600;border:1px solid #cbd5e1;background:#fff;color:#1f2937}
.anchor-bar.run{background:#eff6ff;border-color:#93c5fd;color:#1e40af}
.anchor-bar.ok{background:#f0fdf4;border-color:#86efac;color:#166534}
.anchor-bar.bad{background:#fef2f2;border-color:#fca5a5;color:#991b1b}
.anchor-bar.warn{background:#fffbeb;border-color:#fcd34d;color:#92400e}
.anchor-l{display:flex;align-items:center;gap:10px;white-space:nowrap}
.anchor-r{display:flex;align-items:center;gap:10px;font-family:Consolas,"Cascadia Mono",monospace;font-size:15px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dots{display:inline-flex;gap:6px;align-items:center}
.dot{width:11px;height:11px;border-radius:50%;background:#bfdbfe;border:1px solid #60a5fa}
.dot.done{background:#2563eb;border-color:#1d4ed8}
.dot.cur{background:#60a5fa;border-color:#1d4ed8;box-shadow:0 0 0 2px #dbeafe}
select,input{font:inherit;font-size:17px;border:1px solid #cbd5e1;border-radius:10px;padding:9px 12px;background:#fff;color:#111827;outline:none}
input{width:165px}
input:focus,select:focus{border-color:#2563eb}
.metrics{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
.metric{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:12px 20px}
.mlabel{font-size:16px;font-weight:600;color:#4b5563;margin-bottom:4px}
.mval{font-size:46px;font-weight:700;line-height:1.08;letter-spacing:-.5px}
.munit{font-size:20px;font-weight:600;color:#6b7280;margin-left:6px}
.good{color:#15803d}.bad{color:#dc2626}
.bottom{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;margin-top:10px}
.plotbox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 14px;height:220px}
.plotbox svg{width:100%;height:100%}
.tablebox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:auto;max-height:220px}
table{width:100%;border-collapse:collapse;font-size:16px}
th{position:sticky;top:0;background:#eef2f7;color:#374151;font-weight:700;text-align:left;padding:8px 12px;border-bottom:1px solid #d7e0ea}
td{padding:8px 12px;border-bottom:1px solid #eef2f7}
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
    <span id="metaPill" class="pill hidden"></span>
    <span id="clock" class="clock">--:--:--</span>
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
    <option value="smart_steady" selected>智能稳态 (≥15s)</option>
    <option value="steady5">5s 稳态</option>
    <option value="steady10">10s 稳态</option>
    <option value="steady15">15s 稳态</option>
    <option value="fast">0.5s 快拍</option>
  </select>
  <input id="manualRef" type="number" step="0.01" min="1" max="500" placeholder="自动雷达">
  <button id="btnAnchor" class="accent" disabled>零点锚定</button>
  <button id="btnUndo">撤销</button>
</section>

<section id="anchorBar" class="anchor-bar hidden">
  <div class="anchor-l">
    <span id="anchorTitle">零点未锚定</span>
  </div>
  <div class="anchor-r">
    <span id="anchorDots" class="dots hidden"></span>
    <span id="anchorDetail"></span>
  </div>
</section>

<section class="metrics">
  <div class="metric"><div class="mlabel">光场</div><span id="vLf" class="mval">—</span><span class="munit">m</span></div>
  <div class="metric"><div class="mlabel">真值</div><span id="vRef" class="mval">—</span><span class="munit">m</span></div>
  <div class="metric"><div class="mlabel">误差</div><span id="vErr" class="mval">—</span><span class="munit">m</span></div>
</section>

<section id="summaryBar" class="summary hidden">
  <div id="sumTitle">累计有效测距 0 次</div>
  <div class="sum-items">
    <div class="sum-item">平均误差<span id="sumMae">—</span></div>
    <div class="sum-item">最大误差<span id="sumMax">—</span></div>
    <div class="sum-item">RMSE<span id="sumRmse">—</span></div>
  </div>
</section>

<section class="bottom">
  <div class="plotbox"><svg id="plot" viewBox="0 0 600 220"></svg></div>
  <div class="tablebox">
    <table>
      <thead><tr><th>#</th><th>时间</th><th>光场</th><th>真值</th><th>误差</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
let st=null, selId=null, lastShown='', ended=false, busyCli=false, pollLock=false, pollPromise=null, modeInit=false, ancCliErr='', ancErrJobSig='', ancErrCalibSha='', ancReqBusy=false, ancNeedSync=false, lastAnchoredSha='';
const jobSigOf=aj=>`${(aj&&aj.state)||''}|${(aj&&aj.started_at)||''}|${(aj&&aj.finished_at)||''}`;
const fmt=v=>Number.isFinite(v)?v.toFixed(2):'—';
const sfmt=v=>Number.isFinite(v)?((v>=0?'+':'')+v.toFixed(2)):'—';
const EST_LABEL={D_fft_bp_45v:'FFT-BP',blend_fftbp_jf49:'BP+JF49',D_jf49:'JF49',D_esf_fixed:'ESF',D_2d_ecc:'ECC',blend_esf_jf49:'JF49+ESF',D_esf_cent:'ESF-旧',D_lsf_peak:'LSF',D_disk_cent:'Disk'};
const MODEL_LABEL={pwlin_invz:'三段线性',linear_invz:'线性',quad_invz:'二次'};
function tickClock(){
  const d=new Date();
  const p=n=>String(n).padStart(2,'0');
  $('clock').textContent=`${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
tickClock();
setInterval(tickClock, 500);

async function post(url, body, timeoutMs){
  const ms=Number.isFinite(timeoutMs)?timeoutMs:(url.includes('/capture')?120000:25000);
  const ctrl=typeof AbortController==='function'?new AbortController():null;
  const tid=ctrl?setTimeout(()=>ctrl.abort(), ms):null;
  try{
    const opts={method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})};
    if(ctrl) opts.signal=ctrl.signal;
    const r=await fetch(url, opts);
    return await r.json();
  }finally{if(tid!==null) clearTimeout(tid);}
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
  const precs=st.pending_records||[];
  const viewRecs=recs.concat(precs);
  const aj=st.anchor_job||{state:'idle'};
  const uiAncRun=aj.state==='running';
  const extAncRun=!!st.anchor_session_active && !uiAncRun;
  const ancLocked=uiAncRun||extAncRun||ancReqBusy||ancNeedSync;
  const za=st.calib_zero_anchor||null;
  if(!selId && viewRecs.length) selId=viewRecs[viewRecs.length-1].id;
  const cur=viewRecs.find(r=>r.id===selId) || (viewRecs.length?viewRecs[viewRecs.length-1]:null);

  // Pill state (single word / compact counter)
  const pill=$('pill');
  let ptxt='就绪', pcls='pill ok';
  if(ended){ptxt='已退出';pcls='pill';}
  else if(uiAncRun){ptxt=(aj.shot_tot?`锚定 ${aj.shot_cur||1}/${aj.shot_tot}`:'锚定中');pcls='pill busy';}
  else if(extAncRun){ptxt='外部锚定中';pcls='pill busy';}
  else if(ancNeedSync){ptxt='同步中';pcls='pill warn';}
  else if(busy){ptxt=(st.cap_tot>3?`采集中 ${st.cap_cur}/${st.cap_tot}`:'采集中');pcls='pill busy';}
  else if(st.error){ptxt='异常';pcls='pill bad';}
  else if(st.pending_writes>0){ptxt='写盘中';pcls='pill busy';}
  else if(!st.cam.fresh){ptxt='连接中';pcls='pill warn';}
  else if(cur && cur.status_tag==='过曝'){ptxt='过曝';pcls='pill bad';}
  else if(cur && cur.status_tag==='遮挡'){ptxt='遮挡';pcls='pill bad';}
  else if(cur && cur.status_tag==='降级'){ptxt='降级';pcls='pill warn';}
  else if(cur && cur.status_tag==='未检出'){ptxt='未检出';pcls='pill warn';}
  pill.textContent=ptxt; pill.className=pcls;

  const mp=$('metaPill');
  const mParts=[];
  if(st.calib_estimator) mParts.push(EST_LABEL[st.calib_estimator]||st.calib_estimator);
  if(st.calib_model_type || (Array.isArray(st.calib_z_range_m) && st.calib_z_range_m.length===2)){
    const ml=MODEL_LABEL[st.calib_model_type]||st.calib_model_type||'';
    const zr=(Array.isArray(st.calib_z_range_m)&&st.calib_z_range_m.length===2&&Number.isFinite(st.calib_z_range_m[0])&&Number.isFinite(st.calib_z_range_m[1]))
      ? `${Math.round(st.calib_z_range_m[0])}–${Math.round(st.calib_z_range_m[1])}m` : '';
    const mStr=[ml,zr].filter(Boolean).join(' ');
    if(mStr) mParts.push(mStr);
  }
  if(za && Number.isFinite(za.z_anchor_mean_m)) mParts.push(st.calib_anchor_drift_warn?'锚定待复核':`已锚定 ${za.z_anchor_mean_m.toFixed(1)}m`);
  if(st.cam && Number.isFinite(st.cam.sensor_temp_c)) mParts.push(`${st.cam.sensor_temp_c.toFixed(1)} °C`);
  if(mParts.length){mp.textContent=mParts.join(' · '); mp.classList.remove('hidden');}
  else{mp.classList.add('hidden');}

  if(!modeInit && st.default_mode){
    if([...$('modeSel').options].some(o=>o.value===st.default_mode)) $('modeSel').value=st.default_mode;
    modeInit=true;
  }

  $('btnShot').disabled=ended||busy||ancLocked||!st.cam.fresh;
  $('modeSel').disabled=ended||busy||ancLocked;
  $('manualRef').disabled=ended||busy||ancLocked;
  $('btnWhite').disabled=ended||busy||ancLocked||!st.cam.fresh||!!st.has_white;
  $('btnWhite').textContent=st.has_white?'白场 ✓':'拍白场';
  $('btnWhite').title=st.has_white?'已加载配对白场（锁定防误触）':'镜头前放置白板后拍摄白场';
  $('btnWhite').style.borderColor=st.has_white?'#16a34a':'#cbd5e1';
  $('btnWhite').style.color=st.has_white?'#15803d':'#1f2937';
  $('btnUndo').disabled=ended||busy||ancLocked||recs.length===0;
  $('expSel').disabled=ended||busy||ancLocked||!st.cam.fresh;
  $('btnQuit').disabled=ended||busy||ancLocked;

  const btnA=$('btnAnchor');
  if(uiAncRun){
    btnA.textContent='取消锚定';
    btnA.className='danger';
    btnA.disabled=ended||ancReqBusy||ancNeedSync||aj.phase==='reloading';
    btnA.title=aj.phase==='reloading'?'已进入热载提交阶段，等待完成':'中止当前零点锚定，不影响正式记录与原标定';
  }else if(extAncRun){
    btnA.textContent='外部锚定中';
    btnA.className='accent';
    btnA.disabled=true;
    btnA.title='外部锚定脚本运行中';
  }else{
    btnA.textContent=za?'重新锚定':'零点锚定';
    btnA.className='accent';
    const noBase=!st.can_anchor;
    const hasRecs=recs.length>0;
    const noWhite=!st.has_white;
    btnA.disabled=ended||busy||ancReqBusy||ancNeedSync||!st.cam.fresh||noBase||hasRecs||noWhite;
    if(hasRecs) btnA.title='已有正式记录，请新建目录后再锚定';
    else if(noBase) btnA.title=st.base_calib_lineage_error||'未加载底座标定 JSON';
    else if(noWhite) btnA.title='请先拍白场';
    else if($('modeSel').value==='smart_steady') btnA.title='自适应微块锚定（每块 18 帧 ≈ 7.7 s，SE ≤ 0.65 mpx 自动收敛，上限 240 s）';
    else btnA.title='连拍 5 组（间隔 15 s）做现场零点锚定并自动热载，不污染正式记录';
  }

  const curJobSig=jobSigOf(aj);
  const curCalSha=st.calib_sha256||'';
  if(za && curCalSha && curCalSha!==lastAnchoredSha){
    if(lastAnchoredSha!=='' || aj.state==='ok'){
      if(document.activeElement!==$('manualRef')) $('manualRef').value='';
    }
    lastAnchoredSha=curCalSha;
  }

  const abar=$('anchorBar'), atitle=$('anchorTitle'), adet=$('anchorDetail'), adots=$('anchorDots');
  adots.innerHTML='';
  adots.classList.add('hidden');
  abar.title='';
  if(uiAncRun||extAncRun||(ancCliErr && (curJobSig!==ancErrJobSig || curCalSha!==ancErrCalibSha))){
    ancCliErr='';
  }
  if(uiAncRun){
    abar.className='anchor-bar run';
    const tot=Number(aj.shot_tot)||(aj.adaptive?4:5);
    const curS=Number(aj.adaptive?(aj.n_valid||aj.shot_cur):aj.shot_cur)||0;
    const tse=Number.isFinite(aj.target_se_mpx)?aj.target_se_mpx.toFixed(2):'0.65';
    let phaseTxt=aj.message||'零点锚定进行中';
    if(aj.phase==='capturing' && st.cap_tot>1){
      const blkLbl=(aj.adaptive && curS>=tot)?`已攒 ${curS} 组（目标 SE ≤ ${tse}）`:`第 ${curS}/${tot} 组`;
      phaseTxt=`零点锚定中 · ${blkLbl}（${st.cap_cur}/${st.cap_tot} 帧）`;
    }else if(aj.phase==='waiting') phaseTxt=`零点锚定中 · ${aj.message||''}`;
    else if(aj.phase==='solving') phaseTxt='零点锚定中 · 验稳与拟合零点';
    else if(aj.phase==='reloading') phaseTxt='零点锚定中 · 写入并热载冻结标定';
    atitle.textContent=phaseTxt;
    adots.classList.remove('hidden');
    const nDots=Math.min(12, Math.max(tot, curS));
    for(let k=1;k<=nDots;k++){
      const sp=document.createElement('span');
      const done=(aj.phase==='waiting'||aj.phase==='solving'||aj.phase==='reloading')?(k<=curS):(k<curS);
      sp.className='dot'+(done?' done':(k===curS && aj.phase==='capturing'?' cur':''));
      adots.appendChild(sp);
    }
    const seVals=Object.values(aj.se_mpx||{}).filter(v=>Number.isFinite(v));
    const cntLbl=(aj.adaptive && curS>=tot)?`已攒 ${curS} 组`:`${curS}/${tot} 组`;
    const seStr=seVals.length?`SE ${Math.max(...seVals).toFixed(2)}/${tse} mpx`:cntLbl;
    const sk=Number(aj.skipped_blocks)||0;
    adet.textContent=sk>0?`${seStr} · 跳过 ${sk}`:seStr;
  }else if(extAncRun){
    abar.className='anchor-bar run';
    atitle.textContent='外部零点锚定进行中（正式采集已锁定）';
    adet.textContent=st.anchor_session_phase||'capturing';
  }else if(ancCliErr){
    abar.className='anchor-bar bad';
    atitle.textContent='无法启动零点锚定';
    adet.textContent=ancCliErr;
    abar.title=ancCliErr;
  }else if(aj.state==='failed'){
    abar.className='anchor-bar bad';
    if(aj.reload_committed){
      if(curCalSha && aj.out_calib_sha256 && curCalSha===aj.out_calib_sha256){
        atitle.textContent='新标定已生效，但交接复核异常（请核对白场/暗场/曝光）';
      }else{
        atitle.textContent='锚定交接复核失败（在线标定已变更，请核对后再采集）';
      }
    }else{
      atitle.textContent='本次锚定未通过（仍保持原标定）';
    }
    adet.textContent=aj.message||aj.error||'门槛未通过';
    abar.title=aj.error||'';
  }else if(aj.state==='cancelled'){
    abar.className='anchor-bar warn';
    atitle.textContent='零点锚定已取消（仍保持原标定，正式记录未受影响）';
    adet.textContent='';
  }else if(za && Number.isFinite(za.z_anchor_mean_m)){
    const pe=za.per_estimator||{};
    const dParts=[], stds=[];
    for(const [k,v] of Object.entries(pe)){
      if(v && Number.isFinite(v.delta_d_mpx)){
        const shortK=k==='D_fft_bp_45v'?'BP':(k==='D_jf49'?'JF49':k);
        dParts.push(`${shortK}${v.delta_d_mpx>=0?'+':''}${v.delta_d_mpx.toFixed(1)}`);
      }
      if(v && Number.isFinite(v.std_mpx)) stds.push(v.std_mpx);
    }
    const maxStd=stds.length?Math.max(...stds):null;
    const sha8=(st.calib_sha256||'').slice(0,8);
    if(st.calib_anchor_drift_warn){
      abar.className='anchor-bar warn';
      atitle.textContent=`零点已锚定 ${za.z_anchor_mean_m.toFixed(2)} m · ${st.calib_anchor_drift_warn}`;
    }else{
      abar.className='anchor-bar ok';
      atitle.textContent=`零点已锚定 · ${za.z_anchor_mean_m.toFixed(2)} m`;
    }
    const info=[];
    if(dParts.length) info.push(`Δ ${dParts.join('/')} mpx`);
    if(maxStd!==null) info.push(`std ${maxStd.toFixed(2)} mpx`);
    if(Number.isFinite(za.n_shots_kept)&&Number.isFinite(za.n_shots_total)) info.push(`有效 ${za.n_shots_kept}/${za.n_shots_total}`);
    if(sha8) info.push(`SHA ${sha8}`);
    adet.textContent=info.join(' · ');
  }else{
    abar.className='anchor-bar hidden';
  }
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

  const sm=st.summary||{};
  const sbar=$('summaryBar');
  if(sm.n>0 && Number.isFinite(sm.mae_m)){
    sbar.classList.remove('hidden');
    $('sumTitle').textContent=`本批统计（${sm.n} 次有效）`;
    const maeEl=$('sumMae');
    maeEl.textContent=`${sm.mae_m.toFixed(2)} m`;
    maeEl.className=sm.mae_m<=1.0?'good':'bad';
    const maxEl=$('sumMax');
    maxEl.textContent=`${sm.max_abs_m.toFixed(2)} m`;
    maxEl.className=sm.max_abs_m<=1.0?'good':'bad';
    $('sumRmse').textContent=`${sm.rmse_m.toFixed(2)} m`;
  }else{
    sbar.classList.add('hidden');
  }

  const tb=$('tbody');
  tb.innerHTML='';
  for(let i=recs.length-1;i>=0;i--){
    const r=recs[i];
    const tr=document.createElement('tr');
    if(r.id===selId) tr.className='sel';
    const ec=Number.isFinite(r.error_m)?(Math.abs(r.error_m)<=1.0?'good':'bad'):'';
    tr.innerHTML=`<td>${r.id.replace('pos_','')}</td><td>${r.time_local||'—'}</td><td>${fmt(r.z_lf_m)}</td><td>${fmt(r.z_ref_m)}</td><td class="${ec}">${sfmt(r.error_m)}</td>`;
    tr.onclick=()=>{selId=r.id;render();};
    tb.appendChild(tr);
  }
  drawPlot(recs);
}

async function poll(force){
  if(ended)return false;
  if(pollLock){
    if(!force)return false;
    if(pollPromise) try{await pollPromise;}catch(_){}
    if(ended)return false;
  }
  pollLock=true;
  let ok=false;
  pollPromise=(async()=>{
    try{
      const r=await fetch('/api/status');
      if(r.ok){
        st=await r.json();
        ok=true;
        if(!ancReqBusy) ancNeedSync=false;
        render();
      }
    }catch(_){}finally{pollLock=false; pollPromise=null;}
  })();
  await pollPromise;
  return ok;
}

$('btnShot').onclick=async()=>{
  if($('btnShot').disabled||ancReqBusy||ancNeedSync)return;
  ancCliErr='';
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
  if(!window.confirm('确认镜头前已放置均匀白板，开始拍摄白场？'))return;
  ancCliErr='';
  busyCli=true; render();
  try{await post('/api/capture_white',{});}
  finally{busyCli=false; await poll();}
};
$('btnAnchor').onclick=async()=>{
  if($('btnAnchor').disabled||ancReqBusy||ancNeedSync)return;
  const aj=(st&&st.anchor_job)||{state:'idle'};
  if(aj.state==='running'){
    ancReqBusy=true; ancNeedSync=true; render();
    try{
      const res=await post('/api/anchor/cancel',{});
      if(res && !res.ok && res.error){
        ancCliErr=res.error;
        ancErrJobSig=jobSigOf(aj);
        ancErrCalibSha=(st&&st.calib_sha256)||'';
      }
    }catch(_){
      ancCliErr='取消请求通信异常，正在同步服务端状态';
      ancErrJobSig=jobSigOf(aj);
      ancErrCalibSha=(st&&st.calib_sha256)||'';
    }finally{
      const synced=await poll(true);
      ancReqBusy=false;
      if(synced) ancNeedSync=false;
      render();
    }
    return;
  }
  const mv=$('manualRef').value.trim();
  const modeVal=$('modeSel').value;
  const payload=(modeVal==='smart_steady')
    ? {adaptive:true, mode:'smart_steady', n_shots:4, max_se_mpx:0.65, max_blocks:16, max_wall_s:240, interval_s:1.0, reuse_recent:true}
    : {mode:modeVal, n_shots:5, interval_s:15};
  if(mv){
    const num=Number(mv);
    if(!Number.isFinite(num)){
      ancCliErr='手输距离格式无效';
      ancErrJobSig=jobSigOf(aj);
      ancErrCalibSha=(st&&st.calib_sha256)||'';
      render();
      return;
    }
    payload.manual_ref_m=num;
    $('manualRef').value='';
  }
  ancCliErr='';
  ancReqBusy=true; ancNeedSync=true; render();
  try{
    const res=await post('/api/anchor/start',payload);
    if(res && !res.ok && res.error){
      ancCliErr=res.error;
      ancErrJobSig=jobSigOf(aj);
      ancErrCalibSha=(st&&st.calib_sha256)||'';
    }
  }catch(_){
    ancCliErr='请求失败，正在同步服务端状态';
    ancErrJobSig=jobSigOf(aj);
    ancErrCalibSha=(st&&st.calib_sha256)||'';
  }finally{
    const synced=await poll(true);
    ancReqBusy=false;
    if(synced) ancNeedSync=false;
    render();
  }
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
  try{
    const res=await post('/api/shutdown',{});
    if(res && res.ok){ended=true; render();}
    else{await poll();}
  }catch(_){await poll();}
};
window.addEventListener('keydown',e=>{
  if(e.code==='Space' && document.activeElement!==$('manualRef') && !$('btnShot').disabled && !ancReqBusy && !ancNeedSync){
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
# Threaded HTTP Server (via lf_common.viewer)
# =============================================================================
def create_http_server(
    app: B1RangingApp,
    host: str = "127.0.0.1",
    port: int = 8768,
) -> ThreadingHTTPServer:
    def _get_csv(h) -> None:
        ok_fl, err_fl = app._disk_writer.wait_idle(timeout=5.0)
        if not ok_fl:
            send_json(h, {"ok": False, "error": err_fl}, code=503)
            return
        p = resolve_topic_asset(app.out_dir / "measurements.csv", app.out_dir / "analysis/b1_campaign/measurements.csv")
        b = p.read_bytes() if p.is_file() else b"id,time_local,z_lf_m,z_ref_m,error_m\n"
        send_bytes(h, 200, "text/csv; charset=utf-8", b)

    def _get_live_jpg(h) -> None:
        _, jpg = app.cam.get_preview("main")
        send_jpg(h, jpg)

    def _get_shot(h) -> None:
        path = urlparse(h.path).path
        if not path.endswith(".jpg"):
            h.send_error(404)
            return
        st_id = path[len("/shot/") : -len(".jpg")]
        if not st_id or "/" in st_id or "\\" in st_id or ".." in st_id:
            h.send_error(400)
            return
        cached = app.get_cached_overlay(st_id)
        if cached is not None:
            send_jpg(h, cached)
            return
        jp = resolve_topic_asset(app.out_dir / st_id / "shot_overlay.jpg",
                                 app.out_dir / "analysis/b1_campaign" / st_id / "shot_overlay.jpg")
        if not jp.is_file():
            h.send_error(404)
            return
        send_jpg(h, jp.read_bytes())

    def _opt_nonempty_str(body: dict[str, Any], key: str) -> str | None:
        val = body.get(key)
        if val is None:
            return None
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return val.strip()

    def _post_capture(h, body: dict[str, Any]) -> None:
        try:
            mref_val, mode = parse_capture_body(body, default_mode=app.default_mode or "steady5")
            cap_uuid = _opt_nonempty_str(body, "capture_uuid")
            anchor_tok = _opt_nonempty_str(body, "anchor_token")
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.capture_and_measure(
            manual_ref_m=mref_val,
            mode=mode,
            capture_uuid=cap_uuid,
            anchor_token=anchor_tok,
        )
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_turb_bench(h, body: dict[str, Any]) -> None:
        try:
            nf = int(body.get("n_frames", 40))
            iv = float(body.get("min_interval_s", 0.45))
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.run_turb_bench(n_frames=nf, min_interval_s=iv)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_capture_white(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            n_f = parse_strict_int(body, "n_frames", 5)
            if not 1 <= n_f <= 20:
                raise ValueError("n_frames must be in [1, 20]")
            allow_ow = parse_strict_bool(body, "allow_overwrite", False)
            anchor_tok = _opt_nonempty_str(body, "anchor_token")
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.capture_white_field(n_frames=n_f, anchor_token=anchor_tok, allow_overwrite=allow_ow)
        send_json(h, res, code=200 if res.get("ok") else int(res.get("http_status", 409)))

    def _post_undo(h, body: dict[str, Any]) -> None:
        try:
            exp_id = body.get("expected_id")
            exp_uuid = body.get("expected_capture_uuid")
            if exp_id is not None and not isinstance(exp_id, str):
                raise ValueError("expected_id must be a string")
            if exp_uuid is not None and not isinstance(exp_uuid, str):
                raise ValueError("expected_capture_uuid must be a string")
            anchor_tok = _opt_nonempty_str(body, "anchor_token")
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.undo_last(expected_id=exp_id, expected_capture_uuid=exp_uuid, anchor_token=anchor_tok)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_exposure(h, body: dict[str, Any]) -> None:
        if not app.cap_lock.acquire(blocking=False):
            send_json(h, {"ok": False, "error": "busy"}, code=409)
            return
        try:
            with app.lock:
                g_err = app._check_anchor_guard_locked(None)
            if g_err is not None:
                send_json(h, {"ok": False, "error": g_err}, code=409)
                return
            try:
                exp_ms = int(body.get("exp_ms", 30))
            except (TypeError, ValueError) as exc:
                send_json(h, {"ok": False, "error": str(exc)}, code=400)
                return
            app.cam.set_exposure_ms(exp_ms)
            send_json(h, {"ok": True})
        finally:
            app.cap_lock.release()

    def _post_reload_calib(h, body: dict[str, Any]) -> None:
        cp = body.get("calib_path")
        if not cp or not pathlib.Path(cp).is_file():
            send_json(h, {"ok": False, "error": "calib file not found"}, code=400)
            return
        try:
            exp_sha = _opt_nonempty_str(body, "expected_sha256")
            anchor_tok = _opt_nonempty_str(body, "anchor_token")
            exp_rc_raw = body.get("expected_records_count")
            exp_rc = int(exp_rc_raw) if exp_rc_raw is not None else None
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.load_calib_file(
            pathlib.Path(cp),
            expected_sha256=exp_sha,
            anchor_token=anchor_tok,
            expected_records_count=exp_rc,
        )
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _strict_bool(body: dict[str, Any], key: str, default: bool = False) -> bool:
        if key not in body or body[key] is None:
            return default
        val = body[key]
        if not isinstance(val, bool):
            raise ValueError(f"{key} must be a JSON boolean")
        return val

    def _strict_int(body: dict[str, Any], key: str, default: int) -> int:
        if key not in body or body[key] is None:
            return default
        val = body[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{key} must be an integer")
        return val

    def _strict_float(body: dict[str, Any], key: str, default: float | None = None) -> float | None:
        if key not in body or body[key] is None:
            return default
        val = body[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{key} must be a finite number")
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"{key} must be finite")
        return f

    def _post_anchor_begin(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            ttl_s = _strict_float(body, "ttl_s", 300.0)
            assert ttl_s is not None
            allow_ne = _strict_bool(body, "allow_nonempty", False)
            cid = _opt_nonempty_str(body, "client_session_id")
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.begin_anchor_session(ttl_s=ttl_s, allow_nonempty=allow_ne, client_session_id=cid)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_anchor_seal(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            tok = _opt_nonempty_str(body, "anchor_token")
            if not tok:
                raise ValueError("anchor_token required")
            to_s = _strict_float(body, "timeout_s", 25.0)
            assert to_s is not None
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.seal_anchor_session(tok, timeout_s=to_s)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_anchor_end(h, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            send_json(h, {"ok": False, "error": "request body must be a JSON object"}, code=400)
            return
        try:
            tok = _opt_nonempty_str(body, "anchor_token")
            cid = _opt_nonempty_str(body, "client_session_id")
            if not tok and not cid:
                raise ValueError("anchor_token or client_session_id required")
            to_s = _strict_float(body, "timeout_s", 25.0)
            assert to_s is not None
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.end_anchor_session(tok, client_session_id=cid, timeout_s=to_s)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_capture_cancel(h, _body: dict[str, Any]) -> None:
        res = app.cancel_active_capture_shot()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_anchor_start(h, body: dict[str, Any]) -> None:
        try:
            params = parse_anchor_start_body(
                body,
                default_mode=app.default_mode or "steady5",
                default_adaptive=False,
                default_n_shots=5,
                default_interval_s=15.0,
                default_max_se_mpx=0.65,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        res = app.start_anchor_job(**params)
        code = 200 if res.get("ok") else int(res.get("http_status", 409))
        send_json(h, res, code=code)

    def _post_anchor_cancel(h, _body: dict[str, Any]) -> None:
        res = app.cancel_anchor_job()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_shutdown(h, _body: dict[str, Any]) -> None:
        if app.is_anchor_job_running():
            send_json(h, {"ok": False, "error": "锚定进行中，请先取消锚定后再退出"}, code=409)
            return
        if not app.cap_lock.acquire(blocking=False):
            send_json(h, {"ok": False, "error": "采集中，禁止退出"}, code=409)
            return
        try:
            if app.is_anchor_job_running():
                send_json(h, {"ok": False, "error": "锚定进行中，请先取消锚定后再退出"}, code=409)
                return
            with app.lock:
                g_err = app._check_anchor_guard_locked(None)
            if g_err is not None:
                send_json(h, {"ok": False, "error": g_err}, code=409)
                return
            ok_fl, err_fl = app.flush_disk_writes(timeout=20.0)
            if not ok_fl:
                send_json(h, {"ok": False, "error": err_fl}, code=500)
                return
            ok_sd, err_sd = app.shutdown()
            if not ok_sd:
                send_json(h, {"ok": False, "error": err_sd}, code=500)
                return
        finally:
            app.cap_lock.release()
        send_json(h, {"ok": True})
        srv = h.server
        if isinstance(srv, ThreadingHTTPServer):
            srv.request_shutdown(delay_s=0.1)

    get_routes = {
        "/": lambda h: send_html(h, HTML_PAGE),
        "/index.html": lambda h: send_html(h, HTML_PAGE),
        "/api/status": lambda h: send_json(h, app.status()),
        "/measurements.csv": _get_csv,
        "/snap/live.jpg": _get_live_jpg,
        "/stream/live.mjpg": lambda h: stream_mjpg(
            h, app.cam.cond, lambda: app.cam.frame_seq, lambda: app.cam.latest_jpg, app.cam.stop_event
        ),
        "/shot/": _get_shot,
    }
    post_routes = {
        "/api/capture": _post_capture,
        "/api/capture_cancel": _post_capture_cancel,
        "/api/turb_bench": _post_turb_bench,
        "/api/capture_white": _post_capture_white,
        "/api/undo": _post_undo,
        "/api/exposure": _post_exposure,
        "/api/reload_calib": _post_reload_calib,
        "/api/anchor/begin": _post_anchor_begin,
        "/api/anchor/seal": _post_anchor_seal,
        "/api/anchor/end": _post_anchor_end,
        "/api/anchor/start": _post_anchor_start,
        "/api/anchor/cancel": _post_anchor_cancel,
        "/api/shutdown": _post_shutdown,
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
    ap.add_argument("--capture-only", action="store_true", help="Ultra-fast capture-only mode: skip disparity estimation, save lossless RAW+ROI+LiDAR immediately")
    ap.add_argument("--all-estimators", action="store_true", help="Compute all 7 disparity estimators even when a frozen calib JSON is loaded")
    ap.add_argument("--default-mode", type=str, default="smart_steady", choices=("smart_steady", "steady5", "steady10", "steady15", "fast"), help="Initial capture mode selected in UI")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Run offline with synthetic camera/LiDAR/rig")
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
        default_mode=args.default_mode,
        capture_only=args.capture_only,
        all_estimators=args.all_estimators,
        use_lidar=not args.no_lidar,
        mock=args.mock,
    )

    srv = create_http_server(app, "127.0.0.1", int(args.port))
    print(f"B1_9X9_VIEWER_READY http://127.0.0.1:{args.port} out_dir={out_dir}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ok_sd, err_sd = app.shutdown()
        srv.server_close()
        if not ok_sd:
            print(f"B1_9X9_VIEWER_SHUTDOWN_ERROR: {err_sd}", file=sys.stderr, flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
