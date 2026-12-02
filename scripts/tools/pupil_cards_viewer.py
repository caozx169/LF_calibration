"""Minimalist one-click Web Viewer for V2.3 front pupil-mask white-field capture (MARS-6500).

Features:
  - 9 visual card buttons (OPEN_start, M1_ap35, M2_ap25, M3_ap18, M4_half_L, M5_half_R,
    M6_half_TOP, M7_half_BOT, OPEN_end), each displaying a true-to-scale SVG silhouette of the
    physical 3D-printed card and its top-hood engraved label ("35", "25", "18", "L", "R", "TOP", "BOT").
  - Live full-frame preview (9-zone net ADU overlay) + live 1:1 center micro-image zoom so the
    operator sees the pupil cutout change immediately upon inserting each card.
  - One click per card captures 5 uncompressed 16-bit Mono12 TIFFs at locked 30 ms linear baseline
    (plus exact dark-grid deep-tail HDR complement 80/200/500 ms for M1/M2/M3), computes float32
    masters, folded micro-image L/R & T/B orientation checks, QA JPGs, session_summary.json, and
    capture_note.txt.
"""

from __future__ import annotations

import argparse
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


CARDS = [
    {
        "id": "OPEN_start",
        "order": 1,
        "title": "1. 空槽全开（起锚）",
        "code": "OPEN",
        "engrave": "无插片",
        "subtitle": "F/2.8 全开基线 · 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "open",
    },
    {
        "id": "M1_ap35mm",
        "order": 2,
        "title": "2. M1 大圆孔 Ø35",
        "code": "M1",
        "engrave": "35",
        "subtitle": "~F/5.7 · 30 ms + 80 ms 各 5 帧",
        "exposures": [30.0, 80.0],
        "shape": "ap35",
    },
    {
        "id": "M2_ap25mm",
        "order": 3,
        "title": "3. M2 中圆孔 Ø25",
        "code": "M2",
        "engrave": "25",
        "subtitle": "~F/8.0 · 30 ms + 200 ms 各 5 帧",
        "exposures": [30.0, 200.0],
        "shape": "ap25",
    },
    {
        "id": "M3_ap18mm",
        "order": 4,
        "title": "4. M3 小圆孔 Ø18",
        "code": "M3",
        "engrave": "18",
        "subtitle": "~F/11 · 30 ms + 500 ms 各 5 帧",
        "exposures": [30.0, 500.0],
        "shape": "ap18",
    },
    {
        "id": "M4_half_L",
        "order": 5,
        "title": "5. M4 左半开",
        "code": "M4",
        "engrave": "L",
        "subtitle": "-X 半瞳 · 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "half_L",
    },
    {
        "id": "M5_half_R",
        "order": 6,
        "title": "6. M5 右半开",
        "code": "M5",
        "engrave": "R",
        "subtitle": "+X 半瞳 · 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "half_R",
    },
    {
        "id": "M6_half_TOP",
        "order": 7,
        "title": "7. M6 上半开",
        "code": "M6",
        "engrave": "TOP",
        "subtitle": "+Y 半瞳（靠提柄）· 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "half_TOP",
    },
    {
        "id": "M7_half_BOT",
        "order": 8,
        "title": "8. M7 下半开",
        "code": "M7",
        "engrave": "BOT",
        "subtitle": "-Y 半瞳（远离提柄）· 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "half_BOT",
    },
    {
        "id": "OPEN_end",
        "order": 9,
        "title": "9. 空槽全开（收尾）",
        "code": "OPEN",
        "engrave": "无插片",
        "subtitle": "亮度漂移闭环 · 30 ms × 5 帧",
        "exposures": [30.0],
        "shape": "open",
    },
]


def local_now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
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
    sha = hasher.hexdigest()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(buf)
        f.write(raw_bytes)
    os.replace(tmp, path)
    return data_offset + nbytes, sha


def write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_camera_temps(cam) -> dict:
    out: dict = {"sensor_temp_c": None, "tec_enable": None, "tec_target_c": None}
    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            cam.DeviceTemperatureSelector.set(1)
            if cam.DeviceTemperature.is_implemented() and cam.DeviceTemperature.is_readable():
                out["sensor_temp_c"] = round(float(cam.DeviceTemperature.get()), 2)
    except Exception:
        pass
    try:
        dev_handle = getattr(cam, "_Device__dev_handle", None)
        if dev_handle is not None and hasattr(gx, "BoolFeature") and hasattr(gx.GxFeatureID, "BOOL_TEC_ENABLE"):
            true_tec = gx.BoolFeature(dev_handle, gx.GxFeatureID.BOOL_TEC_ENABLE)
            if true_tec.is_implemented() and true_tec.is_readable():
                out["tec_enable"] = bool(true_tec.get())
    except Exception:
        pass
    try:
        if hasattr(cam, "TecTargetTemperature") and cam.TecTargetTemperature.is_implemented():
            out["tec_target_c"] = round(float(cam.TecTargetTemperature.get()), 2)
    except Exception:
        pass
    return out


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


def fast_frame_stats(arr: np.ndarray) -> dict:
    total = int(arr.size)
    min_v = int(arr.min())
    max_v = int(arr.max())
    sat4090 = int(np.count_nonzero(arr >= 4090))
    n_zero = int(np.count_nonzero(arr == 0))
    if max_v <= 4095:
        hist = np.bincount(arr.ravel(), minlength=4096)
        csum = np.cumsum(hist)
        vals = np.arange(4096, dtype=np.float64)
        mean_v = float(np.dot(hist, vals) / total)
        p50 = int(np.searchsorted(csum, int(math.ceil(0.50 * total))))
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
        p999 = int(np.searchsorted(csum, int(math.ceil(0.999 * total))))
    else:
        mean_v = float(arr.mean())
        p50, p99, p999 = [float(x) for x in np.percentile(arr, [50, 99, 99.9])]
    return {
        "min": min_v,
        "p50": p50,
        "mean": round(mean_v, 2),
        "p99": p99,
        "p999": p999,
        "max": max_v,
        "sat4090": sat4090,
        "n_zero": n_zero,
    }


def zone_9_means(img: np.ndarray, box: int = 1000) -> dict:
    h, w = img.shape
    cy, cx = h // 2, w // 2
    hb = box // 2
    rois = {
        "center": img[cy - hb : cy + hb, cx - hb : cx + hb],
        "top": img[:box, cx - hb : cx + hb],
        "bottom": img[-box:, cx - hb : cx + hb],
        "left": img[cy - hb : cy + hb, :box],
        "right": img[cy - hb : cy + hb, -box:],
        "TL": img[:box, :box],
        "TR": img[:box, -box:],
        "BL": img[-box:, :box],
        "BR": img[-box:, -box:],
    }
    return {k: round(float(v.mean()), 2) for k, v in rois.items()}


def compute_folded_cell(
    master: np.ndarray,
    ref_centers_img: np.ndarray | None,
    dark_pedestal: float = 94.0,
    pitch_nom: int = 9,
) -> tuple[dict, np.ndarray]:
    h, w = master.shape
    cy, cx = h // 2, w // 2
    sz = 900
    net = np.maximum(master[cy - sz // 2 : cy + sz // 2, cx - sz // 2 : cx + sz // 2].astype(np.float32) - dark_pedestal, 0.0)
    ref_sub = (
        np.maximum(ref_centers_img[cy - sz // 2 : cy + sz // 2, cx - sz // 2 : cx + sz // 2].astype(np.float32) - dark_pedestal, 0.0)
        if ref_centers_img is not None
        else net
    )
    kdil = max(5, pitch_nom - 2) | 1
    dil = cv2.dilate(ref_sub, np.ones((kdil, kdil), np.uint8))
    pks = np.argwhere((ref_sub == dil) & (ref_sub > np.percentile(ref_sub, 85)))
    half = pitch_nom // 2
    margin = half + 2
    pks = pks[(pks[:, 0] >= margin) & (pks[:, 0] < sz - margin) & (pks[:, 1] >= margin) & (pks[:, 1] < sz - margin)]

    csize = 2 * half + 1
    cell = np.zeros((csize, csize), dtype=np.float64)
    if len(pks) > 10:
        for py, px in pks:
            cell += net[py - half : py + half + 1, px - half : px + half + 1]
        cell /= len(pks)

    left_m = float(cell[:, :half].mean())
    right_m = float(cell[:, half + 1 :].mean())
    top_m = float(cell[:half, :].mean())
    bot_m = float(cell[half + 1 :, :].mean())
    ctr_v = float(cell[half, half])
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    c_pos = np.maximum(cell - np.percentile(cell, 10), 0.0)
    csum = float(c_pos.sum())
    cent_y = float((c_pos * yy).sum() / csum) if csum > 0 else 0.0
    cent_x = float((c_pos * xx).sum() / csum) if csum > 0 else 0.0
    metrics = {
        "n_cells_folded": int(len(pks)),
        "used_open_centers": ref_centers_img is not None,
        "center_peak_net_adu": round(ctr_v, 2),
        "L_over_R": round(left_m / max(right_m, 1e-6), 3),
        "T_over_B": round(top_m / max(bot_m, 1e-6), 3),
        "centroid_yx_px": [round(cent_y, 3), round(cent_x, 3)],
        "folded_cell_net_adu": np.round(cell, 2).tolist(),
    }
    return metrics, cell


def render_live_jpg(arr: np.ndarray, exp_ms: float, stats: dict, zones: dict, temp_c: float | None, dark_pedestal: float = 94.0) -> bytes:
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    net = np.maximum(arr.astype(np.float32) - dark_pedestal, 0.0)
    hi = max(float(stats["p999"]) - dark_pedestal, 100.0)

    full_s = cv2.resize(net, (480, 360), interpolation=cv2.INTER_AREA)
    full_u8 = np.clip(full_s / hi * 255.0, 0, 255).astype(np.uint8)
    full_col = cv2.applyColorMap(full_u8, cv2.COLORMAP_VIRIDIS)
    pos_map = {
        "TL": (46, 46), "top": (240, 46), "TR": (434, 46),
        "left": (46, 180), "center": (240, 180), "right": (434, 180),
        "BL": (46, 314), "bottom": (240, 314), "BR": (434, 314),
    }
    for zk, (zx, zy) in pos_map.items():
        if zk in zones:
            txt = f"{zones[zk] - dark_pedestal:.0f}"
            cv2.putText(full_col, txt, (zx - 22, zy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(full_col, txt, (zx - 22, zy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Center 90x90 1:1 micro-images zoomed 4x -> 360x360
    c90 = net[cy - 45 : cy + 45, cx - 45 : cx + 45]
    c_hi = max(float(np.percentile(c90, 99.5)), 50.0)
    c_u8 = np.clip(c90 / c_hi * 255.0, 0, 255).astype(np.uint8)
    c_col = cv2.applyColorMap(cv2.resize(c_u8, (360, 360), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO)

    sep = np.full((360, 6, 3), 24, dtype=np.uint8)
    comb = np.hstack([full_col, sep, c_col])
    cv2.putText(
        comb,
        f"LIVE {exp_ms:.0f}ms | T={temp_c}C | p50={stats['p50']} p999={stats['p999']} sat={stats['sat4090']}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        comb,
        f"LIVE {exp_ms:.0f}ms | T={temp_c}C | p50={stats['p50']} p999={stats['p999']} sat={stats['sat4090']}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(comb, "Center 90x90 (1:1 Micro-Images)", (496, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", comb, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    return jpg.tobytes() if ok else b""


class PupilViewerApp:
    def __init__(self, out_root: pathlib.Path, port: int, black_level: float = 80.0, preview_exp_ms: float = 30.0, frames: int = 5, pitch_nom: int = 9):
        self.out_root = out_root
        self.port = port
        self.black_level = black_level
        self.preview_exp_ms = preview_exp_ms
        self.frames_per_exp = frames
        self.pitch_nom = pitch_nom
        self.dark_pedestal = 94.0

        self.lock = threading.Lock()
        self.cam = None
        self.dm = None
        self.sn = "UNKNOWN"
        self.model = "MARS-6500"
        self.streaming = False
        self.busy_card: str | None = None
        self.last_error: str | None = None
        self.last_msg: str = "初始化中..."
        self.stop_event = threading.Event()

        self.latest_jpg: bytes = b""
        self.latest_stats: dict = {}
        self.latest_zones: dict = {}
        self.latest_temps: dict = {}
        self.motors: dict = read_motors_readonly()
        self.open_ref_master: np.ndarray | None = None
        self.completed: dict[str, dict] = {}

        self._connect_camera()
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.out_root / f"pupil_white_9x9_{ts}_{self.sn}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.last_msg = f"就绪 · 会话目录 {self.session_dir}"
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()

    def _connect_camera(self) -> None:
        if gx is None:
            raise RuntimeError("gxipy not available")
        self.dm = gx.DeviceManager()
        n, lst = self.dm.update_device_list(timeout=2000)
        if n == 0:
            n_all, lst_all = self.dm.update_all_device_list(timeout=2000)
            if n_all == 0:
                raise RuntimeError("No Galaxy camera detected")
            chosen = lst_all[0]
            if not str(chosen.get("ip", "")).startswith("192.168.102."):
                self.dm.gige_force_ip(chosen["mac"], "192.168.102.12", "255.255.255.0", "0.0.0.0")
                time.sleep(1.0)
            n, lst = self.dm.update_device_list(timeout=2000)
            if n == 0:
                raise RuntimeError("Camera unreachable after gige_force_ip")
        info = lst[0]
        self.sn = str(info.get("sn", "UNKNOWN"))
        self.model = str(info.get("model_name", "MARS-6500"))
        self.cam = self.dm.open_device_by_sn(self.sn)
        self.cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
        if self.cam.ExposureAuto.is_implemented():
            self.cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
        if self.cam.GainAuto.is_implemented():
            self.cam.GainAuto.set(gx.GxAutoEntry.OFF)
        if self.cam.BlackLevelAuto.is_implemented():
            self.cam.BlackLevelAuto.set(gx.GxAutoEntry.OFF)
        if hasattr(self.cam, "AcquisitionFrameRateMode") and self.cam.AcquisitionFrameRateMode.is_implemented():
            try:
                self.cam.AcquisitionFrameRateMode.set(gx.GxSwitchEntry.OFF)
            except Exception:
                pass
        self.cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO12)
        self.cam.Gain.set(0.0)
        self.cam.BlackLevel.set(float(self.black_level))
        if self.cam.ReverseX.is_implemented():
            self.cam.ReverseX.set(False)
        if self.cam.ReverseY.is_implemented():
            self.cam.ReverseY.set(False)
        self.cam.ExposureTime.set(self.preview_exp_ms * 1000.0)
        self.latest_temps = read_camera_temps(self.cam)
        self.cam.stream_on()
        self.streaming = True

    def _preview_loop(self) -> None:
        while not self.stop_event.is_set():
            acquired = self.lock.acquire(timeout=0.2)
            if not acquired:
                time.sleep(0.1)
                continue
            try:
                if self.cam is not None and self.streaming and self.busy_card is None:
                    raw = self.cam.data_stream[0].get_image(timeout=1500)
                    if raw is not None and raw.get_status() == gx.GxFrameStatusList.SUCCESS:
                        arr = raw.get_numpy_array()
                        if arr is not None:
                            st = fast_frame_stats(arr)
                            zs = zone_9_means(arr)
                            temps = read_camera_temps(self.cam)
                            jpg = render_live_jpg(arr, self.preview_exp_ms, st, zs, temps.get("sensor_temp_c"), self.dark_pedestal)
                            self.latest_stats = st
                            self.latest_zones = zs
                            self.latest_temps = temps
                            if jpg:
                                self.latest_jpg = jpg
            except Exception as e:
                self.last_error = f"preview: {e}"
            finally:
                self.lock.release()
            time.sleep(0.45)

    def _grab_clean(self, exp_ms: float, n_frames: int) -> tuple[list[np.ndarray], float]:
        if self.streaming:
            self.cam.stream_off()
            self.streaming = False
        self.cam.ExposureTime.set(exp_ms * 1000.0)
        exp_rb = round(float(self.cam.ExposureTime.get()) / 1000.0, 3)
        if hasattr(self.cam.data_stream[0], "flush_queue"):
            try:
                self.cam.data_stream[0].flush_queue()
            except Exception:
                pass
        self.cam.stream_on()
        self.streaming = True
        timeout_ms = max(5000, int(exp_ms * 4 + 4000))
        frames = []
        for _ in range(2):
            _ = self.cam.data_stream[0].get_image(timeout=timeout_ms)
        for fi in range(n_frames):
            raw = self.cam.data_stream[0].get_image(timeout=timeout_ms)
            if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                raise RuntimeError(f"Grab failed exp={exp_ms}ms #{fi}")
            frames.append(np.ascontiguousarray(raw.get_numpy_array(), dtype=np.uint16))
        self.cam.stream_off()
        self.streaming = False
        return frames, exp_rb

    def _restore_preview_stream(self) -> None:
        if self.cam is None:
            return
        if self.streaming:
            self.cam.stream_off()
            self.streaming = False
        self.cam.ExposureTime.set(self.preview_exp_ms * 1000.0)
        if hasattr(self.cam.data_stream[0], "flush_queue"):
            try:
                self.cam.data_stream[0].flush_queue()
            except Exception:
                pass
        self.cam.stream_on()
        self.streaming = True

    def capture_card(self, card_id: str) -> dict:
        spec = next((c for c in CARDS if c["id"] == card_id), None)
        if spec is None:
            raise ValueError(f"Unknown card id: {card_id}")

        with self.lock:
            self.busy_card = card_id
            self.last_error = None
            self.last_msg = f"正在采集 {spec['title']}..."
            try:
                exp_results = []
                for exp_ms in spec["exposures"]:
                    t0 = local_now_str()
                    temps_b = read_camera_temps(self.cam)
                    frames, exp_rb = self._grab_clean(exp_ms, self.frames_per_exp)
                    temps_a = read_camera_temps(self.cam)

                    exp_tag = f"{int(round(exp_rb)):04d}ms"
                    sub_dir = self.session_dir / f"{card_id}_{exp_tag}"
                    sub_dir.mkdir(parents=True, exist_ok=True)

                    acc = np.zeros_like(frames[0], dtype=np.float64)
                    fmeta = []
                    for fi, arr in enumerate(frames):
                        fpath = sub_dir / f"frame_{fi:02d}.tif"
                        nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                        st = fast_frame_stats(arr)
                        acc += arr.astype(np.float64)
                        fmeta.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **st})

                    master = (acc / len(frames)).astype(np.float32)
                    np.save(sub_dir / "master_float32.npy", master)
                    st_m = fast_frame_stats(np.round(master).astype(np.uint16))
                    zs = zone_9_means(master)
                    cm, _ = compute_folded_cell(master, self.open_ref_master, self.dark_pedestal, self.pitch_nom)
                    if card_id == "OPEN_start" and self.open_ref_master is None:
                        self.open_ref_master = master

                    # Save compact QA jpg using render_live_jpg style
                    qa_bytes = render_live_jpg(np.round(master).astype(np.uint16), exp_rb, st_m, zs, temps_a.get("sensor_temp_c"), self.dark_pedestal)
                    qa_path = self.session_dir / f"qa_{card_id}_{exp_tag}.jpg"
                    if qa_bytes:
                        qa_path.write_bytes(qa_bytes)

                    rec = {
                        "card": card_id,
                        "code": spec["code"],
                        "engrave": spec["engrave"],
                        "exp_tag": exp_tag,
                        "exp_ms_readback": exp_rb,
                        "timestamp_local": t0,
                        "timestamp_utc": utc_now_iso(),
                        "camera_model": self.model,
                        "camera_sn": self.sn,
                        "pixel_format": "Mono12",
                        "black_level": self.black_level,
                        "gain_db": 0.0,
                        "reverse_xy": False,
                        "temps_before": temps_b,
                        "temps_after": temps_a,
                        "motors_readonly": self.motors.get("motors", {}),
                        "n_frames": len(frames),
                        "master_stats": st_m,
                        "zones_9": zs,
                        "cell_metrics": cm,
                        "qa_jpg": qa_path.name,
                        "frames": fmeta,
                    }
                    write_json_atomic(sub_dir / "card_meta.json", rec)
                    exp_results.append(rec)

                # Refresh preview from last 30ms master & restore live stream
                base_r = exp_results[0]
                self.completed[card_id] = {
                    "card": card_id,
                    "captured_at": base_r["timestamp_local"],
                    "exposures": [
                        {
                            "exp_ms": r["exp_ms_readback"],
                            "p50": r["master_stats"]["p50"],
                            "p999": r["master_stats"]["p999"],
                            "max": r["master_stats"]["max"],
                            "sat4090": r["master_stats"]["sat4090"],
                            "center": r["zones_9"]["center"],
                            "L_over_R": r["cell_metrics"]["L_over_R"],
                            "T_over_B": r["cell_metrics"]["T_over_B"],
                            "centroid_yx": r["cell_metrics"]["centroid_yx_px"],
                            "temp_c": r["temps_after"].get("sensor_temp_c"),
                        }
                        for r in exp_results
                    ],
                }
                self._write_session_summary(exp_results)
                self._restore_preview_stream()
                self.last_msg = f"已拍完 {spec['title']}（{', '.join(str(int(e))+'ms' for e in spec['exposures'])}）"
                return {"ok": True, "card": card_id, "summary": self.completed[card_id]}
            except Exception as e:
                self.last_error = str(e)
                self.last_msg = f"采集出错: {e}"
                try:
                    self._restore_preview_stream()
                except Exception:
                    pass
                return {"ok": False, "error": str(e)}
            finally:
                self.busy_card = None

    def _write_session_summary(self, new_recs: list[dict]) -> None:
        sum_path = self.session_dir / "session_summary.json"
        if sum_path.exists():
            sess = json.loads(sum_path.read_text(encoding="utf-8"))
        else:
            sess = {
                "session_dir": str(self.session_dir),
                "created_local": local_now_str(),
                "camera_model": self.model,
                "camera_sn": self.sn,
                "pixel_format": "Mono12",
                "black_level": self.black_level,
                "gain_db": 0.0,
                "reverse_xy": False,
                "mla_nominal_pitch_px": self.pitch_nom,
                "motors_readonly": self.motors.get("motors", {}),
                "captures": [],
            }
        for r in new_recs:
            key = (r["card"], r["exp_tag"])
            sess["captures"] = [c for c in sess["captures"] if (c["card"], c["exp_tag"]) != key]
            sess["captures"].append({k: v for k, v in r.items() if k != "frames"})
        sess["updated_local"] = local_now_str()
        write_json_atomic(sum_path, sess)

        lines = [
            f"# capture_note.txt - Front Pupil-Mask White-Field Session ({self.session_dir.name})",
            f"updated: {local_now_str()} (P16Gen2 local UTC+8)",
            f"camera: {self.model} (SN: {self.sn}, 9344x7000, Mono12 right-aligned uint16, reverse_xy=False)",
            f"settings: BlackLevel={self.black_level} (Off), Gain=0.0 dB (Off), ExposureAuto=Off, TriggerMode=Off",
            "lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (locked F/2.8 wide open, VR unpowered) + V2.3 PLA front aperture clamshell",
            f"motors_readonly: {json.dumps(self.motors.get('motors', {}), ensure_ascii=False)}",
            "captures:",
        ]
        for c in sess["captures"]:
            st = c["master_stats"]
            cm = c["cell_metrics"]
            lines.append(
                f"  - {c['card']:12s} | exp={c['exp_ms_readback']:6.1f}ms | {c['n_frames']}f | "
                f"T={c['temps_after'].get('sensor_temp_c')}C | p50={st['p50']} p999={st['p999']} max={st['max']} sat={st['sat4090']} | "
                f"L/R={cm['L_over_R']:.2f} T/B={cm['T_over_B']:.2f} cent={cm['centroid_yx_px']}"
            )
        (self.session_dir / "capture_note.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def status_dict(self) -> dict:
        return {
            "ok": True,
            "camera_model": self.model,
            "camera_sn": self.sn,
            "session_dir": str(self.session_dir),
            "preview_exp_ms": self.preview_exp_ms,
            "busy_card": self.busy_card,
            "last_msg": self.last_msg,
            "last_error": self.last_error,
            "temps": self.latest_temps,
            "stats": self.latest_stats,
            "zones": self.latest_zones,
            "motors": self.motors.get("motors", {}),
            "done_count": len(self.completed),
            "total_count": len(CARDS),
            "completed": self.completed,
            "cards": CARDS,
        }

    def close(self) -> None:
        self.stop_event.set()
        with self.lock:
            if self.cam is not None:
                try:
                    if self.streaming:
                        self.cam.stream_off()
                        self.streaming = False
                except Exception:
                    pass
                try:
                    self.cam.close_device()
                except Exception:
                    pass
                self.cam = None


def build_html() -> str:
    # Real-scale SVG icons matching V2.3 physical cards (blade 86x98 mm + top pull hood 92x6.5 mm + engraved text)
    # Coordinate mapping: viewBox="0 0 110 122", card center at (55, 66), 1 mm = 1.0 px
    # Clear optical window Ø76 mm (r=38); half-open Ø74 mm (r=37); ap35 r=17.5, ap25 r=12.5, ap18 r=9.0
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>光瞳插片白场极简采图 (MARS-6500)</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: #11161f; color: #e6edf3; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: #171e2b; border-bottom: 1px solid #2a3446; gap: 12px;
  }
  .title { font-size: 17px; font-weight: 700; color: #f0f6fc; }
  .meta { font-size: 13px; color: #9fb0c7; display: flex; gap: 14px; flex-wrap: wrap; align-items: center; }
  .pill { background: #222c3c; padding: 3px 9px; border-radius: 999px; color: #cde2ff; font-weight: 600; }
  .pill.ok { background: #143d2b; color: #6ee7b7; }
  .pill.busy { background: #4b320d; color: #fcd34d; }
  .btn-stop {
    background: #3a1d24; color: #fca5a5; border: 1px solid #7f1d1d; padding: 6px 12px;
    border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .btn-stop:hover { background: #5c1e2a; }
  .main { display: grid; grid-template-columns: 1.08fr 1.25fr; gap: 16px; padding: 14px 18px; max-width: 1600px; margin: 0 auto; }
  @media (max-width: 1120px) { .main { grid-template-columns: 1fr; } }
  .panel { background: #171e2b; border: 1px solid #263143; border-radius: 10px; padding: 12px; }
  .live-img { width: 100%; border-radius: 6px; background: #0a0d13; display: block; border: 1px solid #263143; }
  .status-bar {
    margin-top: 10px; padding: 9px 12px; border-radius: 7px; background: #0f1520;
    border: 1px solid #263143; font-size: 13px; color: #c9d8eb; display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  }
  .cards-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 11px; }
  .card-btn {
    background: #1d2636; border: 2px solid #2e3b52; border-radius: 10px; padding: 10px 8px 9px;
    color: #e6edf3; cursor: pointer; text-align: center; transition: all 0.14s ease;
    display: flex; flex-direction: column; align-items: center; gap: 5px;
  }
  .card-btn:hover:not(:disabled) { border-color: #60a5fa; background: #233047; transform: translateY(-1px); }
  .card-btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .card-btn.done { border-color: #22c55e; background: #142b23; }
  .card-btn.busy { border-color: #f59e0b; background: #362711; }
  .card-btn.next { border-color: #38bdf8; box-shadow: 0 0 0 2px rgba(56,189,248,0.22); }
  .card-svg { width: 88px; height: 98px; display: block; }
  .card-title { font-size: 14px; font-weight: 700; color: #f8fafc; line-height: 1.25; }
  .card-sub { font-size: 11.5px; color: #9ab0ca; line-height: 1.25; }
  .card-badge {
    margin-top: 2px; font-size: 11.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    background: #273449; color: #cbd5e1; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .card-btn.done .card-badge { background: #166534; color: #dcfce7; }
  .card-btn.busy .card-badge { background: #b45309; color: #fef3c7; }
  .card-btn.next .card-badge { background: #0369a1; color: #e0f2fe; }
  .hint { margin-top: 10px; font-size: 12.5px; color: #8ea3be; line-height: 1.5; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title">光瞳插片白场极简采图 · <span id="camSn">MARS-6500</span></div>
    <div class="meta">
      <span class="pill" id="progPill">0 / 9 已完成</span>
      <span class="pill" id="tempPill">T_sen: -- °C</span>
      <span class="pill" id="motorPill">zoom/focus: --</span>
      <button class="btn-stop" onclick="shutdownServer()">拍完关闭并释放相机</button>
    </div>
  </div>

  <div class="main">
    <div class="panel">
      <img id="liveImg" class="live-img" src="/snap/live.jpg" alt="live preview">
      <div class="status-bar">
        <span id="msgText">正在连接相机...</span>
        <span id="dirText" style="color:#7c93b0;"></span>
      </div>
      <div class="hint">
        操作说明：按数字顺序 <b>1 → 9</b> 插入对应形状与顶柄刻字的黑色插片，观察右侧 <b>1:1 中心微像</b> 变成对应形状后，点一下该卡片即可自动拍完并落盘（约 4–9 秒/片）。<br>
        插片方向：提柄刻字面（凸起 T 檐一侧）朝向镜头/相机方向插入；蓝色高亮框为建议下一片，绿色为已拍完（可随时重拍覆盖）。
      </div>
    </div>

    <div class="panel">
      <div id="cardsGrid" class="cards-grid"></div>
    </div>
  </div>

<script>
function cardSvg(shape, engrave) {
  // Base V2.3 silhouette: blade x=[12..98], y=[19..117]; optical center=(55, 74)
  // Top T-hood x=[9..101], y=[6..19] with engraved text centered at (55, 15.5)
  if (shape === "open") {
    return `<svg class="card-svg" viewBox="0 0 110 122">
      <rect x="8" y="14" width="94" height="100" rx="8" fill="#0d131d" stroke="#475569" stroke-width="2" stroke-dasharray="5 4"/>
      <circle cx="55" cy="68" r="37" fill="#38bdf8" fill-opacity="0.24" stroke="#7dd3fc" stroke-width="2.5"/>
      <text x="55" y="73" text-anchor="middle" fill="#e0f2fe" font-size="14" font-weight="700">空槽</text>
      <text x="55" y="10" text-anchor="middle" fill="#94a3b8" font-size="10">无插片</text>
    </svg>`;
  }
  let cutout = "";
  let dirLabel = "";
  if (shape === "ap35") {
    cutout = `<circle cx="55" cy="72" r="17.5" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
  } else if (shape === "ap25") {
    cutout = `<circle cx="55" cy="72" r="12.5" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
  } else if (shape === "ap18") {
    cutout = `<circle cx="55" cy="72" r="9.0" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
  } else if (shape === "half_L") {
    // Left semicircle open (x <= 55)
    cutout = `<path d="M 55 37 A 35 35 0 0 0 55 107 Z" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
    dirLabel = `<text x="38" y="76" text-anchor="middle" fill="#0c4a6e" font-size="12" font-weight="800">开</text>`;
  } else if (shape === "half_R") {
    // Right semicircle open (x >= 55)
    cutout = `<path d="M 55 37 A 35 35 0 0 1 55 107 Z" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
    dirLabel = `<text x="72" y="76" text-anchor="middle" fill="#0c4a6e" font-size="12" font-weight="800">开</text>`;
  } else if (shape === "half_TOP") {
    // Top semicircle open (y <= 72, near top pull hood)
    cutout = `<path d="M 20 72 A 35 35 0 0 1 90 72 Z" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
    dirLabel = `<text x="55" y="59" text-anchor="middle" fill="#0c4a6e" font-size="12" font-weight="800">开</text>`;
  } else if (shape === "half_BOT") {
    // Bottom semicircle open (y >= 72, away from pull hood)
    cutout = `<path d="M 20 72 A 35 35 0 0 0 90 72 Z" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.6"/>`;
    dirLabel = `<text x="55" y="94" text-anchor="middle" fill="#0c4a6e" font-size="12" font-weight="800">开</text>`;
  }
  return `<svg class="card-svg" viewBox="0 0 110 122">
    <!-- Top T-hood handle with engraved label -->
    <rect x="9" y="4" width="92" height="16" rx="3.5" fill="#334155" stroke="#64748b" stroke-width="1.4"/>
    <text x="55" y="16" text-anchor="middle" fill="#fde047" font-size="11.5" font-weight="800">${engrave}</text>
    <!-- Solid black PLA card blade -->
    <rect x="13" y="20" width="84" height="96" rx="4" fill="#111827" stroke="#64748b" stroke-width="1.4"/>
    <!-- Optical aperture dashed reference circle (Ø74 mm) -->
    <circle cx="55" cy="72" r="35" fill="none" stroke="#334155" stroke-width="1.1" stroke-dasharray="3 3"/>
    ${cutout}
    ${dirLabel}
  </svg>`;
}

let lastState = null;
let lastCardsSig = "";

function renderCards(st) {
  const sig = JSON.stringify({busy: st.busy_card, done: st.completed});
  if (sig === lastCardsSig) return;
  lastCardsSig = sig;
  const grid = document.getElementById("cardsGrid");
  const doneMap = st.completed || {};
  let nextId = null;
  for (const c of st.cards) {
    if (!doneMap[c.id]) { nextId = c.id; break; }
  }
  grid.innerHTML = st.cards.map(c => {
    const info = doneMap[c.id];
    const isBusy = st.busy_card === c.id;
    const isNext = !st.busy_card && nextId === c.id;
    const cls = ["card-btn", info ? "done" : "", isBusy ? "busy" : "", isNext ? "next" : ""].filter(Boolean).join(" ");
    let badge = "点击拍摄";
    if (isBusy) {
      badge = "采集中，请勿拔片...";
    } else if (info) {
      const e0 = info.exposures[0];
      const lr = e0.L_over_R.toFixed(2);
      const tb = e0.T_over_B.toFixed(2);
      badge = `✓ p999=${e0.p999} | L/R=${lr} T/B=${tb}`;
    } else if (isNext) {
      badge = "▶ 建议下一片";
    }
    const disabled = st.busy_card ? "disabled" : "";
    return `<button class="${cls}" ${disabled} onclick="captureCard('${c.id}')">
      ${cardSvg(c.shape, c.engrave)}
      <div class="card-title">${c.title}</div>
      <div class="card-sub">${c.subtitle}</div>
      <div class="card-badge">${badge}</div>
    </button>`;
  }).join("");
}

async function captureCard(cardId) {
  if (lastState && lastState.busy_card) return;
  document.getElementById("msgText").textContent = `正在采集 ${cardId}，请保持插片不动...`;
  try {
    const res = await fetch("/api/capture", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({card_id: cardId})
    });
    const data = await res.json();
    if (!data.ok) {
      alert("采集失败: " + (data.error || "unknown"));
    }
  } catch (e) {
    alert("请求失败: " + e);
  } finally {
    await refreshStatus();
  }
}

async function shutdownServer() {
  if (!confirm("确认拍完并关闭 Viewer 释放相机？")) return;
  try {
    await fetch("/api/shutdown", {method: "POST"});
    document.getElementById("msgText").textContent = "已关闭并释放相机，可关闭本页面。";
  } catch (e) {}
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const st = await res.json();
    lastState = st;
    document.getElementById("camSn").textContent = `${st.camera_model} (${st.camera_sn})`;
    const prog = document.getElementById("progPill");
    prog.textContent = `${st.done_count} / ${st.total_count} 已完成`;
    prog.className = "pill " + (st.done_count === st.total_count ? "ok" : (st.busy_card ? "busy" : ""));
    const t = st.temps && st.temps.sensor_temp_c !== null ? `${st.temps.sensor_temp_c} °C` : "--";
    document.getElementById("tempPill").textContent = `T_sen: ${t}`;
    const z = st.motors && st.motors.zoom ? st.motors.zoom.pos : "--";
    const f = st.motors && st.motors.focus ? st.motors.focus.pos : "--";
    document.getElementById("motorPill").textContent = `zoom=${z} / focus=${f}`;
    document.getElementById("msgText").textContent = st.last_error ? `错误: ${st.last_error}` : st.last_msg;
    document.getElementById("dirText").textContent = st.session_dir;
    renderCards(st);
  } catch (e) {}
}

setInterval(() => {
  if (!lastState || !lastState.busy_card) {
    document.getElementById("liveImg").src = "/snap/live.jpg?t=" + Date.now();
  }
}, 700);
setInterval(refreshStatus, 1200);
refreshStatus();
</script>
</body>
</html>
"""


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: PupilViewerApp, server_ref: list):
    html_bytes = build_html().encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html_bytes)
            elif p == "/api/status":
                self._send(200, "application/json; charset=utf-8", json.dumps(app.status_dict(), ensure_ascii=False).encode("utf-8"))
            elif p == "/snap/live.jpg":
                jpg = app.latest_jpg
                if jpg:
                    self._send(200, "image/jpeg", jpg)
                else:
                    self._send(503, "text/plain", b"Waiting for first frame...")
            else:
                self._send(404, "text/plain", b"Not found")

        def do_POST(self):
            p = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if p == "/api/capture":
                if app.busy_card is not None:
                    self._send(409, "application/json; charset=utf-8", json.dumps({"ok": False, "error": "Camera busy"}).encode("utf-8"))
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                    res = app.capture_card(str(req.get("card_id", "")))
                    self._send(200 if res.get("ok") else 500, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8"))
                except Exception as e:
                    self._send(400, "application/json; charset=utf-8", json.dumps({"ok": False, "error": str(e)}).encode("utf-8"))
            elif p == "/api/shutdown":
                self._send(200, "application/json; charset=utf-8", b'{"ok":true}')
                def _stop():
                    time.sleep(0.2)
                    app.close()
                    if server_ref:
                        server_ref[0].shutdown()
                threading.Thread(target=_stop, daemon=True).start()
            else:
                self._send(404, "text/plain", b"Not found")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimalist pupil-mask white-field viewer")
    parser.add_argument("--out-root", type=str, default=r"D:\20261201")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--preview-exp-ms", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--mla-pitch", type=int, default=9)
    args = parser.parse_args()

    app = PupilViewerApp(
        out_root=pathlib.Path(args.out_root),
        port=args.port,
        black_level=args.black_level,
        preview_exp_ms=args.preview_exp_ms,
        frames=args.frames,
        pitch_nom=args.mla_pitch,
    )
    server_ref: list = []
    httpd = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(app, server_ref))
    server_ref.append(httpd)
    print(f"[viewer] Running at http://127.0.0.1:{args.port} | session={app.session_dir}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        httpd.server_close()


if __name__ == "__main__":
    main()
