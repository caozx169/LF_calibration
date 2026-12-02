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
import json
import pathlib
import sys
import threading
import time
from typing import Any, Callable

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
    read_camera_temps as _read_camera_temps,
)
from lf_common.io import (  # noqa: E402
    compute_u16_histogram_stats,
    write_capture_note,
    write_json_atomic as _write_json_atomic,
    write_tiff_u16_atomic as _write_tiff_u16_atomic,
)
from lf_common.rig import read_motors_readonly as _read_motors_readonly  # noqa: E402
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg,
    send_html,
    send_jpg,
    send_json,
)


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
    nbytes, sha = _write_tiff_u16_atomic(path, arr, compute_sha256=True)
    return nbytes, sha or ""


def write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    _write_json_atomic(path, obj, allow_nan=True)


def read_camera_temps(cam: Any) -> dict:
    return _read_camera_temps(cam)


def read_motors_readonly(*, mock: bool = False) -> dict:
    return _read_motors_readonly(mock=mock)


def fast_frame_stats(arr: np.ndarray) -> dict:
    arr_np = np.asarray(arr)
    st = compute_u16_histogram_stats(
        arr_np,
        sat_threshold=4090,
        clip_to_4095=True,
        include_p999=True,
        include_dual_sat=True,
    )
    mean_v = float(arr_np.mean()) if st["max_adu"] > 4095 else float(st["mean_adu"])
    return {
        "min": st["min_adu"],
        "p50": st["p50_adu"],
        "mean": round(mean_v, 2),
        "p99": st["p99_adu"],
        "p999": st["p999_adu"],
        "max": st["max_adu"],
        "sat4090": st["sat4090_cnt"],
        "n_zero": st["zero_cnt"],
    }


def zone_9_means(img: np.ndarray, box: int = 1000) -> dict:
    h, w = img.shape
    eff = max(2, min(int(box), h, w))
    cy, cx = h // 2, w // 2
    hb = eff // 2
    rois = {
        "center": img[cy - hb : cy + hb, cx - hb : cx + hb],
        "top": img[:eff, cx - hb : cx + hb],
        "bottom": img[h - eff :, cx - hb : cx + hb],
        "left": img[cy - hb : cy + hb, :eff],
        "right": img[cy - hb : cy + hb, w - eff :],
        "TL": img[:eff, :eff],
        "TR": img[:eff, w - eff :],
        "BL": img[h - eff :, :eff],
        "BR": img[h - eff :, w - eff :],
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
    sz = min(900, h, w)
    half_sz = sz // 2
    net = np.maximum(master[cy - half_sz : cy + half_sz, cx - half_sz : cx + half_sz].astype(np.float32) - dark_pedestal, 0.0)
    ref_sub = (
        np.maximum(ref_centers_img[cy - half_sz : cy + half_sz, cx - half_sz : cx + half_sz].astype(np.float32) - dark_pedestal, 0.0)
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
    return encode_jpg(comb, quality=84)


class PupilViewerApp:
    def __init__(
        self,
        out_root: pathlib.Path,
        port: int = 8767,
        black_level: float = 80.0,
        preview_exp_ms: float = 30.0,
        frames: int = 5,
        pitch_nom: int = 9,
        *,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
        serial: str | None = None,
        force_ip: str = "192.168.102.12",
    ):
        self.out_root = pathlib.Path(out_root)
        self.port = int(port)
        self.black_level = float(black_level)
        self.preview_exp_ms = float(preview_exp_ms)
        self.frames_per_exp = int(frames)
        self.pitch_nom = int(pitch_nom)
        self.dark_pedestal = 94.0
        self.mock = bool(mock)

        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.sn = str(serial).strip() if serial else ("MOCK-MARS6500" if self.mock else "UNKNOWN")
        self.model = "MARS-6500"
        self.busy_card: str | None = None
        self.last_error: str | None = None
        self.last_msg: str = "初始化中..."

        self.latest_jpg: bytes = b""
        self.latest_stats: dict = {}
        self.latest_zones: dict = {}
        self.latest_temps: dict = {}
        self.motors: dict = read_motors_readonly(mock=self.mock)
        self.open_ref_master: np.ndarray | None = None
        self.completed: dict[str, dict] = {}

        has_sn = bool(serial is not None and str(serial).strip() != "")
        sn_clean = str(serial).strip() if has_sn else ""
        if backend_factory is None and self.mock:
            mock_sn = sn_clean or "MOCK-MARS6500"
            backend_factory = lambda: MockCameraBackend(
                devices=[{"index": 1, "sn": mock_sn, "model_name": "MARS-6500-18GTM-TF (MOCK)"}],
                pixel_format="Mono12",
                shape=(1080, 1440),
                frame_delay_s=0.04,
            )

        self.cam = CameraStreamWorker(
            backend_factory=backend_factory,
            mock=self.mock,
            serial=sn_clean or None,
            model_contains=None,
            allow_index_fallback=not has_sn,
            force_ip=force_ip or None,
            exp_ms=self.preview_exp_ms,
            black_level=self.black_level,
            gain_db=0.0,
            reverse_xy=False,
            newest_only=True,
            buffer_count=2,
            disable_frame_rate_limit=True,
            preview_builder=self._on_preview_frame,
            placeholders={"main": make_placeholder_jpg(846, 360, "Connecting MARS-6500...")},
            poll_temps=True,
            temp_poll_interval_s=1.5,
            reconnect=False,
            auto_start=True,
        )

        deadline = time.monotonic() + (4.0 if self.mock else 8.0)
        while time.monotonic() < deadline:
            if self.cam.connected or self.cam.last_error:
                break
            time.sleep(0.02)
        if self.cam.connected:
            self.sn = self.cam.serial_number or self.sn
            self.model = self.cam.model_name or self.model
            self.latest_temps = dict(self.cam.temp_info)
        elif self.cam.last_error:
            self.last_error = self.cam.last_error

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.out_root / f"pupil_white_9x9_{ts}_{self.sn}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.last_msg = f"就绪 · 会话目录 {self.session_dir}"

    def _on_preview_frame(self, arr: np.ndarray, worker: CameraStreamWorker) -> dict[str, bytes] | None:
        if self.busy_card is not None:
            return None
        st = fast_frame_stats(arr)
        zs = zone_9_means(arr)
        temps = dict(worker.temp_info)
        jpg = render_live_jpg(arr, worker.exp_ms, st, zs, temps.get("sensor_temp_c"), self.dark_pedestal)
        with self.lock:
            self.sn = worker.serial_number or self.sn
            self.model = worker.model_name or self.model
            self.latest_stats = st
            self.latest_zones = zs
            self.latest_temps = temps
            if jpg:
                self.latest_jpg = jpg
        return {"main": jpg} if jpg else None

    def _grab_clean(self, exp_ms: float, n_frames: int) -> tuple[list[np.ndarray], float]:
        with self.cam.lock:
            self.cam.pending_exp_ms = float(exp_ms)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            with self.cam.lock:
                if self.cam.pending_exp_ms is None:
                    break
                err = self.cam.last_error
            if not self.cam.connected:
                raise RuntimeError(err or "Camera disconnected during exposure change")
            time.sleep(0.01)
        else:
            raise TimeoutError(f"Timed out switching exposure to {exp_ms} ms")

        self.cam.wait_fresh_frames(n_discard=2, min_delay_s=0.0, timeout_s=max(6.0, exp_ms * 0.01 + 4.0))
        res = self.cam.grab_raw_burst(
            n_frames=n_frames,
            timeout=max(12.0, n_frames * (exp_ms / 1000.0 + 1.5) + 5.0),
        )
        if not res["ok"]:
            raise RuntimeError(res.get("error") or f"Grab failed exp={exp_ms}ms")
        exp_rb = round(float(res["exp_ms_per_frame"][0]), 3) if res.get("exp_ms_per_frame") else round(float(self.cam.exp_ms), 3)
        frames = [np.ascontiguousarray(f, dtype=np.uint16) for f in res["frames"]]
        return frames, exp_rb

    def _restore_preview_stream(self) -> None:
        self.cam.request_exposure(self.preview_exp_ms)

    def capture_card(self, card_id: str) -> dict:
        spec = next((c for c in CARDS if c["id"] == card_id), None)
        if spec is None:
            raise ValueError(f"Unknown card id: {card_id}")

        with self.cap_lock:
            self.busy_card = card_id
            self.last_error = None
            self.last_msg = f"正在采集 {spec['title']}..."
            try:
                exp_results = []
                for exp_ms in spec["exposures"]:
                    t0 = local_now_str()
                    temps_b = self.cam.read_temps_fresh()
                    frames, exp_rb = self._grab_clean(exp_ms, self.frames_per_exp)
                    temps_a = self.cam.read_temps_fresh()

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
        write_capture_note(
            self.session_dir / "capture_note.txt",
            session=self.session_dir.name,
            camera_model=self.model,
            camera_sn=self.sn,
            pixel_format="Mono12",
            exposure_ms=self.preview_exp_ms,
            gain_db=0.0,
            black_level_sdk_units=self.black_level,
            measured_dark_mean_dn=self.dark_pedestal,
            lens_mla_moved="unchanged",
            extra_lines=lines,
        )

    def status_dict(self) -> dict:
        with self.lock:
            temps = dict(self.latest_temps) if self.latest_temps else dict(self.cam.temp_info)
            stats = dict(self.latest_stats)
            zones = dict(self.latest_zones)
        return {
            "ok": True,
            "camera_model": self.model,
            "camera_sn": self.sn,
            "session_dir": str(self.session_dir),
            "preview_exp_ms": self.preview_exp_ms,
            "busy_card": self.busy_card,
            "last_msg": self.last_msg,
            "last_error": self.last_error,
            "temps": temps,
            "stats": stats,
            "zones": zones,
            "motors": self.motors.get("motors", {}),
            "done_count": len(self.completed),
            "total_count": len(CARDS),
            "completed": self.completed,
            "cards": CARDS,
        }

    def close(self) -> None:
        self.cam.shutdown()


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


def create_http_server(
    app: PupilViewerApp,
    host: str = "0.0.0.0",
    port: int = 8767,
) -> ThreadingHTTPServer:
    html_bytes = build_html().encode("utf-8")

    def _get_live_jpg(h) -> None:
        with app.lock:
            jpg = app.latest_jpg
        if not jpg:
            _, jpg = app.cam.get_preview("main")
        send_jpg(h, jpg)

    def _post_capture(h, payload: dict) -> None:
        if app.cap_lock.locked() or app.busy_card is not None:
            send_json(h, {"ok": False, "error": "Camera busy"}, code=409)
            return
        try:
            res = app.capture_card(str(payload.get("card_id", "")))
            send_json(h, res, code=200 if res.get("ok") else 500)
        except ValueError as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
        except Exception as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)

    get_routes = {
        "/": lambda h: send_html(h, html_bytes),
        "/index.html": lambda h: send_html(h, html_bytes),
        "/api/status": lambda h: send_json(h, app.status_dict()),
        "/snap/live.jpg": _get_live_jpg,
    }
    post_routes = {
        "/api/capture": _post_capture,
    }
    return create_viewer_server(
        host,
        port,
        get_routes,
        post_routes,
        on_shutdown=app.close,
        register_shutdown=True,
        shutdown_delay_s=0.1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimalist pupil-mask white-field viewer")
    parser.add_argument("--out-root", type=str, default=r"D:\20261201")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--preview-exp-ms", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--mla-pitch", type=int, default=9)
    parser.add_argument("--sn", type=str, default="", help="Optional target camera SN")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    parser.add_argument("--mock", action="store_true", help="Run offline with synthetic camera/rig")
    args = parser.parse_args()

    app = PupilViewerApp(
        out_root=pathlib.Path(args.out_root),
        port=args.port,
        black_level=args.black_level,
        preview_exp_ms=args.preview_exp_ms,
        frames=args.frames,
        pitch_nom=args.mla_pitch,
        mock=args.mock,
        serial=args.sn or None,
        force_ip=args.force_ip,
    )
    httpd = create_http_server(app, "0.0.0.0", args.port)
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
