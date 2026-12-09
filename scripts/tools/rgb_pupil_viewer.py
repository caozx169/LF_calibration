"""Synced one-click Web Viewer for Experiment A (MacBook pure Blue/Green/Red white-field + black pupil cards).

Two web endpoints on one lightweight HTTP server (default port 8768 on P16Gen2):
  - Control Viewer (open on P16Gen2): http://127.0.0.1:8768/
      Live full-frame 9-zone net ADU + 1:1 center micro-image preview, MBA sync indicator,
      and 4 big SVG-illustrated one-click card buttons:
        1. OPEN       : auto-switches MBA BLUE -> GREEN -> RED, auto-picks zero-clipping exposure
                        (micro-cell center net ~2000-2500 ADU, p999 <= 3250), locks each color's
                        exposure, and captures 5 frames/color.
        2. M3_ap18mm  : insert black M3 ONCE -> auto-switches BLUE -> GREEN -> RED at locked
                        exposures, 15 frames/color (zero pinhole re-insertion jitter across colors).
        3. M4_half_L  : insert black M4 ONCE -> auto-switches BLUE -> GREEN -> RED at locked
                        exposures, 5 frames/color (exact same knife-edge position across colors).
        4. OPEN_end   : optional 3-frame/color drift check before covering the lens.
        5. DARK       : switches MBA to #000000 black, captures 10-frame matched same-temp darks
                        for all locked exposures.
  - Synced Screen Page (open fullscreen on MacBook): http://<P16Gen2_IP>:8768/screen
      Polls /api/screen every 180 ms, renders pure #0000FF / #00FF00 / #FF0000 / #000000 / #FFFFFF,
      waits 2 animation frames, and POSTs /api/screen_ack so P16Gen2 never grabs mid-transition.
      Zero text and hidden cursor when fullscreen. Falls back cleanly to manual color switching
      if MBA sync is not connected.
"""

from __future__ import annotations

import argparse
import datetime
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

import capture_rgb_pupil_white as crw  # noqa: E402
from lf_common.camera import (  # noqa: E402
    CameraBackend,
    CameraStreamWorker,
    MockCameraBackend,
)
from lf_common.viewer import (  # noqa: E402
    ThreadingHTTPServer,
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg,
    parse_query_params,
    send_html,
    send_jpg,
    send_json,
)

COLOR_SPECS = {
    "BLUE": {"hex": "#0000FF", "label": "纯蓝 #0000FF (~455 nm)", "init_ms": 60.0},
    "GREEN": {"hex": "#00FF00", "label": "纯绿 #00FF00 (~535 nm)", "init_ms": 35.0},
    "RED": {"hex": "#FF0000", "label": "纯红 #FF0000 (~620 nm)", "init_ms": 60.0},
    "BLACK": {"hex": "#000000", "label": "纯黑 #000000", "init_ms": 30.0},
    "WHITE": {"hex": "#FFFFFF", "label": "纯白 #FFFFFF", "init_ms": 30.0},
}

RGB_ORDER = ["BLUE", "GREEN", "RED"]

CARD_STEPS = [
    {
        "id": "OPEN",
        "order": 1,
        "title": "1. 空槽全开 OPEN",
        "engrave": "无插片",
        "subtitle": "自动切蓝→绿→红 · 寻曝光并各拍 5 帧",
        "shape": "open",
        "frames": 5,
    },
    {
        "id": "M3_ap18mm",
        "order": 2,
        "title": "2. 黑卡 M3 (Ø18)",
        "engrave": "18",
        "subtitle": "插一次卡 · 蓝→绿→红锁曝光各拍 15 帧",
        "shape": "ap18",
        "frames": 15,
    },
    {
        "id": "M4_half_L",
        "order": 3,
        "title": "3. 黑卡 M4 (左半开)",
        "engrave": "L",
        "subtitle": "插一次卡 · 蓝→绿→红锁曝光各拍 5 帧",
        "shape": "half_L",
        "frames": 5,
    },
    {
        "id": "OPEN_end",
        "order": 4,
        "title": "4. 空槽复核 OPEN_end",
        "engrave": "无插片",
        "subtitle": "可选 8 秒 · 蓝→绿→红各 3 帧查屏漂",
        "shape": "open",
        "frames": 3,
    },
    {
        "id": "DARK",
        "order": 5,
        "title": "5. 收尾暗场 M8+黑布",
        "engrave": "M8",
        "subtitle": "屏切纯黑 · 按已锁三曝光各拍 10 帧暗场",
        "shape": "dark",
        "frames": 10,
    },
]


def render_live_jpg(arr: np.ndarray, exp_ms: float, color: str, stats: dict[str, Any], zones: dict[str, float], temp_c: float | None, dark_pedestal: float = 95.0) -> bytes:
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
            cv2.putText(full_col, txt, (zx - 22, zy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(full_col, txt, (zx - 22, zy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)

    c90 = net[cy - 45 : cy + 45, cx - 45 : cx + 45]
    c_hi = max(float(np.percentile(c90, 99.5)), 50.0)
    c_u8 = np.clip(c90 / c_hi * 255.0, 0, 255).astype(np.uint8)
    c_col = cv2.applyColorMap(cv2.resize(c_u8, (360, 360), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO)

    sep = np.full((360, 6, 3), 24, dtype=np.uint8)
    comb = np.hstack([full_col, sep, c_col])
    header = f"LIVE [{color}] {exp_ms:.0f}ms | T={temp_c}C | ctr={zones.get('center', 0)-dark_pedestal:.0f} p999={stats['p999']} sat={stats['sat4090']}"
    cv2.putText(comb, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(comb, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comb, "Center 90x90 (1:1 Micro-Images)", (496, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return encode_jpg(comb, quality=84)


class RGBPupilViewerApp:
    def __init__(
        self,
        out_root: pathlib.Path,
        port: int = 8768,
        black_level: float = 80.0,
        preview_exp_ms: float = 40.0,
        pitch_nom: int = 9,
        target_sn: str = "CFR24070002",
        force_ip: str = "192.168.102.12",
        *,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
    ):
        self.out_root = pathlib.Path(out_root)
        self.port = int(port)
        self.black_level = float(black_level)
        self.preview_exp_ms = float(preview_exp_ms)
        self.pitch_nom = int(pitch_nom)
        self.dark_pedestal = 95.0
        self.mock = bool(mock)

        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.screen_lock = threading.Lock()

        # Synced MacBook screen state
        self.screen_color = "BLUE"
        self.screen_seq = 1
        self.screen_ack_seq = 0
        self.screen_ack_color = ""
        self.screen_last_seen_ts = 0.0
        self.screen_fullscreen = False

        self.busy_action: str | None = None
        self.progress_msg: str = "就绪"
        self.last_error: str | None = None

        self.latest_jpg: bytes = b""
        self.latest_stats: dict[str, Any] = {}
        self.latest_zones: dict[str, float] = {}
        self.latest_temps: dict[str, Any] = {}
        self.motors: dict[str, Any] = crw.read_motors_readonly(mock=self.mock)

        sn_clean = str(target_sn or "").strip()
        if backend_factory is None and self.mock:
            mock_sn = sn_clean or "MOCK-MARS6500"
            backend_factory = lambda: MockCameraBackend(
                devices=[{"index": 1, "sn": mock_sn, "model_name": "MARS-6500-18GTM-TF (MOCK)"}],
                pixel_format="Mono12",
                shape=(1080, 1440),
                frame_delay_s=0.04,
            )

        self.sn = sn_clean or ("MOCK-MARS6500" if self.mock else "UNKNOWN")
        self.model = "MARS-6500"
        self.cam = CameraStreamWorker(
            backend_factory=backend_factory,
            mock=self.mock,
            serial=sn_clean or None,
            model_contains=None,
            allow_index_fallback=not bool(sn_clean),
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
        self.session_dir = self.out_root / f"expA_rgb_white_9x9_{ts}_{self.sn}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = {"locked_exp_ms": {}, "captures": [], "darks": []}
        self.m3_ref_master: np.ndarray | None = None
        self.completed_cards: dict[str, dict[str, Any]] = {}
        self.meta_header = {
            "model": self.model,
            "sn": self.sn,
            "black_level": float(self.black_level),
            "gain_db": 0.0,
            "reverse_xy": False,
            "motors_readonly": self.motors.get("motors", {}),
        }
        self.progress_msg = f"就绪 · 目录 {self.session_dir}"

    def _on_preview_frame(self, arr: np.ndarray, worker: CameraStreamWorker) -> dict[str, bytes] | None:
        if self.busy_action is not None:
            return None
        st = crw.fast_frame_stats(arr)
        zs = crw.zone_9_means(arr)
        temps = dict(worker.temp_info)
        jpg = render_live_jpg(arr, worker.exp_ms, self.screen_color, st, zs, temps.get("sensor_temp_c"), self.dark_pedestal)
        with self.lock:
            self.sn = worker.serial_number or self.sn
            self.model = worker.model_name or self.model
            self.latest_stats = st
            self.latest_zones = zs
            self.latest_temps = temps
            if jpg:
                self.latest_jpg = jpg
        return {"main": jpg} if jpg else None

    def _grab_clean_via_worker(
        self,
        exp_ms: float,
        n_frames: int,
        flush_frames: int = 2,
    ) -> tuple[list[np.ndarray], float, list[dict[str, Any]]]:
        with self.cam.lock:
            self.cam.pending_exp_ms = float(exp_ms)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            with self.cam.lock:
                if self.cam.pending_exp_ms is None:
                    break
                err = self.cam.last_error
            if not self.cam.connected:
                raise RuntimeError(err or "Camera disconnected during exposure switch")
            time.sleep(0.01)
        else:
            raise TimeoutError(f"Timed out switching exposure to {exp_ms} ms")

        self.cam.wait_fresh_frames(
            n_discard=max(1, int(flush_frames)),
            min_delay_s=0.0,
            timeout_s=max(6.0, exp_ms * 0.01 + 4.0),
        )
        res = self.cam.grab_raw_burst(
            n_frames=n_frames,
            timeout=max(12.0, n_frames * (exp_ms / 1000.0 + 1.5) + 5.0),
        )
        if not res["ok"]:
            raise RuntimeError(res.get("error") or f"Grab failed at exp={exp_ms}ms")
        exp_rb = round(float(res["exp_ms_per_frame"][0]), 3) if res.get("exp_ms_per_frame") else round(float(self.cam.exp_ms), 3)
        frames = [np.ascontiguousarray(f, dtype=np.uint16) for f in res["frames"]]
        ts_list = res.get("ts_list") or []
        fids = res.get("frame_ids") or []
        fmeta: list[dict[str, Any]] = []
        for fi in range(len(frames)):
            dt_ms = round((ts_list[fi] - ts_list[fi - 1]) * 1000.0, 2) if fi > 0 and fi < len(ts_list) else None
            fid = int(fids[fi]) if fi < len(fids) and fids[fi] is not None else fi
            fmeta.append({"index": fi, "dt_wall_ms": dt_ms, "frame_id": fid})
        return frames, exp_rb, fmeta

    def _auto_pick_open_exposure_worker(
        self,
        init_ms: float = 40.0,
        target_center_net: float = 2050.0,
        max_p999_raw: float = 3250.0,
        hot_px_tol: int = 20,
    ) -> tuple[float, dict[str, Any], float]:
        exp_try = crw.round_clean_exposure_ms(init_ms)
        for _ in range(5):
            frames, exp_rb, _ = self._grab_clean_via_worker(exp_try, n_frames=1, flush_frames=2)
            arr = frames[0]
            st = crw.fast_frame_stats(arr)
            zs = crw.zone_9_means(arr)
            ctr_net = max(10.0, float(zs["center"]) - self.dark_pedestal)
            p999_net = max(10.0, float(st["p999"]) - self.dark_pedestal)
            if st["sat4090"] > hot_px_tol or st["p999"] >= 3950:
                exp_try = crw.round_clean_exposure_ms(exp_rb * 0.45)
                continue
            scale_ctr = target_center_net / ctr_net
            scale_p999 = (max_p999_raw - self.dark_pedestal) / p999_net
            scale = min(scale_ctr, scale_p999)
            if 1750.0 <= ctr_net <= 2350.0 and st["p999"] <= max_p999_raw and st["sat4090"] <= hot_px_tol:
                return exp_rb, st, ctr_net
            cand = crw.round_clean_exposure_ms(exp_rb * max(0.25, min(4.0, scale)))
            if abs(cand - exp_rb) < 1.0:
                return exp_rb, st, ctr_net
            exp_try = cand
        frames, exp_rb, _ = self._grab_clean_via_worker(exp_try, n_frames=1, flush_frames=2)
        arr = frames[0]
        st = crw.fast_frame_stats(arr)
        zs = crw.zone_9_means(arr)
        ctr_net = float(zs["center"]) - self.dark_pedestal
        if st["sat4090"] > hot_px_tol and exp_rb > 2.0:
            exp_rb = crw.round_clean_exposure_ms(exp_rb * 0.75)
            frames, exp_rb, _ = self._grab_clean_via_worker(exp_rb, n_frames=1, flush_frames=2)
            arr = frames[0]
            st = crw.fast_frame_stats(arr)
            zs = crw.zone_9_means(arr)
            ctr_net = float(zs["center"]) - self.dark_pedestal
        return exp_rb, st, ctr_net

    def screen_state(self) -> dict[str, Any]:
        with self.screen_lock:
            now = time.time()
            connected = (now - self.screen_last_seen_ts) < 3.5
            spec = COLOR_SPECS.get(self.screen_color, COLOR_SPECS["BLUE"])
            return {
                "color": self.screen_color,
                "hex": spec["hex"],
                "label": spec["label"],
                "seq": self.screen_seq,
                "ack_seq": self.screen_ack_seq,
                "ack_color": self.screen_ack_color,
                "connected": connected,
                "fullscreen": self.screen_fullscreen,
                "age_s": round(now - self.screen_last_seen_ts, 2) if self.screen_last_seen_ts > 0 else None,
            }

    def record_screen_poll(self, fullscreen: bool | None = None) -> dict[str, Any]:
        with self.screen_lock:
            self.screen_last_seen_ts = time.time()
            if fullscreen is not None:
                self.screen_fullscreen = bool(fullscreen)
            spec = COLOR_SPECS.get(self.screen_color, COLOR_SPECS["BLUE"])
            return {
                "color": self.screen_color,
                "hex": spec["hex"],
                "label": spec["label"],
                "seq": self.screen_seq,
            }

    def record_screen_ack(self, seq: int, color: str, fullscreen: bool | None = None) -> None:
        with self.screen_lock:
            self.screen_last_seen_ts = time.time()
            if fullscreen is not None:
                self.screen_fullscreen = bool(fullscreen)
            if seq >= self.screen_ack_seq:
                self.screen_ack_seq = int(seq)
                self.screen_ack_color = str(color)

    def set_screen_color_and_wait(self, color: str, require_ack: bool = True, settle_s: float = 0.55, timeout_s: float = 6.0) -> bool:
        if color not in COLOR_SPECS:
            raise ValueError(f"Unknown color: {color}")
        with self.screen_lock:
            self.screen_color = color
            self.screen_seq += 1
            target_seq = self.screen_seq
            connected = (time.time() - self.screen_last_seen_ts) < 3.5

        if not require_ack:
            return connected
        if not connected:
            raise RuntimeError(f"MacBook 同步屏幕未连接（请在 MBA 打开 http://<P16Gen2-host>:{self.port}/screen 并全屏，或使用下方单色手动模式）")

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            with self.screen_lock:
                if self.screen_ack_seq >= target_seq and self.screen_ack_color == color:
                    break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"等待 MacBook 切换至 {color} 超时（请确认 MBA 浏览器前台全屏未休眠）")
        time.sleep(settle_s)
        return True

    def _restore_preview_stream(self) -> None:
        cur_col = self.screen_color
        exp_p = float(self.state.get("locked_exp_ms", {}).get(cur_col, self.preview_exp_ms))
        self.preview_exp_ms = exp_p
        self.cam.request_exposure(exp_p)

    def _capture_one_color_card(self, color: str, card: str, n_frames: int, auto_exp: bool) -> dict[str, Any]:
        if auto_exp:
            self.progress_msg = f"[{card}] {color} 自动寻曝光..."
            init_ms = float(self.state.get("locked_exp_ms", {}).get(color, COLOR_SPECS[color]["init_ms"]))
            exp_ms, st_p, ctr_net = self._auto_pick_open_exposure_worker(
                init_ms=init_ms,
                target_center_net=2050.0,
                max_p999_raw=3250.0,
            )
            self.state.setdefault("locked_exp_ms", {})[color] = exp_ms
        else:
            if color not in self.state.get("locked_exp_ms", {}):
                raise RuntimeError(f"尚未锁定 {color} 曝光，请先拍 1. 空槽全开 OPEN")
            exp_ms = float(self.state["locked_exp_ms"][color])

        self.progress_msg = f"[{card}] {color} @ {exp_ms:.0f} ms 采集 {n_frames} 帧..."
        t0 = crw.local_now_str()
        temps_b = self.cam.read_temps_fresh()
        frames, exp_rb, fmeta = self._grab_clean_via_worker(exp_ms, n_frames=n_frames, flush_frames=2)
        temps_a = self.cam.read_temps_fresh()

        exp_tag = f"{int(round(exp_rb)):04d}ms"
        sub_dir = self.session_dir / f"{color}_{card}_{exp_tag}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        acc = np.zeros_like(frames[0], dtype=np.float64)
        saved_frames = []
        frame_means = []
        for fi, arr in enumerate(frames):
            fpath = sub_dir / f"frame_{fi:02d}.tif"
            nbytes, sha = crw.write_tiff_u16_atomic(fpath, arr)
            st = crw.fast_frame_stats(arr)
            frame_means.append(float(st["mean"]))
            acc += arr.astype(np.float64)
            saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

        flk_pct = round(100.0 * (max(frame_means) - min(frame_means)) / max(float(np.mean(frame_means)) - self.dark_pedestal, 1.0), 3)
        master = (acc / len(frames)).astype(np.float32)
        np.save(sub_dir / "master_float32.npy", master)
        if "M3" in card.upper() and self.m3_ref_master is None:
            self.m3_ref_master = master

        st_m = crw.fast_frame_stats(np.round(master).astype(np.uint16))
        zs = crw.zone_9_means(master)
        qa_path = self.session_dir / f"qa_{color}_{card}_{exp_tag}.jpg"
        cm = crw.compute_folded_cell_and_qa(
            master, f"{color} {card}", exp_rb, st_m, zs,
            temps_a.get("sensor_temp_c"), qa_path, ref_centers_img=self.m3_ref_master,
            dark_pedestal=self.dark_pedestal, pitch_nom=self.pitch_nom,
        )

        # Also update live preview image right after each color finishes
        jpg = render_live_jpg(np.round(master).astype(np.uint16), exp_rb, color, st_m, zs, temps_a.get("sensor_temp_c"), self.dark_pedestal)
        if jpg:
            self.latest_jpg = jpg
            self.latest_stats = st_m
            self.latest_zones = zs
            self.latest_temps = temps_a

        rec = {
            "color": color,
            "card": card,
            "exp_tag": exp_tag,
            "exp_ms_target": exp_ms,
            "exp_ms_readback": exp_rb,
            "timestamp_local": t0,
            "timestamp_utc": crw.utc_now_iso(),
            "camera_model": self.model,
            "camera_sn": self.sn,
            "pixel_format": "Mono12",
            "black_level": float(self.black_level),
            "gain_db": 0.0,
            "reverse_xy": False,
            "temps_before": temps_b,
            "temps_after": temps_a,
            "motors_readonly": self.motors.get("motors", {}),
            "n_frames": len(frames),
            "flicker_pct": flk_pct,
            "master_stats": st_m,
            "zones_9": zs,
            "cell_metrics": cm,
            "qa_jpg": qa_path.name,
            "frames": saved_frames,
        }
        crw.write_json_atomic(sub_dir / "card_meta.json", rec)

        key = (color, card)
        self.state["captures"] = [c for c in self.state.get("captures", []) if (c["color"], c["card"]) != key]
        self.state["captures"].append({k: v for k, v in rec.items() if k != "frames"})
        crw.save_state_and_note(self.session_dir, self.state, self.meta_header)
        print(
            f"[SAVED] {color:5s} / {card:10s} @ {exp_rb:6.1f}ms ({len(frames):2d}f) | "
            f"T={temps_a.get('sensor_temp_c')}C | ctr_net={zs['center']-self.dark_pedestal:.0f} "
            f"p999={st_m['p999']} sat={st_m['sat4090']} flk={flk_pct:.2f}% | "
            f"crn/ctr={cm['corner_over_center']:.4f} L/R={cm['L_over_R']:.2f}",
            flush=True,
        )
        return rec

    def run_card_rgb_auto(self, card_id: str) -> dict[str, Any]:
        spec = next((c for c in CARD_STEPS if c["id"] == card_id), None)
        if spec is None:
            raise ValueError(f"Unknown card_id: {card_id}")

        with self.cap_lock:
            self.busy_action = card_id
            self.last_error = None
            try:
                if card_id == "DARK":
                    # Best-effort switch MBA to BLACK if connected
                    self.set_screen_color_and_wait("BLACK", require_ack=False)
                    time.sleep(0.5 if not self.mock else 0.05)
                    exp_list = sorted({float(v) for v in self.state.get("locked_exp_ms", {}).values()})
                    if not exp_list:
                        raise RuntimeError("尚未锁定任何颜色曝光，请先拍 OPEN")
                    dark_recs = []
                    for exp_ms in exp_list:
                        self.progress_msg = f"[DARK] {exp_ms:.0f} ms 采集 10 帧暗场..."
                        t0 = crw.local_now_str()
                        temps_b = self.cam.read_temps_fresh()
                        frames, exp_rb, fmeta = self._grab_clean_via_worker(exp_ms, n_frames=10, flush_frames=2)
                        temps_a = self.cam.read_temps_fresh()
                        exp_tag = f"{int(round(exp_rb)):04d}ms"
                        sub_dir = self.session_dir / f"DARK_{exp_tag}"
                        sub_dir.mkdir(parents=True, exist_ok=True)
                        acc = np.zeros_like(frames[0], dtype=np.float64)
                        saved_frames = []
                        n_zero_any = 0
                        for fi, arr in enumerate(frames):
                            fpath = sub_dir / f"frame_{fi:02d}.tif"
                            nbytes, sha = crw.write_tiff_u16_atomic(fpath, arr)
                            st = crw.fast_frame_stats(arr)
                            n_zero_any += st["n_zero"]
                            acc += arr.astype(np.float64)
                            saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})
                        master = (acc / len(frames)).astype(np.float32)
                        np.save(sub_dir / "master_dark_float32.npy", master)
                        st_m = crw.fast_frame_stats(np.round(master).astype(np.uint16))
                        zs = crw.zone_9_means(master)
                        rec = {
                            "exp_tag": exp_tag,
                            "exp_ms_target": exp_ms,
                            "exp_ms_readback": exp_rb,
                            "timestamp_local": t0,
                            "timestamp_utc": crw.utc_now_iso(),
                            "n_frames": len(frames),
                            "temps_before": temps_b,
                            "temps_after": temps_a,
                            "n_zero_any_frame": n_zero_any,
                            "master_stats": st_m,
                            "zones_9": zs,
                            "frames": saved_frames,
                        }
                        crw.write_json_atomic(sub_dir / "dark_meta.json", rec)
                        self.state["darks"] = [d for d in self.state.get("darks", []) if d["exp_tag"] != exp_tag]
                        self.state["darks"].append({k: v for k, v in rec.items() if k != "frames"})
                        dark_recs.append({"exp_ms": exp_rb, "mean": st_m["mean"], "n_zero": n_zero_any, "T": temps_a.get("sensor_temp_c")})
                        print(f"[DARK] {exp_tag} (10f) | T={temps_a.get('sensor_temp_c')}C | mean={st_m['mean']:.3f} n_zero={n_zero_any}", flush=True)
                    crw.save_state_and_note(self.session_dir, self.state, self.meta_header)
                    self.completed_cards["DARK"] = {"done_at": crw.local_now_str(), "darks": dark_recs}
                    self._restore_preview_stream()
                    self.progress_msg = f"暗场已完成（{len(exp_list)} 档曝光 × 10 帧）"
                    return {"ok": True, "card_id": card_id, "summary": self.completed_cards["DARK"]}

                # For OPEN, M3_ap18mm, M4_half_L, OPEN_end: cycle BLUE -> GREEN -> RED synced with MBA
                auto_exp = (card_id == "OPEN")
                n_frames = int(spec["frames"])
                per_color = []
                for color in RGB_ORDER:
                    self.progress_msg = f"[{card_id}] 正在将 MacBook 切至 {color}..."
                    self.set_screen_color_and_wait(color, require_ack=True)
                    rec = self._capture_one_color_card(color, card_id, n_frames=n_frames, auto_exp=auto_exp)
                    per_color.append({
                        "color": color,
                        "exp_ms": rec["exp_ms_readback"],
                        "ctr_net": round(rec["zones_9"]["center"] - self.dark_pedestal, 1),
                        "p999": rec["master_stats"]["p999"],
                        "sat": rec["master_stats"]["sat4090"],
                        "crn_ctr": rec["cell_metrics"]["corner_over_center"],
                        "L_R": rec["cell_metrics"]["L_over_R"],
                        "T": rec["temps_after"].get("sensor_temp_c"),
                    })
                self.completed_cards[card_id] = {"done_at": crw.local_now_str(), "colors": per_color}
                self._restore_preview_stream()
                self.progress_msg = f"已完成 {spec['title']}（蓝/绿/红三色全齐）"
                return {"ok": True, "card_id": card_id, "summary": self.completed_cards[card_id]}
            except Exception as e:
                self.last_error = str(e)
                self.progress_msg = f"出错: {e}"
                try:
                    self._restore_preview_stream()
                except Exception:
                    pass
                return {"ok": False, "error": str(e)}
            finally:
                self.busy_action = None

    def run_manual_single(self, color: str, card_id: str) -> dict[str, Any]:
        """Fallback manual single (color, card) capture if operator switches MBA screen manually."""
        spec = next((c for c in CARD_STEPS if c["id"] == card_id and card_id != "DARK"), None)
        if spec is None or color not in RGB_ORDER:
            raise ValueError(f"Invalid manual request: {color} / {card_id}")
        with self.cap_lock:
            self.busy_action = f"{color}_{card_id}"
            self.last_error = None
            try:
                self.set_screen_color_and_wait(color, require_ack=False)
                rec = self._capture_one_color_card(color, card_id, n_frames=int(spec["frames"]), auto_exp=(card_id == "OPEN"))
                self._restore_preview_stream()
                self.progress_msg = f"手动完成 {color} / {card_id} ({rec['exp_ms_readback']:.0f} ms)"
                return {"ok": True, "color": color, "card_id": card_id, "exp_ms": rec["exp_ms_readback"]}
            except Exception as e:
                self.last_error = str(e)
                self.progress_msg = f"出错: {e}"
                try:
                    self._restore_preview_stream()
                except Exception:
                    pass
                return {"ok": False, "error": str(e)}
            finally:
                self.busy_action = None

    def status_dict(self) -> dict[str, Any]:
        with self.lock:
            temps = dict(self.latest_temps) if self.latest_temps else dict(self.cam.temp_info)
            stats = dict(self.latest_stats)
            zones = dict(self.latest_zones)
        # Build per-(color, card) detailed summary map for the 3x3 matrix UI
        pair_info: dict[str, dict[str, Any]] = {}
        for c in self.state.get("captures", []):
            k = f"{c['color']}_{c['card']}"
            pair_info[k] = {
                "exp_ms": c["exp_ms_readback"],
                "n_frames": c["n_frames"],
                "ctr_net": round(c["zones_9"]["center"] - self.dark_pedestal, 0),
                "p999": c["master_stats"]["p999"],
                "sat": c["master_stats"]["sat4090"],
                "crn_ctr": c["cell_metrics"]["corner_over_center"],
                "L_R": c["cell_metrics"]["L_over_R"],
                "T": c["temps_after"].get("sensor_temp_c"),
            }
        dark_list = [
            {
                "exp_ms": d["exp_ms_readback"],
                "mean": round(d["master_stats"]["mean"], 2),
                "n_zero": d["n_zero_any_frame"],
                "T": d["temps_after"].get("sensor_temp_c"),
            }
            for d in self.state.get("darks", [])
        ]
        return {
            "ok": True,
            "camera_model": self.model,
            "camera_sn": self.sn,
            "session_dir": str(self.session_dir),
            "preview_exp_ms": self.preview_exp_ms,
            "busy_action": self.busy_action,
            "progress_msg": self.progress_msg,
            "last_error": self.last_error,
            "temps": temps,
            "stats": stats,
            "zones": zones,
            "motors": self.motors.get("motors", {}),
            "screen": self.screen_state(),
            "locked_exp_ms": self.state.get("locked_exp_ms", {}),
            "completed_cards": self.completed_cards,
            "done_pairs": list(pair_info.keys()),
            "pair_info": pair_info,
            "darks": dark_list,
            "cards": CARD_STEPS,
        }

    def close(self) -> None:
        self.cam.shutdown()


def build_control_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>实验 A · 三色纯屏光瞳白场采图 (MARS-6500 9×9)</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: #101620; color: #e6edf3; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: #171f2e; border-bottom: 1px solid #293548; gap: 10px;
  }
  .title { font-size: 16.5px; font-weight: 700; color: #f8fafc; }
  .meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12.5px; }
  .pill { background: #222e42; padding: 4px 10px; border-radius: 999px; color: #cfe2ff; font-weight: 600; }
  .pill.ok { background: #143d2b; color: #6ee7b7; }
  .pill.busy { background: #4a310c; color: #fcd34d; }
  .btn-stop {
    background: #3a1d24; color: #fca5a5; border: 1px solid #7f1d1d; padding: 6px 12px;
    border-radius: 7px; cursor: pointer; font-size: 12.5px; font-weight: 600;
  }
  .btn-stop:hover { background: #5a202c; }
  .main { display: grid; grid-template-columns: 0.96fr 1.34fr; gap: 15px; padding: 14px 18px; max-width: 1640px; margin: 0 auto; }
  @media (max-width: 1120px) { .main { grid-template-columns: 1fr; } }
  .panel { background: #171f2e; border: 1px solid #263247; border-radius: 10px; padding: 12px; }
  .live-img { width: 100%; border-radius: 6px; background: #0a0e15; display: block; border: 1px solid #263247; }
  .bar {
    margin-top: 9px; padding: 8px 11px; border-radius: 7px; background: #0f1520;
    border: 1px solid #263247; font-size: 13px; color: #cbd8ea; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .hint { margin-top: 10px; font-size: 12.5px; color: #94a8c4; line-height: 1.6; }
  .rows { display: flex; flex-direction: column; gap: 10px; }
  .card-row {
    display: grid; grid-template-columns: 138px 1fr; gap: 10px; align-items: center;
    background: #131b29; border: 1px solid #263348; border-radius: 10px; padding: 9px 10px;
  }
  .card-id { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 3px; }
  .card-svg { width: 64px; height: 72px; display: block; }
  .card-name { font-size: 13.5px; font-weight: 700; color: #f8fafc; line-height: 1.2; }
  .card-note { font-size: 11px; color: #94a8c4; line-height: 1.25; }
  .col-btns { display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; }
  .shot-btn {
    border: 2px solid #334155; border-radius: 9px; padding: 10px 8px; cursor: pointer;
    color: #f8fafc; text-align: center; transition: all 0.14s ease;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
    min-height: 82px;
  }
  .shot-btn.blue { background: #142548; border-color: #2563eb; }
  .shot-btn.green { background: #113123; border-color: #16a34a; }
  .shot-btn.red { background: #3b171b; border-color: #dc2626; }
  .shot-btn.dark { background: #1b2434; border-color: #64748b; grid-column: span 3; min-height: 68px; }
  .shot-btn:hover:not(:disabled) { filter: brightness(1.18); transform: translateY(-1px); }
  .shot-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .shot-btn.done { border-color: #22c55e; box-shadow: inset 0 0 0 1px rgba(34,197,94,0.45); }
  .shot-btn.busy { border-color: #f59e0b; background: #3b2a0e; }
  .shot-btn.next { box-shadow: 0 0 0 3px rgba(56,189,248,0.45); }
  .shot-top { font-size: 13.5px; font-weight: 700; }
  .shot-sub { font-size: 11.5px; color: #cbd5e1; }
  .shot-badge {
    font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
    background: rgba(0,0,0,0.38); color: #e2e8f0; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .shot-btn.done .shot-badge { background: #166534; color: #dcfce7; }
  .shot-btn.busy .shot-badge { background: #b45309; color: #fef3c7; }
  .shot-btn.next .shot-badge { background: #0284c7; color: #e0f2fe; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title">实验 A · 三色纯屏白场采图 · <span id="camSn">MARS-6500</span></div>
    <div class="meta">
      <span class="pill" id="progPill">0 / 9 组已完成</span>
      <span class="pill" id="expPill">锁定曝光: 未定</span>
      <span class="pill" id="tempPill">T_sen: -- °C</span>
      <span class="pill" id="motorPill">zoom/focus: --</span>
      <button class="btn-stop" onclick="shutdownServer()">拍完关闭并释放相机</button>
    </div>
  </div>

  <div class="main">
    <div class="panel">
      <img id="liveImg" class="live-img" src="/snap/live.jpg" alt="live">
      <div class="bar">
        <span id="msgText">加载中...</span>
        <span id="errText" style="color:#fca5a5;"></span>
      </div>
      <div class="hint">
        <b>推荐节奏（只换 3 次卡 + 1 次暗场盖，消除重插刀口误差）：</b><br>
        1. MacBook 打开下载里的 <code>rgb_screen_calibrator.html</code>，关原彩显示/夜览/自动亮度、亮度锁 80–100%，按 <b>F</b> 全屏贴镜口。<br>
        2. <b>第 1 行（空槽 OPEN）</b>：MacBook 依次按 <b>1 蓝 → 2 绿 → 3 红</b>，每切一色点对应按钮，自动寻最佳无饱和曝光并锁死。<br>
        3. <b>第 2 行（黑卡 M3 Ø18）</b>：插一次黑 M3，MacBook 依次按 <b>1 → 2 → 3</b> 点三下（各 15 帧）。<br>
        4. <b>第 3 行（黑卡 M4 左半开 L）</b>：换一次黑 M4，MacBook 依次按 <b>1 → 2 → 3</b> 点三下（各 5 帧）。<br>
        5. <b>第 4 行（收尾暗场）</b>：拔掉黑卡（可选先点 OPEN_end 复核），盖上 M8 + 黑布（MacBook 按 <b>0</b> 切黑），一键按已锁三曝光各补 10 帧同温暗场。
      </div>
    </div>

    <div class="panel">
      <div id="rowsBox" class="rows"></div>
    </div>
  </div>

<script>
function cardSvg(shape, engrave) {
  let cutout = '';
  if (shape === 'open') {
    cutout = '<circle cx="55" cy="66" r="37" fill="#0b1220" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 3"/>';
  } else if (shape === 'ap18') {
    cutout = '<circle cx="55" cy="66" r="9.5" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>';
  } else if (shape === 'half_L') {
    cutout = '<path d="M55,29 A37,37 0 0,0 55,103 Z" fill="#f8fafc"/>';
  } else if (shape === 'dark') {
    cutout = '<circle cx="55" cy="66" r="24" fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3"/><text x="55" y="70" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700">DARK</text>';
  }
  const bladeFill = shape === 'open' ? '#162033' : (shape === 'dark' ? '#1e3a5f' : '#0f172a');
  return `<svg class="card-svg" viewBox="0 0 110 122">
    <rect x="9" y="6" width="92" height="10" rx="2.5" fill="#334155" stroke="#64748b" stroke-width="1"/>
    <text x="55" y="14" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-weight="700">${engrave}</text>
    <rect x="12" y="16" width="86" height="98" rx="4" fill="${bladeFill}" stroke="#475569" stroke-width="1.5"/>
    ${cutout}
  </svg>`;
}

const COLS = [
  { id: 'BLUE',  cls: 'blue',  key: '1', name: '纯蓝 #0000FF' },
  { id: 'GREEN', cls: 'green', key: '2', name: '纯绿 #00FF00' },
  { id: 'RED',   cls: 'red',   key: '3', name: '纯红 #FF0000' },
];

const ROWS = [
  { id: 'OPEN',      title: '1. 空槽 OPEN',      engrave: '无插片', shape: 'open',   note: '自动寻曝光并锁死 · 5 帧', frames: 5,  required: true },
  { id: 'M3_ap18mm', title: '2. 黑卡 M3 (Ø18)',  engrave: '18',    shape: 'ap18',   note: '锁曝光不饱和叠加 · 15 帧', frames: 15, required: true },
  { id: 'M4_half_L', title: '3. 黑卡 M4 (左开)', engrave: 'L',     shape: 'half_L', note: '锁曝光测半瞳谷底 · 5 帧', frames: 5,  required: true },
  { id: 'DARK',      title: '4. 同温暗场',        engrave: 'M8',    shape: 'dark',   note: '盖 M8 + 黑布 · 按已锁曝光各 10 帧', frames: 10, required: true },
  { id: 'OPEN_end',  title: '可选 · OPEN_end',    engrave: '无插片', shape: 'open',   note: '拔卡后查屏亮漂移 · 3 帧', frames: 3,  required: false },
];

async function shootCell(color, cardId) {
  const res = await fetch('/api/capture_manual', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({color, card_id: cardId})
  });
  const j = await res.json();
  if (!j.ok) alert('采集提示: ' + (j.error || '未知错误'));
  pollStatus();
}

async function shootDark() {
  const res = await fetch('/api/capture_card', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({card_id: 'DARK'})
  });
  const j = await res.json();
  if (!j.ok) alert('暗场采集提示: ' + (j.error || '未知错误'));
  pollStatus();
}

async function shutdownServer() {
  if (!confirm('确认已拍完并关闭 Viewer 释放相机？')) return;
  await fetch('/api/shutdown', {method: 'POST'});
  document.getElementById('msgText').textContent = 'Viewer 已关闭，相机句柄已释放。';
}

function render(s) {
  document.getElementById('camSn').textContent = `${s.camera_model} (${s.camera_sn})`;
  const pinfo = s.pair_info || {};
  const coreKeys = [];
  for (const r of ['OPEN','M3_ap18mm','M4_half_L']) for (const c of COLS) coreKeys.push(`${c.id}_${r}`);
  const coreDone = coreKeys.filter(k => Boolean(pinfo[k])).length;
  const prog = document.getElementById('progPill');
  prog.textContent = `${coreDone} / 9 组 + ${(s.darks || []).length} 档暗场`;
  prog.className = 'pill ' + (coreDone === 9 && (s.darks || []).length > 0 ? 'ok' : (s.busy_action ? 'busy' : ''));

  const exps = s.locked_exp_ms || {};
  const expStr = COLS.map(c => `${c.id[0]}:${exps[c.id] ? Math.round(exps[c.id])+'ms' : '--'}`).join(' / ');
  document.getElementById('expPill').textContent = '锁定曝光: ' + expStr;
  document.getElementById('tempPill').textContent = `T_sen: ${s.temps && s.temps.sensor_temp_c !== null && s.temps.sensor_temp_c !== undefined ? s.temps.sensor_temp_c : '--'} °C`;
  if (s.motors && s.motors.zoom && s.motors.focus) {
    document.getElementById('motorPill').textContent = `z=${s.motors.zoom.pos} f=${s.motors.focus.pos}`;
  }
  document.getElementById('msgText').textContent = s.progress_msg || '';
  document.getElementById('errText').textContent = s.last_error || '';

  // Determine next suggested step in core sequence
  let nextKey = null;
  for (const k of coreKeys) {
    if (!pinfo[k]) { nextKey = k; break; }
  }
  if (!nextKey && (s.darks || []).length === 0) nextKey = 'DARK';

  const box = document.getElementById('rowsBox');
  box.innerHTML = ROWS.map(row => {
    if (row.id === 'DARK') {
      const isBusy = s.busy_action === 'DARK';
      const darks = s.darks || [];
      const lockedN = Object.keys(exps).length;
      const isDone = darks.length > 0 && darks.length >= Math.max(1, new Set(Object.values(exps)).size);
      const isNext = !s.busy_action && nextKey === 'DARK';
      const cls = isBusy ? 'busy' : (isDone ? 'done' : (isNext ? 'next' : ''));
      const disabled = Boolean(s.busy_action) || lockedN === 0;
      const badge = isBusy ? '暗场采集中...' : (isDone ? `已完成 (${darks.map(d => Math.round(d.exp_ms)+'ms:'+d.mean).join(' | ')})` : (lockedN === 0 ? '请先完成 OPEN 锁定曝光' : '盖好 M8+黑布 后点此一键全采'));
      return `<div class="card-row">
        <div class="card-id">${cardSvg(row.shape, row.engrave)}<div class="card-name">${row.title}</div><div class="card-note">${row.note}</div></div>
        <div class="col-btns">
          <button class="shot-btn dark ${cls}" ${disabled ? 'disabled' : ''} onclick="shootDark()">
            <div class="shot-top">一键采集全部已锁曝光的同温暗场（每档 10 帧）</div>
            <div class="shot-sub">MacBook 先按 0 切纯黑，装上 M8 暗场盖并罩黑布</div>
            <div class="shot-badge">${badge}</div>
          </button>
        </div>
      </div>`;
    }

    const btns = COLS.map(col => {
      const k = `${col.id}_${row.id}`;
      const info = pinfo[k];
      const isBusy = s.busy_action === k;
      const isDone = Boolean(info);
      const isNext = !s.busy_action && nextKey === k;
      const needOpen = (row.id !== 'OPEN' && !exps[col.id]);
      const disabled = Boolean(s.busy_action) || needOpen;
      const cls = isBusy ? 'busy' : (isDone ? 'done' : (isNext ? 'next' : ''));
      let badge = '待拍摄';
      if (isBusy) badge = '采集中...';
      else if (isDone) badge = `✓ ${Math.round(info.exp_ms)}ms · ctr=${Math.round(info.ctr_net)} · sat=${info.sat}`;
      else if (needOpen) badge = '先拍同色 OPEN';
      else if (isNext) badge = `下一步 · MBA 按 ${col.key}`;
      const subTxt = row.id === 'OPEN'
        ? `MBA 按 ${col.key} · 自动曝光 × ${row.frames} 帧`
        : `MBA 按 ${col.key} · 锁 ${exps[col.id] ? Math.round(exps[col.id])+'ms' : '--'} × ${row.frames} 帧`;
      return `<button class="shot-btn ${col.cls} ${cls}" ${disabled ? 'disabled' : ''} onclick="shootCell('${col.id}','${row.id}')">
        <div class="shot-top">${col.name}</div>
        <div class="shot-sub">${subTxt}</div>
        <div class="shot-badge">${badge}</div>
      </button>`;
    }).join('');

    return `<div class="card-row">
      <div class="card-id">${cardSvg(row.shape, row.engrave)}<div class="card-name">${row.title}</div><div class="card-note">${row.note}</div></div>
      <div class="col-btns">${btns}</div>
    </div>`;
  }).join('');
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    if (r.ok) render(await r.json());
  } catch (_) {}
}

function refreshLive() {
  document.getElementById('liveImg').src = '/snap/live.jpg?t=' + Date.now();
}

pollStatus();
setInterval(pollStatus, 900);
setInterval(refreshLive, 700);
</script>
</body>
</html>
"""


def build_screen_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MacBook 纯色同步屏（实验 A）</title>
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #0000FF;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
    user-select: none; -webkit-user-select: none;
  }
  body.hide-cursor { cursor: none; }
  #hud {
    position: fixed; left: 50%; top: 28px; transform: translateX(-50%);
    background: rgba(15, 18, 26, 0.88); color: #f1f5f9;
    border: 1px solid rgba(255,255,255,0.25); border-radius: 12px;
    padding: 16px 22px; max-width: 620px; width: calc(100% - 40px);
    text-align: center; transition: opacity 0.2s ease;
  }
  #hud.hidden { opacity: 0; pointer-events: none; }
  .big { font-size: 18px; font-weight: 700; margin-bottom: 8px; }
  .sub { font-size: 13px; color: #cbd5e1; line-height: 1.55; margin-bottom: 12px; }
  .btn {
    background: #2563eb; color: #fff; border: none; border-radius: 8px;
    padding: 10px 20px; font-size: 15px; font-weight: 700; cursor: pointer;
  }
</style>
</head>
<body>
  <div id="hud">
    <div class="big" id="lbl">已连接 P16Gen2 · 等待全屏</div>
    <div class="sub">
      请关闭 MacBook 原彩显示 (True Tone)、夜览与自动亮度，屏幕亮度锁定 80–100%。<br>
      点击下方按钮或按 <b>F</b> 进入全屏后，提示框与鼠标将立即彻底消失，由 P16Gen2 自动切蓝 / 绿 / 红 / 黑。
    </div>
    <button class="btn" onclick="enterFs()">点击进入全屏纯色同步模式 (F)</button>
  </div>
<script>
let lastSeq = -1;
let manualOverride = false;
const hud = document.getElementById('hud');
const lbl = document.getElementById('lbl');

function isFs() {
  return Boolean(document.fullscreenElement || document.webkitFullscreenElement);
}

function updateHudVis() {
  if (isFs()) {
    hud.classList.add('hidden');
    document.body.classList.add('hide-cursor');
  } else {
    hud.classList.remove('hidden');
    document.body.classList.remove('hide-cursor');
  }
}

function enterFs() {
  const el = document.documentElement;
  const fn = el.requestFullscreen || el.webkitRequestFullscreen;
  if (fn) Promise.resolve(fn.call(el)).then(updateHudVis).catch(() => {});
}

function applyColor(hex, label, seq, color) {
  document.documentElement.style.background = hex;
  document.body.style.background = hex;
  lbl.textContent = label + ' (已同步)';
  // Wait 2 animation frames so display compositor has definitely presented the new color before ACKing
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      fetch('/api/screen_ack', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({seq, color, fullscreen: isFs()})
      }).catch(() => {});
    });
  });
}

async function poll() {
  if (manualOverride) return;
  try {
    const r = await fetch('/api/screen?fs=' + (isFs() ? '1' : '0'), {cache: 'no-store'});
    if (!r.ok) return;
    const j = await r.json();
    if (j.seq !== lastSeq) {
      lastSeq = j.seq;
      applyColor(j.hex, j.label, j.seq, j.color);
    }
  } catch (_) {}
}

document.addEventListener('fullscreenchange', updateHudVis);
document.addEventListener('webkitfullscreenchange', updateHudVis);
document.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k === 'f') { e.preventDefault(); enterFs(); }
  else if (k === 'h') {
    hud.classList.toggle('hidden');
    document.body.classList.toggle('hide-cursor');
  }
});

updateHudVis();
poll();
setInterval(poll, 180);
</script>
</body>
</html>
"""


def create_http_server(
    app: RGBPupilViewerApp,
    host: str = "0.0.0.0",
    port: int = 8768,
) -> ThreadingHTTPServer:
    ctrl_bytes = build_control_html().encode("utf-8")
    scr_bytes = build_screen_html().encode("utf-8")

    def _get_api_screen(h) -> None:
        qs = parse_query_params(h)
        fs_vals = qs.get("fs", [])
        fs = True if "1" in fs_vals else (False if "0" in fs_vals else None)
        send_json(h, app.record_screen_poll(fs))

    def _get_live_jpg(h) -> None:
        with app.lock:
            jpg = app.latest_jpg
        if not jpg:
            _, jpg = app.cam.get_preview("main")
        send_jpg(h, jpg)

    def _post_screen_ack(h, req: dict[str, Any]) -> None:
        try:
            seq = int(req.get("seq", 0))
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)
            return
        app.record_screen_ack(seq, str(req.get("color", "")), req.get("fullscreen"))
        send_json(h, {"ok": True})

    def _post_set_screen(h, req: dict[str, Any]) -> None:
        col = str(req.get("color", "BLUE")).upper()
        try:
            app.set_screen_color_and_wait(col, require_ack=False)
            send_json(h, {"ok": True})
        except Exception as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)

    def _post_capture_card(h, req: dict[str, Any]) -> None:
        if app.cap_lock.locked() or app.busy_action is not None:
            send_json(h, {"ok": False, "error": "Camera busy"}, code=409)
            return
        try:
            res = app.run_card_rgb_auto(str(req.get("card_id", "")))
            send_json(h, res, code=200 if res.get("ok") else 400)
        except ValueError as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)

    def _post_capture_manual(h, req: dict[str, Any]) -> None:
        if app.cap_lock.locked() or app.busy_action is not None:
            send_json(h, {"ok": False, "error": "Camera busy"}, code=409)
            return
        try:
            res = app.run_manual_single(str(req.get("color", "")).upper(), str(req.get("card_id", "")))
            send_json(h, res, code=200 if res.get("ok") else 400)
        except ValueError as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400)

    get_routes = {
        "/": lambda h: send_html(h, ctrl_bytes),
        "/index.html": lambda h: send_html(h, ctrl_bytes),
        "/screen": lambda h: send_html(h, scr_bytes),
        "/screen.html": lambda h: send_html(h, scr_bytes),
        "/api/screen": _get_api_screen,
        "/api/status": lambda h: send_json(h, app.status_dict()),
        "/snap/live.jpg": _get_live_jpg,
    }
    post_routes = {
        "/api/screen_ack": _post_screen_ack,
        "/api/set_screen": _post_set_screen,
        "/api/capture_card": _post_capture_card,
        "/api/capture_manual": _post_capture_manual,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Synced Experiment A RGB Pupil White-Field Viewer")
    parser.add_argument("--out-root", type=str, default="D:\\")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--preview-exp-ms", type=float, default=40.0)
    parser.add_argument("--mla-pitch", type=int, default=9)
    parser.add_argument("--target-sn", type=str, default="CFR24070002")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    parser.add_argument("--mock", action="store_true", help="Run offline with synthetic camera/rig")
    args = parser.parse_args()

    app = RGBPupilViewerApp(
        out_root=pathlib.Path(args.out_root),
        port=args.port,
        black_level=args.black_level,
        preview_exp_ms=args.preview_exp_ms,
        pitch_nom=args.mla_pitch,
        target_sn=args.target_sn,
        force_ip=args.force_ip,
        mock=args.mock,
    )
    httpd = create_http_server(app, "0.0.0.0", args.port)
    print(f"[rgb-viewer] Control: http://127.0.0.1:{args.port}/ | MBA screen: http://<P16Gen2-host>:{args.port}/screen | session={app.session_dir}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
