"""Minimalist Real-Time USAF MTF & Perception Range Viewer for MARS-6500 9x9 + Titan M1-R LiDAR.

Designed as the Indicator 1.3 companion to b1_9x9_ranging_viewer.py (Indicator 1.4):
  - Identical clean light-mode desktop aesthetic for seamless OBS recording & dual-indicator video.
  - Explicitly binds MARS-6500 9x9 (SN: CFR24070002), Mono12, BL=80, Gain=0 dB, upright flip180=False,
    using calibrated microlens lattice, paired white flat-field, and matched exposure dark master.
  - Floor-aware pure-APD2 3D LiDAR plane distance for the low-mounted 1200x1200 mm aluminum USAF board.
  - CAD-template NCC + 2D ECC registration + 45-view 4x physical light-field digital refocusing
    + exact Test-Outline §3.4.1.2 / §3.4.3 linear Michelson MTF on Table-9 elements (-6-5/-6-4/-6-3).
  - Live growing MTF-vs-Distance curve with MTF = 0.2 threshold, live valid range counter (>= 10 m),
    Table-10 live table, click-on-preview target hint fallback, and zero-loss Mono12 RAW archiving.
"""
from __future__ import annotations

import argparse
import csv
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
import tifffile

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

import b1_9x9_core as b1core  # noqa: E402
import b1_9x9_ranging_viewer as b1v  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
import usaf_9x9_core as ucore  # noqa: E402
from lf_common.camera import CameraBackend  # noqa: E402
from lf_common.io import write_capture_note, write_json_atomic  # noqa: E402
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

DEFAULT_OUT_DIR = pathlib.Path(r"D:\20261204_m9_4f_100m_usaf")
DEFAULT_CALIB_PATH = pathlib.Path(r"D:\20261203_m9_4f_accept_calib\calib_9x9_b1_frozen.json")
DEFAULT_WHITE_PATH = pathlib.Path(r"D:\20261203_m9_4f_accept_calib\white_paired\white_net_f32.npy")
DEFAULT_CENTERS_PATH = pathlib.Path(r"D:\20261203_m9_4f_accept_calib\white_paired\mla_centers_refined.npy")
TABLE10_FIELDS = [
    "id", "time_local", "usaf_id", "mtf", "mtf_h", "mtf_v", "mtf_center_baseline",
    "z_ref_m", "ref_source", "img_lp_mm", "nearest_10_usaf_id", "best_slope", "ncc",
    "roi_sat_px", "board_sat_px", "lidar_rms_mm", "status_tag", "measurement_valid", "raw_dir",
]


def _lidar_points(result: dict[str, Any]) -> dict[str, np.ndarray]:
    frames = [np.frombuffer(buf, dtype=llv.NEUV_DTYPE) for buf in result["frames"]]
    chunks = [fr[fr["z"] > 0] for fr in frames]
    points = np.concatenate(chunks)
    return {
        "x_mm": points["x"], "y_mm": points["y"], "z_mm": points["z"],
        "apd_id": points["apd_id"], "row": points["row"], "col": points["col"],
        "intensity": points["intensity"],
        "frame_idx": np.repeat(np.arange(len(chunks), dtype=np.int16), [len(fr) for fr in chunks]),
        "frame_timestamps": np.asarray(result["t_frames_unix"], dtype=np.float64),
        "frame_seqs": np.asarray(result["frame_seqs"], dtype=np.int64),
        "frame_ids": np.asarray(result["frame_ids"], dtype=np.int64),
    }


class UsafMtfApp:
    def __init__(
        self,
        out_dir: pathlib.Path,
        exp_ms: int = 30,
        lidar_frames: int = 3,
        lidar_power: int = 45,
        centers_path: pathlib.Path | None = None,
        dark_dir: pathlib.Path | None = None,
        white_path: pathlib.Path | None = None,
        calib_path: pathlib.Path | None = None,
        spec_path: pathlib.Path | None = None,
        tmpl_path: pathlib.Path | None = None,
        f_mla_px: float = ucore.DEFAULT_F_MLA_PX,
        eval_mode: bool = False,
        default_mode: str = "steady5",
        use_lidar: bool = True,
        mock: bool = False,
        backend_factory: Callable[[], CameraBackend] | None = None,
        shared_cam: b1v.Camera9x9Worker | None = None,
        shared_lidar: llv.LidarWorker | None = None,
        shared_cap_lock: threading.Lock | None = None,
    ):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lidar_frames = int(lidar_frames)
        self.f_mla_px = float(f_mla_px)
        self.eval_mode = bool(eval_mode)
        self.default_mode = str(default_mode or "steady5")
        self.use_lidar = bool(use_lidar)
        self.mock = bool(mock)
        self._owns_cam = shared_cam is None
        self._owns_lidar = shared_lidar is None

        self.lock = threading.Lock()
        self.cap_lock = shared_cap_lock if shared_cap_lock is not None else threading.Lock()
        self.busy = False
        self.last_error = ""
        self.click_hint_xy: tuple[float, float] | None = None

        self.spec, self.tmpl_u8 = ucore.load_usaf_spec(spec_path, tmpl_path)

        # Load frozen calibration (used only as refocus slope prior s0 = A/Z + C, optional)
        cp = pathlib.Path(calib_path) if calib_path else (DEFAULT_CALIB_PATH if DEFAULT_CALIB_PATH.is_file() else None)
        self.calib: dict[str, Any] | None = json.loads(cp.read_text(encoding="utf-8")) if (cp and cp.is_file()) else None
        self.calib_path = cp

        # Optical lattice, dark master, paired white flat-field
        cnp = pathlib.Path(centers_path) if centers_path else (DEFAULT_CENTERS_PATH if DEFAULT_CENTERS_PATH.is_file() else b1v.DEFAULT_CENTERS_PATH)
        self.centers_path = cnp
        self.centers_calibrated = cnp.is_file()
        if self.centers_calibrated:
            self.lat = b1core.Lattice9x9(np.load(cnp), flip180=False)
        else:
            if self.mock:
                ys = np.arange(4, 540, 9, dtype=np.float32)
                xs = np.arange(4, 720, 9, dtype=np.float32)
            else:
                ys = np.arange(10.5, 6985.0, 9.0085, dtype=np.float32)
                xs = np.arange(14.5, 9330.0, 9.0085, dtype=np.float32)
            gy, gx_a = np.meshgrid(ys, xs, indexing="ij")
            self.lat = b1core.Lattice9x9(np.stack([gy, gx_a], axis=-1), flip180=False)

        self.dark_dir = pathlib.Path(dark_dir) if dark_dir else b1v.DEFAULT_DARK_DIR
        self._dark_cache: dict[int, tuple[np.ndarray | float, str]] = {}
        self.dark_f32, self.dark_src = self._get_dark_cached(exp_ms)

        wp = pathlib.Path(white_path) if white_path else (DEFAULT_WHITE_PATH if DEFAULT_WHITE_PATH.is_file() else None)
        self.white_path = wp
        self.white_net_f32: np.ndarray | None = None
        if wp and wp.is_file():
            if wp.suffix.lower() == ".npy":
                self.white_net_f32 = np.load(wp).astype(np.float32)
            else:
                im = cv2.imdecode(np.fromfile(wp, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim != 2:
                    raise ValueError(f"Invalid monochrome white reference: {wp}")
                self.white_net_f32 = np.where(im < 4090, im.astype(np.float32) - self.dark_f32, 0.0)

        self.motors_info = llv.read_motors_readonly(mock=self.mock)
        self.records: list[dict[str, Any]] = []
        self._load_existing_records()
        self._save_records_and_exports()
        self._write_capture_note(exp_ms)

        if shared_cam is not None:
            self.cam = shared_cam
        else:
            self.cam = b1v.Camera9x9Worker(
                exp_ms=exp_ms,
                sn=b1v.CAM_SN,
                auto_start=True,
                mock=self.mock,
                backend_factory=backend_factory,
                preview_maps=(self.lat.cx, self.lat.cy),
            )
        if shared_lidar is not None:
            self.lidar = shared_lidar
        else:
            self.lidar = (
                llv.LidarWorker(init_power=lidar_power, depth_max_m=125.0, auto_start=True, mock=self.mock)
                if self.use_lidar
                else None
            )

    def _get_dark_cached(self, exp_ms: int) -> tuple[np.ndarray | float, str]:
        k = int(exp_ms)
        if k not in self._dark_cache:
            self._dark_cache[k] = b1v._find_best_dark_master(self.dark_dir, k)
        return self._dark_cache[k]

    def _write_capture_note(self, exp_ms: int) -> None:
        p = self.out_dir / "capture_note.txt"
        if p.is_file():
            return
        extra = [
            "Task: Indicator 1.3 Far-Field Light-Field Perception Range (USAF-1951 MTF)",
            f"Target: {self.spec.get('board_name', 'DFvision 1200x1200mm Aluminum USAF-1951')}",
            f"Exposure_init_ms: {exp_ms}",
            "MLA: 9x9 (chrome=true, flip180=False)",
            "Lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (EM diaphragm locked open F2.8, VR unpowered)",
            f"Motors_start: {json.dumps(self.motors_info, ensure_ascii=False)}",
            f"Dark_ref: {self.dark_src}",
            f"White_ref: {self.white_path or 'none'}",
            f"Centers_ref: {self.centers_path if self.centers_calibrated else 'nominal'}",
            f"F_mla_px: {self.f_mla_px}",
        ]
        write_capture_note(
            p,
            session=self.out_dir.name,
            camera_model="MARS-6500-18GTM-TF",
            camera_sn=b1v.CAM_SN,
            pixel_format="Mono12",
            gain_db=0.0,
            black_level_sdk_units=80.0,
            lens_mla_moved="unchanged",
            extra_lines=extra,
        )

    def _load_existing_records(self) -> None:
        rp = self.out_dir / "records.json"
        if rp.is_file():
            self.records = json.loads(rp.read_text(encoding="utf-8-sig"))

    def _save_records_and_exports(self, records: list[dict[str, Any]] | None = None) -> None:
        if records is not None:
            write_json_atomic(self.out_dir / "records.json", records, allow_nan=False)
            self.records = records
        try:
            self._write_exports()
        except OSError as exc:
            # records.json is canonical. Regenerate derived files on the next
            # capture/undo or restart, while preserving the committed record.
            self.last_error = f"导出失败（测站记录已保存）: {exc}"

    def _write_exports(self) -> None:
        # 1. Official Table 10 CSV
        csv_path = self.out_dir / "table10_measurements.csv"
        tmp = csv_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=TABLE10_FIELDS)
            w.writeheader()
            for r in self.records:
                w.writerow({
                    "id": r.get("id"),
                    "time_local": r.get("time_local"),
                    "usaf_id": r.get("usaf_id"),
                    "mtf": r.get("mtf"),
                    "mtf_h": r.get("mtf_h"),
                    "mtf_v": r.get("mtf_v"),
                    "mtf_center_baseline": r.get("mtf_center"),
                    "z_ref_m": r.get("z_ref_m"),
                    "ref_source": r.get("ref_source"),
                    "img_lp_mm": r.get("img_lp_mm"),
                    "nearest_10_usaf_id": r.get("nearest_10_usaf_id"),
                    "best_slope": r.get("best_slope"),
                    "ncc": (r.get("detect") or {}).get("ncc"),
                    "roi_sat_px": r.get("roi_sat_px"),
                    "board_sat_px": r.get("board_sat_px"),
                    "lidar_rms_mm": (r.get("lidar") or {}).get("plane_rms_mm"),
                    "status_tag": r.get("status_tag"),
                    "measurement_valid": ucore.valid_perception_record(r),
                    "raw_dir": r.get("raw_dir"),
                })
        tmp.replace(csv_path)

        # Acceptance data for the outro renderer.
        summary = ucore.compute_perception_range_summary(self.records, threshold=0.2)
        stations = []
        for r in self.records:
            if ucore.valid_perception_record(r):
                stations.append({
                    "id": r.get("id"),
                    "time_local": r.get("time_local"),
                    "depth_m": round(float(r["z_ref_m"]), 3),
                    "usaf": str(r.get("usaf_id") or "-6-4"),
                    "mtf": float(r["mtf"]),
                    "mtf_h": r.get("mtf_h"),
                    "mtf_v": r.get("mtf_v"),
                    "mtf_center": r.get("mtf_center"),
                    "raw_dir": r.get("raw_dir"),
                })
        stations.sort(key=lambda s: s["depth_m"])
        data_1_3 = {
            "stations": stations,
            "pass_range_m": summary["range_m"],
            "range_min_m": summary["z_min_pass_m"],
            "range_max_m": summary["z_max_pass_m"],
            "mtf_max": summary["mtf_max"],
            "passed_10m": summary["passed_10m"],
            "curve_points": summary["curve_points"],
            "max_gap_m": summary["max_gap_m"],
        }
        write_json_atomic(self.out_dir / "data_1_3.json", data_1_3, allow_nan=False)

    def _next_station_id(self) -> str:
        mx = 0
        for r in self.records:
            s = str(r.get("id", ""))
            if s.startswith("pos_") and s[4:].isdigit():
                mx = max(mx, int(s[4:]))
        for folder in (self.out_dir, self.out_dir / "_undone"):
            for p in folder.glob("pos_*"):
                seq = p.name.split("_")[1]
                if p.is_dir() and seq.isdigit():
                    mx = max(mx, int(seq))
        return f"pos_{mx + 1:03d}"

    def set_click_hint(self, x_norm: float | None, y_norm: float | None) -> dict[str, Any]:
        with self.lock:
            if x_norm is None or y_norm is None:
                self.click_hint_xy = None
            else:
                if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (x_norm, y_norm)):
                    return {"ok": False, "error": "靶心坐标超出图像"}
                cx = x_norm * self.lat.nc - 0.5
                cy = y_norm * self.lat.nr - 0.5
                self.click_hint_xy = (round(cx, 1), round(cy, 1))
            return {"ok": True, "click_hint_xy": list(self.click_hint_xy) if self.click_hint_xy else None}

    def capture_and_measure(
        self,
        manual_ref_m: float | None = None,
        mode: str | None = None,
        usaf_override: str = "auto",
    ) -> dict[str, Any]:
        if not self.cap_lock.acquire(blocking=False):
            return {"ok": False, "error": "采集中，请稍候"}
        with self.lock:
            self.busy = True
            self.last_error = ""
            hint_xy = self.click_hint_xy
        try:
            if self.cam.has_pending_cmd():
                return {"ok": False, "error": "曝光切换中"}
            mode_cfg = {
                "fast":     (3,  0.0),
                "steady3":  (8,  0.35),
                "steady5":  (12, 0.40),
                "steady10": (20, 0.48),
            }
            mode = mode or self.default_mode
            n_lf, min_iv = mode_cfg[mode]
            st_id = self._next_station_id()
            st_dir = self.out_dir / st_id
            st_dir.mkdir(parents=True, exist_ok=True)
            t_local = datetime.datetime.now().strftime("%H:%M:%S")
            t_start = time.time()

            # Concurrent synchronized capture: LF Mono12 burst + Titan M1-R LiDAR frames
            lid_holder: dict[str, Any] = {}
            def _grab_lidar() -> None:
                if self.lidar is not None:
                    try:
                        lid_holder["res"] = self.lidar.collect_frames(n_frames=self.lidar_frames, timeout=8.0)
                    except Exception as exc:
                        lid_holder["res"] = {"ok": False, "error": str(exc)}

            th_lid = threading.Thread(target=_grab_lidar, daemon=True)
            th_lid.start()

            lf_timeout = max(12.0, n_lf * max(min_iv, 0.35) + 12.0)
            try:
                lf_res = self.cam.grab_raw_burst(n_frames=n_lf, timeout=lf_timeout, min_interval_s=min_iv)
            finally:
                th_lid.join()

            frames: list[np.ndarray] = lf_res.get("frames") or []
            t_lf = lf_res.get("t_frames_unix") or []

            # Preserve incomplete bursts for diagnosis as well as complete stations.
            for fi, fr in enumerate(frames):
                tifffile.imwrite(str(st_dir / f"lf_{fi:02d}.tif"), fr, compression=None)

            # 1. LiDAR distance extraction (floor-aware APD2 plane)
            lidar_info: dict[str, Any] = {"ok": False, "reason": "no_lidar", "occluded": False}
            lid_res = lid_holder.get("res") or {}
            if lid_res.get("error"):
                lidar_info["reason"] = lid_res["error"]
            if lid_res.get("frames"):
                pts = _lidar_points(lid_res)
                np.savez_compressed(str(st_dir / "lidar_raw.npz"), **pts)
                if lid_res.get("ok"):
                    lidar_info = ucore.extract_usaf_lidar_apd2(pts)
            t_lidar = lid_res.get("t_frames_unix") or []
            if t_lf and t_lidar:
                lidar_info["dt_lf_minus_lidar0_ms"] = round((t_lf[0] - t_lidar[0]) * 1000.0, 1)
            if not lf_res.get("ok") or not frames:
                err = lf_res.get("error") or "相机采图失败"
                write_json_atomic(st_dir / "capture_failed.json", {
                    "id": st_id, "time_local": t_local, "error": err,
                    "n_lf_frames": len(frames), "requested_lf_frames": n_lf,
                    "raw_dir": str(st_dir), "lidar": lidar_info,
                })
                with self.lock:
                    self.last_error = err
                return {"ok": False, "error": err, "raw_dir": str(st_dir)}

            exp_ms = int(lf_res.get("exp_ms", round(self.cam.exp_ms)))
            dark_f32, dark_src = self._get_dark_cached(exp_ms)

            if manual_ref_m is not None and math.isfinite(float(manual_ref_m)) and float(manual_ref_m) > 1.0:
                z_ref_m = round(float(manual_ref_m), 4)
                ref_source = "manual"
            elif lidar_info.get("ok") and lidar_info.get("z_apd2_m") is not None:
                z_ref_m = round(float(lidar_info["z_apd2_m"]), 4)
                ref_source = "lidar_apd2"
            else:
                z_ref_m = None
                ref_source = "none"

            # 2. Decode flat-fielded center view (temporal mean of first/mid/last frames for clean NCC)
            rep_idxs = sorted(set([0, len(frames) // 2, len(frames) - 1]))
            ctr_stack = [self.lat.decode_center_view_full(frames[i], dark_f32, self.white_net_f32) for i in rep_idxs]
            ctr_view = np.mean(np.stack(ctr_stack, axis=0), axis=0).astype(np.float32)

            # 3. Detect 1200x1200 mm DFvision USAF board via physical-scale CAD NCC + 2D ECC
            det = ucore.detect_usaf_board(
                ctr_view,
                self.tmpl_u8,
                z_hint_m=z_ref_m,
                f_mla_px=self.f_mla_px,
                board_mm=float(self.spec["board_width_mm"]),
                click_hint_xy=hint_xy,
            )

            recon_res = None
            mtf_res = None
            if det.get("ok"):
                # 4. 45-view 4x physical light-field digital refocusing + single-center baseline
                recon_res = ucore.reconstruct_usaf_roi_4x(
                    self.lat,
                    frames,
                    dark_f32,
                    self.white_net_f32,
                    det,
                    self.tmpl_u8,
                    z_ref_m=z_ref_m,
                    calib=self.calib,
                    up=4,
                )
                np.save(str(st_dir / "recon_4x_roi.npy"), recon_res["recon_4x"])
                # 5. Exact Test-Outline §3.4.1 / §3.4.3 linear Michelson MTF
                mtf_res = ucore.evaluate_usaf_elements(
                    recon_res["recon_4x"],
                    recon_res["center_4x"],
                    recon_res["M_board2recon"],
                    self.spec,
                    z_ref_m=z_ref_m,
                    usaf_override=usaf_override,
                    M_board2center=recon_res["M_board2center"],
                    up=recon_res["up"],
                )

            # Render clean 4:3 visual overlay with 4x USAF inset & 1D waveform
            overlay_bgr = ucore.render_usaf_shot_overlay(ctr_view, det, recon_res, mtf_res, self.spec)
            (st_dir / "shot_overlay.jpg").write_bytes(encode_jpg(overlay_bgr, quality=88))

            roi_sat = int(recon_res["roi_sat_px"]) if recon_res else 0
            board_sat = int(recon_res["board_sat_px"]) if recon_res else 0
            occluded = bool(lidar_info.get("occluded", False))
            if board_sat:
                status_tag = "过曝"
            elif not det.get("ok") or mtf_res is None or mtf_res.get("mtf_lf4x") is None or not recon_res["focus_scored"]:
                status_tag = "未检出"
            elif occluded:
                status_tag = "遮挡"
            elif z_ref_m is None:
                status_tag = "缺少参考距离"
            elif not self.centers_calibrated or self.white_net_f32 is None or not isinstance(dark_f32, np.ndarray):
                status_tag = "缺少光度标定"
            elif (mtf_res["img_lp_mm"] is None or mtf_res["img_lp_mm"] < 10.0
                  or mtf_res["usaf_id"] != ucore.select_table9_element(z_ref_m)[0]):
                status_tag = "选频待核"
            elif mtf_res.get("pass_0p2"):
                status_tag = "达标"
            else:
                status_tag = "未超过0.2"

            rec = {
                "id": st_id,
                "time_local": t_local,
                "elapsed_s": round(time.time() - t_start, 2),
                "mode": str(mode),
                "n_lf_frames": len(frames),
                "lf_frame_timestamps": t_lf,
                "exp_ms": exp_ms,
                "z_ref_m": z_ref_m,
                "ref_source": ref_source,
                "usaf_id": mtf_res["usaf_id"] if mtf_res else ucore.select_table9_element(z_ref_m, usaf_override)[0],
                "img_lp_mm": mtf_res["img_lp_mm"] if mtf_res else None,
                "nearest_10_usaf_id": mtf_res["nearest_10_usaf_id"] if mtf_res else None,
                "mtf": mtf_res["mtf_lf4x"] if mtf_res else None,
                "mtf_h": mtf_res["mtf_h_lf4x"] if mtf_res else None,
                "mtf_v": mtf_res["mtf_v_lf4x"] if mtf_res else None,
                "mtf_center": mtf_res["mtf_center"] if mtf_res else None,
                "pass_0p2": bool(mtf_res["pass_0p2"]) if mtf_res else False,
                "best_slope": recon_res["best_slope"] if recon_res else None,
                "roi_sat_px": roi_sat,
                "board_sat_px": board_sat,
                "valid_views": recon_res["valid_views"] if recon_res else 0,
                "recon_ecc": recon_res["recon_ecc"] if recon_res else None,
                "roi_box_view": recon_res["roi_box_view"] if recon_res else None,
                "M_board2recon": recon_res["M_board2recon"].tolist() if recon_res else None,
                "occluded": occluded,
                "measurement_valid": status_tag in {"达标", "未超过0.2"},
                "status_tag": status_tag,
                "detect": det,
                "lidar": lidar_info,
                "all_elements": mtf_res["all_elements"] if mtf_res else {},
                "raw_dir": str(st_dir),
                "dark_src": dark_src,
                "white_src": str(self.white_path) if self.white_net_f32 is not None else None,
                "centers_src": str(self.centers_path) if self.centers_calibrated else None,
                "f_mla_px": self.f_mla_px,
                "mock": self.mock,
            }
            write_json_atomic(st_dir / "meta.json", rec, allow_nan=False)

            with self.lock:
                self._save_records_and_exports([*self.records, rec])
            return {"ok": True, "record": rec}
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb, flush=True)
            with self.lock:
                self.last_error = str(exc)
            return {"ok": False, "error": str(exc)}
        finally:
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
                last = self.records[-1]
                undone_dir = self.out_dir / "_undone"
                undone_dir.mkdir(exist_ok=True)
                src = self.out_dir / str(last["id"])
                dst = None
                if src.is_dir():
                    dst = undone_dir / f"{last['id']}_{time.time_ns()}"
                    shutil.move(str(src), str(dst))
                try:
                    self._save_records_and_exports(self.records[:-1])
                except OSError:
                    if dst is not None:
                        shutil.move(str(dst), str(src))
                    raise
            return {"ok": True, "undone": last["id"]}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self.cap_lock.release()

    def status(self) -> dict[str, Any]:
        cam_st = self.cam.status()
        prog_cur, prog_tot = self.cam.capture_progress()
        lid_st = self.lidar.status() if self.lidar is not None else {"connected": False, "scanning": False}
        with self.lock:
            recs = [dict(r, valid_for_range=ucore.valid_perception_record(r)) for r in self.records]
            busy = self.busy
            err = self.last_error
            hint = list(self.click_hint_xy) if self.click_hint_xy else None
            has_white = self.white_net_f32 is not None
        summary = ucore.compute_perception_range_summary(recs, threshold=0.2)
        return {
            "busy": busy,
            "cap_cur": prog_cur,
            "cap_tot": prog_tot,
            "error": err or cam_st.get("error", ""),
            "cam": cam_st,
            "lidar": {
                "connected": bool(lid_st.get("connected")),
                "scanning": bool(lid_st.get("scanning")),
                "error": lid_st.get("error", ""),
            },
            "has_white": has_white,
            "click_hint_xy": hint,
            "lat_wh": [int(self.lat.nc), int(self.lat.nr)],
            "default_mode": self.default_mode,
            "eval_mode": self.eval_mode,
            "summary": summary,
            "records": recs,
        }

    def shutdown(self) -> None:
        if getattr(self, "_owns_cam", True) and self.cam is not None:
            self.cam.shutdown()
        if getattr(self, "_owns_lidar", True) and self.lidar is not None:
            self.lidar.shutdown()


# =============================================================================
# Minimalist Light Desktop HTML UI (matches 1.4 Viewer design 1:1)
# =============================================================================
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>9×9 感知范围测试（USAF MTF）</title>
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
.head-r{display:flex;align-items:center;gap:10px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:hidden}
.frame{position:relative;aspect-ratio:4/3;max-height:360px;background:#eef2f7;display:flex;align-items:center;justify-content:center;cursor:crosshair}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.frame img:not([src]){display:none}
.hint-dot{position:absolute;width:18px;height:18px;border:2px solid #0d9488;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none;box-shadow:0 0 0 2px rgba(255,255,255,.85)}
.bar{display:flex;align-items:center;gap:12px;margin:10px 0;flex-wrap:wrap}
button,.btn{font:inherit;font-size:17px;font-weight:600;border-radius:10px;border:1px solid #cbd5e1;background:#fff;color:#1f2937;padding:10px 18px;cursor:pointer;text-decoration:none}
button:hover,.btn:hover{background:#eff6ff}
button:disabled{opacity:.42;cursor:not-allowed}
.primary{background:#0d9488;border-color:#0d9488;color:#fff;font-size:20px;padding:11px 34px}
.primary:hover{background:#0f766e}
.danger{color:#b91c1c;border-color:#fecaca}
select,input{font:inherit;font-size:17px;border:1px solid #cbd5e1;border-radius:10px;padding:9px 12px;background:#fff;color:#111827;outline:none}
input{width:150px}
input:focus,select:focus{border-color:#0d9488}
.metrics{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
.metric{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:12px 20px}
.mlabel{font-size:16px;font-weight:600;color:#4b5563;margin-bottom:4px;display:flex;justify-content:space-between;align-items:center}
.mtag{font-size:14px;font-weight:700;padding:2px 10px;border-radius:999px;background:#f0fdfa;color:#0f766e;border:1px solid #99f6e4}
.mval{font-size:46px;font-weight:700;line-height:1.08;letter-spacing:-.5px}
.munit{font-size:20px;font-weight:600;color:#6b7280;margin-left:6px}
.good{color:#15803d}.bad{color:#dc2626}.teal{color:#0f766e}
.summary{display:flex;align-items:center;justify-content:space-between;gap:18px;background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 20px;margin-top:10px;font-size:19px;font-weight:700;color:#374151}
.sum-items{display:flex;align-items:center;gap:24px;flex-wrap:wrap}
.sum-item span{margin-left:6px;font-size:22px}
.bottom{display:grid;grid-template-columns:1.15fr 1fr;gap:14px;margin-top:10px}
.plotbox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;padding:10px 14px;height:224px}
.plotbox svg{width:100%;height:100%}
.tablebox{background:#fff;border:1px solid #d7e0ea;border-radius:14px;overflow:auto;max-height:224px}
table{width:100%;border-collapse:collapse;font-size:16px}
th{position:sticky;top:0;background:#eef2f7;color:#374151;font-weight:700;text-align:left;padding:8px 10px;border-bottom:1px solid #d7e0ea}
td{padding:8px 10px;border-bottom:1px solid #eef2f7}
tbody tr{cursor:pointer}
tbody tr:hover,tbody tr.sel{background:#f0fdfa}
.hidden{display:none!important}
</style>
</head>
<body>
<main>
<header>
  <div class="head-l">
    <h1>9×9 远距感知范围测试</h1>
    <span id="pill" class="pill">连接中</span>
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
    <a class="btn" href="/table10_measurements.csv" download>表10 CSV</a>
    <button id="btnQuit" class="danger">退出</button>
  </div>
</header>

<section class="views">
  <div class="card"><div class="frame" id="liveFrame" title="左键点击锁定靶心，右键清除"><img id="live" src="/stream/live.mjpg" alt=""><div id="hintDot" class="hint-dot hidden"></div></div></div>
  <div class="card"><div class="frame" style="cursor:default"><img id="shot" alt=""></div></div>
</section>

<section class="bar">
  <button id="btnShot" class="primary" disabled>拍照测 MTF</button>
  <select id="modeSel">
    <option value="fast">0.5s 快拍</option>
    <option value="steady3">3s 稳态</option>
    <option value="steady5" selected>5s 稳态</option>
    <option value="steady10">10s 稳态</option>
  </select>
  <select id="usafSel">
    <option value="auto" selected>自动 (表9)</option>
    <option value="-6-5">USAF -6-5</option>
    <option value="-6-4">USAF -6-4</option>
    <option value="-6-3">USAF -6-3</option>
    <option value="-6-2">USAF -6-2</option>
  </select>
  <input id="manualRef" type="number" step="0.01" min="10" max="200" placeholder="自动雷达">
  <button id="btnClearHint" class="hidden">清除靶心</button>
  <button id="btnUndo">撤销</button>
  <span id="actionError" role="status"></span>
</section>

<section class="metrics">
  <div class="metric">
    <div class="mlabel"><span>参考距离</span><span id="tagRef" class="mtag">激光雷达</span></div>
    <span id="vRef" class="mval">—</span><span class="munit">m</span>
  </div>
  <div class="metric">
    <div class="mlabel"><span>重构 MTF</span><span id="tagUsaf" class="mtag">USAF —</span></div>
    <span id="vMtf" class="mval">—</span><span id="vMtfSub" class="munit"></span>
  </div>
  <div class="metric">
    <div class="mlabel"><span>有效感知范围（MTF &gt; 0.2）</span><span id="tagPass" class="mtag">指标 ≥ 10 m</span></div>
    <span id="vRange" class="mval">—</span><span class="munit">m</span>
  </div>
</section>

<section id="summaryBar" class="summary hidden">
  <div id="sumTitle">累计测试 0 站</div>
  <div class="sum-items">
    <div class="sum-item">达标区间<span id="sumSpan" class="teal">—</span></div>
    <div class="sum-item">峰值 MTF<span id="sumPeak">—</span></div>
    <div class="sum-item">判定<span id="sumJudge">—</span></div>
  </div>
</section>

<section class="bottom">
  <div class="plotbox"><svg id="plot" viewBox="0 0 620 224"></svg></div>
  <div class="tablebox">
    <table>
      <thead><tr><th>#</th><th>时间</th><th>参考深度</th><th>USAF</th><th>MTF</th><th>状态</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
let st=null, selId=null, lastShown='', ended=false, busyCli=false, pollLock=false, modeInit=false;
let actionError='';
const fmt2=v=>Number.isFinite(v)?v.toFixed(2):'—';
const fmt3=v=>Number.isFinite(v)?v.toFixed(3):'—';
function tickClock(){
  const d=new Date(); const p=n=>String(n).padStart(2,'0');
  $('clock').textContent=`${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
tickClock(); setInterval(tickClock, 500);
async function post(url, body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  return await r.json();
}

function imageRect(){
  const img=$('live'), box=img.getBoundingClientRect();
  if(!img.naturalWidth || !box.width || !box.height) return null;
  const scale=Math.min(box.width/img.naturalWidth, box.height/img.naturalHeight);
  const width=img.naturalWidth*scale, height=img.naturalHeight*scale;
  return {left:box.left+(box.width-width)/2, top:box.top+(box.height-height)/2, width, height};
}

function drawHint(){
  const hd=$('hintDot'), box=imageRect(), outer=$('liveFrame').getBoundingClientRect();
  const hint=st?.click_hint_xy;
  hd.classList.toggle('hidden', !hint||!box);
  $('btnClearHint').classList.toggle('hidden', !hint);
  if(!hint || !box) return;
  hd.style.left=`${box.left-outer.left+(hint[0]+0.5)/st.lat_wh[0]*box.width}px`;
  hd.style.top=`${box.top-outer.top+(hint[1]+0.5)/st.lat_wh[1]*box.height}px`;
}

function drawPlot(recs, sm){
  const svg=$('plot');
  const pts=recs.filter(r=>Number.isFinite(r.z_ref_m)&&Number.isFinite(r.mtf)).sort((a,b)=>a.z_ref_m-b.z_ref_m);
  const W=620,H=224,L=50,R=20,T=18,B=34, pw=W-L-R, ph=H-T-B;
  let xmin=89, xmax=111;
  if(pts.length){
    xmin=Math.min(89, pts[0].z_ref_m-1.5);
    xmax=Math.max(111, pts[pts.length-1].z_ref_m+1.5);
  }
  const ymax=Math.max(0.65, ...pts.map(p=>p.mtf*1.15));
  const sx=x=>L+(x-xmin)/(xmax-xmin)*pw;
  const sy=y=>T+(ymax-y)/ymax*ph;
  const y02=sy(0.2);

  let out='';
  if(sm && Number.isFinite(sm.z_min_pass_m) && Number.isFinite(sm.z_max_pass_m) && sm.z_max_pass_m>sm.z_min_pass_m){
    const xA=sx(sm.z_min_pass_m), xB=sx(sm.z_max_pass_m);
    out+=`<rect x="${xA.toFixed(1)}" y="${T}" width="${(xB-xA).toFixed(1)}" height="${(y02-T).toFixed(1)}" fill="#dcfce7" opacity="0.72"/>`;
  }
  out+=`<line x1="${L}" y1="${y02.toFixed(1)}" x2="${W-R}" y2="${y02.toFixed(1)}" stroke="#15803d" stroke-width="2" stroke-dasharray="6,4"/>`;
  out+=`<text x="${L+6}" y="${(y02+16).toFixed(1)}" font-size="13" font-weight="700" fill="#15803d">MTF = 0.2 阈值</text>`;
  out+=`<line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  out+=`<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#94a3b8" stroke-width="1.5"/>`;
  for(const yv of [0.0, 0.2, 0.4, 0.6]){
    if(yv<=ymax+1e-6){
      const py=sy(yv);
      out+=`<text x="${L-8}" y="${(py+5).toFixed(1)}" text-anchor="end" font-size="13" font-weight="600" fill="#4b5563">${yv.toFixed(1)}</text>`;
    }
  }
  for(let zv=Math.ceil(xmin/5)*5; zv<=xmax; zv+=5){
    const px=sx(zv);
    out+=`<text x="${px.toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="13" font-weight="600" fill="#4b5563">${zv} m</text>`;
  }
  let d='', prev=null;
  for(const [z,m] of sm.curve_points||[]){
    if(m===null){prev=null;continue;}
    d+=`${prev!==null&&z-prev<=sm.max_gap_m?'L':'M'}${sx(z).toFixed(1)},${sy(m).toFixed(1)} `;
    prev=z;
  }
  out+=`<path d="${d}" fill="none" stroke="#0d9488" stroke-width="2.6"/>`;
  for(const p of pts){
    const cx=sx(p.z_ref_m), cy=sy(p.mtf);
    const col=p.valid_for_range===false?'#94a3b8':(p.mtf>0.2?'#15803d':'#dc2626');
    const rad=p.id===selId?8:5.5;
    out+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}" fill="${col}" stroke="#fff" stroke-width="2"/>`;
  }
  svg.innerHTML=out;
}

function render(){
  if(!st)return;
  for(const el of document.querySelectorAll('.setup-only')) el.classList.toggle('hidden', !!st.eval_mode);
  const busy=st.busy||busyCli;
  const recs=st.records||[];
  if(!selId && recs.length) selId=recs[recs.length-1].id;
  const cur=recs.find(r=>r.id===selId) || (recs.length?recs[recs.length-1]:null);

  const pill=$('pill');
  let ptxt='就绪', pcls='pill ok';
  if(ended){ptxt='已退出';pcls='pill';}
  else if(busy){ptxt=(st.cap_tot>3?`采集中 ${st.cap_cur}/${st.cap_tot}`:'采集中');pcls='pill busy';}
  else if(!st.cam.fresh){ptxt='连接中';pcls='pill warn';}
  else if(cur && cur.status_tag==='过曝'){ptxt='过曝';pcls='pill bad';}
  else if(cur && cur.status_tag==='未检出'){ptxt='未检出';pcls='pill warn';}
  pill.textContent=ptxt; pill.className=pcls;

  if(!modeInit && st.default_mode){
    if([...$('modeSel').options].some(o=>o.value===st.default_mode)) $('modeSel').value=st.default_mode;
    modeInit=true;
  }
  $('btnShot').disabled=ended||busy||!st.cam.fresh||st.cam.exp_pending;
  $('modeSel').disabled=ended||busy;
  $('usafSel').disabled=ended||busy;
  $('btnUndo').disabled=ended||busy||recs.length===0;
  $('expSel').disabled=ended||busy||!st.cam.fresh;
  if(!st.cam.exp_pending && document.activeElement!==$('expSel')){
    const v=String(st.cam.exp_ms);
    if([...$('expSel').options].some(o=>o.value===v)) $('expSel').value=v;
  }

  drawHint();
  $('actionError').textContent=actionError||st.error||'';

  const sm=st.summary||{};
  $('vRef').textContent=cur?fmt2(cur.z_ref_m):'—';
  $('tagRef').textContent=cur?.ref_source==='manual'?'手动参考':(cur?.ref_source==='lidar_apd2'?'激光雷达':'参考距离');
  $('tagUsaf').textContent=cur?`USAF ${cur.usaf_id||'—'}`:'USAF —';
  const mEl=$('vMtf');
  if(cur && Number.isFinite(cur.mtf)){
    mEl.textContent=fmt3(cur.mtf);
    mEl.className='mval '+(cur.valid_for_range===false?'':(cur.mtf>0.2?'good':'bad'));
    $('vMtfSub').textContent=(Number.isFinite(cur.mtf_h)&&Number.isFinite(cur.mtf_v))?`(H ${cur.mtf_h.toFixed(2)} / V ${cur.mtf_v.toFixed(2)})`:'';
  }else{
    mEl.textContent='—'; mEl.className='mval'; $('vMtfSub').textContent='';
  }

  const rEl=$('vRange');
  if(sm.n>0){
    rEl.textContent=sm.range_m.toFixed(1);
    rEl.className='mval '+(sm.passed_10m?'good':'teal');
  }else{
    rEl.textContent='—'; rEl.className='mval';
  }

  if(cur && cur.id!==lastShown){
    $('shot').src=`/shot/${cur.id}.jpg?t=${Date.now()}`;
    lastShown=cur.id;
  }else if(!cur){
    $('shot').removeAttribute('src');
    lastShown='';
  }

  const sbar=$('summaryBar');
  if(sm.n>0){
    sbar.classList.remove('hidden');
    $('sumTitle').textContent=`累计有效测站 ${sm.n} 站（达标 ${sm.n_pass} 站）`;
    $('sumSpan').textContent=(Number.isFinite(sm.z_min_pass_m)&&Number.isFinite(sm.z_max_pass_m))?`${sm.z_min_pass_m.toFixed(1)}–${sm.z_max_pass_m.toFixed(1)} m`:'—';
    $('sumPeak').textContent=Number.isFinite(sm.mtf_max)?sm.mtf_max.toFixed(3):'—';
    const jEl=$('sumJudge');
    jEl.textContent=sm.passed_10m?'达标（≥ 10 m）':'继续采站';
    jEl.className=sm.passed_10m?'good':'teal';
  }else{
    sbar.classList.add('hidden');
  }

  const tb=$('tbody'); tb.innerHTML='';
  for(let i=recs.length-1;i>=0;i--){
    const r=recs[i];
    const tr=document.createElement('tr');
    if(r.id===selId) tr.className='sel';
    const mc=Number.isFinite(r.mtf)&&r.valid_for_range!==false?(r.mtf>0.2?'good':'bad'):'';
    tr.innerHTML=`<td>${r.id.replace('pos_','')}</td><td>${r.time_local||'—'}</td><td>${fmt2(r.z_ref_m)} m</td><td>${r.usaf_id||'—'}</td><td class="${mc}">${fmt3(r.mtf)}</td><td class="${mc}">${r.status_tag||'—'}</td>`;
    tr.onclick=()=>{selId=r.id;render();};
    tb.appendChild(tr);
  }
  drawPlot(recs, sm);
}

async function poll(){
  if(pollLock||ended)return;
  pollLock=true;
  try{const r=await fetch('/api/status'); if(r.ok){st=await r.json();render();}}
  catch(_){}finally{pollLock=false;}
}

$('liveFrame').onclick=async(e)=>{
  const rect=imageRect();
  if(!rect)return;
  const xn=(e.clientX-rect.left)/rect.width;
  const yn=(e.clientY-rect.top)/rect.height;
  if(xn<0||xn>1||yn<0||yn>1)return;
  await post('/api/set_hint',{x_norm:xn,y_norm:yn});
  await poll();
};
$('live').addEventListener('load',drawHint);
window.addEventListener('resize',drawHint);
$('liveFrame').oncontextmenu=async(e)=>{
  e.preventDefault();
  await post('/api/set_hint',{x_norm:null,y_norm:null});
  await poll();
};
$('btnClearHint').onclick=async()=>{
  await post('/api/set_hint',{x_norm:null,y_norm:null});
  await poll();
};
$('btnShot').onclick=async()=>{
  if($('btnShot').disabled)return;
  actionError='';
  busyCli=true; render();
  try{
    const mv=$('manualRef').value.trim();
    const payload={mode:$('modeSel').value, usaf_override:$('usafSel').value};
    if(mv) payload.manual_ref_m=Number(mv);
    const res=await post('/api/capture',payload);
    if(res.ok && res.record){selId=res.record.id; lastShown=''; $('manualRef').value='';}
    else actionError=res.error||'采集失败';
  }catch(e){actionError=String(e);}
  finally{busyCli=false; render(); await poll();}
};
$('btnUndo').onclick=async()=>{
  if($('btnUndo').disabled)return;
  busyCli=true; render();
  try{
    const res=await post('/api/undo',{});
    actionError=res.ok?'':(res.error||'撤销失败');
    if(res.ok){selId=null; lastShown='';}
  }catch(e){actionError=String(e);}
  finally{busyCli=false; render(); await poll();}
};
$('expSel').onchange=async()=>{
  try{
    const res=await post('/api/exposure',{exp_ms:Number($('expSel').value)});
    actionError=res.ok?'':(res.error||'曝光设置失败');
  }catch(e){actionError=String(e);}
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
poll(); setInterval(poll, 700);
</script>
</body>
</html>
"""


def create_http_server(app: UsafMtfApp, host: str = "127.0.0.1", port: int = 8769) -> ThreadingHTTPServer:
    def _get_csv(h) -> None:
        p = app.out_dir / "table10_measurements.csv"
        b = p.read_bytes() if p.is_file() else b"id,time_local,usaf_id,mtf,z_ref_m\n"
        send_bytes(h, 200, "text/csv; charset=utf-8", b)

    def _get_live_jpg(h) -> None:
        _, jpg = app.cam.get_preview("main")
        send_jpg(h, jpg)

    def _get_shot(h) -> None:
        path = urlparse(h.path).path
        if not path.endswith(".jpg"):
            h.send_error(404); return
        st_id = path[len("/shot/") : -len(".jpg")]
        if not st_id or "/" in st_id or "\\" in st_id or ".." in st_id:
            h.send_error(400); return
        jp = app.out_dir / st_id / "shot_overlay.jpg"
        try:
            jpg = jp.read_bytes()
        except FileNotFoundError:
            h.send_error(404); return
        send_jpg(h, jpg)

    def _post_capture(h, body: dict[str, Any]) -> None:
        try:
            mref = body.get("manual_ref_m")
            mref_val = float(mref) if mref is not None else None
            mode = str(body.get("mode", app.default_mode))
            uov = str(body.get("usaf_override", "auto"))
            if mref_val is not None and (not math.isfinite(mref_val) or not 10.0 <= mref_val <= 200.0):
                raise ValueError("参考距离须在 10–200 m 内")
            if mode not in {"fast", "steady3", "steady5", "steady10"}:
                raise ValueError("无效的采集模式")
            if uov != "auto" and uov not in app.spec["elements"]:
                raise ValueError("无效的 USAF 编号")
        except (TypeError, ValueError) as exc:
            send_json(h, {"ok": False, "error": str(exc)}, code=400); return
        res = app.capture_and_measure(manual_ref_m=mref_val, mode=mode, usaf_override=uov)
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_set_hint(h, body: dict[str, Any]) -> None:
        try:
            xn, yn = body.get("x_norm"), body.get("y_norm")
            res = app.set_click_hint(float(xn) if xn is not None else None, float(yn) if yn is not None else None)
        except (TypeError, ValueError):
            res = {"ok": False, "error": "无效的靶心坐标"}
        send_json(h, res, code=200 if res["ok"] else 400)

    def _post_undo(h, _body: dict[str, Any]) -> None:
        res = app.undo_last()
        send_json(h, res, code=200 if res.get("ok") else 409)

    def _post_exposure(h, body: dict[str, Any]) -> None:
        try:
            exp_ms = float(body["exp_ms"])
            if not math.isfinite(exp_ms) or not exp_ms.is_integer() or not 5 <= exp_ms <= 500:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            send_json(h, {"ok": False, "error": "曝光须为 5–500 ms 的整数"}, code=400); return
        if not app.cap_lock.acquire(blocking=False):
            send_json(h, {"ok": False, "error": "busy"}, code=409); return
        try:
            app.cam.set_exposure_ms(int(exp_ms))
        finally:
            app.cap_lock.release()
        send_json(h, {"ok": True})

    return create_viewer_server(
        host,
        port,
        get_routes={
            "/": lambda h: send_html(h, HTML_PAGE),
            "/index.html": lambda h: send_html(h, HTML_PAGE),
            "/api/status": lambda h: send_json(h, app.status()),
            "/table10_measurements.csv": _get_csv,
            "/snap/live.jpg": _get_live_jpg,
            "/stream/live.mjpg": lambda h: stream_mjpg(
                h, app.cam.cond, lambda: app.cam.frame_seq, lambda: app.cam.latest_jpg, app.cam.stop_event
            ),
            "/shot/": _get_shot,
        },
        post_routes={
            "/api/capture": _post_capture,
            "/api/set_hint": _post_set_hint,
            "/api/undo": _post_undo,
            "/api/exposure": _post_exposure,
        },
        on_shutdown=app.shutdown,
        register_shutdown=True,
        shutdown_delay_s=0.1,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Indicator 1.3 Real-Time 9x9 USAF MTF Viewer")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--exp-ms", type=int, default=30)
    ap.add_argument("--lidar-frames", type=int, default=3)
    ap.add_argument("--lidar-power", type=int, default=45)
    ap.add_argument("--centers", type=str, default="")
    ap.add_argument("--dark-dir", type=str, default="")
    ap.add_argument("--white", type=str, default="")
    ap.add_argument("--calib", type=str, default="")
    ap.add_argument("--spec", type=str, default="")
    ap.add_argument("--tmpl", type=str, default="")
    ap.add_argument("--f-mla-px", type=float, default=ucore.DEFAULT_F_MLA_PX)
    ap.add_argument("--eval-mode", action="store_true")
    ap.add_argument("--default-mode", type=str, default="steady5", choices=("fast", "steady3", "steady5", "steady10"))
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    app = UsafMtfApp(
        out_dir=pathlib.Path(args.out_dir),
        exp_ms=args.exp_ms,
        lidar_frames=args.lidar_frames,
        lidar_power=args.lidar_power,
        centers_path=pathlib.Path(args.centers) if args.centers else None,
        dark_dir=pathlib.Path(args.dark_dir) if args.dark_dir else None,
        white_path=pathlib.Path(args.white) if args.white else None,
        calib_path=pathlib.Path(args.calib) if args.calib else None,
        spec_path=pathlib.Path(args.spec) if args.spec else None,
        tmpl_path=pathlib.Path(args.tmpl) if args.tmpl else None,
        f_mla_px=args.f_mla_px,
        eval_mode=args.eval_mode,
        default_mode=args.default_mode,
        use_lidar=not args.no_lidar,
        mock=args.mock,
    )
    srv = create_http_server(app, "127.0.0.1", int(args.port))
    print(f"USAF_9X9_MTF_VIEWER_READY http://127.0.0.1:{args.port} out_dir={args.out_dir}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
