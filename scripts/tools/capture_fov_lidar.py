"""Synchronized off-axis FoV + Titan M1-R LiDAR capture for MARS-6500 (Mono12) + dual ZWO EAFN.

Protocol (2026-11-30 30 m Board 2 FoV + 6-DOF LiDAR extrinsic session):
  1. --check-lidar : Non-invasive Titan M1-R connectivity, 35% power streaming, and 30 m depth check
     (does NOT touch MARS-6500 or motors; safe while GalaxyView is open).
  2. --preview     : Fast upright 200 mm MARS-6500 snapshot with 50% / 70% FoV ellipses and 10% safe
     margin box to verify Board 2 framing before committing a station capture.
  3. --capture --station <name> --session-dir <dir> [--anchor-only]:
     - center (--anchor-only): zero-motor-move sync capture at current parked (33738, 32750) —
       3 clean Mono12 LF frames + 3 fresh post-trigger LiDAR frames (35% power) + LiDAR RGB.
     - off-axis stations (left / right / up / down / ...): zoom locked at 200 mm (33738),
       7 focus steps around f0=32750 ([+300, +150, +60, 0, -60, -150, -300], 3 clean LF frames/step,
       full-frame + 4x4 spatial-tile passerby rejection) + 3 synchronized post-trigger LiDAR frames
       at f0 (35% power, saved in exact lf_lidar_viewer.py lidar_points.npz schema) + LiDAR RGB +
       4-panel visual QA JPEG + session capture_note.txt & fov_lidar_summary.json.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import pathlib
import shutil
import sys
import threading
import time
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

import calibrate_rig_limits as crl  # noqa: E402
import capture_white_matrix as cwm  # noqa: E402
import lf_lidar_viewer as llv  # noqa: E402
from lf_common.camera import resolve_mars_serial  # noqa: E402
from lf_common.io import write_json_atomic  # noqa: E402
from lf_common.rig import DualRigController  # noqa: E402


def _open_mars_for_fov(*, serial: str | None, mla_block: int, rig_cfg: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    sig = inspect.signature(cwm.open_mars6500)
    if len(sig.parameters) == 0:
        return cwm.open_mars6500()
    return cwm.open_mars6500(serial=serial, mla_block=mla_block, rig_cfg=rig_cfg)


DEFAULT_ZOOM_200 = 33738
DEFAULT_F0 = 32750
DEFAULT_OFFAXIS_OFFSETS = [300, 150, 60, 0, -60, -150, -300]


def full_frame_motion_metrics(macs: list[np.ndarray]) -> tuple[float, float]:
    """Return (global_trimmed_mad_dn, worst_4x4_tile_mad_dn) across consecutive macro frames."""
    if len(macs) < 2:
        return 0.0, 0.0
    worst_global = 0.0
    worst_tile = 0.0
    for i in range(len(macs) - 1):
        g = crl.robust_mad(macs[i], macs[i + 1], crop=0.05, keep_frac=0.85)
        if g > worst_global:
            worst_global = g
        diff = np.abs(macs[i].astype(np.float32) - macs[i + 1].astype(np.float32))
        h, w = diff.shape
        y0, y1 = int(h * 0.04), int(h * 0.96)
        x0, x1 = int(w * 0.04), int(w * 0.96)
        sub = diff[y0:y1, x0:x1]
        th, tw = sub.shape[0] // 4, sub.shape[1] // 4
        for r in range(4):
            for c in range(4):
                tile = sub[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
                tm = float(np.mean(tile))
                if tm > worst_tile:
                    worst_tile = tm
    return float(worst_global), float(worst_tile)


def grab_clean_burst_fov(
    cam,
    n_frames: int = 3,
    max_retries: int = 6,
    global_mad_thresh: float = 2.5,
    tile_mad_thresh: float = 10.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], float, float, int]:
    """Grab n_frames burst with full-frame + 4x4 spatial-tile passerby rejection."""
    last_raw: list[np.ndarray] = []
    last_mac: list[np.ndarray] = []
    last_ts: list[float] = []
    last_g = 999.0
    last_t = 999.0
    for attempt in range(max_retries):
        raws: list[np.ndarray] = []
        ts_list: list[float] = []
        for _ in range(n_frames):
            img = cam.data_stream[0].get_image(timeout=3000)
            if img is None:
                raise RuntimeError("MARS-6500 frame timeout during FoV burst")
            ts_list.append(time.time())
            raws.append(img.get_numpy_array().copy())
        macs = [cwm.macro_upright(f, p=13) for f in raws]
        g_mad, t_mad = full_frame_motion_metrics(macs)
        last_raw, last_mac, last_ts, last_g, last_t = raws, macs, ts_list, g_mad, t_mad
        if g_mad <= global_mad_thresh and t_mad <= tile_mad_thresh:
            return raws, macs, ts_list, g_mad, t_mad, attempt
        print(
            f"      [motion-reject {attempt + 1}/{max_retries}] "
            f"gMAD={g_mad:.2f} (<= {global_mad_thresh}), tileMAD={t_mad:.2f} (<= {tile_mad_thresh}), waiting 1.2s..."
        )
        time.sleep(1.2)
    return last_raw, last_mac, last_ts, last_g, last_t, max_retries


def wait_lidar_ready(lidar: llv.LidarWorker, timeout_s: float = 18.0) -> dict[str, Any]:
    """Wait until LidarWorker is actively scanning and streaming fresh point clouds."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        st = lidar.status()
        if st.get("scanning") and lidar.latest_raw_seq >= 2:
            return st
        if st.get("error") and not st.get("connected"):
            raise RuntimeError(f"LiDAR error during startup: {st['error']}")
        time.sleep(0.25)
    st = lidar.status()
    raise RuntimeError(f"LiDAR failed to stream within {timeout_s:.1f}s (status={st})")


def pack_lidar_frames(frames: list[bytes]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    chunks = []
    fidx_chunks = []
    per_frame_counts = []
    for fi, buf in enumerate(frames):
        a = np.frombuffer(buf, dtype=llv.NEUV_DTYPE)
        v = a[a["z"] > 0]
        chunks.append(v)
        fidx_chunks.append(np.full(len(v), fi, dtype=np.uint16))
        per_frame_counts.append(int(len(v)))
    pts = np.concatenate(chunks) if chunks else np.empty(0, dtype=llv.NEUV_DTYPE)
    fidx = np.concatenate(fidx_chunks) if fidx_chunks else np.empty(0, dtype=np.uint16)
    return pts, fidx, per_frame_counts


def save_lidar_npz(path: pathlib.Path, pts: np.ndarray, fidx: np.ndarray) -> None:
    """Save compressed NPZ with exact lf_lidar_viewer.py schema."""
    np.savez_compressed(
        path,
        frame_idx=fidx,
        x_mm=pts["x"],
        y_mm=pts["y"],
        z_mm=pts["z"],
        row=pts["row"],
        col=pts["col"],
        intensity=pts["intensity"],
        apd_id=pts["apd_id"],
        lid=pts["lid"],
        tof=pts["tof"],
        time_sec=pts["time_sec"],
        time_usec=pts["time_usec"],
    )


def summarize_corridor_30m_lidar(pts: np.ndarray, z_min_m: float = 25.0, z_max_m: float = 36.0) -> dict[str, Any]:
    """Summarize diffuse-target corridor points in the 25-36 m band (works on matte boards, not only retroreflectors)."""
    if len(pts) == 0:
        return {"total_pts": 0, "band_pts": 0}
    zm = pts["z"].astype(np.float32) * 1e-3
    col = pts["col"]
    row = pts["row"]
    apd = pts["apd_id"]
    inten = pts["intensity"]

    band = (zm >= z_min_m) & (zm <= z_max_m)
    center_band = band & (col >= 400) & (col <= 1400) & (row >= 120) & (row <= 640)
    apd2_band = center_band & (apd == 2)

    out: dict[str, Any] = {
        "total_pts": int(len(pts)),
        "band_25_36m_pts": int(band.sum()),
        "center_25_36m_pts": int(center_band.sum()),
        "apd2_center_25_36m_pts": int(apd2_band.sum()),
    }
    sub_mask = apd2_band if int(apd2_band.sum()) >= 30 else center_band
    if int(sub_mask.sum()) >= 20:
        zc = zm[sub_mask]
        bins = np.arange(z_min_m, z_max_m + 0.25, 0.25)
        h, e = np.histogram(zc, bins=bins)
        idx = int(np.argmax(h))
        z_mode = float(0.5 * (e[idx] + e[idx + 1]))
        near_mode = sub_mask & (np.abs(zm - z_mode) <= 0.45)
        nm = int(near_mode.sum())
        out["mode_z_m"] = round(z_mode, 3)
        out["mode_cluster_pts"] = nm
        if nm >= 10:
            z_cl = zm[near_mode]
            a_cl = apd[near_mode]
            c_cl = col[near_mode]
            r_cl = row[near_mode]
            i_cl = inten[near_mode]
            m2 = a_cl == 2
            out["z_med_m"] = round(float(np.median(z_cl)), 4)
            out["z_apd2_med_m"] = round(float(np.median(z_cl[m2])), 4) if int(m2.sum()) >= 10 else None
            out["z_apd2_iqr_m"] = round(float(np.percentile(z_cl[m2], 75) - np.percentile(z_cl[m2], 25)), 4) if int(m2.sum()) >= 10 else None
            out["apd2_pct"] = round(float(np.mean(m2) * 100.0), 1)
            out["col_p05_p95"] = [int(np.percentile(c_cl, 5)), int(np.percentile(c_cl, 95))]
            out["row_p05_p95"] = [int(np.percentile(r_cl, 5)), int(np.percentile(r_cl, 95))]
            out["int_p50"] = int(np.median(i_cl))
            out["int_p95"] = int(np.percentile(i_cl, 95))
    return out


def render_lidar_maps(pts: np.ndarray, z_lo: float = 25.0, z_hi: float = 36.0) -> tuple[np.ndarray, np.ndarray]:
    """Render (full intensity map 720x360, 25-36m depth map 720x360) with APD2 col 600..1000 guides."""
    w, h = llv.LIDAR_MAP_W, llv.LIDAR_MAP_H
    inten_canvas = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)
    depth_canvas = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)

    if len(pts) > 0:
        sx = w / 1800.0
        sy = h / 720.0
        px = np.clip((pts["col"].astype(np.float32) * sx).astype(np.int32), 0, w - 1)
        py = np.clip((pts["row"].astype(np.float32) * sy).astype(np.int32), 0, h - 1)
        k2 = np.ones((2, 2), np.uint8)

        # Intensity map
        val = np.maximum(pts["intensity"], 1)
        grid_i = np.zeros((h, w), dtype=np.uint8)
        np.maximum.at(grid_i, (py, px), val)
        grid_id = cv2.dilate(grid_i, k2, iterations=1)
        col_i = cv2.applyColorMap(grid_id, cv2.COLORMAP_INFERNO)
        inten_canvas[grid_id > 0] = col_i[grid_id > 0]

        # Depth map focused on 25-36 m band (background <25m dark blue, >36m dim gray)
        zm = pts["z"].astype(np.float32) * 1e-3
        in_band = (zm >= z_lo) & (zm <= z_hi)
        if np.any(in_band):
            px_b = px[in_band]
            py_b = py[in_band]
            zb = zm[in_band]
            norm = np.clip((zb - z_lo) / max(z_hi - z_lo, 0.5) * 254.0 + 1.0, 1, 255).astype(np.uint8)
            near_code = (256 - norm.astype(np.int32)).astype(np.uint8)
            grid_near = np.zeros((h, w), dtype=np.uint8)
            np.maximum.at(grid_near, (py_b, px_b), near_code)
            near_d = cv2.dilate(grid_near, k2, iterations=1)
            fg = near_d > 0
            grid_d = np.zeros_like(near_d)
            grid_d[fg] = (256 - near_d[fg].astype(np.int32)).astype(np.uint8)
            col_d = cv2.applyColorMap(grid_d, cv2.COLORMAP_TURBO)
            depth_canvas[fg] = col_d[fg]

    # Draw APD2 center band guides (col 600..1000)
    x600 = int(600 * w / 1800.0)
    x1000 = int(1000 * w / 1800.0)
    for cv_img in (inten_canvas, depth_canvas):
        cv2.line(cv_img, (x600, 0), (x600, h - 1), (70, 210, 110), 1)
        cv2.line(cv_img, (x1000, 0), (x1000, h - 1), (70, 210, 110), 1)
    return inten_canvas, depth_canvas


def render_lf_fov_overlay(macro_up: np.ndarray, title: str, w_out: int = 720, h_out: int = 540) -> np.ndarray:
    """Render upright LF preview (BGR) with 50% / 70% FoV ellipses, 10% safe margin, and crosshair."""
    lo, hi = float(np.percentile(macro_up, 1)), float(np.percentile(macro_up, 99.5))
    u8 = np.clip((macro_up - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(cv2.resize(u8, (w_out, h_out), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)

    cx, cy = w_out // 2, h_out // 2
    # 50% and 70% FoV ellipses
    cv2.ellipse(bgr, (cx, cy), (int(cx * 0.50), int(cy * 0.50)), 0, 0, 360, (90, 200, 255), 1, cv2.LINE_AA)
    cv2.ellipse(bgr, (cx, cy), (int(cx * 0.70), int(cy * 0.70)), 0, 0, 360, (80, 255, 130), 2, cv2.LINE_AA)
    # 10% edge safe margin box
    mx, my = int(w_out * 0.10), int(h_out * 0.10)
    cv2.rectangle(bgr, (mx, my), (w_out - mx, h_out - my), (0, 180, 255), 1)
    # Axes + crosshair
    cv2.line(bgr, (0, cy), (w_out - 1, cy), (100, 100, 100), 1)
    cv2.line(bgr, (cx, 0), (cx, h_out - 1), (100, 100, 100), 1)
    cv2.line(bgr, (cx - 18, cy), (cx + 18, cy), (60, 60, 255), 2)
    cv2.line(bgr, (cx, cy - 18), (cx, cy + 18), (60, 60, 255), 2)

    cv2.rectangle(bgr, (0, 0), (w_out, 28), (15, 15, 20), -1)
    cv2.putText(bgr, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return bgr


def save_station_qa_quad(
    out_path: pathlib.Path,
    lf_f0_overlay: np.ndarray,
    inten_map: np.ndarray,
    depth_map: np.ndarray,
    rgb_bgr: np.ndarray | None,
    header_depth: str,
    header_inten: str,
) -> None:
    """Save 2x2 QA panel (1440x900) combining LF FoV overlay, LiDAR depth/intensity, and LiDAR RGB."""
    tw, th = 720, 450
    p1 = cv2.resize(lf_f0_overlay, (tw, th), interpolation=cv2.INTER_AREA)

    p2 = cv2.resize(depth_map, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(p2, (0, 0), (tw, 26), (15, 15, 20), -1)
    cv2.putText(p2, header_depth, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 180), 1, cv2.LINE_AA)

    p3 = cv2.resize(inten_map, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(p3, (0, 0), (tw, 26), (15, 15, 20), -1)
    cv2.putText(p3, header_inten, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 120), 1, cv2.LINE_AA)

    if rgb_bgr is not None and rgb_bgr.size > 0:
        p4 = cv2.resize(rgb_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cx, cy = tw // 2, th // 2
        cv2.line(p4, (cx - 16, cy), (cx + 16, cy), (0, 255, 255), 1)
        cv2.line(p4, (cx, cy - 16), (cx, cy + 16), (0, 255, 255), 1)
    else:
        p4 = np.full((th, tw, 3), (20, 22, 26), dtype=np.uint8)
        cv2.putText(p4, "LiDAR RGB unavailable", (180, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
    cv2.rectangle(p4, (0, 0), (tw, 26), (15, 15, 20), -1)
    cv2.putText(p4, "Titan M1-R 1080P RGB", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1, cv2.LINE_AA)

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    grid = np.vstack([top, bot])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def write_session_capture_note(session_dir: pathlib.Path, summary: dict[str, Any]) -> None:
    st_lines = []
    for st in summary.get("stations", []):
        lid = st.get("lidar", {})
        c30 = lid.get("corridor_30m", {})
        st_lines.append(
            f"  - {st['station']:10s} | mode={st['mode']:11s} | LF_steps={len(st['lf_steps'])} "
            f"| LiDAR_pts={lid.get('total_valid_points', 0)} | z_apd2_med={c30.get('z_apd2_med_m')} m "
            f"(apd2={c30.get('apd2_pct')}%) | dt={st.get('dt_lf_minus_lidar0_ms')} ms | T_cam={st.get('sensor_temp_c')} C"
        )
    orient_str = "180deg inverted" if summary.get("flip180", True) else "0deg upright"
    mla_b = summary.get("mla_block", 13)
    z_step = summary.get("zoom_step", DEFAULT_ZOOM_200)
    note = (
        f"Session: {session_dir.name}\n"
        f"Updated: {datetime.datetime.now().isoformat(timespec='seconds')}\n"
        f"Camera: MARS-6500-18GTM-TF SN={summary.get('camera_sn')} ({mla_b}x{mla_b} MLA, Mono12, BlackLevel=80, Gain=0dB, reverse_xy=False, {orient_str})\n"
        f"Exposure: {summary.get('exposure_ms')} ms (50Hz integer multiple)\n"
        f"Lens: Nikon AF-S 70-200mm f/2.8E FL ED VR locked at F2.8, zoom locked at 200mm (step {z_step})\n"
        f"LiDAR: Neuvition Titan M1-R (192.168.1.101:6668), power={summary.get('lidar_power_pct')}%, 3 frames/station\n"
        f"Thermal state: TEC=0.0 C\n"
        f"Stations ({len(summary.get('stations', []))}):\n" + "\n".join(st_lines) + "\n"
    )
    tmp_note = session_dir / f".capture_note.txt.tmp"
    tmp_note.write_text(note, encoding="utf-8")
    tmp_note.replace(session_dir / "capture_note.txt")


def cmd_check_lidar(args: argparse.Namespace) -> int:
    print(f"=== TITAN M1-R LIDAR CHECK (power={args.lidar_power}%, n_frames={args.lidar_frames}) ===")
    lidar = llv.LidarWorker(init_power=args.lidar_power, depth_max_m=45.0, auto_start=True)
    try:
        st = wait_lidar_ready(lidar, timeout_s=18.0)
        time.sleep(0.5)
        res = lidar.collect_frames(n_frames=args.lidar_frames, timeout=15.0)
        if not res["ok"]:
            raise RuntimeError(f"LiDAR capture failed: {res['error']}")
        pts, fidx, counts = pack_lidar_frames(res["frames"])
        c30 = summarize_corridor_30m_lidar(pts)
        rgb = lidar.get_latest_rgb()
        st_after = lidar.status()
        inten_map, depth_map = render_lidar_maps(pts)
        print(f"Connected & streaming OK | fps={st_after['fps']} | power={st_after['power_pct']}% | per_frame_pts={counts}")
        print(f"Laser status: {st_after['laser_status']}")
        print(f"Corridor 25-36m summary: {json.dumps(c30, ensure_ascii=False)}")
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            dummy_lf = np.full((450, 720, 3), (18, 20, 24), dtype=np.uint8)
            cv2.putText(dummy_lf, "LiDAR-only check (MARS-6500 untouched)", (70, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 210, 240), 2)
            save_station_qa_quad(
                out_p,
                dummy_lf,
                inten_map,
                depth_map,
                rgb,
                f"Depth 25-36m | z_apd2={c30.get('z_apd2_med_m')}m apd2={c30.get('apd2_pct')}% pts={c30.get('mode_cluster_pts')}",
                f"Intensity | pwr={st_after['power_pct']}% total_pts={len(pts)} ({counts})",
            )
            print(f"Saved LiDAR QA image: {out_p}")
        return 0
    finally:
        lidar.shutdown()


def cmd_preview(args: argparse.Namespace) -> int:
    rig = DualRigController()
    mla_block = int(getattr(args, "mla_block", 13))
    target_sn = resolve_mars_serial(serial=getattr(args, "camera_sn", ""), mla_block=mla_block, rig_cfg=rig.cfg)
    dm, cam, cam_meta = _open_mars_for_fov(serial=target_sn, mla_block=mla_block, rig_cfg=rig.cfg)
    try:
        cam.ExposureTime.set(args.exp_ms * 1000.0)
        exp_ms = float(cam.ExposureTime.get()) / 1000.0
        mst = rig.status()
        raws = cwm.grab_burst(cam, 1)
        arr = raws[0]
        mac = cwm.macro_upright(arr, p=mla_block)
        stats = llv.compute_exact_u16_stats(arr)
        temps = cwm.read_camera_temps(cam)
        zpos = mst.get("zoom", {}).get("pos")
        fpos = mst.get("focus", {}).get("pos")
        title = (
            f"PREVIEW z={zpos} f={fpos} exp={exp_ms:.0f}ms | "
            f"max={stats['max_adu_full']} sat={stats['sat_pct_full']:.4f}% T={temps['sensor_temp_c']}C"
        )
        ov = render_lf_fov_overlay(mac, title)
        out_p = pathlib.Path(args.out or r"C:\Users\Thinkpad\zwo_eaf_sdk\fov_preview_qa.jpg")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"{title} -> {out_p}")
        return 0
    finally:
        try:
            cam.stream_off()
            cam.close_device()
        except Exception:
            pass
        del dm
        rig.close()


def cmd_capture(args: argparse.Namespace) -> int:
    station_name = "".join(c for c in args.station.strip() if c.isalnum() or c in ("-", "_"))
    if not station_name:
        raise ValueError("Invalid --station name")

    # Start LiDAR startup immediately in parallel so its ~4.2s init overlaps with camera/motor setup
    print(f"=== STARTING FOV+LIDAR CAPTURE: station={station_name} (anchor_only={args.anchor_only}) ===")
    lidar = llv.LidarWorker(init_power=args.lidar_power, depth_max_m=45.0, auto_start=True)
    rig = DualRigController()
    mla_block = int(getattr(args, "mla_block", 13))
    target_sn = resolve_mars_serial(serial=getattr(args, "camera_sn", ""), mla_block=mla_block, rig_cfg=rig.cfg)
    dm, cam, cam_meta = _open_mars_for_fov(serial=target_sn, mla_block=mla_block, rig_cfg=rig.cfg)
    try:
        cam.ExposureTime.set(args.exp_ms * 1000.0)
        exp_ms = float(cam.ExposureTime.get()) / 1000.0
        temps0 = cwm.read_camera_temps(cam)

        if args.session_dir:
            session_dir = pathlib.Path(args.session_dir)
        else:
            day_str = datetime.datetime.now().strftime("%Y%m%d")
            ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = pathlib.Path(rf"D:\{day_str}_board2_fov_lidar_30m_{ts_str}_{cam_meta['sn']}")
        session_dir.mkdir(parents=True, exist_ok=True)

        st_root = session_dir / station_name
        if st_root.exists():
            if not args.overwrite:
                raise RuntimeError(f"Station directory already exists: {st_root} (pass --overwrite to replace)")
            shutil.rmtree(st_root)
        st_root.mkdir(parents=True, exist_ok=True)

        # Ensure motors parked cleanly:
        # For --anchor-only, if already at (z200, f0), do NOT touch motors at all (zero disturbance).
        mst0 = rig.status()
        z_cur = int(mst0["zoom"]["pos"])
        f_cur = int(mst0["focus"]["pos"])
        print(f"Initial motors: zoom={z_cur}, focus={f_cur} | cam_temps={temps0} | exp={exp_ms:.1f} ms")

        if args.anchor_only:
            focus_steps = [args.f0]
            if f_cur != args.f0:
                rig.move_safe("focus", args.f0)
            if z_cur != args.zoom:
                rig.move_safe("zoom", args.zoom)
        else:
            focus_steps = [args.f0 + off for off in DEFAULT_OFFAXIS_OFFSETS]
            if z_cur != args.zoom:
                # Park focus first to avoid focus-motor barrel torque coupling
                rig.move_safe("focus", focus_steps[0])
                rig.move_safe("zoom", args.zoom)

        # Wait for LiDAR to finish init and stream fresh frames
        lid_st0 = wait_lidar_ready(lidar, timeout_s=18.0)
        print(f"LiDAR ready: fps={lid_st0['fps']}, power={lid_st0['power_pct']}%, laser={lid_st0['laser_status']}")

        t_station_start = time.time()
        lf_step_records: list[dict[str, Any]] = []
        f0_macro_for_qa: np.ndarray | None = None
        f0_raw_stats: dict[str, Any] = {}
        f0_lf_t0: float | None = None

        lidar_res: dict[str, Any] | None = None
        lidar_rgb: np.ndarray | None = None
        lidar_st_cap: dict[str, Any] = {}

        for idx, f_tgt in enumerate(focus_steps, 1):
            if not (args.anchor_only and f_cur == f_tgt and z_cur == args.zoom):
                pf, ef = rig.move_safe("focus", f_tgt)
                if ef != "E0":
                    raise RuntimeError(f"Focus motor error at f={f_tgt}: {ef}")
            else:
                pf, ef = f_cur, "E0"
            pz = int(rig.get_pos("zoom"))

            is_sync_step = (f_tgt == args.f0) or (len(focus_steps) == 1)
            lid_box: dict[str, Any] = {}
            lid_thread: threading.Thread | None = None
            if is_sync_step:
                def _collect_lid():
                    lid_box["res"] = lidar.collect_frames(n_frames=args.lidar_frames, timeout=15.0)
                    lid_box["rgb"] = lidar.get_latest_rgb()
                    lid_box["status"] = lidar.status()
                lid_thread = threading.Thread(target=_collect_lid, daemon=True)
                lid_thread.start()

            raws, macs, ts_list, g_mad, t_mad, retries = grab_clean_burst_fov(
                cam,
                n_frames=args.n_frames,
                global_mad_thresh=args.global_mad_thresh,
                tile_mad_thresh=args.tile_mad_thresh,
            )

            if lid_thread is not None:
                lid_thread.join(timeout=18.0)
                lidar_res = lid_box.get("res")
                lidar_rgb = lid_box.get("rgb")
                lidar_st_cap = lid_box.get("status", {})
                if not lidar_res or not lidar_res.get("ok"):
                    raise RuntimeError(f"LiDAR sync capture failed: {lidar_res}")

            step_tag = "anchor" if args.anchor_only else "offaxis"
            step_dir = st_root / f"s{idx:03d}_z{pz:05d}_f{pf:05d}_{step_tag}"
            step_dir.mkdir(parents=True, exist_ok=True)
            for fi, arr in enumerate(raws):
                cwm.save_mono12_tiff(step_dir / f"frame_{fi:02d}.tiff", arr)

            full_stats = llv.compute_exact_u16_stats(raws[0])
            master_m = np.mean(macs, axis=0)
            ten, lap = crl.sharpness(master_m)
            temps = cwm.read_camera_temps(cam)

            if is_sync_step:
                f0_macro_for_qa = master_m
                f0_raw_stats = full_stats
                f0_lf_t0 = ts_list[0]

            step_rec = {
                "index": idx,
                "dir": step_dir.name,
                "tag": step_tag,
                "zoom_step": pz,
                "focus_step": int(pf),
                "focus_offset_from_f0": int(pf - args.f0),
                "n_frames": args.n_frames,
                "exposure_ms": exp_ms,
                "t_frames_unix": [round(t, 4) for t in ts_list],
                "global_mad_dn": round(g_mad, 3),
                "worst_tile_mad_dn": round(t_mad, 3),
                "passerby_retries": int(retries),
                "full_tenengrad": round(float(ten), 2),
                "full_lap_var": round(float(lap), 2),
                "sensor_temp_c": temps["sensor_temp_c"],
                "tec_enable": temps["tec_enable"],
                **full_stats,
            }
            lf_step_records.append(step_rec)
            print(
                f"  [{idx}/{len(focus_steps)}] z={pz} f={pf} ({pf - args.f0:+4d}) | "
                f"max={full_stats['max_adu_full']:4d} sat={full_stats['sat_pct_full']:.4f}% "
                f"ten={ten:8.1f} gMAD={g_mad:.2f} tMAD={t_mad:.2f}(r={retries}) T={temps['sensor_temp_c']}C"
            )

        if lidar_res is None:
            raise RuntimeError("Missing LiDAR capture result for station")
        pts, fidx, per_frame_counts = pack_lidar_frames(lidar_res["frames"])
        save_lidar_npz(st_root / "lidar_points.npz", pts, fidx)
        c30 = summarize_corridor_30m_lidar(pts)
        inten_map, depth_map = render_lidar_maps(pts)
        cv2.imwrite(str(st_root / "lidar_map_intensity.jpg"), inten_map, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cv2.imwrite(str(st_root / "lidar_map_depth30m.jpg"), depth_map, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if lidar_rgb is not None:
            cv2.imwrite(str(st_root / "lidar_rgb.png"), lidar_rgb)

        if f0_macro_for_qa is None:
            raise RuntimeError("Missing f0 macro frame for station QA")
        lf_title = (
            f"{station_name} | z={args.zoom} f={args.f0} | max={f0_raw_stats['max_adu_full']} "
            f"sat={f0_raw_stats['sat_pct_full']:.4f}% T={temps0['sensor_temp_c']}C"
        )
        lf_ov = render_lf_fov_overlay(f0_macro_for_qa, lf_title)
        cv2.imwrite(str(st_root / "lf_preview_fov.jpg"), lf_ov, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        qa_quad_path = st_root / f"qa_station_{station_name}.jpg"
        save_station_qa_quad(
            qa_quad_path,
            lf_ov,
            inten_map,
            depth_map,
            lidar_rgb,
            f"Depth 25-36m | z_apd2={c30.get('z_apd2_med_m')}m apd2={c30.get('apd2_pct')}% pts={c30.get('mode_cluster_pts')}",
            f"Intensity | pwr={lidar_st_cap.get('power_pct')}% valid={len(pts)} ({per_frame_counts})",
        )

        lidar_t0 = lidar_res["t_frames_unix"][0] if lidar_res["t_frames_unix"] else None
        dt_ms = round((f0_lf_t0 - lidar_t0) * 1000.0, 1) if (f0_lf_t0 is not None and lidar_t0 is not None) else None

        # Park focus back to sharp f0 so next manual aiming preview is crisp
        if not args.anchor_only:
            rig.move_safe("focus", args.f0)

        station_meta = {
            "station": station_name,
            "mode": "anchor_only" if args.anchor_only else "fov_7step",
            "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - t_station_start, 1),
            "note": args.note,
            "camera_sn": cam_meta["sn"],
            "exposure_ms": exp_ms,
            "sensor_temp_c": temps0["sensor_temp_c"],
            "tec_enable": temps0["tec_enable"],
            "zoom_motor_temp_c": rig.get_temp("zoom"),
            "focus_motor_temp_c": rig.get_temp("focus"),
            "motors_end": rig.status(),
            "dt_lf_minus_lidar0_ms": dt_ms,
            "lf_steps": lf_step_records,
            "lidar": {
                "file": "lidar_points.npz",
                "frames_requested": args.lidar_frames,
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
        write_json_atomic(st_root / "station_meta.json", station_meta, allow_nan=False, indent=2)

        # Update unified session summary + capture_note.txt
        sum_path = session_dir / "fov_lidar_summary.json"
        if sum_path.exists():
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
        else:
            summary = {
                "session_dir": str(session_dir),
                "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "camera_sn": cam_meta["sn"],
                "exposure_ms": exp_ms,
                "zoom_step": args.zoom,
                "f0_step": args.f0,
                "lidar_power_pct": args.lidar_power,
                "stations": [],
            }
        summary["stations"] = [s for s in summary.get("stations", []) if s.get("station") != station_name]
        summary["stations"].append(station_meta)
        summary["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        write_json_atomic(sum_path, summary, allow_nan=False, indent=2)
        write_session_capture_note(session_dir, summary)

        print(
            f"=== DONE station={station_name} in {station_meta['elapsed_s']}s | "
            f"LiDAR z_apd2={c30.get('z_apd2_med_m')}m (apd2={c30.get('apd2_pct')}%, pts={len(pts)}) | "
            f"dt={dt_ms}ms | QA={qa_quad_path} ==="
        )
        print(f"SESSION_DIR={session_dir}")
        return 0
    finally:
        lidar.shutdown()
        try:
            cam.stream_off()
            cam.close_device()
        except Exception:
            pass
        del dm
        rig.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Synchronized Board 2 FoV + Titan M1-R LiDAR capture")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-lidar", action="store_true", help="Test Titan M1-R streaming & 30m depth (no camera/motor access)")
    group.add_argument("--preview", action="store_true", help="Grab 1 upright LF frame with 50%%/70%% FoV guide overlay")
    group.add_argument("--capture", action="store_true", help="Run synchronized LF + LiDAR capture for one station")

    parser.add_argument("--station", type=str, default="center", help="Station name (center/left/right/up/down/...)")
    parser.add_argument("--anchor-only", action="store_true", help="Single f0 step + 3 LiDAR frames without moving parked motors")
    parser.add_argument("--session-dir", type=str, default="", help="Unified session directory on D:\\20261130\\...")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing station directory if re-shooting")
    parser.add_argument("--note", type=str, default="", help="Optional station note")
    parser.add_argument("--zoom", type=int, default=DEFAULT_ZOOM_200, help="Locked zoom step (default 33738 = 200mm)")
    parser.add_argument("--f0", type=int, default=DEFAULT_F0, help="Nominal peak focus step (default 32750)")
    parser.add_argument("--exp-ms", type=float, default=30.0, help="Fixed 50Hz-synced LF exposure in ms")
    parser.add_argument("--n-frames", type=int, default=3, help="LF frames per focus step")
    parser.add_argument("--lidar-power", type=int, default=35, help="Titan M1-R laser power percent")
    parser.add_argument("--lidar-frames", type=int, default=3, help="Fresh post-trigger LiDAR frames per station")
    parser.add_argument("--global-mad-thresh", type=float, default=2.5, help="Full-frame trimmed MAD threshold (DN)")
    parser.add_argument("--tile-mad-thresh", type=float, default=10.0, help="Worst 4x4 tile MAD threshold (DN)")
    parser.add_argument("--mla-block", type=int, default=13, choices=[9, 13], help="MLA pitch block size (13 or 9)")
    parser.add_argument("--sn", "--camera-sn", dest="camera_sn", type=str, default="", help="Override MARS-6500 serial number")
    parser.add_argument("--out", type=str, default="", help="Output QA JPEG path for --check-lidar or --preview")
    args = parser.parse_args()

    if args.check_lidar:
        return cmd_check_lidar(args)
    if args.preview:
        return cmd_preview(args)
    return cmd_capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
