"""Experiment A capture tool: RGB (Blue/Green/Red) pure-color MacBook white-field with black pupil cards.

Designed for Daheng MARS-6500 9x9 (SN: CFR24070002, chromed, Mono12, BL=80, Gain=0 dB, ReverseXY=False).
Motors are read-only and NEVER moved.

Workflow (recommended card-outer order to eliminate knife-edge / pinhole re-insertion jitter across wavelengths):
  1. Empty slot (OPEN): capture BLUE, GREEN, RED with --exp-ms auto
     (auto-picks zero-clipping exposure targeting OPEN center net ~2250 ADU in [2000, 2500] ADU,
     and locks each color's exposure into session_state.json).
  2. Insert black M3_ap18mm ONCE: capture BLUE, GREEN, RED with --exp-ms locked --frames 15.
  3. Insert black M4_half_L ONCE: capture BLUE, GREEN, RED with --exp-ms locked --frames 5.
  4. Optional OPEN_end drift check (3 frames each), then cover lens (M8 + black cloth) and run
     --mode dark to capture 10-frame matched same-temperature darks for all locked exposures.

Also supports color-outer order seamlessly (--exp-ms auto on OPEN, --exp-ms locked on M3/M4).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
import time
import types
from typing import Any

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


def local_now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
    """Atomically write uncompressed 16-bit little-endian Baseline TIFF 6.0."""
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


def write_json_atomic(path: pathlib.Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_camera_temps(cam) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sensor_temp_c": None,
        "mainboard_temp_c": None,
        "temperatures": {},
        "tec_enable": None,
        "tec_target_c": None,
    }
    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            rng = cam.DeviceTemperatureSelector.get_range()
            entries = []
            if isinstance(rng, dict):
                for k, v in rng.items():
                    entries.append((str(k), v) if isinstance(v, int) else (str(v), k))
            if not entries:
                entries = [("Sensor", 1), ("Mainboard", 2)]
            for name, code in entries:
                try:
                    cam.DeviceTemperatureSelector.set(code)
                    if cam.DeviceTemperature.is_implemented() and cam.DeviceTemperature.is_readable():
                        val = round(float(cam.DeviceTemperature.get()), 3)
                        out["temperatures"][name] = val
                        low = name.lower()
                        if "sensor" in low or code == 1:
                            out["sensor_temp_c"] = val
                        elif "mainboard" in low or "board" in low or code == 2:
                            out["mainboard_temp_c"] = val
                except Exception:
                    pass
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
            out["tec_target_c"] = round(float(cam.TecTargetTemperature.get()), 3)
    except Exception:
        pass
    return out


def read_motors_readonly() -> dict[str, Any]:
    try:
        import rig_control  # type: ignore

        rig = rig_control.DualRigController()
        try:
            return {"ok": True, "motors": rig.status()}
        finally:
            rig.close()
    except Exception as e:
        return {"ok": False, "error": str(e), "motors": {}}


def open_camera_auto(force_ip: str = "192.168.102.12", target_sn: str | None = "CFR24070002"):
    if gx is None:
        raise RuntimeError("gxipy not available")
    dm = gx.DeviceManager()
    n, lst = dm.update_device_list(timeout=2000)
    if n == 0 or (target_sn and not any(d.get("sn") == target_sn for d in lst)):
        n_all, lst_all = dm.update_all_device_list(timeout=2000)
        if n_all == 0:
            raise RuntimeError("No Galaxy camera detected")
        chosen = next((d for d in lst_all if target_sn and d.get("sn") == target_sn), lst_all[0])
        if not str(chosen.get("ip", "")).startswith("192.168.102."):
            print(f"[cam] Forcing IP {force_ip} on SN={chosen.get('sn')} MAC={chosen.get('mac')} (was {chosen.get('ip')})")
            dm.gige_force_ip(chosen["mac"], force_ip, "255.255.255.0", "0.0.0.0")
            time.sleep(1.0)
        n, lst = dm.update_device_list(timeout=2000)
        if n == 0:
            raise RuntimeError("Camera unreachable after gige_force_ip")
    chosen = next((d for d in lst if target_sn and d.get("sn") == target_sn), lst[0])
    cam = dm.open_device_by_sn(chosen["sn"])
    return dm, cam, chosen


def configure_camera(cam, black_level: float = 80.0) -> None:
    cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
    if cam.ExposureAuto.is_implemented():
        cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
    if cam.GainAuto.is_implemented():
        cam.GainAuto.set(gx.GxAutoEntry.OFF)
    if cam.BlackLevelAuto.is_implemented():
        cam.BlackLevelAuto.set(gx.GxAutoEntry.OFF)
    if hasattr(cam, "AcquisitionFrameRateMode") and cam.AcquisitionFrameRateMode.is_implemented():
        try:
            cam.AcquisitionFrameRateMode.set(gx.GxSwitchEntry.OFF)
        except Exception:
            pass
    cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO12)
    cam.Gain.set(0.0)
    cam.BlackLevel.set(float(black_level))
    if cam.ReverseX.is_implemented():
        cam.ReverseX.set(False)
    if cam.ReverseY.is_implemented():
        cam.ReverseY.set(False)


def grab_frames_clean(cam, exp_ms: float, n_frames: int, flush_frames: int = 2) -> tuple[list[np.ndarray], float, list[dict[str, Any]]]:
    cam.ExposureTime.set(exp_ms * 1000.0)
    exp_rb_ms = round(float(cam.ExposureTime.get()) / 1000.0, 3)
    if hasattr(cam.data_stream[0], "flush_queue"):
        try:
            cam.data_stream[0].flush_queue()
        except Exception:
            pass
    cam.stream_on()
    timeout_ms = max(5000, int(exp_ms * 4 + 4000))
    frames: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    t_prev = None
    try:
        for _ in range(flush_frames):
            _ = cam.data_stream[0].get_image(timeout=timeout_ms)
        for fi in range(n_frames):
            raw = cam.data_stream[0].get_image(timeout=timeout_ms)
            t_now = time.perf_counter()
            if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                raise RuntimeError(f"Grab failed at exp={exp_ms}ms frame={fi}")
            arr = np.ascontiguousarray(raw.get_numpy_array(), dtype=np.uint16)
            dt_ms = round((t_now - t_prev) * 1000.0, 2) if t_prev is not None else None
            t_prev = t_now
            frames.append(arr)
            meta.append({
                "index": fi,
                "dt_wall_ms": dt_ms,
                "frame_id": int(raw.get_frame_id()) if hasattr(raw, "get_frame_id") else fi,
            })
    finally:
        cam.stream_off()
    return frames, exp_rb_ms, meta


def fast_frame_stats(arr: np.ndarray) -> dict[str, Any]:
    total = int(arr.size)
    min_v = int(arr.min())
    max_v = int(arr.max())
    sat4090 = int(np.count_nonzero(arr >= 4090))
    sat4095 = int(np.count_nonzero(arr >= 4095))
    n_zero = int(np.count_nonzero(arr == 0))
    if max_v <= 4095:
        hist = np.bincount(arr.ravel(), minlength=4096)
        csum = np.cumsum(hist)
        vals = np.arange(4096, dtype=np.float64)
        mean_v = float(np.dot(hist, vals) / total)
        p01 = int(np.searchsorted(csum, int(math.ceil(0.01 * total))))
        p50 = int(np.searchsorted(csum, int(math.ceil(0.50 * total))))
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
        p999 = int(np.searchsorted(csum, int(math.ceil(0.999 * total))))
    else:
        mean_v = float(arr.mean())
        p01, p50, p99, p999 = [float(x) for x in np.percentile(arr, [1, 50, 99, 99.9])]
    return {
        "min": min_v,
        "p01": p01,
        "p50": p50,
        "mean": round(mean_v, 3),
        "p99": p99,
        "p999": p999,
        "max": max_v,
        "sat4090": sat4090,
        "sat4095": sat4095,
        "n_zero": n_zero,
    }


def zone_9_means(img: np.ndarray, box: int = 1000) -> dict[str, float]:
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


def round_clean_exposure_ms(val_ms: float) -> float:
    """Round exposure cleanly (1 ms for <20 ms, 5 ms for 20-100 ms, 10 ms for >100 ms)."""
    val_ms = max(2.0, min(1000.0, float(val_ms)))
    if val_ms < 20.0:
        return max(2.0, round(val_ms))
    if val_ms <= 100.0:
        return max(20.0, round(val_ms / 5.0) * 5.0)
    return min(1000.0, round(val_ms / 10.0) * 10.0)


def auto_pick_open_exposure(
    cam,
    init_ms: float = 40.0,
    dark_pedestal: float = 95.0,
    target_center_net: float = 2050.0,
    max_p999_raw: float = 3250.0,
    hot_px_tol: int = 20,
) -> tuple[float, dict[str, Any], float]:
    """Select clean zero-clipping exposure targeting OPEN micro-cell center net ~2000-2500 ADU.

    Note: macro center-box mean is ~0.82x the microlens peak center and edge midpoints are ~1.13x peak,
    so targeting macro center mean ~2050 ADU with p999 <= 3250 ADU places the microlens cell center
    cleanly in [2000, 2500] ADU with >800 ADU headroom below 4095.
    Tolerates <= hot_px_tol isolated sensor hot pixels (CFR24070002 has 1 fixed hot pixel).
    """
    exp_try = round_clean_exposure_ms(init_ms)
    for _ in range(5):
        frames, exp_rb, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
        arr = frames[0]
        st = fast_frame_stats(arr)
        zs = zone_9_means(arr)
        ctr_net = max(10.0, float(zs["center"]) - dark_pedestal)
        p999_net = max(10.0, float(st["p999"]) - dark_pedestal)
        print(
            f"  [auto-exp] try={exp_rb:6.1f} ms -> center_mean_net={ctr_net:7.1f}, "
            f"p999={st['p999']}, sat4090={st['sat4090']}"
        )
        if st["sat4090"] > hot_px_tol or st["p999"] >= 3950:
            exp_try = round_clean_exposure_ms(exp_rb * 0.45)
            continue
        # Scale toward target_center_net, capped so predicted p999 stays <= max_p999_raw
        scale_ctr = target_center_net / ctr_net
        scale_p999 = (max_p999_raw - dark_pedestal) / p999_net
        scale = min(scale_ctr, scale_p999)
        if 1750.0 <= ctr_net <= 2350.0 and st["p999"] <= max_p999_raw and st["sat4090"] <= hot_px_tol:
            return exp_rb, st, ctr_net
        cand = round_clean_exposure_ms(exp_rb * max(0.25, min(4.0, scale)))
        if abs(cand - exp_rb) < 1.0:
            return exp_rb, st, ctr_net
        exp_try = cand

    frames, exp_rb, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
    arr = frames[0]
    st = fast_frame_stats(arr)
    zs = zone_9_means(arr)
    ctr_net = float(zs["center"]) - dark_pedestal
    if st["sat4090"] > hot_px_tol and exp_rb > 2.0:
        exp_rb = round_clean_exposure_ms(exp_rb * 0.75)
        frames, exp_rb, _ = grab_frames_clean(cam, exp_rb, n_frames=1, flush_frames=2)
        arr = frames[0]
        st = fast_frame_stats(arr)
        zs = zone_9_means(arr)
        ctr_net = float(zs["center"]) - dark_pedestal
    return exp_rb, st, ctr_net


def compute_folded_cell_and_qa(
    master: np.ndarray,
    label: str,
    exp_ms: float,
    stats: dict[str, Any],
    zones: dict[str, float],
    temp_c: float | None,
    out_jpg: pathlib.Path,
    ref_centers_img: np.ndarray | None = None,
    dark_pedestal: float = 95.0,
    pitch_nom: int = 9,
) -> dict[str, Any]:
    """Fold central micro-images (preferring M3 pinhole centers when available) and save QA JPG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = master.shape
    cy, cx = h // 2, w // 2
    net = np.maximum(master.astype(np.float32) - dark_pedestal, 0.0)

    sz = 900
    sub_net = net[cy - sz // 2 : cy + sz // 2, cx - sz // 2 : cx + sz // 2]
    ref_sub = (
        np.maximum(ref_centers_img[cy - sz // 2 : cy + sz // 2, cx - sz // 2 : cx + sz // 2].astype(np.float32) - dark_pedestal, 0.0)
        if ref_centers_img is not None
        else sub_net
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
            cell += sub_net[py - half : py + half + 1, px - half : px + half + 1]
        cell /= len(pks)

    left_m = float(cell[:, :half].mean())
    right_m = float(cell[:, half + 1 :].mean())
    top_m = float(cell[:half, :].mean())
    bot_m = float(cell[half + 1 :, :].mean())
    ctr_v = float(cell[half, half])
    corner_m = float(np.mean([cell[0, 0], cell[0, -1], cell[-1, 0], cell[-1, -1]]))
    edge_mid_m = float(np.mean([cell[0, half], cell[-1, half], cell[half, 0], cell[half, -1]]))
    row_mid = cell[half, :]

    cell_metrics = {
        "n_cells_folded": int(len(pks)),
        "used_external_centers": ref_centers_img is not None,
        "center_net_adu": round(ctr_v, 2),
        "edge_mid_net_adu": round(edge_mid_m, 2),
        "corner_net_adu": round(corner_m, 2),
        "edge_mid_over_center": round(edge_mid_m / max(ctr_v, 1e-6), 5),
        "corner_over_center": round(corner_m / max(ctr_v, 1e-6), 5),
        "row_mid_net_adu": [round(float(v), 2) for v in row_mid],
        "L_over_R": round(left_m / max(right_m, 1e-6), 4),
        "T_over_B": round(top_m / max(bot_m, 1e-6), 4),
        "folded_cell_net_adu": np.round(cell, 2).tolist(),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=120)
    full_s = cv2.resize(net, (467, 350), interpolation=cv2.INTER_AREA)
    im0 = axes[0].imshow(full_s, cmap="viridis", aspect="auto")
    axes[0].set_title(
        f"{label} | {exp_ms:.1f} ms | T={temp_c}C\n"
        f"ctr_net={zones['center'] - dark_pedestal:.0f} p999={stats['p999']} sat4090={stats['sat4090']}"
    )
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    pos_map = {
        "TL": (45, 45), "top": (233, 45), "TR": (420, 45),
        "left": (45, 175), "center": (233, 175), "right": (420, 175),
        "BL": (45, 305), "bottom": (233, 305), "BR": (420, 305),
    }
    for zk, (zx, zy) in pos_map.items():
        if zk in zones:
            axes[0].text(
                zx, zy, f"{zones[zk] - dark_pedestal:.0f}", color="white", ha="center", va="center",
                fontsize=8, fontweight="bold", bbox=dict(facecolor="black", alpha=0.45, pad=1.5, edgecolor="none"),
            )

    c90 = net[cy - 45 : cy + 45, cx - 45 : cx + 45]
    im1 = axes[1].imshow(c90, cmap="inferno", interpolation="nearest")
    axes[1].set_title("Center 90x90 Raw Micro-Images (Net ADU)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(cell, cmap="inferno", interpolation="nearest")
    axes[2].set_title(
        f"Folded {csize}x{csize} (N={len(pks)})\n"
        f"crn/ctr={cell_metrics['corner_over_center']:.4f} | L/R={cell_metrics['L_over_R']:.2f}"
    )
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    for iy in range(csize):
        for ix in range(csize):
            axes[2].text(ix, iy, f"{cell[iy, ix]:.0f}", ha="center", va="center", color="cyan", fontsize=7)

    fig.tight_layout()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)
    return cell_metrics


def load_state(sess_dir: pathlib.Path) -> dict[str, Any]:
    p = sess_dir / "session_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"locked_exp_ms": {}, "captures": [], "darks": []}


def save_state_and_note(sess_dir: pathlib.Path, state: dict[str, Any], meta_header: dict[str, Any]) -> None:
    state["updated_local"] = local_now_str()
    state["meta"] = meta_header
    write_json_atomic(sess_dir / "session_state.json", state)

    lines = [
        f"# capture_note.txt - Experiment A: RGB Pure-Color White-Field ({sess_dir.name})",
        f"updated: {local_now_str()} (P16Gen2 local UTC+8)",
        f"camera: {meta_header.get('model')} (SN: {meta_header.get('sn')}, 9344x7000, Mono12 right-aligned uint16, reverse_xy=False)",
        f"settings: BlackLevel={meta_header.get('black_level')} (Off), Gain=0.0 dB (Off), ExposureAuto=Off, TriggerMode=Off",
        "lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (locked F/2.8 wide open, VR unpowered) + black PLA front pupil cards",
        "light_source: MacBook IPS fullscreen pure primaries BLUE=#0000FF / GREEN=#00FF00 / RED=#FF0000 (True Tone/Night Shift/Auto-Brightness OFF)",
        f"motors_readonly: {json.dumps(meta_header.get('motors_readonly', {}), ensure_ascii=False)}",
        f"locked_exp_ms: {json.dumps(state.get('locked_exp_ms', {}), ensure_ascii=False)}",
        "captures:",
    ]
    for c in state.get("captures", []):
        st = c["master_stats"]
        cm = c["cell_metrics"]
        lines.append(
            f"  - {c['color']:5s} / {c['card']:10s} | exp={c['exp_ms_readback']:6.1f}ms | {c['n_frames']:2d}f | "
            f"T={c['temps_after'].get('sensor_temp_c')}C | ctr={c['zones_9']['center']:.1f} p999={st['p999']} "
            f"sat4090={st['sat4090']} flk={c['flicker_pct']:.2f}% | crn/ctr={cm['corner_over_center']:.4f} L/R={cm['L_over_R']:.2f}"
        )
    lines.append("darks:")
    for d in state.get("darks", []):
        st = d["master_stats"]
        lines.append(
            f"  - dark_{d['exp_tag']} | exp={d['exp_ms_readback']:6.1f}ms | {d['n_frames']:2d}f | "
            f"T={d['temps_after'].get('sensor_temp_c')}C | mean={st['mean']:.3f} p50={st['p50']} n_zero={st['n_zero']}"
        )
    (sess_dir / "capture_note.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment A: RGB pure-color MacBook white-field + black pupil cards")
    parser.add_argument("--session-dir", type=str, required=True, help="Session directory on P16Gen2 (e.g. D:\\20261202\\expA_rgb_white_9x9)")
    parser.add_argument("--mode", type=str, required=True, choices=["probe", "capture", "dark"])
    parser.add_argument("--color", type=str, default="BLUE", choices=["BLUE", "GREEN", "RED", "WHITE", "BLACK"])
    parser.add_argument("--card", type=str, default="OPEN", help="Card label: OPEN, M3_ap18mm, M4_half_L, OPEN_end")
    parser.add_argument("--exp-ms", type=str, default="auto", help="'auto' (OPEN), 'locked' (reuse color's locked exp), or float ms")
    parser.add_argument("--exposures", type=str, default="auto", help="For --mode dark: 'auto' (all locked exps) or comma-separated ms list")
    parser.add_argument("--frames", type=int, default=0, help="Frames to capture (0 = auto default: 15 for M3, 10 for dark, 5 otherwise)")
    parser.add_argument("--init-ms", type=float, default=40.0, help="Initial probe ms for --exp-ms auto")
    parser.add_argument("--target-center-net", type=float, default=2050.0, help="Target OPEN macro center mean net ADU (~2300-2500 cell center)")
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--dark-pedestal", type=float, default=95.0)
    parser.add_argument("--mla-pitch", type=int, default=9)
    parser.add_argument("--target-sn", type=str, default="CFR24070002")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    args = parser.parse_args()

    sess_dir = pathlib.Path(args.session_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(sess_dir)

    # Prefer M3_ap18mm master for crisp center locking in QA display if one already exists
    ref_centers = None
    for cand in sorted(sess_dir.glob("*_M3_ap18mm_*/master_float32.npy")):
        ref_centers = np.load(cand)
        break

    motors = read_motors_readonly()
    dm, cam, dev_info = open_camera_auto(force_ip=args.force_ip, target_sn=args.target_sn or None)
    sn = str(dev_info.get("sn", "UNKNOWN"))
    model = str(dev_info.get("model_name", "MARS-6500"))
    meta_header = {
        "model": model,
        "sn": sn,
        "black_level": float(args.black_level),
        "gain_db": 0.0,
        "reverse_xy": False,
        "motors_readonly": motors.get("motors", {}),
    }

    try:
        configure_camera(cam, black_level=args.black_level)

        if args.mode == "dark":
            n_frames = args.frames if args.frames > 0 else 10
            if args.exposures.strip().lower() == "auto":
                exp_list = sorted({float(v) for v in state.get("locked_exp_ms", {}).values()})
                if not exp_list:
                    raise RuntimeError("No locked exposures found in session_state.json; pass --exposures e.g. '30,60,90'")
            else:
                exp_list = [float(x.strip()) for x in args.exposures.split(",") if x.strip()]

            for exp_ms in exp_list:
                t0 = local_now_str()
                temps_b = read_camera_temps(cam)
                frames, exp_rb, fmeta = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
                temps_a = read_camera_temps(cam)
                exp_tag = f"{int(round(exp_rb)):04d}ms"
                sub_dir = sess_dir / f"DARK_{exp_tag}"
                sub_dir.mkdir(parents=True, exist_ok=True)

                acc = np.zeros_like(frames[0], dtype=np.float64)
                saved_frames = []
                n_zero_any = 0
                for fi, arr in enumerate(frames):
                    fpath = sub_dir / f"frame_{fi:02d}.tif"
                    nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                    st = fast_frame_stats(arr)
                    n_zero_any += st["n_zero"]
                    acc += arr.astype(np.float64)
                    saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

                master = (acc / len(frames)).astype(np.float32)
                np.save(sub_dir / "master_dark_float32.npy", master)
                st_m = fast_frame_stats(np.round(master).astype(np.uint16))
                zs = zone_9_means(master)
                rec = {
                    "exp_tag": exp_tag,
                    "exp_ms_target": exp_ms,
                    "exp_ms_readback": exp_rb,
                    "timestamp_local": t0,
                    "timestamp_utc": utc_now_iso(),
                    "n_frames": len(frames),
                    "temps_before": temps_b,
                    "temps_after": temps_a,
                    "n_zero_any_frame": n_zero_any,
                    "master_stats": st_m,
                    "zones_9": zs,
                    "frames": saved_frames,
                }
                write_json_atomic(sub_dir / "dark_meta.json", rec)
                state["darks"] = [d for d in state.get("darks", []) if d["exp_tag"] != exp_tag]
                state["darks"].append({k: v for k, v in rec.items() if k != "frames"})
                print(
                    f"[DARK] {exp_tag} ({len(frames)}f) | T={temps_a['sensor_temp_c']}C | "
                    f"mean={st_m['mean']:.3f} ctr={zs['center']:.2f} n_zero_any={n_zero_any}"
                )
            save_state_and_note(sess_dir, state, meta_header)
            return 0

        # Determine exposure for probe or capture
        exp_arg = args.exp_ms.strip().lower()
        if exp_arg == "auto":
            exp_ms, st_probe, ctr_net = auto_pick_open_exposure(
                cam,
                init_ms=args.init_ms,
                dark_pedestal=args.dark_pedestal,
                target_center_net=args.target_center_net,
            )
            print(f"[auto-exp] {args.color}/{args.card}: chosen={exp_ms:.1f} ms (ctr_net={ctr_net:.1f}, p999={st_probe['p999']}, sat4090={st_probe['sat4090']})")
        elif exp_arg == "locked":
            if args.color not in state.get("locked_exp_ms", {}):
                raise RuntimeError(f"No locked exposure for color {args.color} yet; capture OPEN with --exp-ms auto first.")
            exp_ms = float(state["locked_exp_ms"][args.color])
            print(f"[locked-exp] {args.color}/{args.card}: using {exp_ms:.1f} ms")
        else:
            exp_ms = float(exp_arg)

        if args.mode == "probe":
            frames, exp_rb, _ = grab_frames_clean(cam, exp_ms, n_frames=3, flush_frames=2)
            means = [float(f.mean()) for f in frames]
            flk_pct = round(100.0 * (max(means) - min(means)) / max(float(np.mean(means)) - args.dark_pedestal, 1.0), 3)
            arr = frames[0]
            st = fast_frame_stats(arr)
            zs = zone_9_means(arr)
            temps = read_camera_temps(cam)
            qa_path = sess_dir / f"probe_{args.color}_{args.card}_{int(round(exp_rb)):04d}ms.jpg"
            cm = compute_folded_cell_and_qa(
                arr.astype(np.float32), f"PROBE {args.color} {args.card}", exp_rb, st, zs,
                temps.get("sensor_temp_c"), qa_path, ref_centers_img=ref_centers,
                dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch,
            )
            print(json.dumps({
                "mode": "probe", "sn": sn, "color": args.color, "card": args.card, "exp_ms": exp_rb,
                "flicker_pct": flk_pct, "temps": temps, "motors": motors.get("motors"),
                "stats": st, "zones_9": zs,
                "cell_metrics": {k: v for k, v in cm.items() if k != "folded_cell_net_adu"},
                "qa_jpg": str(qa_path),
            }, indent=2, ensure_ascii=False))
            return 0

        # Formal capture
        if args.frames > 0:
            n_frames = args.frames
        else:
            n_frames = 15 if "M3" in args.card.upper() else 5

        t0 = local_now_str()
        temps_b = read_camera_temps(cam)
        frames, exp_rb, fmeta = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
        temps_a = read_camera_temps(cam)

        exp_tag = f"{int(round(exp_rb)):04d}ms"
        sub_dir = sess_dir / f"{args.color}_{args.card}_{exp_tag}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        acc = np.zeros_like(frames[0], dtype=np.float64)
        saved_frames = []
        frame_means = []
        for fi, arr in enumerate(frames):
            fpath = sub_dir / f"frame_{fi:02d}.tif"
            nbytes, sha = write_tiff_u16_atomic(fpath, arr)
            st = fast_frame_stats(arr)
            frame_means.append(float(st["mean"]))
            acc += arr.astype(np.float64)
            saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

        flk_pct = round(100.0 * (max(frame_means) - min(frame_means)) / max(float(np.mean(frame_means)) - args.dark_pedestal, 1.0), 3)
        master = (acc / len(frames)).astype(np.float32)
        np.save(sub_dir / "master_float32.npy", master)
        st_m = fast_frame_stats(np.round(master).astype(np.uint16))
        zs = zone_9_means(master)
        qa_path = sess_dir / f"qa_{args.color}_{args.card}_{exp_tag}.jpg"
        cm = compute_folded_cell_and_qa(
            master, f"{args.color} {args.card}", exp_rb, st_m, zs,
            temps_a.get("sensor_temp_c"), qa_path, ref_centers_img=ref_centers,
            dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch,
        )

        # Lock this color's exposure when capturing OPEN
        if args.card.upper() == "OPEN":
            state.setdefault("locked_exp_ms", {})[args.color] = exp_rb

        rec = {
            "color": args.color,
            "card": args.card,
            "exp_tag": exp_tag,
            "exp_ms_target": exp_ms,
            "exp_ms_readback": exp_rb,
            "timestamp_local": t0,
            "timestamp_utc": utc_now_iso(),
            "camera_model": model,
            "camera_sn": sn,
            "pixel_format": "Mono12",
            "black_level": float(args.black_level),
            "gain_db": 0.0,
            "reverse_xy": False,
            "temps_before": temps_b,
            "temps_after": temps_a,
            "motors_readonly": motors.get("motors", {}),
            "n_frames": len(frames),
            "flicker_pct": flk_pct,
            "master_stats": st_m,
            "zones_9": zs,
            "cell_metrics": cm,
            "qa_jpg": qa_path.name,
            "frames": saved_frames,
        }
        write_json_atomic(sub_dir / "card_meta.json", rec)

        key = (args.color, args.card)
        state["captures"] = [c for c in state.get("captures", []) if (c["color"], c["card"]) != key]
        state["captures"].append({k: v for k, v in rec.items() if k != "frames"})
        save_state_and_note(sess_dir, state, meta_header)

        print(
            f"[SAVED] {args.color:5s} / {args.card:10s} @ {exp_rb:6.1f}ms ({len(frames):2d}f) | "
            f"T={temps_a['sensor_temp_c']}C | ctr_net={zs['center'] - args.dark_pedestal:.0f} "
            f"p999={st_m['p999']} sat4090={st_m['sat4090']} flk={flk_pct:.2f}% | "
            f"crn/ctr={cm['corner_over_center']:.4f} L/R={cm['L_over_R']:.2f}"
        )
        return 0
    finally:
        cam.close_device()


if __name__ == "__main__":
    raise SystemExit(main())
