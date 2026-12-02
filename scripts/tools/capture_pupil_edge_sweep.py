"""Experiment B capture tool: Black front pupil cards (OPEN, M4_half_L, M5_half_R, M2_ap25mm)
on a defocused vertical slanted-edge target across 5 focus steps (f_best and +/-250, +/-420 steps).

Designed for Daheng MARS-6500 9x9 (SN: CFR24070002, chromed, 0-deg upright flip180=False, Mono12,
BL=80, Gain=0 dB, ReverseXY=False) + Nikon 70-200mm f/2.8E + dual ZWO EAFN.

Sub-modes (operator swaps physical cards only 4 times total: OPEN -> M4_L -> M5_R -> M2_25, plus M8 dark):
  1. --mode align       : Grab live preview (auto-picks 10ms-multiple zero-clipping exposure on target ROI)
                          and save framing/edge QA JPG (align_qa.jpg) before sweeping.
  2. --mode find-focus  : Optionally run mandatory 15s zoom anchor check (tele soft_min), then coarse-to-fine
                          auto-focus search on the target ROI; locks f_best & exp_ms in session_state.json.
  3. --mode sweep-card  : Automatically sweep all 5 focus steps [f_best+420, +250, 0, -250, -420] via
                          DualRigController.move_safe(use_overshoot=True) with contrast-normalized passerby
                          rejection, atomic 16-bit TIFF saving, and a 5-panel QA montage + in-situ 9x9 pupil
                          crop verifying card identity (OPEN vs M4_L vs M5_R vs M2_25).
  4. --mode dark        : Capture 10-frame matched same-exposure darks with M8 cap / lens covered.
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
sys.path.insert(0, r"C:\Users\Thinkpad\zwo_eaf_sdk")

try:
    import gxipy as gx  # noqa: E402
except ImportError:
    gx = None


DEFAULT_OFFSETS = [420, 250, 0, -250, -420]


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


def write_json_atomic(path: pathlib.Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_camera_temps(cam) -> dict[str, Any]:
    out: dict[str, Any] = {"sensor_temp_c": None, "mainboard_temp_c": None, "tec_enable": None, "tec_target_c": None}
    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            for name, code in [("Sensor", 1), ("Mainboard", 2)]:
                try:
                    cam.DeviceTemperatureSelector.set(code)
                    if cam.DeviceTemperature.is_implemented() and cam.DeviceTemperature.is_readable():
                        val = round(float(cam.DeviceTemperature.get()), 3)
                        if code == 1:
                            out["sensor_temp_c"] = val
                        else:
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


def grab_frames_clean(cam, exp_ms: float, n_frames: int, flush_frames: int = 2) -> tuple[list[np.ndarray], float]:
    cam.ExposureTime.set(exp_ms * 1000.0)
    exp_rb = round(float(cam.ExposureTime.get()) / 1000.0, 3)
    if hasattr(cam.data_stream[0], "flush_queue"):
        try:
            cam.data_stream[0].flush_queue()
        except Exception:
            pass
    cam.stream_on()
    timeout_ms = max(5000, int(exp_ms * 4 + 4000))
    frames: list[np.ndarray] = []
    try:
        for _ in range(flush_frames):
            _ = cam.data_stream[0].get_image(timeout=timeout_ms)
        for fi in range(n_frames):
            raw = cam.data_stream[0].get_image(timeout=timeout_ms)
            if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                raise RuntimeError(f"Grab failed at exp={exp_ms}ms frame={fi}")
            frames.append(np.ascontiguousarray(raw.get_numpy_array(), dtype=np.uint16))
    finally:
        cam.stream_off()
    return frames, exp_rb


def macro_upright(arr: np.ndarray, p: int = 9, flip180: bool = False) -> np.ndarray:
    h, w = (arr.shape[0] // p) * p, (arr.shape[1] // p) * p
    m = arr[:h, :w].reshape(h // p, p, w // p, p).mean(axis=(1, 3)).astype(np.float32)
    return m[::-1, ::-1] if flip180 else m


def central_roi_slices(shape: tuple[int, int], frac: float = 0.28) -> tuple[slice, slice]:
    h, w = shape
    hy = max(16, int(round(h * frac / 2.0)))
    hx = max(16, int(round(w * frac / 2.0)))
    return slice(h // 2 - hy, h // 2 + hy), slice(w // 2 - hx, w // 2 + hx)


def roi_sharpness(macro_up: np.ndarray, roi_frac: float = 0.28) -> tuple[float, float]:
    sy, sx = central_roi_slices(macro_up.shape, frac=roi_frac)
    sub = macro_up[sy, sx].astype(np.float32)
    gx_im = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    gy_im = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
    # Emphasize vertical edge horizontal gradient gx alongside isotropic Tenengrad
    ten_all = float(np.mean(gx_im * gx_im + gy_im * gy_im))
    ten_x = float(np.mean(gx_im * gx_im))
    return ten_all, ten_x


def roi_motion_score(m1: np.ndarray, m2: np.ndarray, roi_frac: float = 0.35) -> tuple[float, float]:
    """Return (trimmed MAD in DN, contrast-normalized MAD fraction) on central ROI."""
    sy, sx = central_roi_slices(m1.shape, frac=roi_frac)
    a = m1[sy, sx]
    b = m2[sy, sx]
    diff = np.abs(a - b).ravel()
    k = max(1, int(0.85 * diff.size))
    mad_dn = float(np.partition(diff, k - 1)[:k].mean())
    contrast = max(float(np.percentile(a, 95) - np.percentile(a, 5)), 20.0)
    return mad_dn, mad_dn / contrast


def grab_clean_burst_passerby_safe(
    cam,
    exp_ms: float,
    n_frames: int,
    mla_block: int = 9,
    flip180: bool = False,
    max_retries: int = 5,
    rel_mad_thresh: float = 0.015,
    abs_mad_floor: float = 3.5,
) -> tuple[list[np.ndarray], list[np.ndarray], float, float, int]:
    """Grab burst with passerby motion rejection scaled safely for both OPEN and dim M2 cards."""
    last_raw: list[np.ndarray] = []
    last_mac: list[np.ndarray] = []
    last_mad = 999.0
    last_rel = 999.0
    for attempt in range(max_retries):
        raws, _ = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
        macs = [macro_upright(f, p=mla_block, flip180=flip180) for f in raws]
        mads, rels = [], []
        for i in range(len(macs) - 1):
            md, rl = roi_motion_score(macs[i], macs[i + 1])
            mads.append(md)
            rels.append(rl)
        worst_mad = max(mads) if mads else 0.0
        worst_rel = max(rels) if rels else 0.0
        last_raw, last_mac, last_mad, last_rel = raws, macs, worst_mad, worst_rel
        if worst_mad <= abs_mad_floor or worst_rel <= rel_mad_thresh:
            return raws, macs, worst_mad, worst_rel, attempt
        print(f"    [motion-reject {attempt + 1}/{max_retries}] MAD={worst_mad:.2f} DN ({worst_rel*100:.2f}%), waiting 1.2s...")
        time.sleep(1.2)
    return last_raw, last_mac, last_mad, last_rel, max_retries


def board_roi_stats(
    raw_arr: np.ndarray,
    macro_up: np.ndarray,
    mla_block: int = 9,
    flip180: bool = False,
    roi_frac: float = 0.28,
    dark_pedestal: float = 95.0,
) -> dict[str, Any]:
    sy, sx = central_roi_slices(macro_up.shape, frac=roi_frac)
    sub_m = macro_up[sy, sx]
    ten_all, ten_x = roi_sharpness(macro_up, roi_frac=roi_frac)

    raw_up = raw_arr[::-1, ::-1] if flip180 else raw_arr
    ry0, ry1 = sy.start * mla_block, min(raw_up.shape[0], sy.stop * mla_block)
    rx0, rx1 = sx.start * mla_block, min(raw_up.shape[1], sx.stop * mla_block)
    sub_raw = raw_up[ry0:ry1, rx0:rx1]

    p05, p50, p95, p99 = [float(x) for x in np.percentile(sub_raw[::2, ::2], [5, 50, 95, 99])]
    return {
        "roi_macro_mean": round(float(sub_m.mean()), 2),
        "roi_raw_p05": round(p05, 1),
        "roi_raw_p50": round(p50, 1),
        "roi_raw_p95": round(p95, 1),
        "roi_raw_p99": round(p99, 1),
        "roi_raw_p99_net": round(p99 - dark_pedestal, 1),
        "roi_raw_max": int(sub_raw.max()),
        "roi_raw_sat4090": int(np.count_nonzero(sub_raw >= 4090)),
        "full_raw_sat4090": int(np.count_nonzero(raw_arr >= 4090)),
        "tenengrad_all": round(ten_all, 2),
        "tenengrad_x": round(ten_x, 2),
    }


def auto_pick_target_exposure_50hz(
    cam,
    mla_block: int = 9,
    flip180: bool = False,
    init_ms: float = 50.0,
    dark_pedestal: float = 95.0,
    target_roi_p99_net: float = 2500.0,
    hot_px_tol: int = 10,
) -> tuple[float, dict[str, Any]]:
    """Auto-pick 10ms-multiple (100 Hz rectified 50 Hz mains flicker-free) exposure on target ROI."""
    exp_try = max(10.0, round(init_ms / 10.0) * 10.0)
    for _ in range(5):
        frames, exp_rb = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
        arr = frames[0]
        m = macro_upright(arr, p=mla_block, flip180=flip180)
        bs = board_roi_stats(arr, m, mla_block=mla_block, flip180=flip180, dark_pedestal=dark_pedestal)
        print(
            f"  [auto-exp] try={exp_rb:5.1f} ms -> roi_p99_net={bs['roi_raw_p99_net']:6.1f}, "
            f"roi_sat4090={bs['roi_raw_sat4090']}, ten_x={bs['tenengrad_x']:.1f}"
        )
        if bs["roi_raw_sat4090"] > hot_px_tol or bs["roi_raw_p99"] >= 3900:
            exp_try = max(10.0, round((exp_rb * 0.5) / 10.0) * 10.0)
            continue
        p99_net = max(20.0, float(bs["roi_raw_p99_net"]))
        if 2000.0 <= p99_net <= 3000.0 and bs["roi_raw_sat4090"] <= hot_px_tol:
            return exp_rb, bs
        cand = max(10.0, min(200.0, round((exp_rb * target_roi_p99_net / p99_net) / 10.0) * 10.0))
        if abs(cand - exp_rb) < 1.0:
            return exp_rb, bs
        exp_try = cand
    frames, exp_rb = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
    arr = frames[0]
    m = macro_upright(arr, p=mla_block, flip180=flip180)
    bs = board_roi_stats(arr, m, mla_block=mla_block, flip180=flip180, dark_pedestal=dark_pedestal)
    return exp_rb, bs


def extract_bright_side_micro_crop(raw_arr: np.ndarray, mla_block: int = 9, flip180: bool = False, dark_pedestal: float = 95.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Find a uniform bright patch inside central target ROI and fold 9x9 micro-images to verify card identity (OPEN/M4/M5/M2)."""
    raw_up = raw_arr[::-1, ::-1] if flip180 else raw_arr
    h, w = raw_up.shape
    cy, cx = h // 2, w // 2
    # Scan a 3x3 grid of 180x180 candidate boxes inside the central 24% of the frame; pick brightest smooth box
    best_patch = raw_up[cy - 90 : cy + 90, cx - 90 : cx + 90]
    best_score = -1.0
    step_y, step_x = int(h * 0.06), int(w * 0.06)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            y0, x0 = cy + dy * step_y - 90, cx + dx * step_x - 90
            patch = raw_up[y0 : y0 + 180, x0 : x0 + 180]
            if patch.shape != (180, 180):
                continue
            # Prefer high mean brightness AND low macro gradient (uniform white part of board, not crossing the edge)
            n_b = 180 // mla_block
            s_b = n_b * mla_block
            p_m = patch[:s_b, :s_b].reshape(n_b, mla_block, n_b, mla_block).mean(axis=(1, 3))
            mean_b = float(p_m.mean()) - dark_pedestal
            std_b = float(p_m.std())
            score = mean_b - 2.0 * std_b
            if score > best_score:
                best_score = score
                best_patch = patch

    net = np.maximum(best_patch.astype(np.float32) - dark_pedestal, 0.0)
    kdil = max(5, mla_block - 2) | 1
    dil = cv2.dilate(net, np.ones((kdil, kdil), np.uint8))
    pks = np.argwhere((net == dil) & (net > np.percentile(net, 80)))
    half = mla_block // 2
    margin = half + 1
    pks = pks[(pks[:, 0] >= margin) & (pks[:, 0] < 180 - margin) & (pks[:, 1] >= margin) & (pks[:, 1] < 180 - margin)]
    csize = 2 * half + 1
    cell = np.zeros((csize, csize), dtype=np.float64)
    if len(pks) > 5:
        for py, px in pks:
            cell += net[py - half : py + half + 1, px - half : px + half + 1]
        cell /= len(pks)
    left_m = float(cell[:, :half].mean())
    right_m = float(cell[:, half + 1 :].mean())
    ctr_v = float(cell[half, half])
    edge_mid = float(np.mean([cell[0, half], cell[-1, half], cell[half, 0], cell[half, -1]]))
    return net[45:135, 45:135], {
        "n_cells": int(len(pks)),
        "bright_center_net": round(ctr_v, 1),
        "edge_over_ctr": round(edge_mid / max(ctr_v, 1e-6), 3),
        "L_over_R": round(left_m / max(right_m, 1e-6), 3),
    }


def save_align_qa(raw_arr: np.ndarray, macro_up: np.ndarray, bstats: dict[str, Any], exp_ms: float, temp_c: float | None, out_jpg: pathlib.Path, mla_block: int = 9, flip180: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=120)
    lo, hi = float(np.percentile(macro_up, 1)), float(np.percentile(macro_up, 99.5))
    axes[0].imshow(macro_up, cmap="gray", vmin=lo, vmax=hi)
    h, w = macro_up.shape
    sy, sx = central_roi_slices((h, w), frac=0.28)
    rect = plt.Rectangle((sx.start, sy.start), sx.stop - sx.start, sy.stop - sy.start, fill=False, edgecolor="lime", lw=1.5)
    axes[0].add_patch(rect)
    axes[0].axhline(h // 2, color="red", lw=0.7, alpha=0.6)
    axes[0].axvline(w // 2, color="red", lw=0.7, alpha=0.6)
    axes[0].set_title(f"Full Upright Macro | exp={exp_ms:.0f}ms T={temp_c}C\nroi_p99_net={bstats['roi_raw_p99_net']:.0f} sat={bstats['roi_raw_sat4090']}")

    sub = macro_up[sy, sx]
    axes[1].imshow(sub, cmap="gray", vmin=float(np.percentile(sub, 1)), vmax=float(np.percentile(sub, 99.5)))
    axes[1].set_title(f"Target Central ROI ({sub.shape[1]}x{sub.shape[0]} vpx)\nten_x={bstats['tenengrad_x']:.1f} ten_all={bstats['tenengrad_all']:.1f}")

    crop90, pm = extract_bright_side_micro_crop(raw_arr, mla_block=mla_block, flip180=flip180)
    axes[2].imshow(crop90, cmap="inferno", interpolation="nearest")
    axes[2].set_title(f"Bright-side 90x90 Raw MLA\nctr={pm['bright_center_net']} edge/ctr={pm['edge_over_ctr']} L/R={pm['L_over_R']}")

    fig.tight_layout()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def save_card_sweep_qa(tiles: list[tuple[np.ndarray, str]], crop90: np.ndarray, pm: dict[str, Any], card: str, out_jpg: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=120)
    ax_flat = axes.ravel()
    for i, (sub_m, lbl) in enumerate(tiles[:5]):
        lo, hi = float(np.percentile(sub_m, 1)), float(np.percentile(sub_m, 99.5))
        ax_flat[i].imshow(sub_m, cmap="gray", vmin=lo, vmax=hi)
        ax_flat[i].set_title(lbl, fontsize=9)
    ax_flat[5].imshow(crop90, cmap="inferno", interpolation="nearest")
    ax_flat[5].set_title(
        f"CARD CHECK: {card}\nbright_ctr={pm['bright_center_net']} | edge/ctr={pm['edge_over_ctr']} | L/R={pm['L_over_R']}",
        fontsize=9,
    )
    fig.suptitle(f"Experiment B Focus Sweep QA - {card}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def load_state(sess_dir: pathlib.Path) -> dict[str, Any]:
    p = sess_dir / "session_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"cards": {}, "dark": None}


def save_state_and_note(sess_dir: pathlib.Path, state: dict[str, Any]) -> None:
    state["updated_local"] = local_now_str()
    write_json_atomic(sess_dir / "session_state.json", state)

    m = state.get("meta", {})
    lines = [
        f"# capture_note.txt - Experiment B: Black Pupil Cards Defocused Vertical Slanted-Edge Sweep ({sess_dir.name})",
        f"updated: {local_now_str()} (P16Gen2 local UTC+8)",
        f"camera: {m.get('model')} (SN: {m.get('sn')}, 9344x7000, Mono12 right-aligned uint16, reverse_xy=False, flip180={m.get('flip180')})",
        f"settings: Exposure={state.get('locked_exp_ms')} ms (50Hz synced), BlackLevel={m.get('black_level')} (Off), Gain=0.0 dB (Off)",
        f"lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (locked F/2.8, VR unpowered), zoom_step={state.get('z200_step')}, f_best={state.get('f_best')}",
        f"target: {state.get('target_note', 'vertical slanted black/white edge at 15-30m')}",
        f"pre_scan_zoom_anchor: {json.dumps(state.get('zoom_anchor_check', {}), ensure_ascii=False)}",
        "cards:",
    ]
    for card_name, cinfo in state.get("cards", {}).items():
        pm = cinfo.get("pupil_check", {})
        lines.append(
            f"  - {card_name:10s} | {len(cinfo.get('stations', []))} steps x {cinfo.get('n_frames')}f | "
            f"pupil L/R={pm.get('L_over_R')} edge/ctr={pm.get('edge_over_ctr')} bright_ctr={pm.get('bright_center_net')}"
        )
        for st in cinfo.get("stations", []):
            lines.append(
                f"      f={st['focus_step']} (df={st['df_from_best']:+4d}) | ten_x={st['tenengrad_x']:8.1f} "
                f"roi_p99={st['roi_raw_p99']:.0f} sat={st['roi_raw_sat4090']} mad={st['inter_frame_mad_dn']:.2f}(r={st['passerby_retries']}) T={st['sensor_temp_c']}C"
            )
    if state.get("dark"):
        d = state["dark"]
        lines.append(
            f"dark: exp={d['exp_ms_readback']}ms x {d['n_frames']}f | T={d['temps_after'].get('sensor_temp_c')}C | "
            f"mean={d['master_stats']['mean']:.3f} n_zero_any={d['n_zero_any_frame']}"
        )
    (sess_dir / "capture_note.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment B: Black pupil cards defocused vertical slanted-edge focus sweep")
    parser.add_argument("--session-dir", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["align", "find-focus", "sweep-card", "dark"])
    parser.add_argument("--card", type=str, default="OPEN", choices=["OPEN", "M4_half_L", "M5_half_R", "M2_ap25mm"])
    parser.add_argument("--exp-ms", type=str, default="auto", help="'auto', 'locked', or float ms (10ms multiple recommended)")
    parser.add_argument("--f-best", type=int, default=None, help="Override f_best focus step")
    parser.add_argument("--offsets", type=str, default="420,250,0,-250,-420", help="Comma-separated focus offsets from f_best")
    parser.add_argument("--frames", type=int, default=0, help="Frames per step (0 = default: 15 for M2_ap25mm, 10 for dark, 5 otherwise)")
    parser.add_argument("--search-lo", type=int, default=32250, help="Coarse focus search lower bound (clamped to soft_min)")
    parser.add_argument("--search-hi", type=int, default=34550, help="Coarse focus search upper bound (clamped to soft_max)")
    parser.add_argument("--skip-zoom-check", action="store_true", help="Skip 15s zoom overshoot anchor check in find-focus")
    parser.add_argument("--target-note", type=str, default="", help="Short description of target board and distance")
    parser.add_argument("--mla-block", type=int, default=9)
    parser.add_argument("--flip180", action="store_true", help="Set only if camera mounted 180-deg inverted (9x9 is upright by default)")
    parser.add_argument("--black-level", type=float, default=80.0)
    parser.add_argument("--dark-pedestal", type=float, default=95.0)
    parser.add_argument("--target-sn", type=str, default="CFR24070002")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    args = parser.parse_args()

    sess_dir = pathlib.Path(args.session_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(sess_dir)
    if args.target_note:
        state["target_note"] = args.target_note

    from rig_control import DualRigController  # type: ignore

    rig = DualRigController()
    zc = rig.cfg["motors"]["zoom"]
    fc = rig.cfg["motors"]["focus"]
    z200 = int(zc["soft_min"])
    f_lo_lim, f_hi_lim = int(fc["soft_min"]), int(fc["soft_max"])

    dm, cam, dev_info = open_camera_auto(force_ip=args.force_ip, target_sn=args.target_sn or None)
    sn = str(dev_info.get("sn", "UNKNOWN"))
    model = str(dev_info.get("model_name", "MARS-6500"))
    state["meta"] = {
        "model": model,
        "sn": sn,
        "mla_block": args.mla_block,
        "flip180": bool(args.flip180),
        "black_level": float(args.black_level),
        "gain_db": 0.0,
        "reverse_xy": False,
        "rig_calibrated_at": rig.cfg.get("calibrated_at"),
    }
    state["z200_step"] = z200

    try:
        configure_camera(cam, black_level=args.black_level)

        if args.mode == "align":
            exp_arg = args.exp_ms.strip().lower()
            if exp_arg == "auto":
                exp_ms, _ = auto_pick_target_exposure_50hz(cam, mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)
            elif exp_arg == "locked":
                exp_ms = float(state["locked_exp_ms"])
            else:
                exp_ms = float(exp_arg)
            frames, exp_rb = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=2)
            arr = frames[0]
            m = macro_upright(arr, p=args.mla_block, flip180=args.flip180)
            bs = board_roi_stats(arr, m, mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)
            temps = read_camera_temps(cam)
            qa_path = sess_dir / "align_qa.jpg"
            save_align_qa(arr, m, bs, exp_rb, temps.get("sensor_temp_c"), qa_path, mla_block=args.mla_block, flip180=args.flip180)
            state["locked_exp_ms"] = exp_rb
            save_state_and_note(sess_dir, state)
            print(json.dumps({
                "mode": "align", "sn": sn, "exp_ms": exp_rb, "temps": temps,
                "motors": rig.status(), "board_roi_stats": bs, "qa_jpg": str(qa_path),
            }, indent=2, ensure_ascii=False))
            return 0

        if args.mode == "find-focus":
            import calibrate_rig_limits as crl  # type: ignore

            # Ensure zoom is settled at z200 via overshoot
            pz0, ez0 = rig.move_safe("zoom", z200, use_overshoot=True)
            if ez0 != "E0":
                raise RuntimeError(f"Zoom move_safe to {z200} failed: {ez0}")

            # Resolve exposure first
            exp_arg = args.exp_ms.strip().lower()
            if exp_arg == "auto":
                exp_ms, _ = auto_pick_target_exposure_50hz(cam, mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)
            elif exp_arg == "locked" and state.get("locked_exp_ms"):
                exp_ms = float(state["locked_exp_ms"])
            else:
                exp_ms = float(exp_arg)
            state["locked_exp_ms"] = exp_ms
            print(f"[find-focus] Locked exp={exp_ms:.1f} ms | z={pz0}")

            # Optional mandatory 15s zoom anchor check
            if not args.skip_zoom_check:
                print("=== 15s PRE-SCAN ZOOM ANCHOR CHECK ===")
                r0, m0_list, _, _, _ = grab_clean_burst_passerby_safe(cam, exp_ms, 2, args.mla_block, args.flip180)
                rig.move_safe("zoom", z200 + 250, use_overshoot=False)
                pz1, ez1 = rig.move_safe("zoom", z200, use_overshoot=False)
                r1, m1_list, _, _, _ = grab_clean_burst_passerby_safe(cam, exp_ms, 2, args.mla_block, args.flip180)
                sc, cc = crl.est_scale(m0_list[-1], m1_list[-1], 0.98, 1.02)
                slip_st = round(abs(math.log(max(sc, 1e-6)) / 0.000318), 2)
                state["zoom_anchor_check"] = {"pz0": pz0, "pz1": pz1, "err": f"{ez0}/{ez1}", "scale": round(sc, 5), "cc": round(cc, 5), "slip_steps": slip_st}
                print(f"Zoom anchor check: scale={sc:.5f} (~{slip_st:.2f} st), cc={cc:.5f}, err={ez0}/{ez1}")
                if slip_st > 3.5 or ez1 != "E0":
                    raise RuntimeError(f"Zoom anchor check FAILED: {state['zoom_anchor_check']}")

            # Coarse search descending (keeps approach monotonic)
            s_lo = max(f_lo_lim + 100, args.search_lo)
            s_hi = min(f_hi_lim - 100, args.search_hi)
            coarse_pts = list(range(s_hi, s_lo - 1, -160))
            if coarse_pts[-1] != s_lo:
                coarse_pts.append(s_lo)
            trace: list[dict[str, Any]] = []
            best_f, best_t = coarse_pts[0], -1.0
            print(f"=== COARSE FOCUS SEARCH [{s_lo}..{s_hi}] ({len(coarse_pts)} pts) ===")
            for ft in coarse_pts:
                pf, ef = rig.move_safe("focus", ft, use_overshoot=True)
                if ef != "E0":
                    raise RuntimeError(f"Focus move error at {ft}: {ef}")
                raws, _ = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=1)
                m = macro_upright(raws[0], p=args.mla_block, flip180=args.flip180)
                t_all, t_x = roi_sharpness(m)
                trace.append({"stage": "coarse", "f": int(pf), "ten_x": round(t_x, 2), "ten_all": round(t_all, 2)})
                print(f"  [coarse] f={pf} | ten_x={t_x:9.1f} ten_all={t_all:9.1f}")
                if t_x > best_t:
                    best_f, best_t = int(pf), t_x

            # Fine search +/-200 around coarse best, step 40
            f_lo_fine = max(f_lo_lim, best_f - 200)
            f_hi_fine = min(f_hi_lim, best_f + 200)
            fine_pts = list(range(f_hi_fine, f_lo_fine - 1, -40))
            print(f"=== FINE FOCUS SEARCH [{f_lo_fine}..{f_hi_fine}] ({len(fine_pts)} pts) ===")
            for ft in fine_pts:
                pf, ef = rig.move_safe("focus", ft, use_overshoot=True)
                if ef != "E0":
                    raise RuntimeError(f"Focus move error at {ft}: {ef}")
                raws, _ = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=1)
                m = macro_upright(raws[0], p=args.mla_block, flip180=args.flip180)
                t_all, t_x = roi_sharpness(m)
                trace.append({"stage": "fine", "f": int(pf), "ten_x": round(t_x, 2), "ten_all": round(t_all, 2)})
                print(f"  [fine]   f={pf} | ten_x={t_x:9.1f} ten_all={t_all:9.1f}")
                if t_x > best_t:
                    best_f, best_t = int(pf), t_x

            # Re-verify exposure right at f_best (sharp edge can have slightly higher local peak than defocused!)
            rig.move_safe("focus", best_f, use_overshoot=True)
            if exp_arg == "auto":
                exp_ms, bs_best = auto_pick_target_exposure_50hz(cam, mla_block=args.mla_block, flip180=args.flip180, init_ms=exp_ms, dark_pedestal=args.dark_pedestal)
            else:
                raws_b, _ = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=2)
                bs_best = board_roi_stats(raws_b[0], macro_upright(raws_b[0], p=args.mla_block, flip180=args.flip180), mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)

            state["f_best"] = int(best_f)
            state["locked_exp_ms"] = float(exp_ms)
            state["focus_search_trace"] = trace
            save_state_and_note(sess_dir, state)

            # Save sharpness curve plot
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120)
            c_pts = [x for x in trace if x["stage"] == "coarse"]
            f_pts = [x for x in trace if x["stage"] == "fine"]
            ax.plot([x["f"] for x in c_pts], [x["ten_x"] for x in c_pts], "o--", label="Coarse (step 160)")
            ax.plot([x["f"] for x in f_pts], [x["ten_x"] for x in f_pts], "s-", label="Fine (step 40)")
            ax.axvline(best_f, color="red", ls=":", lw=1.5, label=f"f_best = {best_f}")
            for off in DEFAULT_OFFSETS:
                if off != 0:
                    ax.axvline(best_f + off, color="gray", ls="--", lw=0.8, alpha=0.6)
            ax.set_xlabel("Focus Motor Step")
            ax.set_ylabel("Vertical-Edge Horizontal Tenengrad")
            ax.set_title(f"Experiment B Auto-Focus Curve | f_best={best_f} | locked exp={exp_ms:.0f} ms")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8.5)
            fig.tight_layout()
            fig.savefig(sess_dir / "focus_peak_qa.png")
            plt.close(fig)

            # Also save align QA right at f_best
            raws_b, _ = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=2)
            m_b = macro_upright(raws_b[0], p=args.mla_block, flip180=args.flip180)
            bs_b = board_roi_stats(raws_b[0], m_b, mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)
            save_align_qa(raws_b[0], m_b, bs_b, exp_ms, read_camera_temps(cam).get("sensor_temp_c"), sess_dir / "f_best_qa.jpg", mla_block=args.mla_block, flip180=args.flip180)

            print(f"[DONE find-focus] f_best={best_f} | locked exp={exp_ms:.1f} ms | plan={[best_f + o for o in DEFAULT_OFFSETS]}")
            return 0

        if args.mode == "sweep-card":
            f_best = int(args.f_best) if args.f_best is not None else int(state.get("f_best", 0))
            if f_best <= 0:
                raise RuntimeError("f_best not set; run --mode find-focus first or pass --f-best")
            exp_arg = args.exp_ms.strip().lower()
            if exp_arg in ("auto", "locked"):
                if not state.get("locked_exp_ms"):
                    raise RuntimeError("locked_exp_ms not set; run --mode find-focus first or pass --exp-ms")
                exp_ms = float(state["locked_exp_ms"])
            else:
                exp_ms = float(exp_arg)
            n_frames = args.frames if args.frames > 0 else (15 if args.card == "M2_ap25mm" else 5)
            offsets = [int(x.strip()) for x in args.offsets.split(",") if x.strip()]

            # Keep zoom locked at z200 (check read-only first; move only if drifted)
            cur_z = rig.get_pos("zoom")
            if cur_z != z200:
                pz, ez = rig.move_safe("zoom", z200, use_overshoot=True)
                if ez != "E0":
                    raise RuntimeError(f"Zoom re-lock to {z200} failed: {ez}")
            else:
                pz = cur_z

            card_dir = sess_dir / args.card
            card_dir.mkdir(parents=True, exist_ok=True)
            stations: list[dict[str, Any]] = []
            qa_tiles: list[tuple[np.ndarray, str]] = []
            pupil_crop90 = None
            pupil_meta: dict[str, Any] = {}
            t_start = time.perf_counter()

            print(f"=== SWEEP CARD: {args.card} | z={pz} f_best={f_best} exp={exp_ms:.1f}ms | {len(offsets)} steps x {n_frames}f ===")
            for si, off in enumerate(offsets, 1):
                f_tgt = int(max(f_lo_lim, min(f_hi_lim, f_best + off)))
                pf, ef = rig.move_safe("focus", f_tgt, use_overshoot=True)
                if ef != "E0":
                    raise RuntimeError(f"Focus move error at {f_tgt}: {ef}")

                temps_b = read_camera_temps(cam)
                raws, macs, mad_dn, mad_rel, retries = grab_clean_burst_passerby_safe(
                    cam, exp_ms, n_frames=n_frames, mla_block=args.mla_block, flip180=args.flip180
                )
                temps_a = read_camera_temps(cam)

                off_tag = f"df{off:+04d}".replace("+", "p").replace("-", "m")
                st_dir = card_dir / f"s{si:02d}_f{pf:05d}_{off_tag}"
                st_dir.mkdir(parents=True, exist_ok=True)
                saved_frames = []
                for fi, arr in enumerate(raws):
                    fpath = st_dir / f"frame_{fi:02d}.tif"
                    nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                    saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha})

                mean_mac = np.mean(macs, axis=0)
                bs = board_roi_stats(raws[0], mean_mac, mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)
                sy, sx = central_roi_slices(mean_mac.shape, frac=0.28)
                qa_tiles.append((
                    mean_mac[sy, sx],
                    f"{args.card} | f={pf} (df={off:+d})\nten_x={bs['tenengrad_x']:.0f} p99={bs['roi_raw_p99']:.0f} sat={bs['roi_raw_sat4090']}",
                ))
                if off == 0 or pupil_crop90 is None:
                    pupil_crop90, pupil_meta = extract_bright_side_micro_crop(raws[0], mla_block=args.mla_block, flip180=args.flip180, dark_pedestal=args.dark_pedestal)

                rec = {
                    "step_index": si,
                    "dir": st_dir.name,
                    "card": args.card,
                    "zoom_step": int(pz),
                    "focus_step": int(pf),
                    "df_from_best": int(pf - f_best),
                    "focus_err": ef,
                    "n_frames": len(raws),
                    "exposure_ms": exp_ms,
                    "inter_frame_mad_dn": round(mad_dn, 3),
                    "inter_frame_mad_rel": round(mad_rel, 5),
                    "passerby_retries": int(retries),
                    "temps_before": temps_b,
                    "temps_after": temps_a,
                    "sensor_temp_c": temps_a.get("sensor_temp_c"),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    **bs,
                    "frames": saved_frames,
                }
                write_json_atomic(st_dir / "station_meta.json", rec)
                stations.append({k: v for k, v in rec.items() if k != "frames"})
                print(
                    f"  [{si}/{len(offsets)}] {args.card:10s} f={pf} (df={pf-f_best:+4d}) | "
                    f"ten_x={bs['tenengrad_x']:8.1f} p99={bs['roi_raw_p99']:6.1f} sat={bs['roi_raw_sat4090']} "
                    f"mad={mad_dn:.2f}(r={retries}) T={temps_a.get('sensor_temp_c')}C | {rec['elapsed_s']:5.1f}s"
                )

            qa_jpg = sess_dir / f"qa_{args.card}.jpg"
            if pupil_crop90 is not None:
                save_card_sweep_qa(qa_tiles, pupil_crop90, pupil_meta, args.card, qa_jpg)

            state.setdefault("cards", {})[args.card] = {
                "card": args.card,
                "captured_local": local_now_str(),
                "n_frames": n_frames,
                "exposure_ms": exp_ms,
                "pupil_check": pupil_meta,
                "qa_jpg": qa_jpg.name,
                "stations": stations,
            }
            save_state_and_note(sess_dir, state)
            print(
                f"[DONE CARD] {args.card} | pupil_check={pupil_meta} | QA={qa_jpg}"
            )
            return 0

        if args.mode == "dark":
            exp_arg = args.exp_ms.strip().lower()
            if exp_arg in ("auto", "locked"):
                if not state.get("locked_exp_ms"):
                    raise RuntimeError("locked_exp_ms not set; pass --exp-ms")
                exp_ms = float(state["locked_exp_ms"])
            else:
                exp_ms = float(exp_arg)
            n_frames = args.frames if args.frames > 0 else 10

            temps_b = read_camera_temps(cam)
            raws, exp_rb = grab_frames_clean(cam, exp_ms, n_frames=n_frames, flush_frames=2)
            temps_a = read_camera_temps(cam)

            exp_tag = f"{int(round(exp_rb)):04d}ms"
            dark_dir = sess_dir / f"DARK_{exp_tag}"
            dark_dir.mkdir(parents=True, exist_ok=True)
            acc = np.zeros_like(raws[0], dtype=np.float64)
            n_zero_any = 0
            saved_frames = []
            for fi, arr in enumerate(raws):
                fpath = dark_dir / f"frame_{fi:02d}.tif"
                nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                nz = int(np.count_nonzero(arr == 0))
                n_zero_any += nz
                acc += arr.astype(np.float64)
                saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, "mean": round(float(arr.mean()), 3), "n_zero": nz})

            master = (acc / len(raws)).astype(np.float32)
            np.save(dark_dir / "master_dark_float32.npy", master)
            st_m = {
                "mean": round(float(master.mean()), 4),
                "median": round(float(np.median(master[::4, ::4])), 2),
                "min": round(float(master.min()), 2),
                "max": round(float(master.max()), 2),
            }
            drec = {
                "exp_tag": exp_tag,
                "exp_ms_readback": exp_rb,
                "timestamp_local": local_now_str(),
                "n_frames": len(raws),
                "temps_before": temps_b,
                "temps_after": temps_a,
                "n_zero_any_frame": n_zero_any,
                "master_stats": st_m,
                "frames": saved_frames,
            }
            write_json_atomic(dark_dir / "dark_meta.json", drec)
            state["dark"] = {k: v for k, v in drec.items() if k != "frames"}
            save_state_and_note(sess_dir, state)
            print(f"[DARK DONE] {exp_tag} ({len(raws)}f) | T={temps_a.get('sensor_temp_c')}C | mean={st_m['mean']:.3f} n_zero_any={n_zero_any}")
            return 0
    finally:
        cam.close_device()
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
