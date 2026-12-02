"""Multi-card front pupil-mask white-field / target capture and instant micro-image QA tool.

Designed for Daheng MARS-6500 (9x9 or 13x13, Mono12) with the V2.3 3D-printed front aperture
clamshell kit (OPEN, M1_ap35, M2_ap25, M3_ap18, M4_half_L, M5_half_R, M6_half_TOP, M7_half_BOT,
M8_dark_cap).

Features:
  - Auto-connects (with gige_force_ip fallback if LLA), reads TRUE BOOL_TEC_ENABLE & SensorTemp,
    reads ZWO EAFN motor positions read-only (never moves motors).
  - Auto-exposure finder (--auto-exp) preferring exact matched dark-field exposures
    {10, 20, 30, 50, 80, 200, 500, 1000} ms when peak lands safely in [1600, 3500] ADU with 0 sat.
  - Stream restart + queue flush + discard frames per exposure (zero stale-buffer risk).
  - Atomic uncompressed 16-bit Baseline TIFF 6.0 saving + float32 master + per-card QA JPG showing
    full-frame 9-zone illumination map, 1:1 center micro-image crop, 4-edge micro-image crops,
    and folded 9x9/13x13 micro-image with L/R/T/B half-pupil orientation balance check.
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

DARK_GRID_MS = [5.0, 10.0, 20.0, 30.0, 50.0, 80.0, 200.0, 500.0, 1000.0]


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
    out: dict = {"sensor_temp_c": None, "mainboard_temp_c": None, "temperatures": {}, "tec_enable": None, "tec_target_c": None}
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


def open_camera_auto(force_ip: str = "192.168.102.12", target_sn: str | None = None):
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


def grab_frames_clean(cam, exp_ms: float, n_frames: int, flush_frames: int = 2) -> tuple[list[np.ndarray], float, list[dict]]:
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
    meta: list[dict] = []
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
            meta.append({"index": fi, "dt_wall_ms": dt_ms, "frame_id": int(raw.get_frame_id()) if hasattr(raw, "get_frame_id") else fi})
    finally:
        cam.stream_off()
    return frames, exp_rb_ms, meta


def fast_frame_stats(arr: np.ndarray) -> dict:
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


def auto_pick_exposure(cam, init_ms: float = 30.0, dark_pedestal: float = 94.0, target_p999: float = 2800.0) -> tuple[float, dict]:
    """Probe and select exposure targeting p99.9 ~ 2800 ADU (zero clipping), preferring DARK_GRID_MS."""
    exp_try = init_ms
    for _ in range(3):
        frames, _, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
        st = fast_frame_stats(frames[0])
        net_peak = max(10.0, float(st["p999"]) - dark_pedestal)
        if st["sat4090"] > 0:
            exp_try = max(1.0, round(exp_try * 0.45, 1))
            continue
        est_ms = exp_try * (target_p999 - dark_pedestal) / net_peak
        est_ms = min(1000.0, max(1.0, est_ms))
        # Prefer exact DARK_GRID_MS if predicted p999 stays safely in [1650, 3450] ADU
        best_grid = None
        best_err = 1e9
        for g in DARK_GRID_MS:
            pred = dark_pedestal + net_peak * (g / exp_try)
            if 1650.0 <= pred <= 3450.0:
                err = abs(pred - target_p999)
                if err < best_err:
                    best_err = err
                    best_grid = g
        chosen = best_grid if best_grid is not None else round(est_ms / 5.0) * 5.0
        chosen = min(1000.0, max(2.0, float(chosen)))
        # Verify chosen once if it changed significantly
        if abs(chosen - exp_try) / max(exp_try, 1.0) < 0.08 and st["sat4090"] == 0:
            return exp_try, st
        exp_try = chosen
    frames, _, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
    st = fast_frame_stats(frames[0])
    # Final safety clamp if any clipping occurred
    if st["sat4090"] > 0 and exp_try > 2.0:
        exp_try = max(2.0, round(exp_try * 0.75, 1))
        frames, _, _ = grab_frames_clean(cam, exp_try, n_frames=1, flush_frames=2)
        st = fast_frame_stats(frames[0])
    return exp_try, st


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


def compute_folded_cell_and_qa(
    master: np.ndarray,
    card_name: str,
    exp_ms: float,
    stats: dict,
    zones: dict,
    temp_c: float | None,
    out_jpg: pathlib.Path,
    ref_centers_img: np.ndarray | None = None,
    dark_pedestal: float = 94.0,
    pitch_nom: int = 9,
) -> dict:
    """Fold center micro-images onto an odd cell box using OPEN white-field centers (if provided)
    or self local peaks, compute L/R/T/B half-pupil balance, and save visual QA JPEG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = master.shape
    cy, cx = h // 2, w // 2
    net = np.maximum(master.astype(np.float32) - dark_pedestal, 0.0)

    # Folded micro-image in center 900x900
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

    cell_size = 2 * half + 1
    cell = np.zeros((cell_size, cell_size), dtype=np.float64)
    if len(pks) > 10:
        for py, px in pks:
            cell += sub_net[py - half : py + half + 1, px - half : px + half + 1]
        cell /= len(pks)

    # Compute L/R and T/B balance (excluding exact center col/row)
    left_m = float(cell[:, :half].mean())
    right_m = float(cell[:, half + 1 :].mean())
    top_m = float(cell[:half, :].mean())
    bot_m = float(cell[half + 1 :, :].mean())
    ctr_v = float(cell[half, half])
    corner_m = float(np.mean([cell[0, 0], cell[0, -1], cell[-1, 0], cell[-1, -1]]))
    edge_mid_m = float(np.mean([cell[0, half], cell[-1, half], cell[half, 0], cell[half, -1]]))

    # Centroid inside cell
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    c_pos = np.maximum(cell - np.percentile(cell, 10), 0.0)
    csum = float(c_pos.sum())
    cent_y = float((c_pos * yy).sum() / csum) if csum > 0 else 0.0
    cent_x = float((c_pos * xx).sum() / csum) if csum > 0 else 0.0

    cell_metrics = {
        "n_cells_folded": int(len(pks)),
        "used_external_open_centers": ref_centers_img is not None,
        "center_peak_net_adu": round(ctr_v, 2),
        "edge_mid_net_adu": round(edge_mid_m, 2),
        "corner_net_adu": round(corner_m, 2),
        "edge_mid_over_center": round(edge_mid_m / max(ctr_v, 1e-6), 4),
        "left_half_net_adu": round(left_m, 2),
        "right_half_net_adu": round(right_m, 2),
        "top_half_net_adu": round(top_m, 2),
        "bot_half_net_adu": round(bot_m, 2),
        "L_over_R": round(left_m / max(right_m, 1e-6), 4),
        "T_over_B": round(top_m / max(bot_m, 1e-6), 4),
        "centroid_yx_px": [round(cent_y, 3), round(cent_x, 3)],
        "folded_cell_net_adu": np.round(cell, 2).tolist(),
    }

    # Build 2x3 QA visual figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), dpi=120)

    # 1. Full frame downsampled with 9-zone numbers
    full_s = cv2.resize(net, (467, 350), interpolation=cv2.INTER_AREA)
    im0 = axes[0, 0].imshow(full_s, cmap="viridis", aspect="auto")
    axes[0, 0].set_title(f"{card_name} | {exp_ms:.1f} ms | T={temp_c}C\np50={stats['p50']} p999={stats['p999']} max={stats['max']} sat={stats['sat4090']}")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Net ADU")
    # Annotate 9 zones
    pos_map = {
        "TL": (45, 45), "top": (233, 45), "TR": (420, 45),
        "left": (45, 175), "center": (233, 175), "right": (420, 175),
        "BL": (45, 305), "bottom": (233, 305), "BR": (420, 305),
    }
    for zk, (zx, zy) in pos_map.items():
        if zk in zones:
            axes[0, 0].text(zx, zy, f"{zones[zk] - dark_pedestal:.0f}", color="white", ha="center", va="center",
                            fontsize=8.5, fontweight="bold", bbox=dict(facecolor="black", alpha=0.45, pad=1.5, edgecolor="none"))

    # 2. Center 90x90 raw micro-images (10x10 cells)
    c90 = net[cy - 45 : cy + 45, cx - 45 : cx + 45]
    im1 = axes[0, 1].imshow(c90, cmap="inferno", interpolation="nearest")
    axes[0, 1].set_title("Center 90x90 Raw Micro-Images (Net ADU)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # 3. Folded 9x9 micro-image (with value overlay!)
    im2 = axes[0, 2].imshow(cell, cmap="inferno", interpolation="nearest")
    axes[0, 2].set_title(
        f"Folded {cell_size}x{cell_size} Cell (N={len(pks)})\n"
        f"L/R={cell_metrics['L_over_R']:.2f} | T/B={cell_metrics['T_over_B']:.2f} | cent=({cent_y:+.2f},{cent_x:+.2f})"
    )
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04, label="Net ADU")
    for iy in range(cell_size):
        for ix in range(cell_size):
            axes[0, 2].text(ix, iy, f"{cell[iy, ix]:.0f}", ha="center", va="center", color="cyan", fontsize=7)

    # 4-6. Off-axis edge crops (Top, Bottom, Left/Right split) to check front-stop vignetting!
    top90 = net[200 : 290, cx - 45 : cx + 45]
    bot90 = net[h - 290 : h - 200, cx - 45 : cx + 45]
    lft90 = net[cy - 45 : cy + 45, 200 : 290]
    rgt90 = net[cy - 45 : cy + 45, w - 290 : w - 200]
    vmax_c = max(float(c90.max()), 10.0)

    axes[1, 0].imshow(top90, cmap="inferno", vmin=0, vmax=vmax_c, interpolation="nearest")
    axes[1, 0].set_title(f"Top Edge (y=200..290) mean={top90.mean():.0f}")

    axes[1, 1].imshow(bot90, cmap="inferno", vmin=0, vmax=vmax_c, interpolation="nearest")
    axes[1, 1].set_title(f"Bottom Edge (y={h-290}..{h-200}) mean={bot90.mean():.0f}")

    lr_comb = np.hstack([lft90, np.full((90, 4), vmax_c * 0.5, dtype=np.float32), rgt90])
    axes[1, 2].imshow(lr_comb, cmap="inferno", vmin=0, vmax=vmax_c, interpolation="nearest")
    axes[1, 2].set_title(f"Left (mean={lft90.mean():.0f}) | Right (mean={rgt90.mean():.0f})")

    fig.tight_layout()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)
    return cell_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture front pupil-mask white-field cards with live micro-image QA")
    parser.add_argument("--session-dir", type=str, required=True, help="Unified session directory on P16Gen2")
    parser.add_argument("--card", type=str, required=True, help="Card label, e.g. OPEN_start, M1_ap35, M4_half_L")
    parser.add_argument("--exposures", type=str, default="auto", help="'auto' or comma-separated ms list e.g. '30,50'")
    parser.add_argument("--init-ms", type=float, default=30.0, help="Initial probe ms when --exposures auto")
    parser.add_argument("--target-p999", type=float, default=2800.0, help="Target p99.9 ADU when auto-picking exposure")
    parser.add_argument("--frames", type=int, default=5, help="Frames per exposure")
    parser.add_argument("--black-level", type=float, default=80.0, help="BlackLevel setting")
    parser.add_argument("--dark-pedestal", type=float, default=94.0, help="Approx dark pedestal for QA display")
    parser.add_argument("--mla-pitch", type=int, default=9, help="Nominal MLA pitch px (9 or 13)")
    parser.add_argument("--probe-only", action="store_true", help="Only grab 1 probe frame + QA JPG without saving TIFF burst")
    parser.add_argument("--open-ref-master", type=str, default=None, help="Optional path to OPEN master_float32.npy for locked MLA centers")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12")
    args = parser.parse_args()

    sess_dir = pathlib.Path(args.session_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect OPEN_start master if not explicitly provided
    open_ref = None
    if args.open_ref_master and pathlib.Path(args.open_ref_master).exists():
        open_ref = np.load(args.open_ref_master)
    else:
        for cand in sorted(sess_dir.glob("OPEN_start_*/master_float32.npy")):
            open_ref = np.load(cand)
            break

    motors = read_motors_readonly()
    dm, cam, dev_info = open_camera_auto(force_ip=args.force_ip)
    sn = str(dev_info.get("sn", "UNKNOWN"))
    model = str(dev_info.get("model_name", "MARS-6500"))

    try:
        configure_camera(cam, black_level=args.black_level)
        temps_start = read_camera_temps(cam)

        if args.exposures.strip().lower() == "auto":
            exp_chosen, st_probe = auto_pick_exposure(cam, init_ms=args.init_ms, dark_pedestal=args.dark_pedestal, target_p999=args.target_p999)
            exp_list = [exp_chosen]
            print(f"[auto-exp] {args.card}: chosen={exp_chosen} ms (probe p999={st_probe['p999']}, max={st_probe['max']}, sat={st_probe['sat4090']})")
        else:
            exp_list = [float(x.strip()) for x in args.exposures.split(",") if x.strip()]

        if args.probe_only:
            exp_ms = exp_list[0]
            frames, exp_rb, _ = grab_frames_clean(cam, exp_ms, n_frames=1, flush_frames=2)
            arr = frames[0]
            st = fast_frame_stats(arr)
            zs = zone_9_means(arr)
            temps_now = read_camera_temps(cam)
            qa_path = sess_dir / f"probe_{args.card}_{int(round(exp_ms)):04d}ms.jpg"
            cm = compute_folded_cell_and_qa(
                arr.astype(np.float32), args.card, exp_rb, st, zs, temps_now["sensor_temp_c"], qa_path,
                ref_centers_img=open_ref, dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch
            )
            print(json.dumps({
                "mode": "probe_only", "sn": sn, "card": args.card, "exp_ms": exp_rb,
                "temps": temps_now, "motors": motors.get("motors"), "stats": st,
                "zones": zs, "cell_metrics": {k: v for k, v in cm.items() if k != "folded_cell_net_adu"},
                "qa_jpg": str(qa_path),
            }, indent=2, ensure_ascii=False))
            return

        results = []
        for exp_ms in exp_list:
            t0_str = local_now_str()
            temps_b = read_camera_temps(cam)
            frames, exp_rb, fmeta = grab_frames_clean(cam, exp_ms, n_frames=args.frames, flush_frames=2)
            temps_a = read_camera_temps(cam)

            exp_tag = f"{int(round(exp_rb)):04d}ms"
            sub_dir = sess_dir / f"{args.card}_{exp_tag}"
            sub_dir.mkdir(parents=True, exist_ok=True)

            acc = np.zeros_like(frames[0], dtype=np.float64)
            saved_frames = []
            for fi, arr in enumerate(frames):
                fpath = sub_dir / f"frame_{fi:02d}.tif"
                nbytes, sha = write_tiff_u16_atomic(fpath, arr)
                st = fast_frame_stats(arr)
                acc += arr.astype(np.float64)
                saved_frames.append({"file": fpath.name, "bytes": nbytes, "sha256": sha, **fmeta[fi], **st})

            master = (acc / len(frames)).astype(np.float32)
            np.save(sub_dir / "master_float32.npy", master)
            st_m = fast_frame_stats(np.round(master).astype(np.uint16))
            zs = zone_9_means(master)
            qa_path = sess_dir / f"qa_{args.card}_{exp_tag}.jpg"
            cm = compute_folded_cell_and_qa(
                master, args.card, exp_rb, st_m, zs, temps_a["sensor_temp_c"], qa_path,
                ref_centers_img=open_ref, dark_pedestal=args.dark_pedestal, pitch_nom=args.mla_pitch
            )
            # If this is OPEN_start, make it available immediately as ref for subsequent exposures
            if args.card == "OPEN_start" and open_ref is None:
                open_ref = master

            rec = {
                "card": args.card,
                "exp_tag": exp_tag,
                "exp_ms_target": exp_ms,
                "exp_ms_readback": exp_rb,
                "timestamp_local": t0_str,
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
                "master_stats": st_m,
                "zones_9": zs,
                "cell_metrics": cm,
                "qa_jpg": qa_path.name,
                "frames": saved_frames,
            }
            write_json_atomic(sub_dir / "card_meta.json", rec)
            results.append(rec)
            print(
                f"[SAVED] {args.card:12s} @ {exp_rb:6.1f}ms ({len(frames)}f) | T={temps_a['sensor_temp_c']}C | "
                f"p50={st_m['p50']} p999={st_m['p999']} max={st_m['max']} sat4090={st_m['sat4090']} | "
                f"C={zs['center']:.0f} L/R={cm['L_over_R']:.2f} T/B={cm['T_over_B']:.2f} cent={cm['centroid_yx_px']}"
            )

        # Update unified session_summary.json & capture_note.txt
        sum_path = sess_dir / "session_summary.json"
        if sum_path.exists():
            sess_sum = json.loads(sum_path.read_text(encoding="utf-8"))
        else:
            sess_sum = {
                "session_dir": str(sess_dir),
                "created_local": local_now_str(),
                "camera_model": model,
                "camera_sn": sn,
                "pixel_format": "Mono12",
                "black_level": float(args.black_level),
                "gain_db": 0.0,
                "reverse_xy": False,
                "mla_nominal_pitch_px": args.mla_pitch,
                "motors_readonly": motors.get("motors", {}),
                "captures": [],
            }
        # Replace existing entry with same (card, exp_tag) if re-shot, else append
        for r in results:
            key = (r["card"], r["exp_tag"])
            sess_sum["captures"] = [c for c in sess_sum["captures"] if (c["card"], c["exp_tag"]) != key]
            sess_sum["captures"].append({k: v for k, v in r.items() if k != "frames"})
        sess_sum["updated_local"] = local_now_str()
        write_json_atomic(sum_path, sess_sum)

        # Rewrite clean capture_note.txt
        note = [
            f"# capture_note.txt - Front Pupil-Mask White-Field Session ({sess_dir.name})",
            f"updated: {local_now_str()} (P16Gen2 local UTC+8)",
            f"camera: {model} (SN: {sn}, 9344x7000, Mono12 right-aligned uint16, reverse_xy=False)",
            f"settings: BlackLevel={args.black_level} (Off), Gain=0.0 dB (Off), ExposureAuto=Off, TriggerMode=Off",
            f"lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (locked F/2.8 wide open, VR unpowered) + V2.3 PLA front aperture clamshell",
            f"motors_readonly: {json.dumps(motors.get('motors', {}), ensure_ascii=False)}",
            "captures:",
        ]
        for c in sess_sum["captures"]:
            st = c["master_stats"]
            cm = c["cell_metrics"]
            note.append(
                f"  - {c['card']:12s} | exp={c['exp_ms_readback']:6.1f}ms | {c['n_frames']}f | "
                f"T={c['temps_after'].get('sensor_temp_c')}C | p50={st['p50']} p999={st['p999']} max={st['max']} sat={st['sat4090']} | "
                f"L/R={cm['L_over_R']:.2f} T/B={cm['T_over_B']:.2f} cent={cm['centroid_yx_px']}"
            )
        (sess_dir / "capture_note.txt").write_text("\n".join(note) + "\n", encoding="utf-8")
    finally:
        cam.close_device()


if __name__ == "__main__":
    main()
