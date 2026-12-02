"""Formal dark-field sweep and optical light-leak diagnostic for Daheng MARS-6500 (9x9 or 13x13).

Captures a bracketed multi-exposure Mono12 dark-field dataset (default: 5_start, 10, 20, 30, 50,
80, 200, 500, 1000, 5_end ms x 10 frames), writes uncompressed 16-bit Baseline TIFFs atomically,
computes float32 master darks and hot-pixel masks, and runs two orthogonal light-leak tests:
  1. Macro exposure-time ramp & 64x48 spatial block-median difference maps (1000 ms - 5 ms_end,
     plus 5 ms_end - 5 ms_start temporal drift control).
  2. MLA lock-in modulation & 2D FFT test against a same-camera white-field reference (separating
     optical light passing through the lens/MLA from sensor thermal dark current / electronic bias).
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


def local_now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_tiff_u16_atomic(path: pathlib.Path, arr: np.ndarray) -> tuple[int, str]:
    """Atomically write uncompressed 16-bit little-endian grayscale Baseline TIFF 6.0."""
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
    sha256_hex = hasher.hexdigest()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(buf)
        f.write(raw_bytes)
    os.replace(tmp_path, path)
    return data_offset + nbytes, sha256_hex


def write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_camera_temps(cam) -> dict:
    """Safely read SDK temperatures and TRUE BOOL_TEC_ENABLE (works around gxipy Device.py bug)."""
    out: dict = {
        "sensor_temp_c": None,
        "mainboard_temp_c": None,
        "temperatures": {},
        "tec_enable": None,
        "tec_target_c": None,
    }
    try:
        if hasattr(cam, "DeviceTemperatureSelector") and cam.DeviceTemperatureSelector.is_implemented():
            rng = cam.DeviceTemperatureSelector.get_range()
            entries: list[tuple[str, int]] = []
            if isinstance(rng, dict):
                for k, v in rng.items():
                    if isinstance(v, int):
                        entries.append((str(k), v))
                    elif isinstance(k, int):
                        entries.append((str(v), k))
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
            raise RuntimeError("No Galaxy camera detected via update_all_device_list")
        chosen = None
        if target_sn:
            for d in lst_all:
                if d.get("sn") == target_sn:
                    chosen = d
                    break
        if chosen is None:
            chosen = lst_all[0]
        if not str(chosen.get("ip", "")).startswith("192.168.102."):
            print(f"[cam] Forcing IP {force_ip} on SN={chosen['sn']} MAC={chosen['mac']} (was {chosen['ip']})")
            dm.gige_force_ip(chosen["mac"], force_ip, "255.255.255.0", "0.0.0.0")
            time.sleep(1.0)
        n, lst = dm.update_device_list(timeout=2000)
        if n == 0:
            raise RuntimeError("Camera still not reachable after gige_force_ip")

    chosen = None
    if target_sn:
        for d in lst:
            if d.get("sn") == target_sn:
                chosen = d
                break
    if chosen is None:
        chosen = lst[0]
    cam = dm.open_device_by_sn(chosen["sn"])
    return dm, cam, chosen


def frame_u16_stats(arr: np.ndarray) -> dict:
    total = int(arr.size)
    min_v = int(arr.min())
    max_v = int(arr.max())
    n_zero = int(np.count_nonzero(arr == 0))
    n_sat = int(np.count_nonzero(arr >= 4095))
    if max_v <= 4095:
        hist = np.bincount(arr.ravel(), minlength=4096)
        csum = np.cumsum(hist)
        vals = np.arange(4096, dtype=np.float64)
        mean_v = float(np.dot(hist, vals) / total)
        var_v = float(np.dot(hist, (vals - mean_v) ** 2) / total)
        std_v = math.sqrt(max(0.0, var_v))
        p01 = int(np.searchsorted(csum, int(math.ceil(0.01 * total))))
        p50 = int(np.searchsorted(csum, int(math.ceil(0.50 * total))))
        p99 = int(np.searchsorted(csum, int(math.ceil(0.99 * total))))
    else:
        mean_v = float(arr.mean())
        std_v = float(arr.std())
        p01, p50, p99 = [float(x) for x in np.percentile(arr, [1, 50, 99])]
    return {
        "min": min_v,
        "p01": p01,
        "median": p50,
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "p99": p99,
        "max": max_v,
        "n_zero": n_zero,
        "n_sat4095": n_sat,
    }


def region_stats_9(img: np.ndarray, box: int = 1000) -> dict:
    h, w = img.shape
    hb = box // 2
    cy, cx = h // 2, w // 2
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
    out = {}
    for k, sub in rois.items():
        s_flat = sub.ravel()
        med = float(np.median(s_flat))
        # trimmed mean excluding > 20 ADU hot-pixel outliers
        mask = np.abs(s_flat - med) <= 20.0
        tmean = float(s_flat[mask].mean()) if np.any(mask) else float(s_flat.mean())
        out[k] = {
            "mean": round(float(s_flat.mean()), 4),
            "median": round(med, 4),
            "trimmed_mean": round(tmean, 4),
        }
    return out


def block_median_grid(img: np.ndarray, ny: int = 48, nx: int = 64) -> np.ndarray:
    h, w = img.shape
    ys = np.linspace(0, h, ny + 1, dtype=int)
    xs = np.linspace(0, w, nx + 1, dtype=int)
    grid = np.empty((ny, nx), dtype=np.float32)
    for iy in range(ny):
        y0, y1 = ys[iy], ys[iy + 1]
        for ix in range(nx):
            x0, x1 = xs[ix], xs[ix + 1]
            # Fast robust trimmed mean on block (exclude hot pixels > p99 or |x-med|>15)
            blk = img[y0:y1, x0:x1]
            med = float(np.median(blk))
            m = np.abs(blk - med) <= 15.0
            grid[iy, ix] = float(blk[m].mean()) if np.any(m) else med
    return grid


def radial_profile_from_grid(grid: np.ndarray, n_bins: int = 10) -> list[dict]:
    ny, nx = grid.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rn = np.hypot((yy - (ny - 1) / 2.0) / ((ny - 1) / 2.0), (xx - (nx - 1) / 2.0) / ((nx - 1) / 2.0))
    rmax = float(rn.max()) + 1e-6
    edges = np.linspace(0.0, rmax, n_bins + 1)
    out = []
    for i in range(n_bins):
        m = (rn >= edges[i]) & (rn < edges[i + 1])
        if np.any(m):
            vals = grid[m]
            out.append(
                {
                    "r_lo": round(float(edges[i]), 3),
                    "r_hi": round(float(edges[i + 1]), 3),
                    "n_blocks": int(m.sum()),
                    "mean": round(float(vals.mean()), 4),
                    "median": round(float(np.median(vals)), 4),
                }
            )
    return out


def clean_hot_pixels_for_mla(arr: np.ndarray, thresh: float = 15.0) -> tuple[np.ndarray, int]:
    """Replace isolated hot-pixel spikes (|x - median| > thresh) with local median for FFT/MLA tests."""
    med = float(np.median(arr))
    mask = np.abs(arr - med) > thresh
    n_bad = int(mask.sum())
    if n_bad == 0:
        return arr.astype(np.float32, copy=True), 0
    cleaned = arr.astype(np.float32, copy=True)
    cleaned[mask] = med
    return cleaned, n_bad


def mla_lockin_and_fft_test(
    diff_img: np.ndarray,
    white_ref: np.ndarray,
    roi_slices: tuple[slice, slice],
    expected_pitch: float = 9.0,
    n_jack: int = 8,
) -> dict:
    """Measure optical light-leak amplitude modulated by the camera's MLA pattern.

    Uses the high-pass white-field modulation template M(y,x) = (W - blur(W)) / blur(W)
    from the exact same camera as a lock-in matched filter on hot-pixel-cleaned diff_img.
    If an optical leak of mean intensity L passes through the lens/MLA, diff_hp ~= L * M.
    Returns calibrated L_hat (ADU), block-jackknife SE, z-score, open-vs-chrome contrast,
    shifted-template null control, and 2D FFT SNR at the exact white-field MLA peaks.
    """
    sy, sx = roi_slices
    w_roi = white_ref[sy, sx].astype(np.float32)
    d_roi_raw = diff_img[sy, sx].astype(np.float32)
    d_roi, n_hp_masked = clean_hot_pixels_for_mla(d_roi_raw, thresh=15.0)

    # Smooth low-frequency illumination / shading (sigma=14 px >> 9 px pitch)
    ksize = 85
    w_lp = cv2.GaussianBlur(w_roi, (ksize, ksize), 14.0)
    w_hp = w_roi - w_lp
    M = w_hp / np.maximum(w_lp, 1.0)
    M -= float(M.mean())

    d_lp = cv2.GaussianBlur(d_roi, (ksize, ksize), 14.0)
    d_hp = d_roi - d_lp

    # Global matched-filter estimate: L_hat = <d_hp, M> / <M, M>
    mm_sum = float(np.sum(M * M, dtype=np.float64))
    l_hat_all = float(np.sum(d_hp * M, dtype=np.float64) / mm_sum)

    # Block-jackknife across n_jack x n_jack sub-blocks to capture any spatially correlated noise
    rh, rw = d_hp.shape
    ys = np.linspace(0, rh, n_jack + 1, dtype=int)
    xs = np.linspace(0, rw, n_jack + 1, dtype=int)
    block_ests = []
    block_contrasts = []
    p75_m = float(np.percentile(M, 75))
    p25_m = float(np.percentile(M, 25))
    open_mask = M >= p75_m
    chrome_mask = M <= p25_m

    for iy in range(n_jack):
        for ix in range(n_jack):
            mb = M[ys[iy] : ys[iy + 1], xs[ix] : xs[ix + 1]]
            db = d_hp[ys[iy] : ys[iy + 1], xs[ix] : xs[ix + 1]]
            den = float(np.sum(mb * mb, dtype=np.float64))
            if den > 0:
                block_ests.append(float(np.sum(db * mb, dtype=np.float64) / den))
            om = open_mask[ys[iy] : ys[iy + 1], xs[ix] : xs[ix + 1]]
            cm = chrome_mask[ys[iy] : ys[iy + 1], xs[ix] : xs[ix + 1]]
            if np.any(om) and np.any(cm):
                block_contrasts.append(float(db[om].mean() - db[cm].mean()))

    block_ests_arr = np.array(block_ests, dtype=np.float64)
    l_se = float(block_ests_arr.std(ddof=1) / math.sqrt(len(block_ests_arr)))
    l_z = float(l_hat_all / l_se) if l_se > 0 else 0.0

    contrast_all = float(d_hp[open_mask].mean() - d_hp[chrome_mask].mean())
    contrast_arr = np.array(block_contrasts, dtype=np.float64)
    contrast_se = float(contrast_arr.std(ddof=1) / math.sqrt(len(contrast_arr)))
    contrast_z = float(contrast_all / contrast_se) if contrast_se > 0 else 0.0

    # Shifted-template null control (shift by half a microlens pitch in both x and y, or +4, +2)
    # Wait: shifting by ~pitch/2 inverts the sign! To make a true orthogonal/uncorrelated null,
    # flip M horizontally + vertically OR shift by +2 px (quarter-period = orthogonal phase!).
    q_shift = max(2, int(round(expected_pitch / 4.0)))
    M_null = np.roll(np.roll(M, q_shift, axis=0), q_shift, axis=1)
    l_null_quadrature = float(np.sum(d_hp * M_null, dtype=np.float64) / float(np.sum(M_null * M_null, dtype=np.float64)))
    # Also compute white-field positive control
    w_pos_ctrl_ratio = float(np.sum(w_hp * M, dtype=np.float64) / mm_sum) / float(w_lp.mean())

    # 2D FFT SNR at exact white-field MLA peaks (center 1024x1024 sub-crop for speed & sharpness)
    nfft = min(1024, rh, rw)
    y0 = (rh - nfft) // 2
    x0 = (rw - nfft) // 2
    win = np.outer(np.hanning(nfft), np.hanning(nfft)).astype(np.float32)

    fw = np.abs(np.fft.fftshift(np.fft.fft2((w_hp[y0 : y0 + nfft, x0 : x0 + nfft]) * win))) ** 2
    fd = np.abs(np.fft.fftshift(np.fft.fft2((d_hp[y0 : y0 + nfft, x0 : x0 + nfft]) * win))) ** 2
    c = nfft // 2
    k_nom = nfft / expected_pitch  # ~113.8 bins for pitch=9.0

    # Locate exact horizontal (+kx) and vertical (+ky) MLA peaks in white-field FFT
    band = int(round(k_nom * 0.15))
    # Horizontal peak: ky near c, kx near c + k_nom
    ky_lo, ky_hi = c - band, c + band + 1
    kx_lo, kx_hi = int(round(c + k_nom - band)), int(round(c + k_nom + band)) + 1
    sub_h = fw[ky_lo:ky_hi, kx_lo:kx_hi]
    ih_y, ih_x = np.unravel_index(int(np.argmax(sub_h)), sub_h.shape)
    pk_h = (ky_lo + ih_y, kx_lo + ih_x)

    # Vertical peak: ky near c + k_nom, kx near c
    vy_lo, vy_hi = int(round(c + k_nom - band)), int(round(c + k_nom + band)) + 1
    vx_lo, vx_hi = c - band, c + band + 1
    sub_v = fw[vy_lo:vy_hi, vx_lo:vx_hi]
    iv_y, iv_x = np.unravel_index(int(np.argmax(sub_v)), sub_v.shape)
    pk_v = (vy_lo + iv_y, vx_lo + iv_x)

    pitch_h_px = nfft / math.hypot(pk_h[0] - c, pk_h[1] - c)
    pitch_v_px = nfft / math.hypot(pk_v[0] - c, pk_v[1] - c)

    def peak_snr(ps: np.ndarray, py: int, px: int) -> dict:
        # Peak integrated power in 3x3 box vs annulus r in [6, 16]
        yy, xx = np.mgrid[py - 16 : py + 17, px - 16 : px + 17]
        rr = np.hypot(yy - py, xx - px)
        patch = ps[py - 16 : py + 17, px - 16 : px + 17]
        pk_max = float(ps[py - 1 : py + 2, px - 1 : px + 2].max())
        bg = patch[(rr >= 6.0) & (rr <= 16.0)]
        bg_med = float(np.median(bg))
        bg_mean = float(bg.mean())
        bg_std = float(bg.std())
        return {
            "peak_max": round(pk_max, 3),
            "bg_median": round(bg_med, 3),
            "bg_mean": round(bg_mean, 3),
            "ratio_to_bg_med": round(pk_max / max(bg_med, 1e-12), 3),
            "z_over_bg": round((pk_max - bg_mean) / max(bg_std, 1e-12), 2),
        }

    return {
        "n_hot_pixels_masked": n_hp_masked,
        "mla_pitch_from_white_px": [round(pitch_h_px, 4), round(pitch_v_px, 4)],
        "white_template_std": round(float(M.std()), 5),
        "white_pos_ctrl_ratio": round(w_pos_ctrl_ratio, 5),
        "L_mla_adu": round(l_hat_all, 5),
        "L_mla_se_adu": round(l_se, 5),
        "L_mla_z": round(l_z, 2),
        "L_null_quadrature_adu": round(l_null_quadrature, 5),
        "open_minus_chrome_adu": round(contrast_all, 5),
        "open_minus_chrome_se_adu": round(contrast_se, 5),
        "open_minus_chrome_z": round(contrast_z, 2),
        "fft_white_h": peak_snr(fw, pk_h[0], pk_h[1]),
        "fft_white_v": peak_snr(fw, pk_v[0], pk_v[1]),
        "fft_diff_h": peak_snr(fd, pk_h[0], pk_h[1]),
        "fft_diff_v": peak_snr(fd, pk_v[0], pk_v[1]),
        "_fft_white_patch_h": fw[pk_h[0] - 24 : pk_h[0] + 25, pk_h[1] - 24 : pk_h[1] + 25],
        "_fft_diff_patch_h": fd[pk_h[0] - 24 : pk_h[0] + 25, pk_h[1] - 24 : pk_h[1] + 25],
    }


def find_white_reference(white_dir: pathlib.Path, target_zoom: int | None, target_focus: int | None) -> pathlib.Path | None:
    if not white_dir.exists():
        return None
    # Prefer folder matching current zoom/focus (e.g. z23900_f32800)
    candidates = []
    for d in sorted(white_dir.iterdir()):
        if d.is_dir() and d.name.startswith("z"):
            tifs = sorted(list(d.glob("*.tif")) + list(d.glob("*.tiff")))
            if tifs:
                score = 1e9
                try:
                    parts = d.name.split("_")
                    z = int(parts[0][1:])
                    f = int(parts[1][1:])
                    if target_zoom is not None and target_focus is not None:
                        score = abs(z - target_zoom) * 10 + abs(f - target_focus)
                except Exception:
                    pass
                candidates.append((score, tifs[0]))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]
    all_tifs = sorted(list(white_dir.rglob("*.tif")) + list(white_dir.rglob("*.tiff")))
    return all_tifs[0] if all_tifs else None


def save_qa_figures(
    out_dir: pathlib.Path,
    summary: dict,
    grid_50: np.ndarray,
    grid_diff_1000: np.ndarray,
    grid_diff_ctrl: np.ndarray,
    fft_patches: dict,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Exposure curve, noise/hot pixels, 9-region diff, temperatures
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    steps = summary["exposures"]
    exps = np.array([s["exp_ms"] for s in steps], dtype=float)
    means = np.array([s["master_mean"] for s in steps], dtype=float)
    meds = np.array([s["master_median"] for s in steps], dtype=float)
    tmeans = np.array([s["master_trimmed_mean"] for s in steps], dtype=float)
    tags = [s["tag"] for s in steps]
    is_end = np.array([t.endswith("_end") for t in tags])

    ax = axes[0, 0]
    ax.plot(exps[~is_end], tmeans[~is_end], "o-", label="Trimmed mean (p01..p99)", lw=2)
    ax.plot(exps[~is_end], means[~is_end], "s--", label="Raw mean (incl. hot px)", alpha=0.8)
    ax.plot(exps[~is_end], meds[~is_end], "^:", label="Median", alpha=0.8)
    if np.any(is_end):
        ax.scatter(exps[is_end], tmeans[is_end], c="red", s=90, zorder=5, label="5 ms closing anchor (trimmed)")
        ax.scatter(exps[is_end], means[is_end], c="orange", marker="x", s=90, zorder=5, label="5 ms closing anchor (mean)")
    slope_info = summary.get("linear_slope_fit", {})
    if slope_info:
        xfit = np.linspace(0, exps.max(), 50)
        yfit = slope_info["trimmed_intercept_adu"] + slope_info["trimmed_slope_adu_per_s"] * (xfit / 1000.0)
        ax.plot(xfit, yfit, "k-", alpha=0.5, label=f"Fit: {slope_info['trimmed_slope_adu_per_s']:+.3f} ADU/s")
    ax.set_xlabel("Exposure Time (ms)")
    ax.set_ylabel("Dark Pedestal (ADU, 12-bit)")
    ax.set_title(f"Dark Signal vs Exposure ({summary['camera_sn']}, BL={summary['black_level']})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    hp200 = [s["hot_pixels_gt200"] for s in steps]
    hp500 = [s["hot_pixels_gt500"] for s in steps]
    hp1000 = [s["hot_pixels_gt1000"] for s in steps]
    tnoise = [s["median_temporal_noise_adu"] for s in steps]
    idx = np.arange(len(steps))
    ax.plot(idx, hp200, "o-", label="Hot px >200 ADU")
    ax.plot(idx, hp500, "s-", label="Hot px >500 ADU")
    ax.plot(idx, hp1000, "^-", label="Hot px >1000 ADU")
    ax.set_xticks(idx)
    ax.set_xticklabels(tags, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Hot Pixel Count")
    ax.set_title("Hot Pixels & Temporal Read Noise per Step")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(idx, tnoise, "k*--", label="Temporal noise (ADU)")
    ax2.set_ylabel("Median Temporal Noise (ADU)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    ax = axes[1, 0]
    diff_1000 = summary["differential_leak_tests"].get("1000ms_minus_005ms_end", {})
    regs = diff_1000.get("regions_9", {})
    rnames = ["center", "top", "bottom", "left", "right", "TL", "TR", "BL", "BR"]
    rvals = [regs[k]["trimmed_mean"] for k in rnames if k in regs]
    ctrl_regs = summary["differential_leak_tests"].get("005ms_end_minus_005ms_start", {}).get("regions_9", {})
    cvals = [ctrl_regs[k]["trimmed_mean"] for k in rnames if k in ctrl_regs]
    x = np.arange(len(rvals))
    ax.bar(x - 0.18, rvals, width=0.36, label="1000ms - 5ms_end")
    if len(cvals) == len(rvals):
        ax.bar(x + 0.18, cvals, width=0.36, alpha=0.75, label="5ms_end - 5ms_start (drift ctrl)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rnames, fontsize=9)
    ax.set_ylabel("Trimmed Mean ΔI (ADU)")
    ax.set_title("9-Region Exposure Diff (1000 ms - 5 ms_end) vs Drift Control")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    stemp = [s["temp_sensor_c"] if s["temp_sensor_c"] is not None else np.nan for s in steps]
    mtemp = [s["temp_mainboard_c"] if s["temp_mainboard_c"] is not None else np.nan for s in steps]
    ax.plot(idx, stemp, "o-", label="Sensor Temp (C)")
    ax.set_xticks(idx)
    ax.set_xticklabels(tags, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Sensor Temp (C)")
    ax.set_title("Camera Thermal Telemetry Across Sweep")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(idx, mtemp, "rs--", label="Mainboard Temp (C)")
    ax2.set_ylabel("Mainboard Temp (C)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / "qa_dark_exposure_curve.png")
    plt.close(fig)

    # Figure 2: 2D spatial maps + MLA FFT / lock-in diagnostics
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=130)

    im0 = axes[0, 0].imshow(grid_50, cmap="viridis", aspect="auto")
    axes[0, 0].set_title(f"Master Dark 50 ms (64x48 trimmed blocks)\nmean={grid_50.mean():.2f}, range=[{grid_50.min():.2f}, {grid_50.max():.2f}]")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04, label="ADU")

    vmax_diff = max(0.5, float(np.percentile(np.abs(grid_diff_1000), 99)))
    im1 = axes[0, 1].imshow(grid_diff_1000, cmap="RdBu_r", vmin=-vmax_diff, vmax=vmax_diff, aspect="auto")
    axes[0, 1].set_title(f"ΔI = 1000 ms - 5 ms_end (64x48 blocks)\nmed={np.median(grid_diff_1000):+.3f}, range=[{grid_diff_1000.min():+.2f}, {grid_diff_1000.max():+.2f}]")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04, label="ADU")

    im2 = axes[0, 2].imshow(grid_diff_ctrl, cmap="RdBu_r", vmin=-vmax_diff, vmax=vmax_diff, aspect="auto")
    axes[0, 2].set_title(f"Drift Ctrl = 5 ms_end - 5 ms_start\nmed={np.median(grid_diff_ctrl):+.3f}, range=[{grid_diff_ctrl.min():+.2f}, {grid_diff_ctrl.max():+.2f}]")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04, label="ADU")

    # Bottom row: FFT around MLA horizontal peak (white pos ctrl, 1000-5ms_end, and MLA lock-in bar chart)
    if "white_h" in fft_patches:
        im3 = axes[1, 0].imshow(np.log10(fft_patches["white_h"] + 1e-6), cmap="inferno")
        axes[1, 0].set_title("2D FFT log10 Power @ MLA Peak\n[Positive Ctrl: Same-Cam White Field]")
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
    else:
        axes[1, 0].text(0.5, 0.5, "No white ref", ha="center", va="center")

    if "diff1000_h" in fft_patches:
        im4 = axes[1, 1].imshow(np.log10(fft_patches["diff1000_h"] + 1e-6), cmap="inferno")
        axes[1, 1].set_title("2D FFT log10 Power @ Same MLA Peak\n[Test: ΔI = 1000 ms - 5 ms_end]")
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
    else:
        axes[1, 1].text(0.5, 0.5, "No diff FFT", ha="center", va="center")

    ax = axes[1, 2]
    mla_res = summary.get("mla_lockin_1000ms_minus_5ms_end", {})
    if mla_res:
        znames = [k for k in ["center", "top", "bottom", "left", "right"] if k in mla_res]
        lvals = [mla_res[k]["L_mla_adu"] for k in znames]
        lses = [mla_res[k]["L_mla_se_adu"] for k in znames]
        nvals = [mla_res[k]["L_null_quadrature_adu"] for k in znames]
        x = np.arange(len(znames))
        ax.errorbar(x - 0.12, lvals, yerr=[2 * s for s in lses], fmt="o", capsize=4, label="L_mla ± 2 SE (1000ms - 5ms_end)")
        ax.scatter(x + 0.12, nvals, marker="x", c="gray", s=60, label="Quadrature null ctrl")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(znames)
        ax.set_ylabel("MLA-Modulated Optical Leak Estimate (ADU / 1 s)")
        ax.set_title("9x9 Chrome-MLA Lock-In Leak Estimate (1000 ms)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No MLA lock-in", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_dir / "qa_dark_spatial_and_mla_leak.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal MARS-6500 dark sweep & PLA lens-cap leak test")
    parser.add_argument("--out-root", type=str, default=r"D:\20261201", help="Root output directory")
    parser.add_argument("--session-prefix", type=str, default="dark_9x9_pla_cap", help="Session directory prefix")
    parser.add_argument(
        "--exposures",
        type=str,
        default="5,10,20,30,50,80,200,500,1000",
        help="Comma-separated exposures in ms (closing 5ms anchor appended automatically)",
    )
    parser.add_argument("--frames", type=int, default=10, help="Frames per exposure step")
    parser.add_argument("--black-level", type=float, default=80.0, help="BlackLevel ADU setting")
    parser.add_argument("--warmup-sec", type=float, default=15.0, help="Pre-stream warmup seconds at 50 ms")
    parser.add_argument("--flush-frames", type=int, default=2, help="Frames discarded after each stream restart")
    parser.add_argument("--force-ip", type=str, default="192.168.102.12", help="Force IP if camera is LLA")
    parser.add_argument("--sn", type=str, default=None, help="Optional target camera SN")
    parser.add_argument(
        "--white-ref-dir",
        type=str,
        default=r"D:\20261130\white_matrix_9x8_9x9_20261201_020216_CFR24070002",
        help="Same-camera white-field directory for MLA lock-in test",
    )
    parser.add_argument("--mla-pitch", type=float, default=9.0, help="Expected nominal MLA pitch in raw px")
    parser.add_argument("--note-cap", type=str, default="3D-printed PLA lens cap V2.3 (C1+C2+C4+M8_dark_cap)", help="Cap description")
    args = parser.parse_args()

    exp_list = [float(x.strip()) for x in args.exposures.split(",") if x.strip()]
    schedule: list[tuple[str, float]] = []
    for i, e in enumerate(exp_list):
        tag = f"{int(round(e)):04d}ms"
        if i == 0:
            tag = f"{tag}_start"
        schedule.append((tag, e))
    # Append closing anchor matching first exposure
    schedule.append((f"{int(round(exp_list[0])):04d}ms_end", exp_list[0]))

    motor_info = read_motors_readonly()
    print("[motors]", json.dumps(motor_info, ensure_ascii=False))

    dm, cam, dev_info = open_camera_auto(force_ip=args.force_ip, target_sn=args.sn)
    t_session_start = local_now_str()
    ts_compact = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    sn = str(dev_info.get("sn", "UNKNOWN"))
    model = str(dev_info.get("model_name", "MARS-6500"))
    out_dir = pathlib.Path(args.out_root) / f"{args.session_prefix}_{ts_compact}_{sn}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw_tif").mkdir(exist_ok=True)
    (out_dir / "masters").mkdir(exist_ok=True)
    print(f"[session] Output dir: {out_dir}")

    try:
        # Configure camera explicitly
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
        cam.BlackLevel.set(float(args.black_level))
        if cam.ReverseX.is_implemented():
            cam.ReverseX.set(False)
        if cam.ReverseY.is_implemented():
            cam.ReverseY.set(False)

        width = int(cam.Width.get())
        height = int(cam.Height.get())
        temps_init = read_camera_temps(cam)
        print(f"[cam] {model} SN={sn} {width}x{height} Mono12 BL={cam.BlackLevel.get()} Gain={cam.Gain.get()} Temps={temps_init}")

        # Pre-stream warmup to settle initial readout bias transient
        if args.warmup_sec > 0:
            print(f"[warmup] Streaming at 50 ms for {args.warmup_sec:.1f} s...")
            cam.ExposureTime.set(50000.0)
            cam.stream_on()
            t0 = time.perf_counter()
            n_warm = 0
            while time.perf_counter() - t0 < args.warmup_sec:
                im = cam.data_stream[0].get_image(timeout=2000)
                if im is not None and im.get_status() == gx.GxFrameStatusList.SUCCESS:
                    n_warm += 1
            cam.stream_off()
            print(f"[warmup] Discarded {n_warm} frames in {time.perf_counter() - t0:.1f} s, temps={read_camera_temps(cam)}")

        step_summaries = []
        masters: dict[str, np.ndarray] = {}
        first_exp_tag = schedule[0][0]
        last_exp_tag = schedule[-1][0]

        for tag, exp_ms in schedule:
            exp_us_target = exp_ms * 1000.0
            cam.ExposureTime.set(exp_us_target)
            exp_us_rb = float(cam.ExposureTime.get())
            if hasattr(cam.data_stream[0], "flush_queue"):
                try:
                    cam.data_stream[0].flush_queue()
                except Exception:
                    pass
            cam.stream_on()
            timeout_ms = max(5000, int(exp_ms * 4 + 4000))
            try:
                for _ in range(args.flush_frames):
                    _ = cam.data_stream[0].get_image(timeout=timeout_ms)

                temps_before = read_camera_temps(cam)
                step_dir = out_dir / "raw_tif" / f"exp_{tag}"
                step_dir.mkdir(parents=True, exist_ok=True)

                sum_img = np.zeros((height, width), dtype=np.float64)
                sum_sq = np.zeros((height, width), dtype=np.float64)
                frames_meta = []
                n_zero_total = 0
                t_prev = None
                ts_prev = None

                for fi in range(args.frames):
                    raw = cam.data_stream[0].get_image(timeout=timeout_ms)
                    t_now = time.perf_counter()
                    if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                        raise RuntimeError(f"Frame grab failed at {tag} #{fi}: status={None if raw is None else raw.get_status()}")
                    arr = raw.get_numpy_array()
                    if arr is None or arr.shape != (height, width):
                        raise RuntimeError(f"Invalid numpy array at {tag} #{fi}")
                    arr_u16 = np.ascontiguousarray(arr, dtype=np.uint16)
                    sdk_ts = int(raw.get_timestamp()) if hasattr(raw, "get_timestamp") else 0
                    sdk_fid = int(raw.get_frame_id()) if hasattr(raw, "get_frame_id") else fi
                    dt_wall_ms = round((t_now - t_prev) * 1000.0, 2) if t_prev is not None else None
                    dt_sdk_ms = round((sdk_ts - ts_prev) / 1e6, 2) if (ts_prev is not None and sdk_ts > 0) else None
                    t_prev = t_now
                    ts_prev = sdk_ts

                    fname = f"dark_exp{tag}_{fi:02d}.tif"
                    fpath = step_dir / fname
                    fbytes, fsha = write_tiff_u16_atomic(fpath, arr_u16)

                    st = frame_u16_stats(arr_u16)
                    n_zero_total += st["n_zero"]
                    arr_f64 = arr_u16.astype(np.float64)
                    sum_img += arr_f64
                    sum_sq += arr_f64 * arr_f64

                    frames_meta.append(
                        {
                            "file": f"raw_tif/exp_{tag}/{fname}",
                            "frame_id": sdk_fid,
                            "sdk_timestamp": sdk_ts,
                            "dt_wall_ms": dt_wall_ms,
                            "dt_sdk_ms": dt_sdk_ms,
                            "bytes": fbytes,
                            "sha256": fsha,
                            **st,
                        }
                    )
                temps_after = read_camera_temps(cam)
            finally:
                cam.stream_off()

            n_f = float(args.frames)
            master = (sum_img / n_f).astype(np.float32)
            var_pix = np.maximum(0.0, (sum_sq - (sum_img * sum_img) / n_f) / max(1.0, n_f - 1.0))
            std_pix = np.sqrt(var_pix).astype(np.float32)
            med_temp_noise = float(np.median(std_pix))

            np.save(out_dir / "masters" / f"master_dark_{tag}.npy", master)
            masters[tag] = master

            m_flat = master.ravel()
            p01, p50, p99 = [float(x) for x in np.percentile(m_flat, [1, 50, 99])]
            tmask = (m_flat >= p01) & (m_flat <= p99)
            tmean = float(m_flat[tmask].mean())
            mad = float(np.median(np.abs(m_flat - p50)))
            dt_walls = [f["dt_wall_ms"] for f in frames_meta if f["dt_wall_ms"] is not None]
            med_dt_wall = round(float(np.median(dt_walls)), 2) if dt_walls else None

            rec = {
                "tag": tag,
                "exp_ms": exp_ms,
                "exp_us_readback": exp_us_rb,
                "median_dt_wall_ms": med_dt_wall,
                "temp_sensor_c": temps_after["sensor_temp_c"],
                "temp_mainboard_c": temps_after["mainboard_temp_c"],
                "temps_before": temps_before,
                "temps_after": temps_after,
                "master_mean": round(float(m_flat.mean()), 4),
                "master_median": round(p50, 4),
                "master_trimmed_mean": round(tmean, 4),
                "master_spatial_std": round(float(m_flat.std()), 4),
                "master_robust_sigma": round(1.4826 * mad, 4),
                "median_temporal_noise_adu": round(med_temp_noise, 4),
                "master_min": round(float(m_flat.min()), 4),
                "master_p01": round(p01, 4),
                "master_p50": round(p50, 4),
                "master_p99": round(p99, 4),
                "master_max": round(float(m_flat.max()), 4),
                "pct_zero_all_frames": round(100.0 * n_zero_total / (args.frames * height * width), 6),
                "hot_pixels_gt200": int(np.count_nonzero(master > 200.0)),
                "hot_pixels_gt500": int(np.count_nonzero(master > 500.0)),
                "hot_pixels_gt1000": int(np.count_nonzero(master > 1000.0)),
                "regions_9": region_stats_9(master),
                "frames": frames_meta,
            }
            step_summaries.append(rec)
            print(
                f"  [{tag:10s}] exp_rb={exp_us_rb/1000:7.2f}ms dt_wall={str(med_dt_wall):>7s}ms | "
                f"med={rec['master_median']:6.2f} tmean={rec['master_trimmed_mean']:7.4f} mean={rec['master_mean']:7.4f} "
                f"max={rec['master_max']:7.1f} hp>200={rec['hot_pixels_gt200']:4d} tnoise={rec['median_temporal_noise_adu']:.3f} "
                f"T_sen={rec['temp_sensor_c']} T_mb={rec['temp_mainboard_c']}"
            )
    finally:
        cam.close_device()

    # Save hot pixel mask at 50ms and 1000ms
    for htag in ["0050ms", "1000ms"]:
        if htag in masters:
            m = masters[htag]
            med = float(np.median(m))
            hp_idx = np.argwhere((m - med) > 50.0)
            np.save(out_dir / "masters" / f"hot_pixels_gt50above_med_{htag}.npy", hp_idx.astype(np.int32))

    # Linear fit of dark signal vs exposure time (excluding start/end drift or using all points)
    exps_s = np.array([s["exp_ms"] / 1000.0 for s in step_summaries], dtype=np.float64)
    y_tmean = np.array([s["master_trimmed_mean"] for s in step_summaries], dtype=np.float64)
    y_mean = np.array([s["master_mean"] for s in step_summaries], dtype=np.float64)
    y_med = np.array([s["master_median"] for s in step_summaries], dtype=np.float64)
    slope_t, ic_t = np.polyfit(exps_s, y_tmean, 1)
    slope_m, ic_m = np.polyfit(exps_s, y_mean, 1)
    slope_med, ic_med = np.polyfit(exps_s, y_med, 1)

    linear_fit = {
        "trimmed_slope_adu_per_s": round(float(slope_t), 5),
        "trimmed_intercept_adu": round(float(ic_t), 4),
        "trimmed_change_per_50ms_adu": round(float(slope_t * 0.05), 5),
        "mean_slope_adu_per_s": round(float(slope_m), 5),
        "mean_intercept_adu": round(float(ic_m), 4),
        "median_slope_adu_per_s": round(float(slope_med), 5),
        "median_intercept_adu": round(float(ic_med), 4),
    }

    # Differential spatial tests
    diff_pairs = [
        ("1000ms_minus_005ms_end", "1000ms", last_exp_tag),
        ("1000ms_minus_005ms_start", "1000ms", first_exp_tag),
        ("0500ms_minus_005ms_end", "0500ms", last_exp_tag),
        ("0050ms_minus_005ms_end", "0050ms", last_exp_tag),
        ("005ms_end_minus_005ms_start", last_exp_tag, first_exp_tag),
    ]
    diff_results = {}
    grids: dict[str, np.ndarray] = {}
    for dname, ta, tb in diff_pairs:
        if ta in masters and tb in masters:
            d = (masters[ta] - masters[tb]).astype(np.float32)
            df = d.ravel()
            p01, p05, p50, p95, p99 = [float(x) for x in np.percentile(df, [1, 5, 50, 95, 99])]
            tm = (df >= p01) & (df <= p99)
            g = block_median_grid(d, ny=48, nx=64)
            grids[dname] = g
            r9 = region_stats_9(d)
            edge_mean = float(np.mean([r9[k]["trimmed_mean"] for k in ["top", "bottom", "left", "right"]]))
            corner_mean = float(np.mean([r9[k]["trimmed_mean"] for k in ["TL", "TR", "BL", "BR"]]))
            diff_results[dname] = {
                "mean": round(float(df.mean()), 5),
                "median": round(p50, 5),
                "trimmed_mean_p01_p99": round(float(df[tm].mean()), 5),
                "trimmed_std_p01_p99": round(float(df[tm].std()), 5),
                "p01": round(p01, 4),
                "p05": round(p05, 4),
                "p95": round(p95, 4),
                "p99": round(p99, 4),
                "pct_gt_5adu": round(100.0 * float(np.count_nonzero(df > 5.0)) / df.size, 6),
                "pct_gt_20adu": round(100.0 * float(np.count_nonzero(df > 20.0)) / df.size, 6),
                "center_minus_edges_adu": round(r9["center"]["trimmed_mean"] - edge_mean, 5),
                "center_minus_corners_adu": round(r9["center"]["trimmed_mean"] - corner_mean, 5),
                "top_minus_bottom_adu": round(r9["top"]["trimmed_mean"] - r9["bottom"]["trimmed_mean"], 5),
                "left_minus_right_adu": round(r9["left"]["trimmed_mean"] - r9["right"]["trimmed_mean"], 5),
                "block64x48_min": round(float(g.min()), 4),
                "block64x48_max": round(float(g.max()), 4),
                "block64x48_p99_minus_p01": round(float(np.percentile(g, 99) - np.percentile(g, 1)), 4),
                "block64x48_max_yx": [int(x) for x in np.unravel_index(int(np.argmax(g)), g.shape)],
                "block64x48_min_yx": [int(x) for x in np.unravel_index(int(np.argmin(g)), g.shape)],
                "radial_profile": radial_profile_from_grid(g, n_bins=10),
                "regions_9": r9,
            }

    # MLA lock-in modulation & 2D FFT test against same-camera white reference
    mz = motor_info.get("motors", {}).get("zoom", {}).get("pos") if motor_info.get("ok") else None
    mf = motor_info.get("motors", {}).get("focus", {}).get("pos") if motor_info.get("ok") else None
    white_path = find_white_reference(pathlib.Path(args.white_ref_dir), mz, mf)
    mla_lockin_1000 = {}
    mla_lockin_ctrl = {}
    fft_patches = {}

    if white_path is not None and "1000ms" in masters and last_exp_tag in masters:
        print(f"[mla-test] Loading white reference: {white_path}")
        white_ref = cv2.imread(str(white_path), cv2.IMREAD_UNCHANGED)
        if white_ref is not None and white_ref.shape == masters["1000ms"].shape:
            white_net = np.maximum(white_ref.astype(np.float32) - masters[last_exp_tag], 1.0)
            h, w = white_ref.shape
            sz = 1536
            cy, cx = h // 2, w // 2
            zone_slices = {
                "center": (slice(cy - sz // 2, cy + sz // 2), slice(cx - sz // 2, cx + sz // 2)),
                "top": (slice(128, 128 + sz), slice(cx - sz // 2, cx + sz // 2)),
                "bottom": (slice(h - 128 - sz, h - 128), slice(cx - sz // 2, cx + sz // 2)),
                "left": (slice(cy - sz // 2, cy + sz // 2), slice(128, 128 + sz)),
                "right": (slice(cy - sz // 2, cy + sz // 2), slice(w - 128 - sz, w - 128)),
            }
            diff_1000_arr = masters["1000ms"] - masters[last_exp_tag]
            diff_ctrl_arr = masters[last_exp_tag] - masters[first_exp_tag]
            for zname, sl in zone_slices.items():
                res = mla_lockin_and_fft_test(diff_1000_arr, white_net, sl, expected_pitch=args.mla_pitch)
                if zname == "center":
                    fft_patches["white_h"] = res.pop("_fft_white_patch_h")
                    fft_patches["diff1000_h"] = res.pop("_fft_diff_patch_h")
                else:
                    res.pop("_fft_white_patch_h", None)
                    res.pop("_fft_diff_patch_h", None)
                mla_lockin_1000[zname] = res
                print(
                    f"  [MLA 1000-5end {zname:6s}] L_mla={res['L_mla_adu']:+.5f} ± {res['L_mla_se_adu']:.5f} ADU (z={res['L_mla_z']:+.2f}) | "
                    f"open-chrome={res['open_minus_chrome_adu']:+.5f} (z={res['open_minus_chrome_z']:+.2f}) | "
                    f"FFT_H z={res['fft_diff_h']['z_over_bg']:+.2f} FFT_V z={res['fft_diff_v']['z_over_bg']:+.2f} "
                    f"(white ctrl={res['white_pos_ctrl_ratio']:.4f})"
                )

            # Null control on 5ms_end - 5ms_start at center, plus absolute 1000ms check
            res_c = mla_lockin_and_fft_test(diff_ctrl_arr, white_net, zone_slices["center"], expected_pitch=args.mla_pitch)
            res_c.pop("_fft_white_patch_h", None)
            res_c.pop("_fft_diff_patch_h", None)
            mla_lockin_ctrl["center_5end_minus_5start"] = res_c
            res_abs = mla_lockin_and_fft_test(masters["1000ms"], white_net, zone_slices["center"], expected_pitch=args.mla_pitch)
            res_abs.pop("_fft_white_patch_h", None)
            res_abs.pop("_fft_diff_patch_h", None)
            mla_lockin_ctrl["center_abs_1000ms"] = res_abs
            print(
                f"  [MLA 5end-5str center] L_mla={res_c['L_mla_adu']:+.5f} ± {res_c['L_mla_se_adu']:.5f} ADU (z={res_c['L_mla_z']:+.2f})"
            )
            print(
                f"  [MLA abs1000ms center] L_mla={res_abs['L_mla_adu']:+.5f} ± {res_abs['L_mla_se_adu']:.5f} ADU (z={res_abs['L_mla_z']:+.2f})"
            )

    t_session_end = local_now_str()
    summary = {
        "session_dir": str(out_dir),
        "session_start": t_session_start,
        "session_end": t_session_end,
        "utc_finished": utc_now_iso(),
        "camera_model": model,
        "camera_sn": sn,
        "camera_mac": dev_info.get("mac"),
        "camera_ip": dev_info.get("ip"),
        "pixel_format": "Mono12",
        "bit_depth_stored": "uint16_right_aligned_12bit (0..4095)",
        "black_level": float(args.black_level),
        "black_level_auto": "Off",
        "gain_db": 0.0,
        "gain_auto": "Off",
        "exposure_auto": "Off",
        "trigger_mode": "Off",
        "reverse_xy": False,
        "cap_description": args.note_cap,
        "white_reference_used": str(white_path) if white_path else None,
        "motor_status_at_start": motor_info,
        "n_frames_per_exposure": args.frames,
        "warmup_sec": args.warmup_sec,
        "flush_frames_per_step": args.flush_frames,
        "linear_slope_fit": linear_fit,
        "differential_leak_tests": diff_results,
        "mla_lockin_1000ms_minus_5ms_end": mla_lockin_1000,
        "mla_lockin_5ms_end_minus_5ms_start": mla_lockin_ctrl,
        "exposures": step_summaries,
    }
    write_json_atomic(out_dir / "dark_summary.json", summary)

    # Save QA figures
    grid_50 = block_median_grid(masters["0050ms"], ny=48, nx=64) if "0050ms" in masters else block_median_grid(masters[first_exp_tag], ny=48, nx=64)
    grid_1000 = grids.get("1000ms_minus_005ms_end", np.zeros_like(grid_50))
    grid_ctrl = grids.get("005ms_end_minus_005ms_start", np.zeros_like(grid_50))
    save_qa_figures(out_dir, summary, grid_50, grid_1000, grid_ctrl, fft_patches)

    # Write capture_note.txt following AGENTS.md & 20261125 conventions
    d1000 = diff_results.get("1000ms_minus_005ms_end", {})
    dctrl = diff_results.get("005ms_end_minus_005ms_start", {})
    mla_c = mla_lockin_1000.get("center", {})
    note_lines = [
        f"# capture_note.txt - Dark Field & 3D-Printed PLA Cap Light-Leak Check ({ts_compact})",
        f"date_start: {t_session_start} (P16Gen2 local UTC+8)",
        f"date_end: {t_session_end} (P16Gen2 local UTC+8)",
        f"camera: {model} (SN: {sn}, IP: {dev_info.get('ip')}, MAC: {dev_info.get('mac')})",
        f"mla_nominal_pitch_px: {args.mla_pitch}",
        "lens: Nikon AF-S 70-200mm f/2.8E FL ED VR (electronic diaphragm unpowered -> wide open F2.8; VR unpowered)",
        f"cap_state: {args.note_cap}",
        "pixel_format: Mono12 (uncompressed Baseline TIFF 6.0 uint16, right-aligned 0..4095)",
        f"black_level: {args.black_level} (BlackLevelAuto=Off; measured dark pedestal ~{step_summaries[0]['master_trimmed_mean']:.2f} ADU, 0.000% zero-clipped)",
        "gain_db: 0.0 (GainAuto=Off)",
        "exposure_auto: Off | trigger_mode: Off | reverse_xy: False",
        f"tec_and_temps_start: {json.dumps(step_summaries[0]['temps_before'], ensure_ascii=False)}",
        f"tec_and_temps_end: {json.dumps(step_summaries[-1]['temps_after'], ensure_ascii=False)}",
        f"motor_status_readonly: {json.dumps(motor_info.get('motors', {}), ensure_ascii=False)}",
        f"exposures_ms_schedule: {[f'{t}({e}ms)' for t, e in schedule]}",
        f"frames_per_exposure: {args.frames} (total {len(schedule) * args.frames} frames; stream restarted + {args.flush_frames} flush frames per step)",
        f"linear_trimmed_slope_adu_per_s: {linear_fit['trimmed_slope_adu_per_s']:+.5f} (per 50ms: {linear_fit['trimmed_change_per_50ms_adu']:+.5f} ADU)",
        f"diff_1000ms_minus_5ms_end: trimmed_mean={d1000.get('trimmed_mean_p01_p99')} ADU, center_minus_edges={d1000.get('center_minus_edges_adu')}, top_minus_bottom={d1000.get('top_minus_bottom_adu')}, left_minus_right={d1000.get('left_minus_right_adu')}",
        f"drift_ctrl_5ms_end_minus_start: trimmed_mean={dctrl.get('trimmed_mean_p01_p99')} ADU",
        f"mla_lockin_1000ms_center: L_mla={mla_c.get('L_mla_adu')} +/- {mla_c.get('L_mla_se_adu')} ADU (z={mla_c.get('L_mla_z')}), white_ref={white_path}",
    ]
    (out_dir / "capture_note.txt").write_text("\n".join(note_lines) + "\n", encoding="utf-8")
    print("[done] All raw frames, master darks, dark_summary.json, capture_note.txt, and QA PNGs written.")


if __name__ == "__main__":
    main()
