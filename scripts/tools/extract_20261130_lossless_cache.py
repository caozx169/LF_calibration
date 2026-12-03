"""Lossless multi-session raw cache & full white-field atlas extractor for 2026-11-30/12-01 campaign.

Runs directly on P16Gen2 (32-core NVMe) over all 12 verified sessions (13x13 CFR24070004 & 9x9 CFR24070002):
  Chunk 1 (~250-350 MB, zero-interpretation full white-field physics + LiDAR + metadata):
    - Exact 2D FFT + 9x7 local patch lattice calibration for ALL 148 white-field stations (pitch, roll, CRA distortion)
    - Canonical full-sensor mla_centers_13x13_20261130.npy & mla_centers_9x9_20261201.npy (+ alignment check vs 11/25)
    - 0.25-px super-resolved micro-image atlases on a 7x9 spatial grid for ALL 148 white-field stations (pure continuous phase binning, no interpolation)
    - 11x15 spatial grid decoded per-view flux maps (cv2.remap INTER_LINEAR) + full-field macro vignette maps
    - Per-station multi-frame temporal noise / PTC statistics and hot-pixel audits
    - All 17 Titan M1-R lidar_points.npz + rgb_1080p.jpg + all session summaries & capture_note.txt

  Chunk 2 (~1.4-2.0 GB, bit-exact uint16 RAW ROI crops for ALL 297 board stations + matched raw white/dark crops):
    - Zero interpolation, zero dark clipping, zero flat-field division
    - Stores bit-exact uint16 raw_sum (sum of 3 or 5 Mono12 frames <= 20475 < 65535), n_frames, unbiased raw_var_f16,
      sat_4095_cnt_u8, sat_4090_cnt_u8, and exact integer native raw_box_yx = [ry0, ry1, rx0, rx1]
    - Matching synchronized same-night raw white-field crops for EVERY board zoom & focus box (on-axis + left/right FoV)
    - Matching 11/25 dark20 & dark50 crops for 13x13 (tagged explicitly as 11/25 BL=60 masters, not same-night)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import shutil
import sys
import tarfile
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if not (_SCRIPT_DIR / "lf_common").is_dir():
    _REPO = _SCRIPT_DIR.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
from lf_common.capture_store import LegacyStationView, iter_station_views, resolve_topic_asset

RAW_H = 7000
RAW_W = 9344
TOPIC_ROOT = pathlib.Path("D:\\")
DATA_ROOT = pathlib.Path(r"D:\20261130")
CENTERS_13_1125 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
    r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
)
DARK_DIR_1125 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters",
    r"D:\20261125_70_200_mono12\dark\masters",
)

SESSIONS = {
    "13x13": {
        "sn": "CFR24070004",
        "mla_n": 13,
        "flip180": True,
        "white_matrix": DATA_ROOT / "white_matrix_9x8_20261130_214941_CFR24070004",
        "ref_white_station": "z33738_f32650",
        "board3_main": DATA_ROOT / "board3_main_30m_20261130_222829_CFR24070004",
        "board3_rot90": DATA_ROOT / "board3_rot90_30m_20261130_224007_CFR24070004",
        "board2_quad": DATA_ROOT / "board2_quad_30m_20261130_224530_CFR24070004",
        "board2_fov_lidar": DATA_ROOT / "board2_fov_lidar_30m_20261130_230818_CFR24070004",
        "corridor_range_45m": DATA_ROOT / "corridor_range_45m_20261201_000615_CFR24070004",
        "topics": {
            "white_matrix": (TOPIC_ROOT / "20261130_dual_white_matrix", "20261130/white_matrix_9x8_20261130_214941_CFR24070004", "m13"),
            "board3_main": (TOPIC_ROOT / "20261130_dual_board3", "20261130/board3_main_30m_20261130_222829_CFR24070004", "m13_main"),
            "board3_rot90": (TOPIC_ROOT / "20261130_dual_board3", "20261130/board3_rot90_30m_20261130_224007_CFR24070004", "m13_rot90"),
            "board2_quad": (TOPIC_ROOT / "20261130_dual_board2", "20261130/board2_quad_30m_20261130_224530_CFR24070004", "m13_quad"),
            "board2_fov_lidar": (TOPIC_ROOT / "20261130_dual_board2", "20261130/board2_fov_lidar_30m_20261130_230818_CFR24070004", "m13_fov"),
            "corridor_range_45m": (TOPIC_ROOT / "20261130_dual_corridor45m", "20261130/corridor_range_45m_20261201_000615_CFR24070004", "m13"),
        },
        "boxes": {
            "onaxis_union": [2000, 4800, 3300, 6100],
            "board3_200": [2000, 4800, 3300, 6100],
            "board3_short": [2200, 4600, 3500, 5900],
            "board2_quad": [2200, 4600, 3500, 5900],
            "fov_center": [2200, 4600, 3500, 5900],
            "fov_right": [2100, 4700, 200, 2800],   # upright right -> raw left (flip180=True)
            "fov_left": [2100, 4700, 6600, 9200],   # upright left  -> raw right (flip180=True)
            "corridor_45m": [2500, 4800, 3600, 5800],
        },
        "white_crop_zooms_onaxis": [33738, 34455, 35172, 36247],  # 200, 153, 120, 85 mm
        "white_crop_zooms_fov": [33738],
    },
    "9x9": {
        "sn": "CFR24070002",
        "mla_n": 9,
        "flip180": False,
        "white_matrix": DATA_ROOT / "white_matrix_9x8_9x9_20261201_020216_CFR24070002",
        "ref_white_station": "z23900_f32800",
        "board3_main": DATA_ROOT / "board3_main_9x9_30m_20261201_022224_CFR24070002",
        "board3_rot90": DATA_ROOT / "board3_rot90_9x9_30m_20261201_021810_CFR24070002",
        "board2_quad": DATA_ROOT / "board2_quad_9x9_30m_20261201_023121_CFR24070002",
        "board2_fov_lidar": DATA_ROOT / "board2_fov_lidar_30m_9x9_20261201_CFR24070002",
        "corridor_range_45m": DATA_ROOT / "corridor_range_45m_9x9_20261201_CFR24070002",
        "topics": {
            "white_matrix": (TOPIC_ROOT / "20261130_dual_white_matrix", "20261130/white_matrix_9x8_9x9_20261201_020216_CFR24070002", "m9"),
            "board3_main": (TOPIC_ROOT / "20261130_dual_board3", "20261130/board3_main_9x9_30m_20261201_022224_CFR24070002", "m9_main"),
            "board3_rot90": (TOPIC_ROOT / "20261130_dual_board3", "20261130/board3_rot90_9x9_30m_20261201_021810_CFR24070002", "m9_rot90"),
            "board2_quad": (TOPIC_ROOT / "20261130_dual_board2", "20261130/board2_quad_9x9_30m_20261201_023121_CFR24070002", "m9_quad"),
            "board2_fov_lidar": (TOPIC_ROOT / "20261130_dual_board2", "20261130/board2_fov_lidar_30m_9x9_20261201_CFR24070002", "m9_fov"),
            "corridor_range_45m": (TOPIC_ROOT / "20261130_dual_corridor45m", "20261130/corridor_range_45m_9x9_20261201_CFR24070002", "m9"),
        },
        "boxes": {
            "onaxis_union": [2500, 5600, 3300, 6100],
            "board3_200": [2800, 5500, 3400, 6000],
            "board3_short": [2800, 5200, 3600, 5800],
            "board2_quad": [2600, 5000, 3400, 5800],
            "fov_center": [2600, 5000, 3400, 5800],
            "fov_pos_01": [2300, 4900, 100, 2700],   # upright left (flip180=False)
            "fov_pos_100": [2300, 4900, 6500, 9100], # upright right (flip180=False)
            "corridor_45m": [3300, 5600, 3600, 5800],
        },
        "white_crop_zooms_onaxis": [23900, 24612, 25325, 26394],  # 200, 153, 120, 85 mm
        "white_crop_zooms_fov": [23900],
    },
}


def _iter_session_stations(cfg: dict[str, Any], skey: str, *, recursive_legacy: bool = False) -> list[LegacyStationView]:
    topic_dir, leg_src, _ = cfg["topics"][skey]
    if (topic_dir / "raw" / "captures.jsonl").is_file():
        return iter_station_views(topic_dir, legacy_source=leg_src, camera_sn=cfg["sn"])
    return iter_station_views(cfg[skey], recursive_legacy=recursive_legacy)


def _session_analysis_dir(cfg: dict[str, Any], skey: str) -> pathlib.Path:
    topic_dir, _, bucket = cfg["topics"][skey]
    cand = topic_dir / "analysis" / bucket
    if cand.is_dir():
        return cand
    return cfg[skey]


# ----------------------------------------------------------------------------------------------------
# Core lattice & white-field measurement (pure measurement, zero interpretation)
# ----------------------------------------------------------------------------------------------------
def load_burst_stats(st_dir_or_files: pathlib.Path | list[pathlib.Path | str], box: list[int] | None = None) -> dict[str, Any]:
    if isinstance(st_dir_or_files, (list, tuple)):
        files = [pathlib.Path(p) for p in st_dir_or_files]
    else:
        files = sorted(pathlib.Path(st_dir_or_files).glob("frame_*.tiff"))
    if not files:
        raise FileNotFoundError(f"No frame_*.tiff in {st_dir_or_files}")
    n = len(files)
    frames = []
    for f in files:
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise RuntimeError(f"Failed to read {f}")
        if box is not None:
            ry0, ry1, rx0, rx1 = box
            im = im[ry0:ry1, rx0:rx1]
        frames.append(im)
    stack = np.stack(frames, axis=0)  # (n, H, W) uint16
    raw_sum = stack.sum(axis=0, dtype=np.uint32)
    assert int(raw_sum.max()) <= 65535, f"raw_sum overflow ({raw_sum.max()}) for n={n}"
    raw_sum_u16 = raw_sum.astype(np.uint16)
    mean_f32 = raw_sum.astype(np.float32) / float(n)
    if n > 1:
        var_f32 = np.var(stack.astype(np.float32), axis=0, ddof=1)
    else:
        var_f32 = np.zeros_like(mean_f32)
    sat_4095 = (stack >= 4095).sum(axis=0).astype(np.uint8)
    sat_4090 = (stack >= 4090).sum(axis=0).astype(np.uint8)
    return {
        "n_frames": n,
        "raw_sum_u16": raw_sum_u16,
        "mean_f32": mean_f32,
        "var_f32": var_f32,
        "sat_4095_cnt": sat_4095,
        "sat_4090_cnt": sat_4090,
        "frame_names": [f.name for f in files],
    }


def fft_lattice_2d(img: np.ndarray, nominal_p: float, cy: int, cx: int, win_sz: int = 1024) -> dict[str, float]:
    """Measure local (pitch_x, pitch_y, ang_x_deg, ang_y_deg, phase_x_rad, phase_y_rad) via Hann-windowed 2D FFT."""
    hs = win_sz // 2
    y0 = max(0, min(img.shape[0] - win_sz, cy - hs))
    x0 = max(0, min(img.shape[1] - win_sz, cx - hs))
    roi = img[y0 : y0 + win_sz, x0 : x0 + win_sz].astype(np.float64)
    roi = roi - roi.mean()
    win = np.hanning(win_sz)
    w2 = np.outer(win, win)
    F = np.fft.fft2(roi * w2)
    Fs = np.fft.fftshift(F)
    mag = np.abs(Fs)
    c = win_sz // 2
    k_nom = win_sz / nominal_p
    k_lo = int(math.floor(k_nom * 0.94))
    k_hi = int(math.ceil(k_nom * 1.06)) + 1
    band = max(8, int(round(k_nom * 0.04)))

    def refine_peak(sub: np.ndarray, r0: int, c0: int) -> tuple[float, float, float]:
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        dy = 0.0
        dx = 0.0
        if 0 < iy < sub.shape[0] - 1:
            denom = sub[iy - 1, ix] - 2.0 * sub[iy, ix] + sub[iy + 1, ix]
            if abs(denom) > 1e-12:
                dy = 0.5 * (sub[iy - 1, ix] - sub[iy + 1, ix]) / denom
        if 0 < ix < sub.shape[1] - 1:
            denom = sub[iy, ix - 1] - 2.0 * sub[iy, ix] + sub[iy, ix + 1]
            if abs(denom) > 1e-12:
                dx = 0.5 * (sub[iy, ix - 1] - sub[iy, ix + 1]) / denom
        ky = (r0 + iy + dy) - c
        kx = (c0 + ix + dx) - c
        # Exact continuous DFT phase at peak via separable vectors
        ex = np.exp(-2j * math.pi * kx * np.arange(win_sz) / win_sz)
        ey = np.exp(-2j * math.pi * ky * np.arange(win_sz) / win_sz)
        val = ey @ (roi * w2) @ ex
        return float(kx), float(ky), float(np.angle(val))

    sub_x = mag[c - band : c + band + 1, c + k_lo : c + k_hi]
    kx1, ky1, ph_x = refine_peak(sub_x, c - band, c + k_lo)
    sub_y = mag[c + k_lo : c + k_hi, c - band : c + band + 1]
    kx2, ky2, ph_y = refine_peak(sub_y, c + k_lo, c - band)

    # Reciprocal matrix K = [[kx1, ky1], [kx2, ky2]] / win_sz -> real lattice vectors = inv(K)
    K = np.array([[kx1, ky1], [kx2, ky2]], dtype=np.float64) / float(win_sz)
    A = np.linalg.inv(K)  # columns are lattice basis vectors [vx, vy] in (x, y) coords
    vx = A[:, 0]  # (dx_col, dy_col)
    vy = A[:, 1]  # (dx_row, dy_row)
    return {
        "y0": float(y0),
        "x0": float(x0),
        "pitch_x": float(np.hypot(vx[0], vx[1])),
        "pitch_y": float(np.hypot(vy[0], vy[1])),
        "ang_x_deg": float(math.degrees(math.atan2(vx[1], vx[0]))),
        "ang_y_deg": float(math.degrees(math.atan2(vy[0], vy[1]))),
        "vx": [float(vx[0]), float(vx[1])],
        "vy": [float(vy[0]), float(vy[1])],
        "phase_x_rad": ph_x,
        "phase_y_rad": ph_y,
    }


def calibrate_9x9_centers_from_white(white_f32: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate exact full-sensor 9x9 microlens lattice centers (YX0, shape ~777x1038x2) from 200mm white field.

    Method:
      1. Central 2048x2048 FFT gives initial basis vectors (vx, vy).
      2. Find exact cell center (bright pupil disk center / minimum-symmetry center) in central 20x20 patch
         by locating the 4 dark corners and centering the symmetric micro-image at (0, 0).
      3. Build a 41x31 grid of template-matching (subpixel NCC against pooled symmetric micro-image) across
         the full 9344x7000 sensor, fit global indexed affine model, and report exact residuals.
    """
    fft0 = fft_lattice_2d(white_f32, 9.01, RAW_H // 2, RAW_W // 2, win_sz=2048)
    vx = np.array(fft0["vx"], dtype=np.float64)  # (dx, dy) per col step
    vy = np.array(fft0["vy"], dtype=np.float64)  # (dx, dy) per row step

    # Pool 40x40 central cells onto a 0.25-px phase grid relative to (RAW_W//2, RAW_H//2) to find exact cell center
    os4 = 4
    p_nom = 0.5 * (fft0["pitch_x"] + fft0["pitch_y"])
    n_bin = int(round(p_nom * os4))
    y_c, x_c = RAW_H // 2, RAW_W // 2
    sub = white_f32[y_c - 200 : y_c + 200, x_c - 200 : x_c + 200]
    yy, xx = np.mgrid[y_c - 200 : y_c + 200, x_c - 200 : x_c + 200].astype(np.float64)
    A = np.column_stack([vx, vy])  # [[vx_x, vy_x], [vx_y, vy_y]]
    A_inv = np.linalg.inv(A)
    uv = A_inv @ np.vstack([xx.ravel() - x_c, yy.ravel() - y_c])
    fu = np.mod(uv[0], 1.0)
    fv = np.mod(uv[1], 1.0)
    bu = np.clip((fu * n_bin).astype(np.int32), 0, n_bin - 1)
    bv = np.clip((fv * n_bin).astype(np.int32), 0, n_bin - 1)
    flat = bv * n_bin + bu
    acc = np.bincount(flat, weights=sub.ravel(), minlength=n_bin * n_bin).reshape(n_bin, n_bin)
    cnt = np.bincount(flat, minlength=n_bin * n_bin).reshape(n_bin, n_bin)
    cell_prof = acc / np.maximum(cnt, 1)

    # Dark corner is the sharp global minimum of the periodic 9x9 micro-image (around ~560 ADU vs ~2020 center!).
    # Smooth slightly with periodic wrap to locate the dark corner, then shift by (+0.5, +0.5) cell to cell center!
    tiled = np.tile(cell_prof, (3, 3))
    sm = cv2.GaussianBlur(tiled.astype(np.float32), (5, 5), 1.0)[n_bin : 2 * n_bin, n_bin : 2 * n_bin]
    iy_min, ix_min = np.unravel_index(np.argmin(sm), sm.shape)
    # Cell center is half a period away from the dark corner; refine by 180-deg self-correlation (exact symmetry center!)
    u0 = ((ix_min + 0.5) / n_bin + 0.5) % 1.0
    v0 = ((iy_min + 0.5) / n_bin + 0.5) % 1.0

    # Refine (u0, v0) by maximizing D4 flip symmetry (flip_u + flip_v correlation) on cell_prof
    best_s, best_uv = -1e18, (u0, v0)
    for dv_s in np.linspace(-0.08, 0.08, 33):
        for du_s in np.linspace(-0.08, 0.08, 33):
            uu = (u0 + du_s) % 1.0
            vv = (v0 + dv_s) % 1.0
            # shift grid so (uu, vv) sits at center (n_bin/2)
            sh_x = int(round((0.5 - uu) * n_bin))
            sh_y = int(round((0.5 - vv) * n_bin))
            rolled = np.roll(np.roll(cell_prof, sh_y, axis=0), sh_x, axis=1)
            # Negative MSE vs 180-deg & mirror flips
            sym = 0.25 * (rolled + rolled[::-1, :] + rolled[:, ::-1] + rolled[::-1, ::-1])
            score = -float(np.mean((rolled - sym) ** 2))
            if score > best_s:
                best_s = score
                best_uv = (uu, vv)
    u0, v0 = best_uv
    origin_xy = np.array([x_c, y_c], dtype=np.float64) + A @ np.array([u0, v0], dtype=np.float64)

    # Create symmetric 9x9 template at 1-px spacing around center
    g = np.arange(-4, 5, dtype=np.float32)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    tmpl_acc = np.zeros((9, 9), dtype=np.float64)
    n_t = 0
    for dr in range(-20, 21):
        for dc in range(-20, 21):
            p_xy = origin_xy + dc * vx + dr * vy
            tmpl_acc += cv2.remap(white_f32, (p_xy[0] + gx).astype(np.float32), (p_xy[1] + gy).astype(np.float32), cv2.INTER_LINEAR)
            n_t += 1
    tmpl = (tmpl_acc / n_t).astype(np.float32)
    tmpl = 0.25 * (tmpl + tmpl[::-1, :] + tmpl[:, ::-1] + tmpl[::-1, ::-1])
    tmpl_zm = tmpl - tmpl.mean()
    tmpl_norm = float(np.linalg.norm(tmpl_zm))

    # Measure local subpixel cell centers over a 31x23 grid covering [150..9194] x [150..6850]
    # Use integer lattice indices (dc, dr) relative to origin_xy
    # First find index range covering image with >= 10 px margin
    corners = np.array([[10.0, 10.0], [RAW_W - 11.0, 10.0], [10.0, RAW_H - 11.0], [RAW_W - 11.0, RAW_H - 11.0]])
    c_idx = (A_inv @ (corners - origin_xy).T).T
    c_min = int(math.ceil(c_idx[:, 0].min()))
    c_max = int(math.floor(c_idx[:, 0].max()))
    r_min = int(math.ceil(c_idx[:, 1].min()))
    r_max = int(math.floor(c_idx[:, 1].max()))

    obs_rc = []
    obs_xy = []
    # Measure over 31 x 23 patches (each patch pools 5x5 local cells for ultra-low noise!)
    sample_cs = np.rint(np.linspace(c_min + 12, c_max - 12, 31)).astype(int)
    sample_rs = np.rint(np.linspace(r_min + 12, r_max - 12, 23)).astype(int)
    for r0 in sample_rs:
        for c0 in sample_cs:
            # Pool 5x5 cells on a 13x13 window (offset -6..+6)
            pred_xy = origin_xy + c0 * vx + r0 * vy
            w13 = np.arange(-6, 7, dtype=np.float32)
            wy, wx = np.meshgrid(w13, w13, indexing="ij")
            p_acc = np.zeros((13, 13), dtype=np.float64)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    pxy = origin_xy + (c0 + dc) * vx + (r0 + dr) * vy
                    p_acc += cv2.remap(white_f32, (pxy[0] + wx).astype(np.float32), (pxy[1] + wy).astype(np.float32), cv2.INTER_LINEAR)
            p_acc /= 25.0
            # Normalized cross-correlation of 9x9 template on 13x13 patch -> 5x5 corr map (shifts -2..+2)
            ncc = cv2.matchTemplate(p_acc.astype(np.float32), tmpl, cv2.TM_CCOEFF_NORMED)
            iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape)
            if 0 < iy < 4 and 0 < ix < 4 and ncc[iy, ix] > 0.90:
                dy = 0.5 * (ncc[iy - 1, ix] - ncc[iy + 1, ix]) / (ncc[iy - 1, ix] - 2 * ncc[iy, ix] + ncc[iy + 1, ix])
                dx = 0.5 * (ncc[iy, ix - 1] - ncc[iy, ix + 1]) / (ncc[iy, ix - 1] - 2 * ncc[iy, ix] + ncc[iy, ix + 1])
                shift_x = (ix - 2) + dx
                shift_y = (iy - 2) + dy
                obs_rc.append([r0 - r_min, c0 - c_min])
                obs_xy.append([pred_xy[0] + shift_x, pred_xy[1] + shift_y])

    obs_rc_arr = np.array(obs_rc, dtype=np.float64)
    obs_xy_arr = np.array(obs_xy, dtype=np.float64)
    des = np.column_stack([np.ones(len(obs_rc_arr)), obs_rc_arr[:, 1], obs_rc_arr[:, 0]])  # [1, col, row]
    bx = np.linalg.lstsq(des, obs_xy_arr[:, 0], rcond=None)[0]
    by = np.linalg.lstsq(des, obs_xy_arr[:, 1], rcond=None)[0]
    res_x = obs_xy_arr[:, 0] - des @ bx
    res_y = obs_xy_arr[:, 1] - des @ by
    res_r = np.hypot(res_x, res_y)

    nr = r_max - r_min + 1
    nc = c_max - c_min + 1
    rr, cc = np.indices((nr, nc), dtype=np.float64)
    cx_full = (bx[0] + bx[1] * cc + bx[2] * rr).astype(np.float32)
    cy_full = (by[0] + by[1] * cc + by[2] * rr).astype(np.float32)
    centers_yx = np.stack([cy_full, cx_full], axis=-1)

    # Verify symmetry of central pooled 9x9 at fitted centers
    cy_c = centers_yx[nr // 2 - 20 : nr // 2 + 21, nc // 2 - 20 : nc // 2 + 21, 0].ravel()
    cx_c = centers_yx[nr // 2 - 20 : nr // 2 + 21, nc // 2 - 20 : nc // 2 + 21, 1].ravel()
    ver = np.zeros((9, 9), dtype=np.float64)
    for yv, xv in zip(cy_c, cx_c):
        ver += cv2.remap(white_f32, (xv + gx).astype(np.float32), (yv + gy).astype(np.float32), cv2.INTER_LINEAR)
    ver /= len(cy_c)

    info = {
        "shape_rc": [int(nr), int(nc)],
        "n_obs_patches": int(len(obs_rc_arr)),
        "pitch_x": float(math.hypot(bx[1], by[1])),
        "pitch_y": float(math.hypot(bx[2], by[2])),
        "ang_x_deg": float(math.degrees(math.atan2(by[1], bx[1]))),
        "ang_y_deg": float(math.degrees(math.atan2(bx[2], by[2]))),
        "origin_xy": [float(bx[0]), float(by[0])],
        "affine_resid_rms_px": float(np.sqrt(np.mean(res_r ** 2))),
        "affine_resid_p95_px": float(np.percentile(res_r, 95)),
        "affine_resid_max_px": float(res_r.max()),
        "obs_rc": obs_rc_arr.tolist(),
        "obs_resid_xy": np.column_stack([res_x, res_y]).tolist(),
        "center_9x9_mean": ver.round(2).tolist(),
        "center_corner_over_mid": float(0.25 * (ver[0, 0] + ver[0, 8] + ver[8, 0] + ver[8, 8]) / ver[4, 4]),
        "center_edge_over_mid": float(0.25 * (ver[0, 4] + ver[8, 4] + ver[4, 0] + ver[4, 8]) / ver[4, 4]),
    }
    return centers_yx, info


def measure_white_station_atlas(
    st_dir: pathlib.Path | list[pathlib.Path | str],
    centers_yx: np.ndarray,
    mla_n: int,
    flip180: bool,
    dark_pedestal: float | np.ndarray | None = None,
    station_name: str | None = None,
) -> dict[str, Any]:
    """Measure complete zero-interpretation white-field atlas for one station (7x9 micro-images + 11x15 views + FFT + PTC).

    By default (dark_pedestal=None), exports raw unsubtracted ADU and tags dark_subtracted=False (ER-17).
    When dark_pedestal (scalar ADU or full-frame float32 array) is provided, subtracts it (clamped >= 0)
    before computing micro_grid, tile_mean, view_flux_grid, and macro_vignette, and tags dark_subtracted=True.
    """
    burst = load_burst_stats(st_dir)
    img = burst["mean_f32"]
    var = burst["var_f32"]
    dark_subtracted = dark_pedestal is not None
    dark_pedestal_adu = 0.0
    if dark_pedestal is not None:
        dark_pedestal_adu = float(np.mean(dark_pedestal))
        img = np.maximum(img - dark_pedestal, 0.0).astype(np.float32)
    nr, nc = centers_yx.shape[:2]

    # 1. Global + 5-zone FFT pitch/roll measurement (center + 4 quadrants -> direct exit-pupil CRA probe!)
    fft_zones = {
        "center": fft_lattice_2d(img, float(mla_n) + 0.012, RAW_H // 2, RAW_W // 2, win_sz=1536),
        "tl": fft_lattice_2d(img, float(mla_n) + 0.012, 1600, 2000, win_sz=1024),
        "tr": fft_lattice_2d(img, float(mla_n) + 0.012, 1600, RAW_W - 2000, win_sz=1024),
        "bl": fft_lattice_2d(img, float(mla_n) + 0.012, RAW_H - 1600, 2000, win_sz=1024),
        "br": fft_lattice_2d(img, float(mla_n) + 0.012, RAW_H - 1600, RAW_W - 2000, win_sz=1024),
    }

    # 2. Local 7x9 grid of 0.25-px super-resolved micro-images (pure continuous phase binning, zero interpolation!)
    # AND local 7x9 temporal noise/PTC summary
    os4 = 4
    half_px = (mla_n // 2) + 1.5  # e.g. 7.5 px for 13x13 -> 61x61 bins; 5.5 px for 9x9 -> 45x45 bins
    m_sz = int(round(2.0 * half_px * os4)) + 1
    gy_tiles, gx_tiles = 7, 9
    r_edges = np.rint(np.linspace(12, nr - 12, gy_tiles + 1)).astype(int)
    c_edges = np.rint(np.linspace(12, nc - 12, gx_tiles + 1)).astype(int)

    # Fit global affine from centers_yx for fast exact pixel->cell lookup
    rr_g, cc_g = np.indices((nr, nc), dtype=np.float64)
    # Use 5x5 stride for affine fit
    rs, cs = rr_g[::8, ::8].ravel(), cc_g[::8, ::8].ravel()
    des = np.column_stack([np.ones(rs.size), cs, rs])
    bx = np.linalg.lstsq(des, centers_yx[::8, ::8, 1].ravel(), rcond=None)[0]
    by = np.linalg.lstsq(des, centers_yx[::8, ::8, 0].ravel(), rcond=None)[0]
    M = np.array([[bx[1], bx[2]], [by[1], by[2]]], dtype=np.float64)
    M_inv = np.linalg.inv(M)
    r0_xy = np.array([bx[0], by[0]], dtype=np.float64)

    micro_grid = np.zeros((gy_tiles, gx_tiles, m_sz, m_sz), dtype=np.float32)
    tile_mean = np.zeros((gy_tiles, gx_tiles), dtype=np.float32)
    tile_var = np.zeros((gy_tiles, gx_tiles), dtype=np.float32)
    tile_center_yx = np.zeros((gy_tiles, gx_tiles, 2), dtype=np.float32)

    for tr in range(gy_tiles):
        r0, r1 = int(r_edges[tr]), int(r_edges[tr + 1])
        for tc in range(gx_tiles):
            c0, c1 = int(c_edges[tc]), int(c_edges[tc + 1])
            # Take central sub-block of up to 40x40 cells per tile for crisp pooling
            rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
            rh, ch = min((r1 - r0) // 2, 22), min((c1 - c0) // 2, 22)
            sub_c = centers_yx[rm - rh : rm + rh, cm - ch : cm + ch]
            tile_center_yx[tr, tc] = [float(centers_yx[rm, cm, 0]), float(centers_yx[rm, cm, 1])]
            ry0 = max(0, int(math.floor(sub_c[..., 0].min())) - mla_n)
            ry1 = min(RAW_H, int(math.ceil(sub_c[..., 0].max())) + mla_n)
            rx0 = max(0, int(math.floor(sub_c[..., 1].min())) - mla_n)
            rx1 = min(RAW_W, int(math.ceil(sub_c[..., 1].max())) + mla_n)
            patch = img[ry0:ry1, rx0:rx1]
            vpatch = var[ry0:ry1, rx0:rx1]
            tile_mean[tr, tc] = float(patch.mean())
            tile_var[tr, tc] = float(np.median(vpatch))

            yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float64)
            dx0 = xx - r0_xy[0]
            dy0 = yy - r0_xy[1]
            c_cont = M_inv[0, 0] * dx0 + M_inv[0, 1] * dy0
            r_cont = M_inv[1, 0] * dx0 + M_inv[1, 1] * dy0
            ci = np.clip(np.rint(c_cont).astype(np.int32), 0, nc - 1)
            ri = np.clip(np.rint(r_cont).astype(np.int32), 0, nr - 1)
            dx = xx - centers_yx[ri, ci, 1]
            dy = yy - centers_yx[ri, ci, 0]
            # Bin at 0.25 px into [-half_px, +half_px]
            ix = np.rint((dx + half_px) * os4).astype(np.int32)
            iy = np.rint((dy + half_px) * os4).astype(np.int32)
            valid = (ix >= 0) & (ix < m_sz) & (iy >= 0) & (iy < m_sz)
            flat = iy[valid] * m_sz + ix[valid]
            s_acc = np.bincount(flat, weights=patch[valid].astype(np.float64), minlength=m_sz * m_sz)
            s_cnt = np.bincount(flat, minlength=m_sz * m_sz)
            micro_grid[tr, tc] = (s_acc / np.maximum(s_cnt, 1)).reshape(m_sz, m_sz).astype(np.float32)

    # 3. Decoded per-view flux maps on 11x15 spatial grid (native raw lattice order) + full macro vignette
    # Unit basis vectors for cv2.remap view decoding
    cu = np.array([bx[1], by[1]], dtype=np.float64)
    ru = np.array([bx[2], by[2]], dtype=np.float64)
    cu /= np.linalg.norm(cu)
    ru /= np.linalg.norm(ru)
    half_v = mla_n // 2
    vy_tiles, vx_tiles = 11, 15
    vr_edges = np.rint(np.linspace(4, nr - 4, vy_tiles + 1)).astype(int)
    vc_edges = np.rint(np.linspace(4, nc - 4, vx_tiles + 1)).astype(int)
    view_flux_grid = np.zeros((vy_tiles, vx_tiles, mla_n, mla_n), dtype=np.float32)
    cy_all = centers_yx[..., 0].astype(np.float32)
    cx_all = centers_yx[..., 1].astype(np.float32)
    macro_acc = np.zeros((nr, nc), dtype=np.float32)
    for iv, dv in enumerate(range(-half_v, half_v + 1)):
        for iu, du in enumerate(range(-half_v, half_v + 1)):
            sx = cx_all + float(du * cu[0] + dv * ru[0])
            sy = cy_all + float(du * cu[1] + dv * ru[1])
            vmap = cv2.remap(img, sx, sy, cv2.INTER_LINEAR)
            macro_acc += vmap
            for tr in range(vy_tiles):
                r0, r1 = int(vr_edges[tr]), int(vr_edges[tr + 1])
                for tc in range(vx_tiles):
                    c0, c1 = int(vc_edges[tc]), int(vc_edges[tc + 1])
                    view_flux_grid[tr, tc, iv, iu] = float(vmap[r0:r1, c0:c1].mean())
    macro_vignette = (macro_acc / float(mla_n * mla_n)).astype(np.float16)

    return {
        "station": station_name or (st_dir.name if isinstance(st_dir, pathlib.Path) else ""),
        "n_frames": burst["n_frames"],
        "n_sat_4095_any": int((burst["sat_4095_cnt"] > 0).sum()),
        "n_sat_4090_any": int((burst["sat_4090_cnt"] > 0).sum()),
        "full_mean": float(img.mean()),
        "full_p01": float(np.percentile(img[::8, ::8], 1)),
        "full_p50": float(np.percentile(img[::8, ::8], 50)),
        "full_p995": float(np.percentile(img[::8, ::8], 99.5)),
        "full_max": float(img.max()),
        "dark_subtracted": bool(dark_subtracted),
        "dark_pedestal_adu": float(dark_pedestal_adu),
        "fft_zones": fft_zones,
        "micro_grid": micro_grid,
        "tile_mean": tile_mean,
        "tile_var": tile_var,
        "tile_center_yx": tile_center_yx,
        "view_flux_grid": view_flux_grid,
        "macro_vignette": macro_vignette,
    }


def _parse_dark_spec(dark_spec: str | float | None) -> float | np.ndarray | None:
    if dark_spec is None:
        return None
    if isinstance(dark_spec, (int, float)):
        return float(dark_spec)
    s = str(dark_spec).strip()
    if not s:
        return None
    p = pathlib.Path(s)
    if p.suffix.lower() == ".npy" and p.exists():
        return np.load(p).astype(np.float32)
    return float(s)


def _white_worker(args_tuple):
    st_spec, station_name, centers_path_str, mla_n, flip180, out_npz_str, dark_spec = args_tuple
    centers_yx = np.load(centers_path_str)
    dark_pedestal = _parse_dark_spec(dark_spec)
    st_input = st_spec if isinstance(st_spec, (list, tuple)) else pathlib.Path(st_spec)
    res = measure_white_station_atlas(
        st_input,
        centers_yx,
        mla_n,
        flip180,
        dark_pedestal=dark_pedestal,
        station_name=station_name,
    )
    np.savez_compressed(
        out_npz_str,
        micro_grid=res["micro_grid"],
        tile_mean=res["tile_mean"],
        tile_var=res["tile_var"],
        tile_center_yx=res["tile_center_yx"],
        view_flux_grid=res["view_flux_grid"],
        macro_vignette=res["macro_vignette"],
        dark_subtracted=np.bool_(res["dark_subtracted"]),
        dark_pedestal_adu=np.float32(res["dark_pedestal_adu"]),
    )
    meta = {k: v for k, v in res.items() if k not in ("micro_grid", "tile_mean", "tile_var", "tile_center_yx", "view_flux_grid", "macro_vignette")}
    meta["npz_rel"] = pathlib.Path(out_npz_str).name
    return meta


def _roi_worker(task: dict[str, Any]) -> dict[str, Any]:
    src = task["frame_files"] if "frame_files" in task else pathlib.Path(task["src_dir"])
    box = task["raw_box_yx"]
    out_path = pathlib.Path(task["out_npz"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    b = load_burst_stats(src, box=box)
    np.savez_compressed(
        out_path,
        raw_sum_u16=b["raw_sum_u16"],
        raw_var_f16=b["var_f32"].astype(np.float16),
        sat_4095_cnt=b["sat_4095_cnt"],
        sat_4090_cnt=b["sat_4090_cnt"],
        raw_box_yx=np.array(box, dtype=np.int32),
        n_frames=np.int32(b["n_frames"]),
    )
    return {
        "key": task["key"],
        "session": task["session"],
        "camera": task["camera"],
        "rel_npz": task["rel_npz"],
        "raw_box_yx": box,
        "n_frames": b["n_frames"],
        "n_sat_4095_any": int((b["sat_4095_cnt"] > 0).sum()),
        "n_sat_4090_any": int((b["sat_4090_cnt"] > 0).sum()),
        "raw_mean_min": round(float(b["mean_f32"].min()), 2),
        "raw_mean_max": round(float(b["mean_f32"].max()), 2),
        "file_bytes": int(out_path.stat().st_size),
    }


def run_chunk1(
    out_root: pathlib.Path,
    workers: int,
    dark_sub_13x13: str | None = None,
    dark_sub_9x9: str | None = None,
) -> None:
    t0 = time.time()
    c1 = out_root / "chunk1"
    c1.mkdir(parents=True, exist_ok=True)
    dark_specs = {"13x13": dark_sub_13x13, "9x9": dark_sub_9x9}
    meta_all: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sensor_hw": [RAW_H, RAW_W],
        "cameras": {},
    }

    # 1. Prepare canonical centers for both cameras
    for cam_key, cfg in SESSIONS.items():
        cam_dir = c1 / cam_key
        cam_dir.mkdir(parents=True, exist_ok=True)
        white_stations = [st for st in _iter_session_stations(cfg, "white_matrix") if st.glob("frame_*.tiff")]
        ref_st = next((st for st in white_stations if st.name == cfg["ref_white_station"]), None)
        if ref_st is None:
            raise FileNotFoundError(f"Missing ref_white_station {cfg['ref_white_station']} for {cam_key}")
        ref_b = load_burst_stats(ref_st.glob("frame_*.tiff"))
        if cam_key == "13x13":
            c13 = np.load(CENTERS_13_1125).astype(np.float32)
            centers_path = cam_dir / "mla_centers_13x13_20261130.npy"
            np.save(centers_path, c13)
            # Measure exact 11/30 FFT on 13x13 ref white
            fft_ref = fft_lattice_2d(ref_b["mean_f32"], 13.012, RAW_H // 2, RAW_W // 2, win_sz=2048)
            calib_info = {
                "source": str(CENTERS_13_1125),
                "shape_rc": [int(c13.shape[0]), int(c13.shape[1])],
                "ref_white_200mm_fft": fft_ref,
                "note": "Reuses 11/25 mla_centers_ideal.npy (same physical CFR24070004 camera & MLA untouched)",
            }
        else:
            c9, calib_info = calibrate_9x9_centers_from_white(ref_b["mean_f32"])
            centers_path = cam_dir / "mla_centers_9x9_20261201.npy"
            np.save(centers_path, c9)
            print(f"[9x9 centers] shape={c9.shape} pitch=({calib_info['pitch_x']:.5f}, {calib_info['pitch_y']:.5f}) "
                  f"ang=({calib_info['ang_x_deg']:.4f}, {calib_info['ang_y_deg']:.4f}) "
                  f"affine_rms={calib_info['affine_resid_rms_px']:.4f} px max={calib_info['affine_resid_max_px']:.4f} px", flush=True)

        # Process ALL 74 white-field stations in parallel
        w_out = cam_dir / "white_atlas"
        w_out.mkdir(parents=True, exist_ok=True)
        cam_dark_spec = dark_specs.get(cam_key)
        tasks = [
            ([str(p) for p in st.glob("frame_*.tiff")], st.name, str(centers_path), cfg["mla_n"], cfg["flip180"], str(w_out / f"{st.name}.npz"), cam_dark_spec)
            for st in sorted(white_stations, key=lambda x: x.name)
        ]
        print(f"[{cam_key}] Extracting white-field atlas for {len(tasks)} stations (workers={workers})...", flush=True)
        st_metas = []
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, m in enumerate(ex.map(_white_worker, tasks), 1):
                st_metas.append(m)
                if i % 15 == 0 or i == len(tasks):
                    print(f"  [{cam_key}] white atlas {i}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
        st_metas.sort(key=lambda x: x["station"])

        # Copy all session summaries, capture_notes, and ALL LiDAR npz + RGB images
        meta_dir = cam_dir / "session_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        lidar_dir = cam_dir / "lidar"
        lidar_dir.mkdir(parents=True, exist_ok=True)
        for skey in ("white_matrix", "board3_main", "board3_rot90", "board2_quad", "board2_fov_lidar", "corridor_range_45m"):
            sdir_ana = _session_analysis_dir(cfg, skey)
            dst_s = meta_dir / skey
            dst_s.mkdir(parents=True, exist_ok=True)
            for fn in ("capture_note.txt", "scan_summary.json", "white_matrix_summary.json", "fov_lidar_summary.json"):
                fp = sdir_ana / fn
                if fp.exists():
                    shutil.copy2(fp, dst_s / fn)
            # Copy LiDAR npz & RGB if present
            for st in sorted(_iter_session_stations(cfg, skey, recursive_legacy=True), key=lambda x: x.name):
                npz = st.file("lidar_points.npz")
                if npz is not None and npz.exists():
                    st_name = pathlib.Path(st.name).name
                    ldst = lidar_dir / skey / st_name
                    ldst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(npz, ldst / "lidar_points.npz")
                    rgb = st.file("rgb_1080p.jpg")
                    if rgb is not None and rgb.exists():
                        shutil.copy2(rgb, ldst / "rgb_1080p.jpg")

        meta_all["cameras"][cam_key] = {
            "sn": cfg["sn"],
            "mla_n": cfg["mla_n"],
            "flip180": cfg["flip180"],
            "centers_file": f"{cam_key}/{centers_path.name}",
            "centers_calib": calib_info,
            "boxes": cfg["boxes"],
            "dark_subtracted": bool(cam_dark_spec is not None),
            "dark_pedestal_spec": cam_dark_spec,
            "white_stations": st_metas,
            "dark_note": (
                "11/25 dark20 & dark50 masters available in chunk2 (same CFR24070004 camera & TEC=0.0C, captured at BL=60 vs 11/30 BL=80 -> +20 ADU offset; not same-night)"
                if cam_key == "13x13"
                else "No dark frames captured for 9x9 CFR24070002 on 11/30-12/01; hardware BlackLevel=80.0, TEC=3.5-3.7 C"
            ),
        }

    # Copy rig_devices snapshots
    for fn in ("rig_devices.json", "rig_devices_13x13_20261130.json"):
        fp = pathlib.Path(r"C:\Users\Thinkpad\zwo_eaf_sdk") / fn
        if fp.exists():
            shutil.copy2(fp, c1 / fn)

    (c1 / "chunk1_manifest.json").write_text(json.dumps(meta_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tar_path = out_root / "chunk1_white_atlas_lidar_meta.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(c1, arcname="chunk1")
    print(f"CHUNK 1 DONE in {time.time() - t0:.1f}s -> {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def run_chunk2(out_root: pathlib.Path, cam_key: str, workers: int) -> None:
    t0 = time.time()
    cfg = SESSIONS[cam_key]
    c2 = out_root / f"chunk2_{cam_key}"
    c2.mkdir(parents=True, exist_ok=True)
    boxes = cfg["boxes"]
    tasks: list[dict[str, Any]] = []

    # 1. Board 3 main (55 stations: 200mm -> board3_200, shorter -> board3_short)
    for st in sorted(_iter_session_stations(cfg, "board3_main"), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if not flist:
            continue
        is_200 = (f"z{cfg['white_crop_zooms_onaxis'][0]}" in st.name)
        box = boxes["board3_200"] if is_200 else boxes["board3_short"]
        tasks.append({
            "key": st.name, "session": "board3_main", "camera": cam_key,
            "frame_files": flist, "raw_box_yx": box,
            "out_npz": str(c2 / "board3_main" / f"{st.name}.npz"),
            "rel_npz": f"board3_main/{st.name}.npz",
        })

    # 2. Board 3 rot90 (13 stations)
    for st in sorted(_iter_session_stations(cfg, "board3_rot90"), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if not flist:
            continue
        tasks.append({
            "key": st.name, "session": "board3_rot90", "camera": cam_key,
            "frame_files": flist, "raw_box_yx": boxes["board3_200"],
            "out_npz": str(c2 / "board3_rot90" / f"{st.name}.npz"),
            "rel_npz": f"board3_rot90/{st.name}.npz",
        })

    # 3. Board 2 quad (32 stations)
    for st in sorted(_iter_session_stations(cfg, "board2_quad"), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if not flist:
            continue
        tasks.append({
            "key": st.name, "session": "board2_quad", "camera": cam_key,
            "frame_files": flist, "raw_box_yx": boxes["board2_quad"],
            "out_npz": str(c2 / "board2_quad" / f"{st.name}.npz"),
            "rel_npz": f"board2_quad/{st.name}.npz",
        })

    # 4. Board 2 FoV + LiDAR (per station subdir -> s001..s00N)
    for st in sorted(_iter_session_stations(cfg, "board2_fov_lidar", recursive_legacy=True), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if "/" not in st.name or not flist:
            continue
        sname, sub_name = st.name.split("/", 1)
        if sname in ("center", "center_post_shake"):
            box = boxes["fov_center"]
        elif f"fov_{sname}" in boxes:
            box = boxes[f"fov_{sname}"]
        else:
            raise ValueError(f"Unmapped FoV station {sname} for {cam_key}")
        tasks.append({
            "key": f"{sname}/{sub_name}", "session": "board2_fov_lidar", "camera": cam_key,
            "frame_files": flist, "raw_box_yx": box,
            "out_npz": str(c2 / "board2_fov_lidar" / sname / f"{sub_name}.npz"),
            "rel_npz": f"board2_fov_lidar/{sname}/{sub_name}.npz",
        })

    # 5. Corridor 39-45m Board 1 ranging (pos_01..pos_05 -> 9 focus steps each)
    for st in sorted(_iter_session_stations(cfg, "corridor_range_45m", recursive_legacy=True), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if "/" not in st.name or not flist:
            continue
        sname, sub_name = st.name.split("/", 1)
        tasks.append({
            "key": f"{sname}/{sub_name}", "session": "corridor_range_45m", "camera": cam_key,
            "frame_files": flist, "raw_box_yx": boxes["corridor_45m"],
            "out_npz": str(c2 / "corridor_range_45m" / sname / f"{sub_name}.npz"),
            "rel_npz": f"corridor_range_45m/{sname}/{sub_name}.npz",
        })

    # 6. Synchronized same-night raw white-field crops (on-axis union for 200/153/120/85mm; left/right FoV for 200mm)
    for st in sorted(_iter_session_stations(cfg, "white_matrix"), key=lambda x: x.name):
        flist = [str(p) for p in st.glob("frame_*.tiff")]
        if not flist or st.name.startswith("anchor_end"):
            continue
        # Parse z step
        z_str = st.name.split("_")[0]
        if not z_str.startswith("z"):
            continue
        z_val = int(z_str[1:])
        if z_val in cfg["white_crop_zooms_onaxis"]:
            tasks.append({
                "key": f"onaxis/{st.name}", "session": "white_raw_crops", "camera": cam_key,
                "frame_files": flist, "raw_box_yx": boxes["onaxis_union"],
                "out_npz": str(c2 / "white_raw_crops" / "onaxis" / f"{st.name}.npz"),
                "rel_npz": f"white_raw_crops/onaxis/{st.name}.npz",
            })
        if z_val in cfg["white_crop_zooms_fov"]:
            fov_keys = ("fov_right", "fov_left") if cam_key == "13x13" else ("fov_pos_01", "fov_pos_100")
            for fk in fov_keys:
                tasks.append({
                    "key": f"{fk}/{st.name}", "session": "white_raw_crops", "camera": cam_key,
                    "frame_files": flist, "raw_box_yx": boxes[fk],
                    "out_npz": str(c2 / "white_raw_crops" / fk / f"{st.name}.npz"),
                    "rel_npz": f"white_raw_crops/{fk}/{st.name}.npz",
                })

    print(f"[{cam_key}] Extracting {len(tasks)} lossless bit-exact RAW ROI crops (workers={workers})...", flush=True)
    recs = []
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_roi_worker, tasks), 1):
            recs.append(r)
            if i % 30 == 0 or i == len(tasks):
                print(f"  [{cam_key}] ROI crops {i}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    # 7. For 13x13, also store matching 11/25 dark20 & dark50 crops (explicitly tagged BL=60)
    dark_meta = None
    if cam_key == "13x13":
        dark_out = c2 / "dark_1125_bl60"
        dark_out.mkdir(parents=True, exist_ok=True)
        dark_files = {}
        for ms in ("020", "050"):
            dm = np.load(DARK_DIR_1125 / f"master_dark_exp{ms}ms_mean_f32.npy")
            ds = np.load(DARK_DIR_1125 / f"master_dark_exp{ms}ms_std_f32.npy")
            for bname in ("onaxis_union", "fov_right", "fov_left"):
                ry0, ry1, rx0, rx1 = boxes[bname]
                fp = dark_out / f"dark{ms}_{bname}.npz"
                np.savez_compressed(
                    fp,
                    dark_mean_f32=dm[ry0:ry1, rx0:rx1].astype(np.float32),
                    dark_std_f32=ds[ry0:ry1, rx0:rx1].astype(np.float32),
                    raw_box_yx=np.array([ry0, ry1, rx0, rx1], dtype=np.int32),
                )
                dark_files[f"dark{ms}_{bname}"] = f"dark_1125_bl60/{fp.name}"
        dark_meta = {
            "source_dir": str(DARK_DIR_1125),
            "bl_setting_when_captured": 60.0,
            "bl_setting_20261130": 80.0,
            "recommended_bl_offset_adu": 20.0,
            "files": dark_files,
        }

    manifest = {
        "camera": cam_key,
        "sn": cfg["sn"],
        "mla_n": cfg["mla_n"],
        "flip180": cfg["flip180"],
        "boxes": boxes,
        "n_items": len(recs),
        "total_bytes": int(sum(r["file_bytes"] for r in recs)),
        "dark_1125_bl60": dark_meta,
        "items": recs,
    }
    (c2 / f"chunk2_{cam_key}_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tar_path = out_root / f"chunk2_raw_rois_{cam_key}.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(c2, arcname=f"chunk2_{cam_key}")
    print(f"CHUNK 2 ({cam_key}) DONE in {time.time() - t0:.1f}s -> {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract lossless 2026-11-30 multi-session cache on P16Gen2")
    parser.add_argument("--out-root", type=str, default=r"D:\20261130_cache")
    parser.add_argument("--part", type=str, default="all", choices=["chunk1", "chunk2_13x13", "chunk2_9x9", "all"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--dark-sub-13x13",
        type=str,
        default=None,
        help="Optional scalar ADU or .npy dark master to subtract for 13x13 white_atlas (default: raw unsubtracted, dark_subtracted=False)",
    )
    parser.add_argument(
        "--dark-sub-9x9",
        type=str,
        default=None,
        help="Optional scalar ADU or .npy dark master to subtract for 9x9 white_atlas (default: raw unsubtracted, dark_subtracted=False)",
    )
    args = parser.parse_args()
    out_root = pathlib.Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.part in ("chunk1", "all"):
        run_chunk1(out_root, args.workers, dark_sub_13x13=args.dark_sub_13x13, dark_sub_9x9=args.dark_sub_9x9)
    if args.part in ("chunk2_13x13", "all"):
        run_chunk2(out_root, "13x13", args.workers)
    if args.part in ("chunk2_9x9", "all"):
        run_chunk2(out_root, "9x9", args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
