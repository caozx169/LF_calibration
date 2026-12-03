"""Parallel 13x13 circular-edge radial ESF & 2D-centroid cache extractor for 30 m & 100 m datasets.

Extracts raw unnormalized flat-fielded radial Edge Spread Functions (ESF) separately for
positive-projection (proj / r_u >= +0.70) and negative-projection (proj / r_u <= -0.70) circle
arcs across all 13x13 = 169 views on s in [-9.0, +9.0] px (step 0.10 px), avoiding outer-ring
background contamination at 100 m where ring width is only ~5.4-7.0 px.

Also extracts:
  - Smooth 5-parameter Fourier center-view edge contour (removes sub-pixel circle eccentricity
    and perspective ellipticity without single-angle derivative jitter).
  - Full-aperture 13x13 raw-sum radial ESF, white-flat relative intensity map (13x13), and
    per-view 2D disc centroid disparity D_2d_cent (13x13).
  - Optional per-frame (1f) radial ESFs for disk5_81v views (r <= 5) on multi-frame burst stations.

Usage (on P16Gen2, synced from local scripts/tools/):
    C:\\Users\\Thinkpad\\miniconda3\\envs\\LFDips_0326\\python.exe C:\\Users\\Thinkpad\\lidar_tools\\extract_100m_radial_esf.py ^
        --manifest C:\\Users\\Thinkpad\\lidar_tools\\station_manifest_20261127.json ^
        --out-dir C:\\Users\\Thinkpad\\lidar_tools\\esf_cache_20261127 ^
        --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

cv2.setNumThreads(1)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if not (SCRIPT_DIR / "lf_common").is_dir():
    _REPO = SCRIPT_DIR.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
from lf_common.capture_store import LegacyStationView, resolve_station_view, resolve_topic_asset
from lf_wide_angle_estimator import get_lattice_unit_vectors, make_angular_offsets

DEFAULT_CENTERS = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
    r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
)
DEFAULT_WHITE200 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\white_flat_200mm.npy",
    r"D:\20261125\calib_200mm_cross5x5\white_flat_200mm.npy",
)
DEFAULT_DARK20 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp020ms_mean_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp020ms_mean_f32.npy",
)
DEFAULT_DARK50 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp050ms_mean_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp050ms_mean_f32.npy",
)

_LEGACY_TO_TOPIC_MAP = (
    ("20261127/lf_lidar_4f_100m", "20261127_m13_4f_100m"),
    ("20261127/lf_lidar_4f_focus_32560", "20261127_m13_4f_100m"),
    ("20261127/lf_lidar_4f_focus_test", "20261127_m13_4f_100m"),
    ("20261127/focus_zoom_scan_30m", "20261127_m13_focus_zoom_30m"),
    ("20261125/lf_lidar_circle_20261126", "20261126_m13_circle_lidar"),
)


def _resolve_manifest_station(entry: dict) -> LegacyStationView | None:
    if entry.get("topic_dir"):
        return resolve_station_view(
            pathlib.Path(entry["topic_dir"]),
            entry.get("station") or entry["id"],
            legacy_source=entry.get("legacy_source"),
        )
    st_dir = pathlib.Path(entry["dir"])
    if (st_dir / "raw" / "captures.jsonl").is_file():
        return resolve_station_view(
            st_dir,
            entry.get("station") or entry["id"],
            legacy_source=entry.get("legacy_source"),
        )
    if st_dir.is_dir():
        return resolve_station_view(st_dir)
    norm = str(entry["dir"]).replace("\\", "/")
    norm_cf = norm.casefold()
    for leg_prefix, topic_name in _LEGACY_TO_TOPIC_MAP:
        token = "/" + leg_prefix.casefold() + "/"
        idx = norm_cf.find(token)
        if idx >= 0:
            drive_root = pathlib.Path(norm[: idx + 1])
            st_rel = norm[idx + len(token) :]
            topic_dir = drive_root / topic_name
            if (topic_dir / "raw" / "captures.jsonl").is_file():
                return resolve_station_view(topic_dir, st_rel, legacy_source=leg_prefix)
    return None

S_HALF_PX = 9.0
S_STEP_PX = 0.10
S_GRID = np.round(np.arange(-S_HALF_PX, S_HALF_PX + 1e-9, S_STEP_PX), 4)
N_S = len(S_GRID)  # 181
THETAS = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
NX_OUT = np.cos(THETAS)
NY_OUT = np.sin(THETAS)
ANG_MOD = np.abs(((THETAS * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
CLEAN_RING = ANG_MOD >= 14.0

OFFS_81 = make_angular_offsets("disk5_81v")
IDX_81_GRID = [(dv + 6, du + 6) for (dv, du) in OFFS_81]

# Precompute per-view angular masks and mean |cos(phi)| projections
_SEL_POS: dict[tuple[int, int], np.ndarray] = {}
_SEL_NEG: dict[tuple[int, int], np.ndarray] = {}
_CPOS_MEAN = np.zeros((13, 13), dtype=np.float32)
_CNEG_MEAN = np.zeros((13, 13), dtype=np.float32)
for _iv, _dv in enumerate(range(-6, 7)):
    for _iu, _du in enumerate(range(-6, 7)):
        _ru = math.hypot(_du, _dv)
        if _ru < 1e-9:
            _SEL_POS[(_iv, _iu)] = CLEAN_RING
            _SEL_NEG[(_iv, _iu)] = CLEAN_RING
            _CPOS_MEAN[_iv, _iu] = 0.0
            _CNEG_MEAN[_iv, _iu] = 0.0
        else:
            _proj = _du * NX_OUT + _dv * NY_OUT
            _sp = CLEAN_RING & ((_proj / _ru) >= 0.70)
            _sn = CLEAN_RING & ((_proj / _ru) <= -0.70)
            _SEL_POS[(_iv, _iu)] = _sp
            _SEL_NEG[(_iv, _iu)] = _sn
            _CPOS_MEAN[_iv, _iu] = float(np.mean(_proj[_sp])) if np.any(_sp) else 0.0
            _CNEG_MEAN[_iv, _iu] = float(np.mean(-_proj[_sn])) if np.any(_sn) else 0.0

_G: dict = {}


def _init_worker(centers_path: str, white_path: str, dark20_path: str, dark50_path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    centers_yx = np.load(centers_path)
    cu, ru = get_lattice_unit_vectors(centers_yx)
    _G["centers_yx"] = centers_yx
    _G["cy_up"] = centers_yx[..., 0].astype(np.float32)[::-1, ::-1]
    _G["cx_up"] = centers_yx[..., 1].astype(np.float32)[::-1, ::-1]
    _G["cu"] = cu
    _G["ru"] = ru
    _G["white"] = np.load(white_path).astype(np.float32)
    _G["dark20"] = np.load(dark20_path).astype(np.float32) + 20.0
    _G["dark50"] = np.load(dark50_path).astype(np.float32) + 20.0


def _fit_smooth_center_contour(c_img: np.ndarray, cxl: float, cyl: float, rin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit smooth 5-term Fourier radial refinement r(th) = r0 + a1 cos + b1 sin + a2 cos2 + b2 sin2."""
    cf0 = spline_filter(c_img.astype(np.float64), order=5, mode="nearest")
    px_r = cxl + rin * NX_OUT
    py_r = cyl + rin * NY_OUT
    s_ref = np.arange(-2.5, 2.501, 0.10, dtype=np.float64)
    p0 = map_coordinates(
        cf0,
        [py_r[:, None] + NY_OUT[:, None] * s_ref[None, :], px_r[:, None] + NX_OUT[:, None] * s_ref[None, :]],
        order=5,
        mode="nearest",
        prefilter=False,
    )
    d0 = -np.gradient(p0, 0.10, axis=1)
    km = np.argmax(d0, axis=1)
    s_raw = np.full(len(THETAS), np.nan, dtype=np.float64)
    for i in range(len(THETAS)):
        k = int(km[i])
        if 1 <= k <= len(s_ref) - 2 and d0[i, k] > 0:
            y0, y1, y2 = d0[i, k - 1], d0[i, k], d0[i, k + 1]
            den = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1e-12 else 0.0
            s_raw[i] = s_ref[k] + delta * 0.10

    ok = CLEAN_RING & np.isfinite(s_raw) & (np.abs(s_raw) <= 1.8)
    if int(ok.sum()) < 30:
        s_fit = np.zeros_like(THETAS)
        rms = float("nan")
        coef = np.zeros(5)
    else:
        X_all = np.column_stack([
            np.ones_like(THETAS),
            np.cos(THETAS),
            np.sin(THETAS),
            np.cos(2.0 * THETAS),
            np.sin(2.0 * THETAS),
        ])
        # Two-pass trimmed least squares to reject any local outlier sector
        idx = ok.copy()
        coef = np.zeros(5)
        for _ in range(2):
            coef, *_ = np.linalg.lstsq(X_all[idx], s_raw[idx], rcond=None)
            res = s_raw - X_all @ coef
            med_abs = float(np.median(np.abs(res[idx])))
            thr = max(0.35, 3.0 * 1.4826 * med_abs)
            idx_new = ok & (np.abs(res) <= thr)
            if int(idx_new.sum()) >= 30:
                idx = idx_new
        s_fit = X_all @ coef
        rms = float(np.sqrt(np.mean((s_raw[idx] - s_fit[idx]) ** 2)))

    px_ex = px_r + s_fit * NX_OUT
    py_ex = py_r + s_fit * NY_OUT
    info = {
        "contour_rms_px": round(rms, 4) if math.isfinite(rms) else None,
        "a0": round(float(coef[0]), 4),
        "a1": round(float(coef[1]), 4),
        "b1": round(float(coef[2]), 4),
        "a2": round(float(coef[3]), 4),
        "b2": round(float(coef[4]), 4),
    }
    return px_ex, py_ex, cf0, info


def _extract_single_raw(
    raw_sub_dark: np.ndarray,
    cx: float,
    cy: float,
    rin: float,
    rout: float,
    only_81: bool = False,
) -> dict:
    cy_up = _G["cy_up"]
    cx_up = _G["cx_up"]
    cu, ru = _G["cu"], _G["ru"]
    white_flat = _G["white"]
    nr, nc = cy_up.shape

    pad = int(round(max(rout * 1.25, rin + 14.0))) + 20
    x0, x1 = max(0, int(cx) - pad), min(nc, int(cx) + pad)
    y0, y1 = max(0, int(cy) - pad), min(nr, int(cy) + pad)
    cxl, cyl = cx - x0, cy - y0
    h_c, w_c = y1 - y0, x1 - x0

    cy_c = cy_up[y0:y1, x0:x1]
    cx_c = cx_up[y0:y1, x0:x1]

    view_list = IDX_81_GRID if only_81 else [(iv, iu) for iv in range(13) for iu in range(13)]

    views_ff: dict[tuple[int, int], np.ndarray] = {}
    views_raw_sum = np.zeros((h_c, w_c), dtype=np.float64) if not only_81 else None
    w_roi_mean = np.full((13, 13), np.nan, dtype=np.float32)

    for iv, iu in view_list:
        dv, du = iv - 6, iu - 6
        du_e, dv_e = -du, -dv
        sx = np.ascontiguousarray(cx_c + du_e * cu[0] + dv_e * ru[0], dtype=np.float32)
        sy = np.ascontiguousarray(cy_c + du_e * cu[1] + dv_e * ru[1], dtype=np.float32)
        wv = cv2.remap(white_flat, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rv = cv2.remap(raw_sub_dark, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wm = float(np.mean(wv))
        w_roi_mean[iv, iu] = wm
        views_ff[(iv, iu)] = rv / np.maximum(wv, max(0.05 * wm, 1.0))
        if views_raw_sum is not None:
            views_raw_sum += rv

    c_img = views_ff[(6, 6)].astype(np.float64)
    px_ex, py_ex, cf0, contour_info = _fit_smooth_center_contour(c_img, cxl, cyl, rin)

    # Full-aperture ESF (only for full 169 pass)
    esf_full_ap = None
    if views_raw_sum is not None:
        cf_fa = spline_filter(views_raw_sum, order=5, mode="nearest")
        xs_fa = px_ex[CLEAN_RING, None] + NX_OUT[CLEAN_RING, None] * S_GRID[None, :]
        ys_fa = py_ex[CLEAN_RING, None] + NY_OUT[CLEAN_RING, None] * S_GRID[None, :]
        esf_fa_rays = map_coordinates(cf_fa, [ys_fa, xs_fa], order=5, mode="nearest", prefilter=False)
        esf_full_ap = np.median(esf_fa_rays, axis=0).astype(np.float32)

    # 2D disc centroid setup (matching analyze_focus_zoom_scan_mp.py)
    yy, xx = np.mgrid[0:h_c, 0:w_c].astype(np.float32)
    rr_2d = np.hypot(xx - cxl, yy - cyl)
    win_disc = rr_2d <= (1.12 * rin)
    ring_bg = (rr_2d >= 1.15 * rin) & (rr_2d <= min(1.30 * rin, rout * 0.98))
    dx_2d = (xx - cxl)[win_disc].astype(np.float64)
    dy_2d = (yy - cyl)[win_disc].astype(np.float64)
    c_bg = float(np.median(c_img[ring_bg])) if np.any(ring_bg) else 0.0
    c_w = np.maximum(c_img[win_disc] - c_bg, 0.0)
    xc0_2d = float(np.sum(c_w * dx_2d) / max(np.sum(c_w), 1e-9))
    yc0_2d = float(np.sum(c_w * dy_2d) / max(np.sum(c_w), 1e-9))

    if only_81:
        esf_pos = np.full((len(OFFS_81), N_S), np.nan, dtype=np.float32)
        esf_neg = np.full((len(OFFS_81), N_S), np.nan, dtype=np.float32)
        d2d = np.full(len(OFFS_81), np.nan, dtype=np.float32)
    else:
        esf_pos = np.full((13, 13, N_S), np.nan, dtype=np.float32)
        esf_neg = np.full((13, 13, N_S), np.nan, dtype=np.float32)
        d2d = np.full((13, 13), np.nan, dtype=np.float32)

    for k_idx, (iv, iu) in enumerate(view_list):
        dv, du = iv - 6, iu - 6
        r_u = math.hypot(du, dv)
        v_img = views_ff[(iv, iu)].astype(np.float64)
        cf_v = cf0 if (iv == 6 and iu == 6) else spline_filter(v_img, order=5, mode="nearest")

        if r_u > 1e-9 and np.any(ring_bg):
            v_bg = float(np.median(v_img[ring_bg]))
            v_w = np.maximum(v_img[win_disc] - v_bg, 0.0)
            v_sum = float(np.sum(v_w))
            if v_sum > 1e-6:
                xc_v = float(np.sum(v_w * dx_2d) / v_sum) - xc0_2d
                yc_v = float(np.sum(v_w * dy_2d) / v_sum) - yc0_2d
                val_2d = -(xc_v * du + yc_v * dv) / (du * du + dv * dv)
                if only_81:
                    d2d[k_idx] = float(val_2d)
                else:
                    d2d[iv, iu] = float(val_2d)

        sp = _SEL_POS[(iv, iu)]
        sn = _SEL_NEG[(iv, iu)]
        if np.any(sp):
            xs_p = px_ex[sp, None] + NX_OUT[sp, None] * S_GRID[None, :]
            ys_p = py_ex[sp, None] + NY_OUT[sp, None] * S_GRID[None, :]
            ep = np.median(map_coordinates(cf_v, [ys_p, xs_p], order=5, mode="nearest", prefilter=False), axis=0)
            if only_81:
                esf_pos[k_idx] = ep.astype(np.float32)
            else:
                esf_pos[iv, iu] = ep.astype(np.float32)
        if iv == 6 and iu == 6:
            if only_81:
                esf_neg[k_idx] = esf_pos[k_idx]
            else:
                esf_neg[iv, iu] = esf_pos[iv, iu]
        elif np.any(sn):
            xs_n = px_ex[sn, None] + NX_OUT[sn, None] * S_GRID[None, :]
            ys_n = py_ex[sn, None] + NY_OUT[sn, None] * S_GRID[None, :]
            en = np.median(map_coordinates(cf_v, [ys_n, xs_n], order=5, mode="nearest", prefilter=False), axis=0)
            if only_81:
                esf_neg[k_idx] = en.astype(np.float32)
            else:
                esf_neg[iv, iu] = en.astype(np.float32)

    w_rel = None
    if not only_81:
        wc = float(w_roi_mean[6, 6])
        w_rel = (w_roi_mean / max(wc, 1e-6)).astype(np.float32)

    return {
        "esf_pos": esf_pos,
        "esf_neg": esf_neg,
        "esf_full_ap": esf_full_ap,
        "d2d": d2d,
        "white_rel": w_rel,
        "contour_info": contour_info,
    }


def _worker_station(entry: dict) -> dict:
    st = _resolve_manifest_station(entry)
    if st is None:
        return {"ok": False, "id": entry["id"], "reason": f"missing_dir:{entry.get('dir')}"}

    exp_ms = float(entry.get("exp_ms", 20.0))
    dark = _G["dark20"] if exp_ms <= 30.0 else _G["dark50"]

    mean_npy = st.file("lf_raw_mean_f32.npy")
    tif0 = st.file("lf_raw.tif")
    if mean_npy is not None and mean_npy.exists():
        raw_nodark = np.load(mean_npy).astype(np.float32)
        source_mode = "burst_mean_f32"
    elif tif0 is not None and tif0.exists():
        raw_nodark = cv2.imread(str(tif0), cv2.IMREAD_UNCHANGED).astype(np.float32)
        source_mode = "single_tif"
    else:
        return {"ok": False, "id": entry["id"], "reason": "no_raw_file"}

    raw_sub = np.clip(raw_nodark - dark, 0.0, None)
    cx = float(entry["cx"])
    cy = float(entry["cy"])
    rin = float(entry["r_in"])
    rout = float(entry["r_out_est"])

    main_res = _extract_single_raw(raw_sub, cx, cy, rin, rout, only_81=False)

    # Optional per-frame extraction for multi-frame bursts
    pf_pos = None
    pf_neg = None
    pf_d2d = None
    if entry.get("extract_burst_frames", False):
        f_paths = [p for p in [st.file("lf_raw.tif")] + [st.file(f"lf_raw_{k:02d}.tif") for k in range(1, 5)] if p is not None and p.exists()]
        if len(f_paths) == 5:
            pf_pos = np.empty((5, len(OFFS_81), N_S), dtype=np.float32)
            pf_neg = np.empty((5, len(OFFS_81), N_S), dtype=np.float32)
            pf_d2d = np.empty((5, len(OFFS_81)), dtype=np.float32)
            for fk, fp in enumerate(f_paths):
                r_k = np.clip(cv2.imread(str(fp), cv2.IMREAD_UNCHANGED).astype(np.float32) - dark, 0.0, None)
                res_k = _extract_single_raw(r_k, cx, cy, rin, rout, only_81=True)
                pf_pos[fk] = res_k["esf_pos"]
                pf_neg[fk] = res_k["esf_neg"]
                pf_d2d[fk] = res_k["d2d"]

    return {
        "ok": True,
        "id": entry["id"],
        "dataset": entry["dataset"],
        "source_mode": source_mode,
        "contour_info": main_res["contour_info"],
        "esf_pos": main_res["esf_pos"],
        "esf_neg": main_res["esf_neg"],
        "esf_full_ap": main_res["esf_full_ap"],
        "d2d": main_res["d2d"],
        "white_rel": main_res["white_rel"],
        "pf_pos": pf_pos,
        "pf_neg": pf_neg,
        "pf_d2d": pf_d2d,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract 13x13 radial ESF + 2D centroid cache for 30m & 100m datasets.")
    ap.add_argument("--manifest", required=True, help="JSON manifest listing stations across datasets.")
    ap.add_argument("--out-dir", required=True, help="Output directory for compressed .npz caches and summary JSON.")
    ap.add_argument("--centers", default=str(DEFAULT_CENTERS))
    ap.add_argument("--white", default=str(DEFAULT_WHITE200))
    ap.add_argument("--dark20", default=str(DEFAULT_DARK20))
    ap.add_argument("--dark50", default=str(DEFAULT_DARK50))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest["stations"]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract_100m_radial_esf] Total stations={len(entries)}, workers={args.workers}", flush=True)

    results = []
    with cf.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.centers, args.white, args.dark20, args.dark50),
    ) as ex:
        for i, res in enumerate(ex.map(_worker_station, entries), 1):
            results.append(res)
            if i % 20 == 0 or i == len(entries):
                ok_cnt = sum(1 for r in results if r["ok"])
                print(f"  progress {i}/{len(entries)} (ok={ok_cnt}, elapsed={time.time()-t0:.1f}s)", flush=True)

    # Group by dataset and save compact compressed .npz per dataset
    by_ds: dict[str, list[tuple[dict, dict]]] = {}
    for ent, res in zip(entries, results):
        by_ds.setdefault(ent["dataset"], []).append((ent, res))

    meta_summary: dict = {
        "s_grid_px": S_GRID.tolist(),
        "c_pos_mean_13x13": _CPOS_MEAN.tolist(),
        "c_neg_mean_13x13": _CNEG_MEAN.tolist(),
        "offs_81": [list(x) for x in OFFS_81],
        "elapsed_s": round(time.time() - t0, 2),
        "datasets": {},
    }

    for ds, pairs in by_ds.items():
        ok_pairs = [(e, r) for (e, r) in pairs if r["ok"]]
        fail_pairs = [(e, r) for (e, r) in pairs if not r["ok"]]
        n_ok = len(ok_pairs)
        esf_pos = np.stack([r["esf_pos"] for _, r in ok_pairs], axis=0)
        esf_neg = np.stack([r["esf_neg"] for _, r in ok_pairs], axis=0)
        esf_fa = np.stack([r["esf_full_ap"] for _, r in ok_pairs], axis=0)
        d2d = np.stack([r["d2d"] for _, r in ok_pairs], axis=0)
        wrel = np.stack([r["white_rel"] for _, r in ok_pairs], axis=0)

        save_dict = {
            "s_grid_px": S_GRID.astype(np.float32),
            "c_pos_mean": _CPOS_MEAN,
            "c_neg_mean": _CNEG_MEAN,
            "esf_pos": esf_pos,
            "esf_neg": esf_neg,
            "esf_full_ap": esf_fa,
            "d2d_cent": d2d,
            "white_rel": wrel,
        }
        has_pf = any(r["pf_pos"] is not None for _, r in ok_pairs)
        if has_pf:
            pf_pos_arr = np.full((n_ok, 5, len(OFFS_81), N_S), np.nan, dtype=np.float32)
            pf_neg_arr = np.full((n_ok, 5, len(OFFS_81), N_S), np.nan, dtype=np.float32)
            pf_d2d_arr = np.full((n_ok, 5, len(OFFS_81)), np.nan, dtype=np.float32)
            for idx_s, (_, r) in enumerate(ok_pairs):
                if r["pf_pos"] is not None:
                    pf_pos_arr[idx_s] = r["pf_pos"]
                    pf_neg_arr[idx_s] = r["pf_neg"]
                    pf_d2d_arr[idx_s] = r["pf_d2d"]
            save_dict["pf_pos_81"] = pf_pos_arr
            save_dict["pf_neg_81"] = pf_neg_arr
            save_dict["pf_d2d_81"] = pf_d2d_arr

        npz_path = out_dir / f"esf_cache_{ds}.npz"
        np.savez_compressed(npz_path, **save_dict)

        st_records = []
        for idx_s, (e, r) in enumerate(ok_pairs):
            rec = dict(e)
            rec["cache_idx"] = idx_s
            rec["source_mode"] = r["source_mode"]
            rec["contour_info"] = r["contour_info"]
            st_records.append(rec)

        meta_summary["datasets"][ds] = {
            "npz_file": npz_path.name,
            "n_ok": n_ok,
            "n_fail": len(fail_pairs),
            "failures": [{"id": e["id"], "reason": r["reason"]} for e, r in fail_pairs],
            "has_per_frame_81": has_pf,
            "stations": st_records,
        }
        print(f"  saved {npz_path.name}: n_ok={n_ok}, n_fail={len(fail_pairs)}, size={npz_path.stat().st_size/1e6:.2f} MB", flush=True)

    (out_dir / "esf_cache_meta.json").write_text(json.dumps(meta_summary, indent=2), encoding="utf-8")
    print(f"[DONE] total elapsed = {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
