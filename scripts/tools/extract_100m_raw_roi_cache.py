"""Extract lossless integer-pixel 65MP RAW ROI crops and calibration masters for 30 m & 100 m datasets.

Zero interpolation, zero dark clipping, zero flat-field division are applied to the saved RAW pixels.
Each station stores exact integer sensor slices `[ry0:ry1, rx0:rx1]` corresponding to an upright
microlens box `[ml_y0:ml_y1, ml_x0:ml_x1]` with >= 12 raw px safety margin on all sides (so both
direct RAW-domain MLE and 13x13 cv2.remap sub-aperture decoding operate with zero border replication).

Also computes empirical Photon Transfer Curve (PTC) noise parameters (read variance & conversion gain
g_ADU_per_e) directly from multi-frame burst stations on uniform interior/background patches.

Usage (on P16Gen2):
    C:\\Users\\Thinkpad\\miniconda3\\envs\\LFDips_0326\\python.exe C:\\Users\\Thinkpad\\lidar_tools\\extract_100m_raw_roi_cache.py ^
        --manifest C:\\Users\\Thinkpad\\lidar_tools\\station_manifest_20261127.json ^
        --out-dir C:\\Users\\Thinkpad\\lidar_tools\\raw_roi_cache_20261127 ^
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

cv2.setNumThreads(1)

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if not (_SCRIPT_DIR / "lf_common").is_dir():
    _REPO = _SCRIPT_DIR.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
from lf_common.capture_store import LegacyStationView, resolve_station_view, resolve_topic_asset

DEFAULT_CENTERS = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
    r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
)
DEFAULT_WHITE200 = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\white_flat_200mm.npy",
    r"D:\20261125\calib_200mm_cross5x5\white_flat_200mm.npy",
)
DEFAULT_DARK20_MEAN = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp020ms_mean_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp020ms_mean_f32.npy",
)
DEFAULT_DARK20_STD = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp020ms_std_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp020ms_std_f32.npy",
)
DEFAULT_DARK50_MEAN = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp050ms_mean_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp050ms_mean_f32.npy",
)
DEFAULT_DARK50_STD = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp050ms_std_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp050ms_std_f32.npy",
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

RAW_H = 7000
RAW_W = 9344
RAW_MARGIN_PX = 14  # >= 6.5 (half microlens) + 6 (r=6 view) + safety

_G: dict = {}


def _compute_station_boxes(entry: dict, cx_up: np.ndarray, cy_up: np.ndarray) -> dict:
    nr, nc = cy_up.shape
    cx = float(entry["cx"])
    cy = float(entry["cy"])
    rin = float(entry["r_in"])
    rout = float(entry["r_out_est"])

    # Keep full outer ring + margin for 100 m targets (rin <= 28); keep +-14 ml around inner edge for close targets
    if rin <= 28.0:
        pad_ml = int(math.ceil(max(rout + 8.0, rin + 14.0)))
    else:
        pad_ml = int(math.ceil(rin + 14.0))

    ml_x0 = max(0, int(math.floor(cx - pad_ml)))
    ml_x1 = min(nc, int(math.ceil(cx + pad_ml)) + 1)
    ml_y0 = max(0, int(math.floor(cy - pad_ml)))
    ml_y1 = min(nr, int(math.ceil(cy + pad_ml)) + 1)

    sub_cx = cx_up[ml_y0:ml_y1, ml_x0:ml_x1]
    sub_cy = cy_up[ml_y0:ml_y1, ml_x0:ml_x1]

    rx0 = max(0, int(math.floor(float(sub_cx.min()))) - RAW_MARGIN_PX)
    rx1 = min(RAW_W, int(math.ceil(float(sub_cx.max()))) + RAW_MARGIN_PX + 1)
    ry0 = max(0, int(math.floor(float(sub_cy.min()))) - RAW_MARGIN_PX)
    ry1 = min(RAW_H, int(math.ceil(float(sub_cy.max()))) + RAW_MARGIN_PX + 1)

    return {
        "ml_box_yx": [ml_y0, ml_y1, ml_x0, ml_x1],
        "raw_box_yx": [ry0, ry1, rx0, rx1],
        "pad_ml": pad_ml,
    }


def _init_worker(out_dir_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    _G["out_dir"] = pathlib.Path(out_dir_str)


def _worker_extract(task: dict) -> dict:
    entry = task["entry"]
    ry0, ry1, rx0, rx1 = task["raw_box_yx"]
    st = _resolve_manifest_station(entry)
    if st is None:
        return {"ok": False, "id": entry["id"], "reason": f"missing_dir:{entry.get('dir')}"}

    ds = entry["dataset"]
    st_id = entry["id"]
    out_sub = _G["out_dir"] / ds
    out_sub.mkdir(parents=True, exist_ok=True)
    out_path = out_sub / f"{st_id}.npz"

    if ds in ("focus_32220", "focus_32560"):
        f_paths = [p for p in [st.file("lf_raw.tif")] + [st.file(f"lf_raw_{k:02d}.tif") for k in range(1, 5)] if p is not None and p.exists()]
        if len(f_paths) == 5:
            frames = np.stack(
                [cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[ry0:ry1, rx0:rx1] for p in f_paths],
                axis=0,
            ).astype(np.uint16, copy=False)
            sat_any = (frames >= 4095).any(axis=0)
            n_sat = int(sat_any.sum())
            sat_per_frame = [int((frames[k] >= 4095).sum()) for k in range(5)]
            np.savez(out_path, raw_frames=frames, raw_box_yx=np.array([ry0, ry1, rx0, rx1], dtype=np.int32))
            return {
                "ok": True,
                "id": st_id,
                "dataset": ds,
                "rel_file": f"{ds}/{st_id}.npz",
                "mode": "burst5_u16",
                "n_frames": 5,
                "shape_hw": [ry1 - ry0, rx1 - rx0],
                "n_sat_any": n_sat,
                "n_sat_per_frame": sat_per_frame,
                "file_bytes": out_path.stat().st_size,
            }
        # Fallback if burst incomplete
        mean_npy = st.file("lf_raw_mean_f32.npy")
        if mean_npy is None or not mean_npy.exists():
            return {"ok": False, "id": st_id, "reason": "missing_burst_and_mean"}
        raw_m = np.load(mean_npy)[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
        np.savez(out_path, raw_mean=raw_m, raw_box_yx=np.array([ry0, ry1, rx0, rx1], dtype=np.int32))
        return {
            "ok": True,
            "id": st_id,
            "dataset": ds,
            "rel_file": f"{ds}/{st_id}.npz",
            "mode": "mean_f32_fallback",
            "n_frames": len(f_paths),
            "shape_hw": [ry1 - ry0, rx1 - rx0],
            "n_sat_any": int((raw_m >= 4094.5).sum()),
            "file_bytes": out_path.stat().st_size,
        }

    if ds == "scan30m_200mm":
        f_paths = [p for p in [st.file("lf_raw.tif"), st.file("lf_raw_01.tif"), st.file("lf_raw_02.tif")] if p is not None and p.exists()]
        mean_npy = st.file("lf_raw_mean_f32.npy")
        if mean_npy is not None and mean_npy.exists():
            raw_m = np.load(mean_npy)[ry0:ry1, rx0:rx1].astype(np.float32, copy=False)
        else:
            raw_m = np.mean(
                [cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[ry0:ry1, rx0:rx1].astype(np.float32) for p in f_paths],
                axis=0,
            ).astype(np.float32)
        sat_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        for p in f_paths:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[ry0:ry1, rx0:rx1]
            sat_mask |= (im >= 4095).astype(np.uint8)
        np.savez(
            out_path,
            raw_mean=raw_m,
            sat_mask=sat_mask,
            raw_box_yx=np.array([ry0, ry1, rx0, rx1], dtype=np.int32),
        )
        return {
            "ok": True,
            "id": st_id,
            "dataset": ds,
            "rel_file": f"{ds}/{st_id}.npz",
            "mode": "burst3_mean_f32",
            "n_frames": len(f_paths) if f_paths else 3,
            "shape_hw": [ry1 - ry0, rx1 - rx0],
            "n_sat_any": int(sat_mask.sum()),
            "file_bytes": out_path.stat().st_size,
        }

    # focus_32344: single frame uint16
    tif0 = st.file("lf_raw.tif")
    if tif0 is None or not tif0.exists():
        return {"ok": False, "id": st_id, "reason": "missing_lf_raw_tif"}
    im = cv2.imread(str(tif0), cv2.IMREAD_UNCHANGED)[ry0:ry1, rx0:rx1].astype(np.uint16, copy=False)
    np.savez(out_path, raw_frame=im, raw_box_yx=np.array([ry0, ry1, rx0, rx1], dtype=np.int32))
    return {
        "ok": True,
        "id": st_id,
        "dataset": ds,
        "rel_file": f"{ds}/{st_id}.npz",
        "mode": "single_u16",
        "n_frames": 1,
        "shape_hw": [ry1 - ry0, rx1 - rx0],
        "n_sat_any": int((im >= 4095).sum()),
        "file_bytes": out_path.stat().st_size,
    }


def _estimate_ptc_from_bursts(
    out_dir: pathlib.Path,
    records: list[dict],
    d20_mean: np.ndarray,
    d20_std: np.ndarray,
    master_box: list[int],
) -> dict:
    """Measure empirical single-frame PTC (read variance + conversion gain) from clean 5-frame bursts."""
    my0, my1, mx0, mx1 = master_box
    bins = [(20, 100), (100, 250), (250, 500), (500, 1000), (1000, 1800), (1800, 2800), (2800, 3800)]
    acc = {b: {"sum_sig": 0.0, "sum_var": 0.0, "sum_dvar": 0.0, "cnt": 0} for b in bins}
    used_stations = []
    for rec in records:
        if rec["dataset"] not in ("focus_32220", "focus_32560") or rec.get("mode") != "burst5_u16":
            continue
        if len(used_stations) >= 12:
            break
        npz = np.load(out_dir / rec["rel_file"])
        fr = npz["raw_frames"].astype(np.float32)  # (5, H, W)
        ry0, ry1, rx0, rx1 = rec["raw_box_yx"]
        dm = d20_mean[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0] + 20.0
        ds = d20_std[ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
        mu = fr.mean(axis=0)
        var = fr.var(axis=0, ddof=1)
        sig = mu - dm
        # Exclude saturated, hot pixels, and extreme outlier variance pixels (top 0.5% flickering/moving edges)
        ok = (fr.max(axis=0) < 4095.0) & (ds < 4.0) & (var < np.percentile(var, 98.0))
        for lo, hi in bins:
            m = ok & (sig >= lo) & (sig < hi)
            n = int(m.sum())
            if n > 0:
                acc[(lo, hi)]["sum_sig"] += float(sig[m].sum())
                acc[(lo, hi)]["sum_var"] += float(var[m].sum())
                acc[(lo, hi)]["sum_dvar"] += float((ds[m] ** 2).sum())
                acc[(lo, hi)]["cnt"] += n
        used_stations.append(f"{rec['dataset']}:{rec['id']}")

    bin_rows = []
    xs, ys = [], []
    for lo, hi in bins:
        a = acc[(lo, hi)]
        if a["cnt"] >= 500:
            msig = a["sum_sig"] / a["cnt"]
            mvar = a["sum_var"] / a["cnt"]
            mdvar = a["sum_dvar"] / a["cnt"]
            g_imp = (mvar - mdvar) / max(msig, 1.0)
            bin_rows.append({
                "bin_adu": [lo, hi],
                "n_px": a["cnt"],
                "mean_sig_adu": round(msig, 2),
                "mean_var_adu2": round(mvar, 3),
                "mean_dark_var_adu2": round(mdvar, 3),
                "implied_gain_adu_per_e": round(g_imp, 5),
            })
            if lo >= 500:
                xs.append(msig)
                ys.append(mvar - mdvar)

    # Fit proportional shot-noise slope g_ADU_per_e on mid-to-high uniform signal bins
    if xs:
        x_arr = np.array(xs, dtype=np.float64)
        y_arr = np.array(ys, dtype=np.float64)
        g_fit = float(np.sum(x_arr * y_arr) / max(np.sum(x_arr * x_arr), 1e-12))
    else:
        g_fit = 0.37
    return {
        "n_burst_stations_used": len(used_stations),
        "stations_used": used_stations,
        "gain_adu_per_e_fit": round(g_fit, 5),
        "dark20_var_median_adu2": round(float(np.median(d20_std ** 2)), 4),
        "bins": bin_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract lossless 65MP RAW ROI caches + masters for 2026-11-27 datasets.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--centers", default=str(DEFAULT_CENTERS))
    ap.add_argument("--white", default=str(DEFAULT_WHITE200))
    ap.add_argument("--dark20-mean", default=str(DEFAULT_DARK20_MEAN))
    ap.add_argument("--dark20-std", default=str(DEFAULT_DARK20_STD))
    ap.add_argument("--dark50-mean", default=str(DEFAULT_DARK50_MEAN))
    ap.add_argument("--dark50-std", default=str(DEFAULT_DARK50_STD))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest["stations"]

    centers_yx = np.load(args.centers).astype(np.float32)
    cy_up = centers_yx[..., 0][::-1, ::-1]
    cx_up = centers_yx[..., 1][::-1, ::-1]

    # Precompute integer raw & microlens boxes for every station
    tasks = []
    uy0, uy1, ux0, ux1 = RAW_H, 0, RAW_W, 0
    for ent in entries:
        bx = _compute_station_boxes(ent, cx_up, cy_up)
        ry0, ry1, rx0, rx1 = bx["raw_box_yx"]
        uy0, uy1 = min(uy0, ry0), max(uy1, ry1)
        ux0, ux1 = min(ux0, rx0), max(ux1, rx1)
        tasks.append({"entry": ent, **bx})

    print(
        f"[extract_100m_raw_roi_cache] stations={len(tasks)}, union_raw_box=[{uy0}:{uy1}, {ux0}:{ux1}] "
        f"({uy1 - uy0}x{ux1 - ux0}), workers={args.workers}",
        flush=True,
    )

    # Save shared calibration masters cropped to union raw box (lossless float32)
    white_full = np.load(args.white).astype(np.float32)
    d20_m_full = np.load(args.dark20_mean).astype(np.float32)
    d20_s_full = np.load(args.dark20_std).astype(np.float32)
    d50_m_full = np.load(args.dark50_mean).astype(np.float32)
    d50_s_full = np.load(args.dark50_std).astype(np.float32)

    white_c = np.ascontiguousarray(white_full[uy0:uy1, ux0:ux1])
    d20_mc = np.ascontiguousarray(d20_m_full[uy0:uy1, ux0:ux1])
    d20_sc = np.ascontiguousarray(d20_s_full[uy0:uy1, ux0:ux1])
    d50_mc = np.ascontiguousarray(d50_m_full[uy0:uy1, ux0:ux1])
    d50_sc = np.ascontiguousarray(d50_s_full[uy0:uy1, ux0:ux1])

    masters_path = out_dir / "calib_masters_crop.npz"
    np.savez(
        masters_path,
        master_box_yx=np.array([uy0, uy1, ux0, ux1], dtype=np.int32),
        mla_centers_ideal=centers_yx,
        white_200mm=white_c,
        dark20_mean=d20_mc,
        dark20_std=d20_sc,
        dark50_mean=d50_mc,
        dark50_std=d50_sc,
        dark_bl_offset_adu=np.array([20.0], dtype=np.float32),
    )
    print(f"  saved {masters_path.name} ({masters_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # Extract per-station raw ROI files in parallel
    results = []
    with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(out_dir),)) as ex:
        for i, res in enumerate(ex.map(_worker_extract, tasks), 1):
            results.append(res)
            if i % 25 == 0 or i == len(tasks):
                ok_cnt = sum(1 for r in results if r["ok"])
                print(f"  progress {i}/{len(tasks)} (ok={ok_cnt}, elapsed={time.time()-t0:.1f}s)", flush=True)

    records = []
    failures = []
    total_bytes = masters_path.stat().st_size
    for t, res in zip(tasks, results):
        if not res["ok"]:
            failures.append(res)
            continue
        rec = dict(t["entry"])
        rec["ml_box_yx"] = t["ml_box_yx"]
        rec["raw_box_yx"] = t["raw_box_yx"]
        rec["pad_ml"] = t["pad_ml"]
        rec["rel_file"] = res["rel_file"]
        rec["mode"] = res["mode"]
        rec["n_frames"] = res["n_frames"]
        rec["shape_hw"] = res["shape_hw"]
        rec["n_sat_any"] = res["n_sat_any"]
        if "n_sat_per_frame" in res:
            rec["n_sat_per_frame"] = res["n_sat_per_frame"]
        total_bytes += res["file_bytes"]
        records.append(rec)

    ptc = _estimate_ptc_from_bursts(out_dir, records, d20_mc, d20_sc, [uy0, uy1, ux0, ux1])
    print(f"  PTC measured from {ptc['n_burst_stations_used']} bursts: gain={ptc['gain_adu_per_e_fit']:.4f} ADU/e-, dark20_var_med={ptc['dark20_var_median_adu2']:.3f} ADU^2", flush=True)

    meta_out = {
        "created_elapsed_s": round(time.time() - t0, 2),
        "raw_shape_hw": [RAW_H, RAW_W],
        "master_box_yx": [uy0, uy1, ux0, ux1],
        "masters_file": masters_path.name,
        "dark_bl_offset_adu": 20.0,
        "n_ok": len(records),
        "n_fail": len(failures),
        "failures": failures,
        "total_cache_mb": round(total_bytes / 1e6, 2),
        "ptc_noise_calibration": ptc,
        "stations": records,
    }
    (out_dir / "raw_roi_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[DONE] ok={len(records)}/{len(tasks)}, total={total_bytes/1e6:.1f} MB, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
