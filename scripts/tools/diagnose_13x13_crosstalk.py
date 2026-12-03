"""Full 13x13 angular Edge Spread / Line Spread Function (ESF/LSF) diagnostic tool.

Measures per-view optical observables across all 169 angular offsets (dv, du) in [-6..+6]^2:
  1. Zero-order observable: white-flat relative intensity map white_rel(dv, du).
  2. First-order & shape observables: orientation-aligned 1D circular-edge derivative profile LSF(s)
     normalized over [-9, +9] px, peak shift s_peak -> D_peak_eff(dv, du), centroid shift
     s_centroid -> D_cent_eff(dv, du), and peak FWHM.
  3. Profile area & two-Gaussian summary metrics:
     - Opposite-of-peak area fraction opposite_of_peak_area_frac(dv, du) for views with |s_peak| > 0.15 px.
     - Constrained 2-Gaussian fit reporting broad-component weight broad_weight_2g and center mu_broad_2g.

Note: Script filename retained for backward compatibility; output keys and plot titles report
measured observables only (per LF_calibration_v2/AGENTS.md Rule 4).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import least_squares

cv2.setNumThreads(2)

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
from eval_4f_100m import detect_circle_2d_multiscale, extract_lidar_target_120m
from lf_common.capture_store import (
    LegacyStationView,
    iter_station_views,
    resolve_station_view,
    resolve_topic_asset,
)
from lf_wide_angle_estimator import get_lattice_unit_vectors


def decode_full_13x13_crop(
    raw_sub_dark: np.ndarray,
    white_flat: np.ndarray,
    centers_yx: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode all 13x13=169 upright views over [y0:y1, x0:x1] + white-flat relative intensity map."""
    cu, ru = get_lattice_unit_vectors(centers_yx)
    cy = centers_yx[..., 0].astype(np.float32)
    cx = centers_yx[..., 1].astype(np.float32)

    raw_f = raw_sub_dark.astype(np.float32, copy=False)
    wf_f = white_flat.astype(np.float32, copy=False)
    h, w = y1 - y0, x1 - x0
    views = np.empty((13, 13, h, w), dtype=np.float32)
    w_roi_mean = np.empty((13, 13), dtype=np.float64)

    for iv, dv in enumerate(range(-6, 7)):
        for iu, du in enumerate(range(-6, 7)):
            du_e, dv_e = -du, -dv
            sx = np.ascontiguousarray((cx + du_e * cu[0] + dv_e * ru[0])[::-1, ::-1][y0:y1, x0:x1], dtype=np.float32)
            sy = np.ascontiguousarray((cy + du_e * cu[1] + dv_e * ru[1])[::-1, ::-1][y0:y1, x0:x1], dtype=np.float32)
            wv = cv2.remap(wf_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rv = cv2.remap(raw_f, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_mean = float(np.mean(wv))
            w_roi_mean[iv, iu] = w_mean
            # Flat-field only inside valid support; keep safe floor to avoid division blowup in extreme corners
            gain = np.maximum(wv, max(0.05 * w_mean, 1.0))
            views[iv, iu] = rv / gain

    w_center = max(float(w_roi_mean[6, 6]), 1e-6)
    white_rel_13x13 = w_roi_mean / w_center
    return views, white_rel_13x13


def _fit_two_gaussian_lsf(s_grid: np.ndarray, lsf_norm: np.ndarray, s_pk: float) -> dict:
    """Decompose normalized 1D LSF(s) into sharp main lobe + broad crosstalk/halo Gaussian."""
    if not np.all(np.isfinite(lsf_norm)):
        return {"ok": False}

    def _model(p):
        w_m, mu_m, sig_m, w_b, mu_b, sig_b = p
        g_m = w_m * np.exp(-0.5 * ((s_grid - mu_m) / sig_m) ** 2) / (sig_m * math.sqrt(2.0 * math.pi))
        g_b = w_b * np.exp(-0.5 * ((s_grid - mu_b) / sig_b) ** 2) / (sig_b * math.sqrt(2.0 * math.pi))
        return g_m + g_b

    # Initialize main lobe at peak, broad lobe slightly opposite sign or wider centered near 0
    mu_b0 = -0.35 * s_pk if abs(s_pk) > 0.25 else 0.0
    p0 = [0.75, s_pk, 1.1, 0.25, mu_b0, 3.8]
    lb = [0.05, s_pk - 1.5, 0.35, 0.0, -8.5, 1.8]
    ub = [1.50, s_pk + 1.5, 3.00, 1.2, 8.5, 12.0]
    p0 = [min(max(v, lo + 1e-4), hi - 1e-4) for v, lo, hi in zip(p0, lb, ub)]

    try:
        sol = least_squares(lambda p: _model(p) - lsf_norm, p0, bounds=(lb, ub), max_nfev=300)
        w_m, mu_m, sig_m, w_b, mu_b, sig_b = [float(v) for v in sol.x]
        pred = _model(sol.x)
        ss_res = float(np.sum((lsf_norm - pred) ** 2))
        ss_tot = max(float(np.sum((lsf_norm - np.mean(lsf_norm)) ** 2)), 1e-12)
        r2 = 1.0 - ss_res / ss_tot
        w_sum = max(w_m + w_b, 1e-9)
        return {
            "ok": True,
            "main_weight_frac": round(w_m / w_sum, 4),
            "broad_weight_frac": round(w_b / w_sum, 4),
            "mu_main_px": round(mu_m, 4),
            "sigma_main_px": round(sig_m, 4),
            "mu_broad_px": round(mu_b, 4),
            "sigma_broad_px": round(sig_b, 4),
            "fit_r2": round(r2, 4),
        }
    except Exception:
        return {"ok": False}


def analyze_station_13x13(
    station_dir: pathlib.Path | LegacyStationView,
    centers_yx: np.ndarray,
    white_flat: np.ndarray,
    dark: np.ndarray,
    s_half_px: float = 9.0,
    s_step_px: float = 0.10,
) -> dict:
    """Measure full 13x13 zero-order intensity, first-order ESF/LSF shifts, and crosstalk observables."""
    st = station_dir if isinstance(station_dir, LegacyStationView) else resolve_station_view(station_dir)
    if st is None:
        return {"ok": False, "station": str(station_dir), "reason": "missing_station"}
    meta_p = st.file("meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p is not None else {}
    lidar_p = st.file("lidar_points.npz")
    lid = extract_lidar_target_120m(lidar_p) if (lidar_p is not None and lidar_p.exists()) else {"ok": False}

    mean_p = st.file("lf_raw_mean_f32.npy")
    tif_p = st.file("lf_raw.tif")
    if mean_p is not None and mean_p.exists():
        raw = np.clip(np.load(mean_p).astype(np.float32) - dark, 0.0, None)
    elif tif_p is not None and tif_p.exists():
        raw = np.clip(cv2.imread(str(tif_p), cv2.IMREAD_UNCHANGED).astype(np.float32) - dark, 0.0, None)
    else:
        return {"ok": False, "station": st.name, "reason": "missing_raw"}

    # Decode upright center view and locate target purely from image
    cu, ru = get_lattice_unit_vectors(centers_yx)
    cx_m = centers_yx[..., 1].astype(np.float32)[::-1, ::-1]
    cy_m = centers_yx[..., 0].astype(np.float32)[::-1, ::-1]
    w_c = cv2.remap(white_flat.astype(np.float32), cx_m, cy_m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_c = cv2.remap(raw, cx_m, cy_m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c_view = r_c / np.maximum(w_c, max(0.05 * float(np.mean(w_c)), 1.0))

    lf2d = detect_circle_2d_multiscale(c_view)
    if not lf2d.get("ok"):
        return {"ok": False, "station": station_dir.name, "reason": f"lf2d:{lf2d.get('reason')}"}

    cx, cy, r_in, r_out = lf2d["cx"], lf2d["cy"], lf2d["r_in"], lf2d["r_out_est"]
    pad = int(round(r_out * 1.15)) + 24
    nr, nc = centers_yx.shape[:2]
    x0, x1 = max(0, int(cx) - pad), min(nc, int(cx) + pad)
    y0, y1 = max(0, int(cy) - pad), min(nr, int(cy) + pad)
    cx_l, cy_l = cx - x0, cy - y0

    views169, white_rel = decode_full_13x13_crop(raw, white_flat, centers_yx, x0, y0, x1, y1)

    # Sample 360 evenly spaced angles along the bright-inner -> dark-outer circle ring edge
    # Outward normal n_out = (cos th, sin th); intensity drops from bright (s < 0) to dark (s > 0)
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    nx_out = np.cos(thetas)
    ny_out = np.sin(thetas)
    px_ring = cx_l + r_in * nx_out
    py_ring = cy_l + r_in * ny_out

    # Exclude 4 narrow cross-bar intersection sectors (+/- 12 deg around 0, 90, 180, 270 deg)
    ang_mod = np.abs(((thetas * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    clean_ring = ang_mod >= 12.0

    s_grid = np.arange(-s_half_px, s_half_px + 1e-6, s_step_px, dtype=np.float64)
    # Build center-view reference ESF/LSF first
    c_img = views169[6, 6].astype(np.float64)
    cf0 = spline_filter(c_img, order=5, mode="nearest")

    # Refine per-angle center-view exact edge crossing s0_offset to remove any tiny ellipticity/eccentricity
    s_ref_grid = np.arange(-2.0, 2.001, 0.10, dtype=np.float64)
    xr0 = px_ring[:, None] + nx_out[:, None] * s_ref_grid[None, :]
    yr0 = py_ring[:, None] + ny_out[:, None] * s_ref_grid[None, :]
    p0_ref = map_coordinates(cf0, [yr0, xr0], order=5, mode="nearest", prefilter=False)
    d0_ref = -np.gradient(p0_ref, 0.10, axis=1)  # positive peak at bright->dark edge
    km0 = np.argmax(d0_ref, axis=1)
    s0_adj = np.where((km0 >= 1) & (km0 <= len(s_ref_grid) - 2), s_ref_grid[km0], 0.0)
    px_exact = px_ring + s0_adj * nx_out
    py_exact = py_ring + s0_adj * ny_out

    # Allocate 13x13 observable grids
    D_peak_map = np.full((13, 13), np.nan, dtype=np.float64)
    D_cent_map = np.full((13, 13), np.nan, dtype=np.float64)
    s_peak_map = np.full((13, 13), np.nan, dtype=np.float64)
    s_cent_map = np.full((13, 13), np.nan, dtype=np.float64)
    fwhm_map = np.full((13, 13), np.nan, dtype=np.float64)
    opp_tail_map = np.full((13, 13), np.nan, dtype=np.float64)
    broad_w_map = np.full((13, 13), np.nan, dtype=np.float64)
    mu_broad_map = np.full((13, 13), np.nan, dtype=np.float64)
    r2_map = np.full((13, 13), np.nan, dtype=np.float64)

    sample_lsfs: dict[str, list[float]] = {}

    for iv, dv in enumerate(range(-6, 7)):
        for iu, du in enumerate(range(-6, 7)):
            r_u = math.hypot(du, dv)
            # Normalize view robustly over the clean ring band
            v_img = views169[iv, iu].astype(np.float64)
            cf_v = spline_filter(v_img, order=5, mode="nearest")

            if r_u < 1e-9:
                sel = clean_ring
                sgn = np.ones(int(sel.sum()), dtype=np.float64)
                c_abs_mean = 1.0
            else:
                # Projection of angular vector (du, dv) onto outward normal n_out
                proj = du * nx_out + dv * ny_out
                sel = clean_ring & ((np.abs(proj) / r_u) >= 0.65)
                if int(sel.sum()) < 20:
                    continue
                # Flip profile orientation whenever proj < 0 so main-lobe shift is ALWAYS at s = -|proj|*D
                sgn = np.sign(proj[sel])
                c_abs_mean = float(np.mean(np.abs(proj[sel])))

            px_s = px_exact[sel]
            py_s = py_exact[sel]
            nx_s = nx_out[sel]
            ny_s = ny_out[sel]

            # Sample ESF along outward normal: s_phys = s_grid * sgn -> wait: if proj < 0, main lobe shifts to +|proj|*D
            # along n_out, so sampling at x = px + n_out * (sgn * s_grid) places main lobe at s_grid = -|proj|*D,
            # while flipping ESF polarity? Wait: if s_phys = sgn * s, bright->dark reverses when sgn=-1!
            # So compute derivative d/d(s_phys) = -d(ESF)/ds_phys FIRST, then mirror the s-axis for sgn < 0!
            xs = px_s[:, None] + nx_s[:, None] * s_grid[None, :]
            ys = py_s[:, None] + ny_s[:, None] * s_grid[None, :]
            esf_raw = map_coordinates(cf_v, [ys, xs], order=5, mode="nearest", prefilter=False)
            # Normalize each ray from inner bright plateau (s in [-4, -2]) to outer dark ring (s in [+1.5, +3.5])
            lsf_rays = -np.gradient(esf_raw, s_step_px, axis=1)
            # Mirror s -> -s for rays with proj < 0 so ALL rays align main lobe at s = -|proj|*D and opposite ghost at +s!
            neg_m = sgn < 0
            lsf_rays[neg_m] = lsf_rays[neg_m, ::-1]

            lsf_med = np.median(lsf_rays, axis=0)
            # Subtract tiny baseline floor from outer edges of window and clip tiny negative ripples for area normalization
            edge_base = float(np.median(np.concatenate([lsf_med[:10], lsf_med[-10:]])))
            lsf_pos = np.maximum(lsf_med - edge_base, 0.0)
            area = float(np.trapezoid(lsf_pos, s_grid)) if hasattr(np, "trapezoid") else float(np.trapz(lsf_pos, s_grid))
            if area <= 1e-6:
                continue
            lsf_norm = lsf_pos / area

            # Peak shift (sub-pixel parabolic around argmax)
            kp = int(np.argmax(lsf_norm))
            if 1 <= kp <= len(s_grid) - 2:
                y0p, y1p, y2p = lsf_norm[kp - 1], lsf_norm[kp], lsf_norm[kp + 1]
                den = y0p - 2.0 * y1p + y2p
                delta = max(-0.5, min(0.5, 0.5 * (y0p - y2p) / den)) if abs(den) > 1e-12 else 0.0
                s_pk = float(s_grid[kp] + delta * s_step_px)
            else:
                s_pk = float(s_grid[kp])

            # Centroid shift over [-8, +8]
            s_cent = float(np.sum(s_grid * lsf_norm) / max(np.sum(lsf_norm), 1e-12))

            # FWHM around peak
            half_max = 0.5 * float(lsf_norm[kp])
            above = np.flatnonzero(lsf_norm >= half_max)
            # Keep contiguous block containing kp
            fwhm = float("nan")
            if len(above) >= 2:
                l_idx = kp
                while l_idx > 0 and lsf_norm[l_idx - 1] >= half_max:
                    l_idx -= 1
                r_idx = kp
                while r_idx < len(lsf_norm) - 1 and lsf_norm[r_idx + 1] >= half_max:
                    r_idx += 1
                fwhm = float((r_idx - l_idx) * s_step_px)

            # Model-free opposite-side tail area fraction (area on opposite side of s=0 relative to peak)
            if r_u > 1e-9 and abs(s_pk) > 0.15:
                opp_mask = (s_grid > 0.0) if s_pk < 0.0 else (s_grid < 0.0)
                opp_frac = float(np.trapezoid(lsf_norm[opp_mask], s_grid[opp_mask])) if hasattr(np, "trapezoid") else float(np.trapz(lsf_norm[opp_mask], s_grid[opp_mask]))
            else:
                opp_frac = float("nan")

            dec2g = _fit_two_gaussian_lsf(s_grid, lsf_norm, s_pk)

            s_peak_map[iv, iu] = round(s_pk, 4)
            s_cent_map[iv, iu] = round(s_cent, 4)
            fwhm_map[iv, iu] = round(fwhm, 3) if math.isfinite(fwhm) else np.nan
            if math.isfinite(opp_frac):
                opp_tail_map[iv, iu] = round(opp_frac, 4)
            if r_u > 1e-9:
                D_peak_map[iv, iu] = round(-s_pk / c_abs_mean, 5)
                D_cent_map[iv, iu] = round(-s_cent / c_abs_mean, 5)
            if dec2g.get("ok"):
                broad_w_map[iv, iu] = dec2g["broad_weight_frac"]
                mu_broad_map[iv, iu] = dec2g["mu_broad_px"]
                r2_map[iv, iu] = dec2g["fit_r2"]

            if dv == 0 and du in (-6, -5, -4, -2, 0, 2, 4, 5, 6):
                sample_lsfs[f"dv0_du{du:+d}"] = [round(float(v), 5) for v in lsf_norm]

    # Summarize by angular ring radius r_bin = round(hypot(du, dv))
    ring_summary = []
    for rb in range(0, 7):
        idxs = [(iv, iu) for iv, dv in enumerate(range(-6, 7)) for iu, du in enumerate(range(-6, 7)) if int(round(math.hypot(du, dv))) == rb]
        if not idxs:
            continue
        w_vals = [white_rel[iv, iu] for iv, iu in idxs]
        dp_vals = [D_peak_map[iv, iu] for iv, iu in idxs if math.isfinite(D_peak_map[iv, iu])]
        dc_vals = [D_cent_map[iv, iu] for iv, iu in idxs if math.isfinite(D_cent_map[iv, iu])]
        bw_vals = [broad_w_map[iv, iu] for iv, iu in idxs if math.isfinite(broad_w_map[iv, iu])]
        ot_vals = [opp_tail_map[iv, iu] for iv, iu in idxs if math.isfinite(opp_tail_map[iv, iu])]
        fw_vals = [fwhm_map[iv, iu] for iv, iu in idxs if math.isfinite(fwhm_map[iv, iu])]
        ring_summary.append({
            "ring_r": rb,
            "n_views": len(idxs),
            "n_valid_opposite_area": len(ot_vals),
            "white_rel_med": round(float(np.median(w_vals)), 4),
            "D_peak_med": round(float(np.median(dp_vals)), 5) if dp_vals else None,
            "D_cent_med": round(float(np.median(dc_vals)), 5) if dc_vals else None,
            "cent_over_peak_med_ratio": round(float(np.median(dc_vals) / np.median(dp_vals)), 4) if (dp_vals and dc_vals and abs(np.median(dp_vals)) > 1e-4) else None,
            "broad_weight_2g_med": round(float(np.median(bw_vals)), 4) if bw_vals else None,
            "opposite_of_peak_area_frac_med": round(float(np.median(ot_vals)), 4) if ot_vals else None,
            "fwhm_main_px_med": round(float(np.median(fw_vals)), 3) if fw_vals else None,
        })

    def _to_list(arr):
        return [[None if not math.isfinite(float(v)) else float(v) for v in row] for row in arr]

    return {
        "ok": True,
        "station": station_dir.name,
        "note": meta.get("note", ""),
        "z_apd2_m": lid.get("z_apd2_med_m") if lid.get("ok") else None,
        "lf2d": lf2d,
        "s_grid_px": [round(float(v), 3) for v in s_grid],
        "ring_summary": ring_summary,
        "white_rel_13x13": _to_list(np.round(white_rel, 4)),
        "D_peak_eff_13x13": _to_list(D_peak_map),
        "D_cent_eff_13x13": _to_list(D_cent_map),
        "broad_weight_2g_13x13": _to_list(broad_w_map),
        "opposite_of_peak_area_frac_13x13": _to_list(opp_tail_map),
        "fwhm_main_px_13x13": _to_list(fwhm_map),
        "fit_r2_13x13": _to_list(r2_map),
        "sample_lsfs_dv0": sample_lsfs,
    }


def plot_crosstalk_summary(results: list[dict], out_png: pathlib.Path) -> None:
    """Render 4-panel observable summary figure (white zero-order, D_cent/D_peak, 2G broad weight, 1D LSF)."""
    ok_res = [r for r in results if r.get("ok")]
    if not ok_res:
        return
    rep = ok_res[-1]  # Show farthest station in 2D maps, compare all stations in 1D / radial curves
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=150)

    def _arr(key):
        return np.array([[np.nan if v is None else float(v) for v in row] for row in rep[key]], dtype=np.float64)

    # Panel A: 13x13 zero-order white relative intensity
    ax = axes[0, 0]
    im0 = ax.imshow(_arr("white_rel_13x13"), cmap="inferno", extent=[-6.5, 6.5, 6.5, -6.5], vmin=0.0, vmax=1.05)
    ax.set_title(f"A. Zero-Order White Flat Intensity ({rep['station']}, Z={rep['z_apd2_m']}m)")
    ax.set_xlabel("du (angular step)"); ax.set_ylabel("dv (angular step)")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04, label="relative intensity")

    # Panel B: 13x13 first-order D_cent / D_peak ratio
    ax = axes[0, 1]
    dp = _arr("D_peak_eff_13x13")
    dc = _arr("D_cent_eff_13x13")
    ratio = np.where(np.isfinite(dp) & (np.abs(dp) > 0.05), dc / dp, np.nan)
    im1 = ax.imshow(ratio, cmap="RdYlBu", extent=[-6.5, 6.5, 6.5, -6.5], vmin=0.3, vmax=1.15)
    ax.set_title("B. First-Order Centroid/Peak Disparity Ratio D_cent / D_peak")
    ax.set_xlabel("du (angular step)"); ax.set_ylabel("dv (angular step)")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04, label="D_cent / D_peak")

    # Panel C: Radial ring profile across stations (2-Gaussian broad component weight + median ratio)
    ax = axes[1, 0]
    for r in ok_res:
        rs = [x["ring_r"] for x in r["ring_summary"] if x["ring_r"] >= 1]
        bw = [x["broad_weight_2g_med"] if x["broad_weight_2g_med"] is not None else np.nan for x in r["ring_summary"] if x["ring_r"] >= 1]
        cp = [x["cent_over_peak_med_ratio"] if x["cent_over_peak_med_ratio"] is not None else np.nan for x in r["ring_summary"] if x["ring_r"] >= 1]
        lbl = f"Z={r['z_apd2_m']:.1f}m" if r["z_apd2_m"] else r["station"]
        ax.plot(rs, bw, "o-", lw=2, label=f"{lbl} 2G broad-comp weight")
        ax.plot(rs, cp, "s--", lw=1.4, alpha=0.75, label=f"{lbl} D_cent_med/D_peak_med")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Angular Ring Radius r = round(hypot(du, dv))")
    ax.set_ylabel("Fraction / Median Ratio")
    ax.set_title("C. 2-Gaussian Broad-Component Weight & Centroid/Peak Median Ratio")
    ax.set_ylim(0.0, 1.25)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Panel D: Measured orientation-aligned 1D LSF(s) across du on representative station
    ax = axes[1, 1]
    sg = np.array(rep["s_grid_px"], dtype=np.float64)
    for du_key, col in [("dv0_du+0", "#111827"), ("dv0_du+2", "#2563eb"), ("dv0_du+4", "#059669"), ("dv0_du+5", "#d97706"), ("dv0_du+6", "#dc2626")]:
        if du_key in rep["sample_lsfs_dv0"]:
            ax.plot(sg, rep["sample_lsfs_dv0"][du_key], lw=1.8, color=col, label=du_key)
    ax.axvline(0.0, color="gray", ls="--", lw=1)
    ax.set_xlim(-8.0, 8.0)
    ax.set_xlabel("Aligned Normal Coordinate s (px)")
    ax.set_ylabel("Normalized Circular-Edge Derivative LSF(s)")
    ax.set_title(f"D. Orientation-Aligned 1D Edge LSF ({rep['station']}, Z={rep['z_apd2_m']}m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 13x13 angular circular-edge ESF/LSF diagnostic")
    parser.add_argument("--session-dir", type=str, required=True)
    parser.add_argument("--legacy-source", type=str, default=None, help="Optional legacy source filter when reading a merged topic dir")
    parser.add_argument("--stations", type=str, nargs="*", default=[], help="Optional station folder names (default: 3 representative near/mid/far stations)")
    parser.add_argument(
        "--centers",
        type=str,
        default=str(
            resolve_topic_asset(
                r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
                r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
            )
        ),
    )
    parser.add_argument(
        "--white",
        type=str,
        default=str(
            resolve_topic_asset(
                r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\white_flat_200mm.npy",
                r"D:\20261125\calib_200mm_cross5x5\white_flat_200mm.npy",
            )
        ),
    )
    parser.add_argument(
        "--dark",
        type=str,
        default=str(
            resolve_topic_asset(
                r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp050ms_mean_f32.npy",
                r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp050ms_mean_f32.npy",
            )
        ),
    )
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    sess = pathlib.Path(args.session_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (sess.parent / f"{sess.name}_edge_lsf_13x13")
    out_dir.mkdir(parents=True, exist_ok=True)

    centers = np.load(args.centers)
    dark = np.load(args.dark).astype(np.float32)
    white = np.load(args.white).astype(np.float32)

    all_st = [
        st
        for st in iter_station_views(sess, legacy_source=args.legacy_source)
        if st.has("meta.json") and st.has("lidar_points.npz")
    ]
    if args.stations:
        want = set(args.stations)
        chosen = [st for st in all_st if st.name in want or pathlib.Path(st.name).name in want]
    else:
        if len(all_st) <= 4:
            chosen = all_st
        else:
            chosen = [all_st[0], all_st[len(all_st) // 2], all_st[-1]]

    results = []
    for st in chosen:
        print(f"[13x13] Analyzing {st.name}...", flush=True)
        res = analyze_station_13x13(st, centers, white, dark)
        results.append(res)
        if res.get("ok"):
            print(f"  Z={res['z_apd2_m']}m | r_in={res['lf2d']['r_in']}px | Ring summary:", flush=True)
            for row in res["ring_summary"]:
                print(
                    f"    r={row['ring_r']}: white={row['white_rel_med']:.3f} | D_pk={row['D_peak_med']} "
                    f"D_cent={row['D_cent_med']} (med_ratio={row['cent_over_peak_med_ratio']}) | broad2G={row['broad_weight_2g_med']} "
                    f"opp_area={row['opposite_of_peak_area_frac_med']} ({row['n_valid_opposite_area']}/{row['n_views']}) | FWHM={row['fwhm_main_px_med']}px",
                    flush=True,
                )
        else:
            print(f"  [FAIL] {res}", flush=True)

    out_json = out_dir / "edge_lsf_diagnostics_13x13.json"
    out_png = out_dir / "edge_lsf_13x13_summary.png"
    out_json.write_text(json.dumps({"session_dir": str(sess), "edge_lsf_diagnostics_13x13": results}, indent=2), encoding="utf-8")
    plot_crosstalk_summary(results, out_png)
    print(f"\nDONE in {time.time() - t0:.1f}s -> {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
