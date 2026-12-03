"""Fast 6-worker parallel 13x13 optical diagnostic analyzer for focus_scan_200mm and zoom_scan.

Identical math to analyze_focus_zoom_scan.py, parallelized across stations with ProcessPoolExecutor
so all 73 stations complete in ~3 minutes with zero SSH timeout risk.
"""
from __future__ import annotations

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
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
if r"C:\Users\Thinkpad\lidar_tools" not in sys.path:
    sys.path.append(r"C:\Users\Thinkpad\lidar_tools")
from eval_4f_100m import _prep_norm_center_img, _refine_circle_2d, detect_circle_2d_multiscale, extract_lidar_target_120m
from lf_common.capture_store import resolve_station_view, resolve_topic_asset
from lf_wide_angle_estimator import WideAngleDecoder, estimate_mv_edge_peak, get_lattice_unit_vectors, make_angular_offsets

SCAN_ROOT = resolve_topic_asset(r"D:\20261127_m13_focus_zoom_30m", r"D:\20261127\focus_zoom_scan_30m")
CENTERS_PATH = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\mla_centers_ideal.npy",
    r"D:\20261125\calib_200mm_cross5x5\mla_centers_ideal.npy",
)
WHITE_200_PATH = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\calib_200mm_cross5x5\white_flat_200mm.npy",
    r"D:\20261125\calib_200mm_cross5x5\white_flat_200mm.npy",
)
WHITE_ZOOM_DIR = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\white\zoom_sweep\masters",
    r"D:\20261125_70_200_mono12\white\zoom_sweep\masters",
)
DARK20_PATH = resolve_topic_asset(
    r"D:\20261125_m13_200mm_calib\analysis\dark\masters\master_dark_exp020ms_mean_f32.npy",
    r"D:\20261125_70_200_mono12\dark\masters\master_dark_exp020ms_mean_f32.npy",
)

_G: dict = {}


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    centers_yx = np.load(CENTERS_PATH)
    dark20 = np.load(DARK20_PATH).astype(np.float32) + 20.0
    offs81 = make_angular_offsets("disk5_81v")
    subs = {}
    for pn in ("grid5_25v", "disk4_49v", "disk5_81v"):
        o = make_angular_offsets(pn)
        subs[pn] = ([offs81.index(x) for x in o], o.index((0, 0)), np.array([[du, dv] for (dv, du) in o], dtype=np.float64))
    r3_idx = [(k, dv, du) for k, (dv, du) in enumerate(offs81) if math.hypot(du, dv) <= 3.1]
    cu, ru = get_lattice_unit_vectors(centers_yx)
    _G["centers_yx"] = centers_yx
    _G["dark20"] = dark20
    _G["offs81"] = offs81
    _G["subs"] = subs
    _G["r3_idx"] = r3_idx
    _G["cu"] = cu
    _G["ru"] = ru
    _G["white_cache"] = {}


def _get_white_dec(z_step: int):
    wc = _G["white_cache"]
    if z_step not in wc:
        if z_step == 35150:
            wf = np.load(WHITE_200_PATH).astype(np.float32)
        else:
            p = WHITE_ZOOM_DIR / f"master_white_z{z_step}_f32830_f32.npy"
            wf = np.clip(np.load(p).astype(np.float32) - _G["dark20"], 1.0, None)
        dec = WideAngleDecoder(_G["centers_yx"], wf, _G["offs81"], min_gain_ratio=0.45)
        wc[z_step] = (wf, dec)
    return wc[z_step]


def _worker_station(args: tuple[str, dict]) -> dict:
    sub_name, rec = args
    folder = rec["folder"]
    st = resolve_station_view(SCAN_ROOT, f"{sub_name}/{folder}")
    if st is None:
        return {"ok": False, "folder": folder, "reason": f"missing_station:{sub_name}/{folder}", "rec": rec}
    z_step = int(rec.get("zoom_target", 35150))
    centers_yx = _G["centers_yx"]
    dark20 = _G["dark20"]
    white_flat, dec81 = _get_white_dec(z_step)
    subs = _G["subs"]
    r3_idx = _G["r3_idx"]
    cu, ru = _G["cu"], _G["ru"]

    lidar_p = st.file("lidar_points.npz")
    lid = extract_lidar_target_120m(lidar_p) if (lidar_p is not None and lidar_p.exists()) else {"ok": False}
    mean_p = st.file("lf_raw_mean_f32.npy")
    tif_p = st.file("lf_raw.tif")
    raw_nodark = (
        np.load(mean_p).astype(np.float32)
        if (mean_p is not None and mean_p.exists())
        else cv2.imread(str(tif_p), cv2.IMREAD_UNCHANGED).astype(np.float32)
    )
    raw = np.clip(raw_nodark - dark20, 0.0, None)

    cv0 = cv2.remap(raw, dec81.mx[dec81.center_idx], dec81.my[dec81.center_idx], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / dec81.gain[dec81.center_idx]
    lf2 = detect_circle_2d_multiscale(cv0, min_ncc=0.22)
    if not lf2.get("ok"):
        return {"ok": False, "folder": folder, "reason": f"lf2d:{lf2.get('reason')}", "rec": rec}

    cx, cy, rin, rout = float(lf2["cx"]), float(lf2["cy"]), float(lf2["r_in"]), float(lf2["r_out_est"])
    nr, nc = centers_yx.shape[:2]
    pad = int(round(rout * 1.25)) + 24
    x0, x1 = max(0, int(cx) - pad), min(nc, int(cx) + pad)
    y0, y1 = max(0, int(cy) - pad), min(nr, int(cy) + pad)
    cxl, cyl = cx - x0, cy - y0

    raw0 = cv2.imread(str(tif_p), cv2.IMREAD_UNCHANGED)
    ry_a = int(round(centers_yx[nr - 1 - min(nr - 1, int(cy + rout)), nc - 1 - min(nc - 1, int(cx + rout)), 0]))
    ry_b = int(round(centers_yx[nr - 1 - max(0, int(cy - rout)), nc - 1 - max(0, int(cx - rout)), 0]))
    rx_a = int(round(centers_yx[nr - 1 - min(nr - 1, int(cy + rout)), nc - 1 - min(nc - 1, int(cx + rout)), 1]))
    rx_b = int(round(centers_yx[nr - 1 - max(0, int(cy - rout)), nc - 1 - max(0, int(cx - rout)), 1]))
    raw_box = raw0[max(0, min(ry_a, ry_b) - 20) : min(raw0.shape[0], max(ry_a, ry_b) + 20), max(0, min(rx_a, rx_b) - 20) : min(raw0.shape[1], max(rx_a, rx_b) + 20)]
    roi_sat_pct = round(100.0 * float(np.mean(raw_box >= 4095)), 5) if raw_box.size else None
    roi_max_adu = int(raw_box.max()) if raw_box.size else None

    crop81 = dec81.decode_crop(raw, x0, y0, x1, y1)
    vm81 = dec81.valid_mask_crop(x0, y0, x1, y1)
    yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float32)
    roi_m = np.hypot(xx - cxl, yy - cyl) <= (rout * 0.94)

    est = {}
    cxs, cys, dus_ic, dvs_ic = [], [], [], []
    for k, dv, du in r3_idx:
        im_n, _, err = _prep_norm_center_img(crop81[k])
        if err:
            continue
        rf = _refine_circle_2d(im_n, cxl, cyl, rin, 0.5, min_inliers=40, min_sectors=12)
        if rf["ok"]:
            cxs.append(rf["cx"]); cys.append(rf["cy"]); dus_ic.append(du); dvs_ic.append(dv)
    d_seed = None
    if len(cxs) >= 12:
        Du_ic = -float(np.polyfit(dus_ic, cxs, 1)[0])
        Dv_ic = -float(np.polyfit(dvs_ic, cys, 1)[0])
        est["IndepCtr_Du"] = round(Du_ic, 5)
        est["IndepCtr_Dv"] = round(Dv_ic, 5)
        est["IndepCtr_mean"] = round(0.5 * (Du_ic + Dv_ic), 5)
        d_seed = 0.5 * (Du_ic + Dv_ic)

    si25, sc25, uv25 = subs["grid5_25v"]
    si49, sc49, uv49 = subs["disk4_49v"]
    si81, sc81, uv81 = subs["disk5_81v"]
    r49_0 = estimate_mv_edge_peak(crop81[si49], uv49, sc49, roi_m, D_init=d_seed, view_valid_mask=vm81[si49], aa_sigma=0.0, ghost_bg_sigma=0.0)
    if r49_0["ok"]:
        d_seed = float(r49_0["D"])
    r81_0 = estimate_mv_edge_peak(crop81[si81], uv81, sc81, roi_m, D_init=d_seed, view_valid_mask=vm81[si81], aa_sigma=0.0, ghost_bg_sigma=0.0)
    r81_hp = estimate_mv_edge_peak(crop81[si81], uv81, sc81, roi_m, D_init=d_seed, view_valid_mask=vm81[si81], aa_sigma=0.80, ghost_bg_sigma=2.5)
    r25_0 = estimate_mv_edge_peak(crop81[si25], uv25, sc25, roi_m, D_init=d_seed, view_valid_mask=vm81[si25], aa_sigma=0.0, ghost_bg_sigma=0.0)
    for nm, r in [("aa0_25", r25_0), ("aa0_49", r49_0), ("aa0_81", r81_0), ("aa080_81_hp", r81_hp)]:
        est[nm] = round(float(r["D"]), 5) if r["ok"] else None

    # Decode full 169 crop
    cy_c = centers_yx[..., 0].astype(np.float32)[::-1, ::-1][y0:y1, x0:x1]
    cx_c = centers_yx[..., 1].astype(np.float32)[::-1, ::-1][y0:y1, x0:x1]
    h_c, w_c = y1 - y0, x1 - x0
    views_ff = np.empty((13, 13, h_c, w_c), dtype=np.float32)
    views_raw = np.empty((13, 13, h_c, w_c), dtype=np.float32)
    w_roi_mean = np.empty((13, 13), dtype=np.float64)
    for iv, dv in enumerate(range(-6, 7)):
        for iu, du in enumerate(range(-6, 7)):
            du_e, dv_e = -du, -dv
            sx = np.ascontiguousarray(cx_c + du_e * cu[0] + dv_e * ru[0], dtype=np.float32)
            sy = np.ascontiguousarray(cy_c + du_e * cu[1] + dv_e * ru[1], dtype=np.float32)
            wv = cv2.remap(white_flat, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rv = cv2.remap(raw, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wm = float(np.mean(wv))
            w_roi_mean[iv, iu] = wm
            views_raw[iv, iu] = rv
            views_ff[iv, iu] = rv / np.maximum(wv, max(0.05 * wm, 1.0))
    white_rel = w_roi_mean / max(float(w_roi_mean[6, 6]), 1e-6)

    ring_w = rout - rin
    s_lim = round(min(11.0, max(5.5, 0.72 * ring_w)) * 2.0) / 2.0
    s_step = 0.10
    s_grid = np.arange(-s_lim, s_lim + 1e-6, s_step, dtype=np.float64)
    lo_band = s_grid <= (-s_lim + 1.5)
    hi_band = s_grid >= (s_lim - 1.5)

    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    nx_out = np.cos(thetas)
    ny_out = np.sin(thetas)
    ang_mod = np.abs(((thetas * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    clean_ring = ang_mod >= 14.0

    c_img = views_ff[6, 6].astype(np.float64)
    cf0 = spline_filter(c_img, order=5, mode="nearest")
    px_ring = cxl + rin * nx_out
    py_ring = cyl + rin * ny_out
    s_ref = np.arange(-2.5, 2.501, 0.10, dtype=np.float64)
    p0_ref = map_coordinates(cf0, [py_ring[:, None] + ny_out[:, None] * s_ref[None, :], px_ring[:, None] + nx_out[:, None] * s_ref[None, :]], order=5, mode="nearest", prefilter=False)
    d0_ref = -np.gradient(p0_ref, 0.10, axis=1)
    km0 = np.argmax(d0_ref, axis=1)
    s0_adj = np.where((km0 >= 1) & (km0 <= len(s_ref) - 2), s_ref[km0], 0.0)
    px_ex = px_ring + s0_adj * nx_out
    py_ex = py_ring + s0_adj * ny_out

    full_ap = np.sum(views_raw, axis=(0, 1)).astype(np.float64)
    cf_fa = spline_filter(full_ap, order=5, mode="nearest")
    esf_fa = map_coordinates(cf_fa, [py_ex[clean_ring, None] + ny_out[clean_ring, None] * s_grid[None, :], px_ex[clean_ring, None] + nx_out[clean_ring, None] * s_grid[None, :]], order=5, mode="nearest", prefilter=False)
    esf_fa_med = np.median(esf_fa, axis=0)
    esf_fa_n = (esf_fa_med - float(np.median(esf_fa_med[hi_band]))) / max(float(np.median(esf_fa_med[lo_band])) - float(np.median(esf_fa_med[hi_band])), 1e-6)
    lsf_fa = -np.gradient(esf_fa_n, s_step)
    i90 = np.flatnonzero(esf_fa_n >= 0.90)
    i10 = np.flatnonzero(esf_fa_n <= 0.10)
    w10_90_full = float(s_grid[i10[0]] - s_grid[i90[-1]]) if (len(i90) and len(i10)) else float("nan")
    lsf_pk_full = float(np.max(lsf_fa))

    esf_c0 = map_coordinates(cf0, [py_ex[clean_ring, None] + ny_out[clean_ring, None] * s_grid[None, :], px_ex[clean_ring, None] + nx_out[clean_ring, None] * s_grid[None, :]], order=5, mode="nearest", prefilter=False)
    esf_c0_m = np.median(esf_c0, axis=0)
    esf_c0_n = (esf_c0_m - float(np.median(esf_c0_m[hi_band]))) / max(float(np.median(esf_c0_m[lo_band])) - float(np.median(esf_c0_m[hi_band])), 1e-6)
    lsf_pk_center = float(np.max(-np.gradient(esf_c0_n, s_step)))

    rr_2d = np.hypot(xx - cxl, yy - cyl)
    win_disc = rr_2d <= (1.12 * rin)
    ring_bg = (rr_2d >= 1.15 * rin) & (rr_2d <= min(1.30 * rin, rout * 0.98))
    dx_2d = (xx - cxl)[win_disc].astype(np.float64)
    dy_2d = (yy - cyl)[win_disc].astype(np.float64)
    c_bg = float(np.median(c_img[ring_bg]))
    c_w = np.maximum(c_img[win_disc] - c_bg, 0.0)
    xc0_2d = float(np.sum(c_w * dx_2d) / max(np.sum(c_w), 1e-9))
    yc0_2d = float(np.sum(c_w * dy_2d) / max(np.sum(c_w), 1e-9))

    D_peak_13 = np.full((13, 13), np.nan, dtype=np.float64)
    D_esf_cent_13 = np.full((13, 13), np.nan, dtype=np.float64)
    D_2d_cent_13 = np.full((13, 13), np.nan, dtype=np.float64)
    fwhm_13 = np.full((13, 13), np.nan, dtype=np.float64)
    opp_area_13 = np.full((13, 13), np.nan, dtype=np.float64)
    lsf_slices_dv0: dict[str, list[float]] = {}
    lsf_slices_du0: dict[str, list[float]] = {}
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    for iv, dv in enumerate(range(-6, 7)):
        for iu, du in enumerate(range(-6, 7)):
            r_u = math.hypot(du, dv)
            v_img = views_ff[iv, iu].astype(np.float64)
            cf_v = spline_filter(v_img, order=5, mode="nearest")

            if r_u > 1e-9:
                v_bg = float(np.median(v_img[ring_bg]))
                v_w = np.maximum(v_img[win_disc] - v_bg, 0.0)
                v_sum = float(np.sum(v_w))
                if v_sum > 1e-6:
                    xc_v = float(np.sum(v_w * dx_2d) / v_sum) - xc0_2d
                    yc_v = float(np.sum(v_w * dy_2d) / v_sum) - yc0_2d
                    D_2d_cent_13[iv, iu] = -(xc_v * du + yc_v * dv) / (du * du + dv * dv)

            if r_u < 1e-9:
                sel = clean_ring
                sgn = np.ones(int(sel.sum()), dtype=np.float64)
                c_abs_mean = 1.0
            else:
                proj = du * nx_out + dv * ny_out
                sel = clean_ring & ((np.abs(proj) / r_u) >= 0.70)
                if int(sel.sum()) < 20:
                    continue
                sgn = np.sign(proj[sel])
                c_abs_mean = float(np.mean(np.abs(proj[sel])))

            xs = px_ex[sel, None] + nx_out[sel, None] * s_grid[None, :]
            ys = py_ex[sel, None] + ny_out[sel, None] * s_grid[None, :]
            esf_raw = map_coordinates(cf_v, [ys, xs], order=5, mode="nearest", prefilter=False)
            hi_r = np.median(esf_raw[:, lo_band], axis=1, keepdims=True)
            lo_r = np.median(esf_raw[:, hi_band], axis=1, keepdims=True)
            span_r = hi_r - lo_r
            good_r = span_r[:, 0] > 1e-3
            if int(good_r.sum()) < 15:
                continue
            esf_n = (esf_raw[good_r] - lo_r[good_r]) / span_r[good_r]
            sgn_g = sgn[good_r]
            neg_m = sgn_g < 0
            esf_aligned = esf_n.copy()
            esf_aligned[neg_m] = 1.0 - esf_n[neg_m, ::-1]
            esf_med = np.median(esf_aligned, axis=0)
            e_hi = float(np.median(esf_med[lo_band]))
            e_lo = float(np.median(esf_med[hi_band]))
            esf_med = (esf_med - e_lo) / max(e_hi - e_lo, 1e-6)

            s_cent = float(trapz_fn(esf_med, s_grid) - s_lim)
            lsf = -np.gradient(esf_med, s_step)
            kp = int(np.argmax(lsf))
            if 1 <= kp <= len(s_grid) - 2:
                y0p, y1p, y2p = lsf[kp - 1], lsf[kp], lsf[kp + 1]
                den = y0p - 2.0 * y1p + y2p
                delta = max(-0.5, min(0.5, 0.5 * (y0p - y2p) / den)) if abs(den) > 1e-12 else 0.0
                s_pk = float(s_grid[kp] + delta * s_step)
            else:
                s_pk = float(s_grid[kp])

            hm = 0.5 * float(lsf[kp])
            l_i, r_i = kp, kp
            while l_i > 0 and lsf[l_i - 1] >= hm:
                l_i -= 1
            while r_i < len(lsf) - 1 and lsf[r_i + 1] >= hm:
                r_i += 1
            fwhm = float((r_i - l_i) * s_step)
            lsf_pos = np.maximum(lsf, 0.0)
            area_pos = float(trapz_fn(lsf_pos, s_grid))
            if r_u > 1e-9 and abs(s_pk) > 0.15 and area_pos > 1e-6:
                opp_m = (s_grid > 0.0) if s_pk < 0.0 else (s_grid < 0.0)
                opp_f = float(trapz_fn(lsf_pos[opp_m], s_grid[opp_m]) / area_pos)
            else:
                opp_f = float("nan")

            fwhm_13[iv, iu] = fwhm
            opp_area_13[iv, iu] = opp_f
            if r_u > 1e-9:
                D_peak_13[iv, iu] = -s_pk / c_abs_mean
                D_esf_cent_13[iv, iu] = -s_cent / c_abs_mean
            if dv == 0 and du in (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6):
                lsf_slices_dv0[f"du{du:+d}"] = [round(float(v), 5) for v in lsf]
            if du == 0 and dv in (-6, -4, -2, 2, 4, 6):
                lsf_slices_du0[f"dv{dv:+d}"] = [round(float(v), 5) for v in lsf]

    ring_summary = []
    for rb in range(1, 7):
        idxs = [(iv, iu) for iv, dv in enumerate(range(-6, 7)) for iu, du in enumerate(range(-6, 7)) if int(round(math.hypot(du, dv))) == rb]
        h_idxs = [(iv, iu) for iv, dv in enumerate(range(-6, 7)) for iu, du in enumerate(range(-6, 7)) if dv == 0 and abs(du) == rb]
        v_idxs = [(iv, iu) for iv, dv in enumerate(range(-6, 7)) for iu, du in enumerate(range(-6, 7)) if du == 0 and abs(dv) == rb]

        def _med(mat, ii):
            vs = [float(mat[a, b]) for a, b in ii if math.isfinite(float(mat[a, b]))]
            return round(float(np.median(vs)), 5) if vs else None

        ring_summary.append({
            "ring_r": rb,
            "n_views": len(idxs),
            "white_rel_med": _med(white_rel, idxs),
            "D_peak_med": _med(D_peak_13, idxs),
            "D_esf_cent_med": _med(D_esf_cent_13, idxs),
            "D_2d_cent_med": _med(D_2d_cent_13, idxs),
            "D_peak_horiz": _med(D_peak_13, h_idxs),
            "D_peak_vert": _med(D_peak_13, v_idxs),
            "D_cent_horiz": _med(D_esf_cent_13, h_idxs),
            "D_cent_vert": _med(D_esf_cent_13, v_idxs),
            "fwhm_med": _med(fwhm_13, idxs),
            "opp_area_med": _med(opp_area_13, idxs),
        })

    m_r4 = np.array([[1 <= round(math.hypot(du, dv)) <= 4 for du in range(-6, 7)] for dv in range(-6, 7)])
    m_r2 = np.array([[1 <= round(math.hypot(du, dv)) <= 2 for du in range(-6, 7)] for dv in range(-6, 7)])
    est["D_esf_cent_r1_4"] = round(float(np.nanmedian(D_esf_cent_13[m_r4])), 5)
    est["D_esf_cent_r1_2"] = round(float(np.nanmedian(D_esf_cent_13[m_r2])), 5)
    est["D_2d_cent_r1_4"] = round(float(np.nanmedian(D_2d_cent_13[m_r4])), 5)
    est["D_2d_cent_r1_2"] = round(float(np.nanmedian(D_2d_cent_13[m_r2])), 5)
    est["D_peak_r1_4"] = round(float(np.nanmedian(D_peak_13[m_r4])), 5)

    return {
        "ok": True,
        "folder": folder,
        "rec": rec,
        "z_apd2_m": lid.get("z_apd2_med_m") if lid.get("ok") else None,
        "apd2_pct": lid.get("apd2_pct") if lid.get("ok") else None,
        "lf2d": lf2,
        "scale_prod": round(rin * float(lid["z_apd2_med_m"]), 2) if (lid.get("ok") and lid.get("z_apd2_med_m")) else None,
        "roi_sat_pct": roi_sat_pct,
        "roi_max_adu": roi_max_adu,
        "w10_90_full_px": round(w10_90_full, 4) if math.isfinite(w10_90_full) else None,
        "lsf_pk_full": round(lsf_pk_full, 5),
        "lsf_pk_center": round(lsf_pk_center, 5),
        "est": est,
        "s_lim_px": s_lim,
        "s_grid_px": [round(float(v), 3) for v in s_grid],
        "ring_summary": ring_summary,
        "lsf_slices_dv0": lsf_slices_dv0,
        "lsf_slices_du0": lsf_slices_du0,
    }


def main() -> None:
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    targets = sys.argv[2:] if len(sys.argv) > 2 else ["focus_scan_200mm", "zoom_scan"]
    t_all = time.time()
    with cf.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for sub_name in targets:
            is_topic = (SCAN_ROOT / "raw" / "captures.jsonl").is_file()
            out_path = (
                SCAN_ROOT / "analysis" / "focus_zoom_scan_30m" / f"analysis_{sub_name}.json"
                if is_topic
                else SCAN_ROOT / f"analysis_{sub_name}.json"
            )
            if out_path.exists() and out_path.stat().st_size > 10000:
                print(f"[SKIP EXISTS] {out_path}", flush=True)
                continue
            man_path = resolve_topic_asset(
                SCAN_ROOT / "analysis" / "focus_zoom_scan_30m" / sub_name / "scan_manifest.jsonl",
                SCAN_ROOT / sub_name / "scan_manifest.jsonl",
            )
            recs = [json.loads(line) for line in man_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            t0 = time.time()
            print(f"[START] {sub_name}: {len(recs)} stations on {n_workers} workers...", flush=True)
            rows = list(ex.map(_worker_station, [(sub_name, r) for r in recs]))
            ok_cnt = sum(1 for r in rows if r.get("ok"))
            out_path.write_text(json.dumps({"sub": sub_name, "n": len(rows), "ok_cnt": ok_cnt, "elapsed_s": round(time.time() - t0, 1), "results": rows}, indent=2), encoding="utf-8")
            print(f"[SAVED] {out_path} ({ok_cnt}/{len(rows)} ok in {time.time()-t0:.1f}s)", flush=True)
    print(f"[ALL DONE] {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
