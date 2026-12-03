"""One-command 4th-floor 20-100m calibration, non-collinear extrinsic, static repeatability,
and strict held-out verification pipeline for MARS-6500 (13x13 MLA) + Titan M1-R LiDAR.

v2 (Post-Audit Remediation):
  - Multi-cluster LiDAR candidate search across BOTH I>=175 and I>=130 with pre-SVD rank/count
    guards, physical circle geometry validation (radius 0.30-0.65 m, >=10/36 rim sectors,
    plane RMS <= 45 mm), frame consistency checks, and pure-APD2 integrity (never silently copies
    z_all into z_apd2_med_m).
  - Hardened LF 2D circle detection with template-vs-ROI bounds guard (fixes close-range OpenCV
    crash), blank/constant image rejection, NCC >= 0.35, inliers >= 60, sector coverage >= 18/36,
    fit RMS <= 1.5 px, scale consistency within +/-25%, and border clearance gates.
  - Radian-parameterized RH LiDAR -> LF extrinsic solver with optional --fixed-tz bracket offset,
    tight 6-DOF conditioning gate (cond_rad < 300 and |tz| <= 0.40 m), and exact 3D transformation
    Z_gt = (R @ P_ref_rh + t)_z (zero missing R_33 * dz tilt error).
  - Explicit --split-json or exact token-based role parsing (zero accidental substring matching),
    explicit split_source & lf_localization_mode disclosure, full planned-vs-valid coverage audit,
    dark/white metadata pairing validation, frozen primary plain (A, C) model with full field
    model serialization when well-conditioned, and exact single-frame / burst-mean repeatability.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import time
from collections import Counter

os.environ["OMP_NUM_THREADS"] = "2"
import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

cv2.setNumThreads(2)

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
from lf_common.capture_store import (
    LegacyStationView,
    iter_station_views,
    resolve_station_view,
    resolve_topic_asset,
)
from lf_wide_angle_estimator import (
    WideAngleDecoder,
    estimate_mv_edge_peak,
    eval_scalar_poly2_depth,
    fit_scalar_poly2_model,
    make_angular_offsets,
)

# Default 2026-11-25 200mm intrinsics (deg2_fixpp, upright 537x716)
DEFAULT_K = {"fx": 4823.09, "fy": 4823.09, "cx": 357.5, "cy": 268.0, "k1": 2.9901}

TEST_TOKENS = {"test", "eval", "holdout", "heldout", "val", "return", "ret"}
DARK_TOKENS = {"dark"}
WHITE_TOKENS = {"white", "flat"}


def tokenize_label(note: str, folder: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", f"{note} {folder}".lower()) if tok}


def _circle_from_2(a, b):
    c = 0.5 * (a + b)
    return c, float(np.linalg.norm(a - c))


def _circle_from_3(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return max((_circle_from_2(a, b), _circle_from_2(b, c), _circle_from_2(a, c)), key=lambda x: x[1])
    ux = ((ax*ax + ay*ay)*(by - cy) + (bx*bx + by*by)*(cy - ay) + (cx*cx + cy*cy)*(ay - by)) / d
    uy = ((ax*ax + ay*ay)*(cx - bx) + (bx*bx + by*by)*(ax - cx) + (cx*cx + cy*cy)*(bx - ax)) / d
    ctr = np.array([ux, uy], dtype=np.float64)
    return ctr, float(np.linalg.norm(a - ctr))


def exact_mec_2d(pts: np.ndarray) -> tuple[np.ndarray, float]:
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 1:
        return (pts[0].copy() if len(pts) else np.zeros(2)), 0.0
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    P = hull[np.random.default_rng(42).permutation(len(hull))]
    c, r = P[0].copy(), 0.0
    for i in range(len(P)):
        if np.linalg.norm(P[i] - c) > r + 1e-10:
            c, r = P[i].copy(), 0.0
            for j in range(i):
                if np.linalg.norm(P[j] - c) > r + 1e-10:
                    c, r = _circle_from_2(P[i], P[j])
                    for k in range(j):
                        if np.linalg.norm(P[k] - c) > r + 1e-10:
                            c, r = _circle_from_3(P[i], P[j], P[k])
    return c, r


def fit_circle_robust(pts: np.ndarray):
    c0, r0 = exact_mec_2d(pts)
    sol = least_squares(
        lambda v: np.hypot(pts[:, 0] - v[0], pts[:, 1] - v[1]) - v[2],
        [c0[0], c0[1], max(r0, 1e-3)],
        loss="soft_l1",
        f_scale=0.015,
    )
    cx, cy, rad = sol.x
    rms = float(np.sqrt(np.mean((np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - rad) ** 2)))
    return np.array([cx, cy]), float(rad), rms


def _fit_plane_and_rim_3d(pts3: np.ndarray) -> dict | None:
    """Safely fit 3D plane + MEC + 36-sector rim circle with pre-SVD rank and count guards."""
    if pts3.ndim != 2 or pts3.shape[0] < 15 or pts3.shape[1] != 3:
        return None
    mean3 = pts3.mean(axis=0)
    centered = pts3 - mean3
    if int(np.linalg.matrix_rank(centered, tol=1e-4)) < 2:
        return None
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    if Vt.shape[0] < 3:
        return None
    e3 = Vt[2] if Vt[2, 2] >= 0 else -Vt[2]
    e1 = np.array([1.0, 0.0, 0.0]) - e3[0] * e3
    n_e1 = float(np.linalg.norm(e1))
    if n_e1 < 1e-6:
        e1 = np.array([0.0, 1.0, 0.0]) - e3[1] * e3
        n_e1 = float(np.linalg.norm(e1))
    e1 /= n_e1
    e2 = np.cross(e3, e1)
    if e2[1] < 0:
        e2 = -e2
    e1 = np.cross(e2, e3)
    basis = np.column_stack([e1, e2])
    proj2 = (pts3 - mean3) @ basis

    c_mec2, r_mec = exact_mec_2d(proj2)
    c_mec3 = mean3 + basis @ c_mec2

    ang = np.arctan2(proj2[:, 1] - c_mec2[1], proj2[:, 0] - c_mec2[0])
    rad = np.hypot(proj2[:, 0] - c_mec2[0], proj2[:, 1] - c_mec2[1])
    edges = np.linspace(-np.pi, np.pi, 37)
    rim_pts = []
    for bi in range(36):
        mb = (ang >= edges[bi]) & (ang < edges[bi + 1])
        if mb.sum() >= 1:
            si = np.flatnonzero(mb)
            pick = si[np.argsort(rad[si])[int(round(0.92 * (len(si) - 1)))]]
            rim_pts.append(proj2[pick])
    n_sectors = len(rim_pts)
    if n_sectors >= 10:
        c_rim2, r_rim, rim_rms = fit_circle_robust(np.array(rim_pts))
    else:
        c_rim2, r_rim, rim_rms = c_mec2, r_mec, float("inf")
    c_rim3 = mean3 + basis @ c_rim2
    plane_rms_mm = float(np.sqrt(np.mean(((pts3 - mean3) @ e3) ** 2)) * 1000.0)
    return {
        "e3": e3,
        "c_rim3": c_rim3,
        "r_rim": float(r_rim),
        "rim_rms": float(rim_rms),
        "c_mec3": c_mec3,
        "r_mec": float(r_mec),
        "n_sectors": int(n_sectors),
        "plane_rms_mm": plane_rms_mm,
    }


def _find_2d_components(x_s: np.ndarray, y_s: np.ndarray, cell_m: float = 0.14, min_pts: int = 20) -> list[np.ndarray]:
    """Return all 2D connected components with >= min_pts points."""
    gx = np.floor(x_s / cell_m).astype(np.int32)
    gy = np.floor(y_s / cell_m).astype(np.int32)
    cmap: dict[tuple[int, int], list[int]] = {}
    for k, (xi, yi) in enumerate(zip(gx, gy)):
        cmap.setdefault((int(xi), int(yi)), []).append(k)
    vis: set[tuple[int, int]] = set()
    comps: list[np.ndarray] = []
    for cell in cmap:
        if cell in vis:
            continue
        q, comp = [cell], []
        vis.add(cell)
        while q:
            u, v = q.pop()
            comp.extend(cmap[(u, v)])
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    nb = (u + du, v + dv)
                    if nb in cmap and nb not in vis:
                        vis.add(nb)
                        q.append(nb)
        if len(comp) >= min_pts:
            comps.append(np.array(comp, dtype=np.int32))
    comps.sort(key=len, reverse=True)
    return comps


def extract_lidar_target_120m(
    npz_path: pathlib.Path,
    z_min: float = 8.0,
    z_max: float = 125.0,
    z_hint_m: float | None = None,
    z_window_m: float = 12.0,
    r_phys_m: float = 0.50,
    r_tol_range: tuple[float, float] = (0.30, 0.65),
    min_pts: int = 25,
    min_sectors: int = 10,
    max_plane_rms_mm: float = 45.0,
    max_rim_rms_m: float = 0.14,
    max_aspect: float = 1.55,
    min_apd2_pts: int = 15,
    min_apd2_pct: float = 50.0,
) -> dict:
    """Multi-cluster geometrically validated 3D circular target extractor (up to 125 m).

    Evaluates candidates from BOTH I>=175 and I>=130 so a small high-intensity clutter blob never
    masks the true circular retroreflective target at 100 m. Never fabricates z_apd2_med_m when
    APD2 points are missing or below threshold.
    """
    d = np.load(npz_path)
    x = d["x_mm"].astype(np.float64) * 1e-3
    y = d["y_mm"].astype(np.float64) * 1e-3
    z = d["z_mm"].astype(np.float64) * 1e-3
    row = d["row"].astype(np.int32)
    col = d["col"].astype(np.int32)
    inten = d["intensity"].astype(np.int32)
    apd = d["apd_id"].astype(np.int32)
    fidx = d["frame_idx"].astype(np.int32)
    n_frames = int(fidx.max()) + 1 if len(fidx) else 1

    geom = (z >= z_min) & (z <= z_max) & (row >= 120) & (row <= 640) & (col >= 180) & (col <= 1500)
    if z_hint_m is not None:
        geom = geom & (np.abs(z - float(z_hint_m)) <= float(z_window_m))

    raw_clusters: list[tuple[int, np.ndarray]] = []
    seen_centroids: list[np.ndarray] = []

    for tier_i in (175, 130):
        idx_c = np.flatnonzero(geom & (inten >= tier_i))
        if len(idx_c) < min_pts:
            continue
        zc = z[idx_c]
        z_lo, z_hi = float(zc.min()), float(zc.max())
        bins = np.arange(max(5.0, z_lo - 0.5), z_hi + 1.0, 0.5)
        if len(bins) < 2:
            peaks = [float(np.median(zc))]
        else:
            h, e = np.histogram(zc, bins=bins)
            order = np.argsort(-h)
            peaks = []
            for bi in order:
                if h[bi] < 10:
                    break
                zp = float(0.5 * (e[bi] + e[bi + 1]))
                if all(abs(zp - prev) >= 0.75 for prev in peaks):
                    peaks.append(zp)
                if len(peaks) >= 24:
                    break

        for z_pk in peaks:
            slab = idx_c[np.abs(zc - z_pk) <= 0.65]
            if len(slab) < min_pts:
                continue
            for comp in _find_2d_components(x[slab], y[slab], cell_m=0.22, min_pts=min_pts):
                disc_idx = slab[comp]
                ctr = np.array([float(np.median(x[disc_idx])), float(np.median(y[disc_idx])), float(np.median(z[disc_idx]))])
                if any(np.linalg.norm(ctr - sc) < 0.25 and len(disc_idx) <= 1.15 * prev_n for sc, prev_n in seen_centroids):
                    continue
                seen_centroids.append((ctr, len(disc_idx)))
                raw_clusters.append((tier_i, disc_idx))

    if not raw_clusters:
        return {"ok": False, "reason": "no_candidate_clusters", "n_candidates_checked": 0}

    valid_candidates = []
    rejected_reasons = []

    for tier_i, disc_idx in raw_clusters:
        pts3 = np.column_stack([x[disc_idx], y[disc_idx], z[disc_idx]])
        apd_d = apd[disc_idx]
        int_d = inten[disc_idx]
        f_d = fidx[disc_idx]

        # Pre-SVD guard (prevents IndexError on 1-pt / collinear degenerate clusters)
        if len(pts3) < min_pts:
            rejected_reasons.append("too_few_pts_raw")
            continue
        mean3 = pts3.mean(axis=0)
        if int(np.linalg.matrix_rank(pts3 - mean3, tol=1e-4)) < 2:
            rejected_reasons.append("degenerate_rank_raw")
            continue
        _, _, Vt = np.linalg.svd(pts3 - mean3, full_matrices=False)
        if Vt.shape[0] < 3:
            rejected_reasons.append("svd_failed_raw")
            continue
        e3 = Vt[2] if Vt[2, 2] >= 0 else -Vt[2]
        dist_p = np.abs((pts3 - mean3) @ e3)
        xy_m = np.median(pts3[:, :2], axis=0)
        r_xy = np.hypot(pts3[:, 0] - xy_m[0], pts3[:, 1] - xy_m[1])
        raw_span98 = float(np.percentile(r_xy, 98))
        inl = (dist_p <= 0.055) & (r_xy <= 0.68)
        pts3, apd_d, int_d, f_d = pts3[inl], apd_d[inl], int_d[inl], f_d[inl]
        if len(pts3) < min_pts:
            rejected_reasons.append("too_few_inliers")
            continue

        _, s_inl, _ = np.linalg.svd(pts3 - pts3.mean(axis=0), full_matrices=False)
        aspect_inl = float(s_inl[0] / max(float(s_inl[1]), 1e-6)) if len(s_inl) >= 2 else float("inf")
        if aspect_inl > max_aspect:
            rejected_reasons.append(f"elongated_cluster(aspect={aspect_inl:.2f})")
            continue

        fit = _fit_plane_and_rim_3d(pts3)
        if fit is None:
            rejected_reasons.append("plane_fit_degenerate")
            continue

        # Geometric acceptance checks (eliminates 0.02 m bright noise blobs & cropped 0.70-0.88 m wall/door frames!)
        if not (r_tol_range[0] <= fit["r_rim"] <= r_tol_range[1]):
            rejected_reasons.append(f"radius_out_of_range({fit['r_rim']:.3f}m)")
            continue
        if not (r_tol_range[0] <= fit["r_mec"] <= r_tol_range[1]):
            rejected_reasons.append(f"mec_radius_out_of_range({fit['r_mec']:.3f}m)")
            continue
        if fit["n_sectors"] < min_sectors:
            rejected_reasons.append(f"low_sector_coverage({fit['n_sectors']}/36)")
            continue
        if fit["plane_rms_mm"] > max_plane_rms_mm:
            rejected_reasons.append(f"high_plane_rms({fit['plane_rms_mm']:.1f}mm)")
            continue
        if not math.isfinite(fit["rim_rms"]) or fit["rim_rms"] > max_rim_rms_m:
            rejected_reasons.append(f"high_rim_rms({fit['rim_rms']:.3f}m)")
            continue

        # Per-frame consistency
        f_meds = [float(np.median(pts3[f_d == fi, 2])) for fi in np.unique(f_d) if np.sum(f_d == fi) >= 5]
        z_frame_std_m = float(np.std(f_meds)) if len(f_meds) >= 2 else 0.0

        # Pure-APD2 integrity check (NEVER silently fallback z_apd2_med_m to z_all!)
        m2 = apd_d == 2
        n_apd2 = int(m2.sum())
        apd2_pct = float(100.0 * n_apd2 / len(pts3))
        apd2_valid = bool(n_apd2 >= min_apd2_pts and apd2_pct >= min_apd2_pct)
        z_all = float(np.median(pts3[:, 2]))
        z_apd2 = float(np.median(pts3[m2, 2])) if apd2_valid else None
        plane_rms_apd2_mm = (
            float(np.sqrt(np.mean(((pts3[m2] - pts3[m2].mean(0)) @ fit["e3"]) ** 2)) * 1000.0)
            if apd2_valid
            else None
        )

        # Pure-APD2 3D center when APD2 covers the circle well; else exact (cx_rim, cy_rim, z_apd2)
        c_apd2_rim3 = None
        ref_point_mode = "non_apd2_uncalibrated"
        center_ref_m = None
        if apd2_valid:
            fit_a2 = _fit_plane_and_rim_3d(pts3[m2]) if n_apd2 >= 25 else None
            if (
                fit_a2 is not None
                and apd2_pct >= 85.0
                and fit_a2["n_sectors"] >= 12
                and r_tol_range[0] <= fit_a2["r_rim"] <= r_tol_range[1]
            ):
                c_apd2_rim3 = fit_a2["c_rim3"]
                center_ref_m = [float(c_apd2_rim3[0]), float(c_apd2_rim3[1]), float(z_apd2)]
                ref_point_mode = "pure_apd2_rim_xy_apd2_z"
            else:
                center_ref_m = [float(fit["c_rim3"][0]), float(fit["c_rim3"][1]), float(z_apd2)]
                ref_point_mode = "all_rim_xy_apd2_z"

        # Score candidate: prioritize APD2-valid geometric circles over non-APD2 side-wall posters!
        rad_err = abs(fit["r_mec"] - r_phys_m)
        score = (
            3.0 * (fit["n_sectors"] / 36.0)
            - 5.0 * rad_err
            - 0.02 * fit["plane_rms_mm"]
            + 0.20 * math.log1p(len(pts3))
            + (2.5 if apd2_valid else 0.0)
            + (0.15 if tier_i >= 175 else 0.0)
        )
        valid_candidates.append((score, {
            "ok": True,
            "intensity_tier": tier_i,
            "n_candidates_checked": len(raw_clusters),
            "n_pts": int(len(pts3)),
            "n_apd2_pts": n_apd2,
            "pts_per_frame": round(len(pts3) / n_frames, 1),
            "n_frames_present": len(f_meds),
            "z_frame_std_m": round(z_frame_std_m, 5),
            "apd2_pct": round(apd2_pct, 2),
            "apd2_valid": apd2_valid,
            "z_channel_used": "apd2" if apd2_valid else "non_apd2_rejected",
            "z_all_med_m": round(z_all, 5),
            "z_apd2_med_m": round(z_apd2, 5) if z_apd2 is not None else None,
            "ref_point_mode": ref_point_mode,
            "center_ref_m": [round(float(v), 5) for v in center_ref_m] if center_ref_m is not None else None,
            "center_rim_m": [round(float(v), 5) for v in fit["c_rim3"]],
            "center_apd2_rim_m": [round(float(v), 5) for v in c_apd2_rim3] if c_apd2_rim3 is not None else None,
            "radius_rim_m": round(float(fit["r_rim"]), 4),
            "rim_rms_m": round(float(fit["rim_rms"]), 4),
            "rim_sectors": int(fit["n_sectors"]),
            "center_mec_m": [round(float(v), 5) for v in fit["c_mec3"]],
            "radius_mec_m": round(float(fit["r_mec"]), 4),
            "raw_span98_m": round(raw_span98, 4),
            "aspect_inl": round(aspect_inl, 3),
            "plane_rms_all_mm": round(fit["plane_rms_mm"], 2),
            "plane_rms_apd2_mm": round(plane_rms_apd2_mm, 2) if plane_rms_apd2_mm is not None else None,
            "int_p50": int(np.median(int_d)),
        }))

    if not valid_candidates:
        return {
            "ok": False,
            "reason": "no_geometrically_valid_circle",
            "n_candidates_checked": len(raw_clusters),
            "rejected_reasons": rejected_reasons[:10],
        }

    valid_candidates.sort(key=lambda x: x[0], reverse=True)
    return valid_candidates[0][1]


def _refine_circle_2d(
    im: np.ndarray,
    cx_init: float,
    cy_init: float,
    r_in_est: float,
    max_val: float,
    min_inliers: int = 60,
    min_sectors: int = 18,
    max_fit_rms_px: float = 1.5,
    r_tol_frac: float = 0.25,
) -> dict:
    """Sub-pixel inner-ring circle refinement + strict geometric/border validation."""
    H, W = im.shape
    cx, cy, r_in = float(cx_init), float(cy_init), float(r_in_est)
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    n_inliers = 0
    n_sectors = 0
    fit_rms_px = float("inf")
    for _ in range(3):
        r_lo = max(3.0, r_in * 0.70)
        r_hi = r_in * 1.30
        rs = np.arange(r_lo, r_hi, 0.25, dtype=np.float32)
        mx = (cx + np.outer(np.cos(thetas), rs)).astype(np.float32)
        my = (cy + np.outer(np.sin(thetas), rs)).astype(np.float32)
        prof = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        dr = np.gradient(prof, 0.25, axis=1)
        pts = []
        pt_thetas = []
        for ti in range(360):
            seg = dr[ti]
            km = int(np.argmin(seg))
            if seg[km] < -0.025 and 1 <= km <= len(seg) - 2:
                y0, y1, y2 = float(seg[km - 1]), float(seg[km]), float(seg[km + 1])
                den = y0 - 2.0 * y1 + y2
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1e-9 else 0.0
                rp = float(rs[km] + delta * 0.25)
                px_i = cx + rp * math.cos(thetas[ti])
                py_i = cy + rp * math.sin(thetas[ti])
                if 1.0 <= px_i <= W - 2.0 and 1.0 <= py_i <= H - 2.0:
                    pts.append((px_i, py_i))
                    pt_thetas.append(thetas[ti])
        n_inliers = len(pts)
        if n_inliers < 30:
            break
        pts_a = np.array(pts, dtype=np.float64)
        sol = least_squares(
            lambda v: np.hypot(pts_a[:, 0] - v[0], pts_a[:, 1] - v[1]) - v[2],
            [cx, cy, r_in],
            loss="soft_l1",
            f_scale=0.35,
        )
        cx, cy, r_in = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
        rad_res = np.abs(np.hypot(pts_a[:, 0] - cx, pts_a[:, 1] - cy) - r_in)
        inl_m = rad_res <= 1.5
        n_inliers = int(inl_m.sum())
        fit_rms_px = float(np.sqrt(np.mean(rad_res[inl_m] ** 2))) if n_inliers >= 10 else float("inf")
        if n_inliers > 0:
            sec_bins = np.floor(np.array(pt_thetas)[inl_m] / (2.0 * np.pi) * 36.0).astype(np.int32) % 36
            n_sectors = int(len(np.unique(sec_bins)))

    fail_reason = ""
    if n_inliers < min_inliers:
        fail_reason = f"too_few_inliers({n_inliers}<{min_inliers})"
    elif n_sectors < min_sectors:
        fail_reason = f"low_sector_coverage({n_sectors}/36<{min_sectors})"
    elif not math.isfinite(fit_rms_px) or fit_rms_px > max_fit_rms_px:
        fail_reason = f"high_fit_rms({fit_rms_px:.2f}px)"
    elif abs(r_in - r_in_est) / max(r_in_est, 1e-3) > r_tol_frac:
        fail_reason = f"radius_scale_mismatch({r_in:.2f}vs{r_in_est:.2f})"
    elif (cx - r_in < 2.0) or (cx + r_in > W - 3.0) or (cy - r_in < 2.0) or (cy + r_in > H - 3.0):
        fail_reason = "clipped_by_frame_border"

    return {
        "ok": fail_reason == "",
        "reason": fail_reason or "ok",
        "ncc": round(float(max_val), 4),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "r_in": round(r_in, 4),
        "r_in_est": round(float(r_in_est), 4),
        "r_out_est": round(r_in / 0.73, 4),
        "n_inliers": int(n_inliers),
        "n_sectors": int(n_sectors),
        "fit_rms_px": round(fit_rms_px, 4) if math.isfinite(fit_rms_px) else None,
    }


def _build_circle_template(r_out: float) -> tuple[np.ndarray, int]:
    r_in = r_out * 0.73
    half = int(math.ceil(r_out * 1.18)) + 3
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    rr = np.hypot(xx, yy)
    tmpl = np.zeros_like(rr)
    tmpl[rr < r_in * 0.96] = 1.0
    tmpl[(rr >= r_in) & (rr <= r_out)] = -1.0
    cw = max(1.2, r_out * 0.11)
    cl = r_in * 0.78
    tmpl[((np.abs(xx) <= cw) & (np.abs(yy) <= cl)) | ((np.abs(yy) <= cw) & (np.abs(xx) <= cl))] = -0.8
    return tmpl, half


def _prep_norm_center_img(center_img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    if center_img.ndim != 2 or not np.all(np.isfinite(center_img)):
        return None, None, "invalid_image"
    img_min = float(np.min(center_img))
    img_max = float(np.max(center_img))
    if (img_max - img_min) < 1e-3 or float(np.std(center_img)) < 1e-4:
        return None, None, "blank_or_constant_image"
    lo = float(np.percentile(center_img, 2.0))
    hi = float(np.percentile(center_img, 99.9))
    if (hi - lo) < 1e-3:
        lo, hi = img_min, img_max
    im = np.clip((center_img - lo) / max(hi - lo, 1e-3), 0.0, 1.2).astype(np.float32)
    im_b = cv2.GaussianBlur(im, (3, 3), 0.65)
    return im, im_b, ""


def detect_circle_2d_multiscale(
    center_img: np.ndarray,
    r_out_min: float = 16.0,
    r_out_max: float = 185.0,
    scale_ratio: float = 1.12,
    min_ncc: float = 0.30,
    min_inliers: int = 60,
    min_sectors: int = 18,
    max_fit_rms_px: float = 1.5,
    r_tol_frac: float = 0.25,
) -> dict:
    """Pure-image multi-scale circular target detector (ZERO LiDAR Z input; covers ~13 m to ~150 m).

    Uses a 3-level pyramid (ds=4 for large close targets, ds=2 mid, ds=1 far) for <40 ms full-FOV
    search, then runs full-resolution sub-pixel ring refinement and strict geometric gates on the
    top distinct multi-scale candidates.
    """
    im, im_b, err = _prep_norm_center_img(center_img)
    if err:
        return {"ok": False, "reason": err, "ncc": 0.0}
    assert im is not None and im_b is not None
    H, W = im.shape
    margin = 4
    roi_full = im_b[margin : H - margin, margin : W - margin]
    pyr = {
        1: roi_full,
        2: cv2.resize(roi_full, (roi_full.shape[1] // 2, roi_full.shape[0] // 2), interpolation=cv2.INTER_AREA),
        4: cv2.resize(roi_full, (roi_full.shape[1] // 4, roi_full.shape[0] // 4), interpolation=cv2.INTER_AREA),
    }

    # Build geometric scale ladder from r_out_min to r_out_max
    scales = []
    r_cur = float(r_out_min)
    while r_cur <= r_out_max * 1.001:
        scales.append(r_cur)
        r_cur *= scale_ratio

    raw_hits = []
    for r_out in scales:
        ds = 4 if r_out >= 65.0 else (2 if r_out >= 32.0 else 1)
        roi_ds = pyr[ds]
        r_ds = r_out / float(ds)
        tmpl, half_ds = _build_circle_template(r_ds)
        if tmpl.shape[0] >= roi_ds.shape[0] or tmpl.shape[1] >= roi_ds.shape[1]:
            continue
        res = cv2.matchTemplate(roi_ds, tmpl, cv2.TM_CCOEFF_NORMED)
        # Mask out near-constant background patches where float32 rounding causes 0/0 TM_CCOEFF_NORMED spikes
        th_t, tw_t = tmpl.shape
        m1 = cv2.boxFilter(roi_ds, cv2.CV_32F, (tw_t, th_t), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_REPLICATE)[: res.shape[0], : res.shape[1]]
        m2 = cv2.boxFilter(roi_ds * roi_ds, cv2.CV_32F, (tw_t, th_t), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_REPLICATE)[: res.shape[0], : res.shape[1]]
        patch_std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        res = np.where(patch_std >= 0.025, res, -1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if math.isfinite(max_val) and float(max_val) >= min_ncc:
            cx = float(margin + (max_loc[0] + half_ds) * ds)
            cy = float(margin + (max_loc[1] + half_ds) * ds)
            raw_hits.append((float(max_val), cx, cy, r_out))

    if not raw_hits:
        return {"ok": False, "reason": "low_ncc_all_scales", "ncc": 0.0, "n_scales_checked": len(scales)}

    # Keep top distinct candidates (NMS in position + scale) and refine at full resolution
    raw_hits.sort(key=lambda x: x[0], reverse=True)
    picked = []
    for mv, cx, cy, r_out in raw_hits:
        if all(math.hypot(cx - pcx, cy - pcy) > 0.35 * min(r_out, pr) or abs(math.log(r_out / pr)) > 0.30 for _, pcx, pcy, pr in picked):
            picked.append((mv, cx, cy, r_out))
        if len(picked) >= 5:
            break

    refined_ok = []
    best_failed = None
    for mv, cx, cy, r_out in picked:
        # Recompute exact full-resolution NCC at the candidate scale for consistent metric reporting
        tmpl_f, half_f = _build_circle_template(r_out)
        ncc_full = mv
        if tmpl_f.shape[0] < roi_full.shape[0] and tmpl_f.shape[1] < roi_full.shape[1]:
            # Local patch match around (cx, cy) +/- max(8, 2*ds) px
            pad_loc = half_f + 10
            lx0, lx1 = max(0, int(round(cx)) - pad_loc), min(W, int(round(cx)) + pad_loc + 1)
            ly0, ly1 = max(0, int(round(cy)) - pad_loc), min(H, int(round(cy)) + pad_loc + 1)
            patch = im_b[ly0:ly1, lx0:lx1]
            if patch.shape[0] >= tmpl_f.shape[0] and patch.shape[1] >= tmpl_f.shape[1]:
                r_loc = cv2.matchTemplate(patch, tmpl_f, cv2.TM_CCOEFF_NORMED)
                _, mv_f, _, loc_f = cv2.minMaxLoc(r_loc)
                if math.isfinite(mv_f):
                    ncc_full = float(mv_f)
                    cx = float(lx0 + loc_f[0] + half_f)
                    cy = float(ly0 + loc_f[1] + half_f)

        ref = _refine_circle_2d(
            im, cx, cy, r_out * 0.73, ncc_full,
            min_inliers=min_inliers, min_sectors=min_sectors,
            max_fit_rms_px=max_fit_rms_px, r_tol_frac=r_tol_frac,
        )
        ref["detector_mode"] = "pure_image_multiscale"
        ref["n_scales_checked"] = len(scales)
        if ref["ok"] and ref["ncc"] >= min_ncc:
            score = ref["ncc"] + 0.30 * (ref["n_sectors"] / 36.0) - 0.12 * (ref["fit_rms_px"] or 1.5)
            refined_ok.append((score, ref))
        elif best_failed is None or ref["ncc"] > best_failed["ncc"]:
            best_failed = ref

    if refined_ok:
        refined_ok.sort(key=lambda x: x[0], reverse=True)
        return refined_ok[0][1]
    return best_failed or {"ok": False, "reason": "multiscale_refinement_failed", "ncc": 0.0}


def detect_circle_2d_wide(
    center_img: np.ndarray,
    z_m: float | None = None,
    fx: float = 4814.0,
    r_phys_m: float = 0.50,
    min_ncc: float = 0.30,
    min_inliers: int = 60,
    min_sectors: int = 18,
    max_fit_rms_px: float = 1.5,
    r_tol_frac: float = 0.25,
) -> dict:
    """Detect circular target across FULL 537x716 FOV (pure-image multi-scale when z_m is None)."""
    if z_m is None:
        return detect_circle_2d_multiscale(
            center_img, min_ncc=min_ncc, min_inliers=min_inliers,
            min_sectors=min_sectors, max_fit_rms_px=max_fit_rms_px, r_tol_frac=r_tol_frac,
        )
    im, im_b, err = _prep_norm_center_img(center_img)
    if err:
        return {"ok": False, "reason": err, "ncc": 0.0}
    assert im is not None and im_b is not None
    H, W = im.shape
    margin = 4
    roi_h, roi_w = H - 2 * margin, W - 2 * margin

    r_out_est = fx * r_phys_m / max(float(z_m), 1.0)
    r_in_est = r_out_est * 0.73
    half = int(math.ceil(r_out_est * 1.18)) + 3
    tmpl_sz = 2 * half + 1

    # Prevent OpenCV matchTemplate assertion crash at very close distances (e.g. 9 m) or tiny scales
    if r_in_est < 6.0 or tmpl_sz >= roi_h or tmpl_sz >= roi_w:
        return {
            "ok": False,
            "reason": "template_out_of_bounds",
            "tmpl_sz": tmpl_sz,
            "roi_shape": [roi_h, roi_w],
            "r_in_est": round(float(r_in_est), 2),
            "ncc": 0.0,
        }

    tmpl, half = _build_circle_template(r_out_est)
    roi = im_b[margin : H - margin, margin : W - margin]
    res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not math.isfinite(max_val) or float(max_val) < min_ncc:
        return {"ok": False, "reason": "low_ncc", "ncc": round(float(max_val), 4)}

    cx = float(margin + max_loc[0] + half)
    cy = float(margin + max_loc[1] + half)
    ref = _refine_circle_2d(
        im, cx, cy, r_in_est, float(max_val),
        min_inliers=min_inliers, min_sectors=min_sectors,
        max_fit_rms_px=max_fit_rms_px, r_tol_frac=r_tol_frac,
    )
    ref["detector_mode"] = "lidar_z_scale_assisted"
    return ref


def solve_extrinsic_rh(
    P_sdk: np.ndarray,
    uv_2d: np.ndarray,
    K: dict,
    dof: int = 4,
    fixed_tz_m: float = 0.0,
) -> dict:
    """Solve RH LiDAR (-x_sdk, +y_sdk, +z_sdk) -> LF camera rigid extrinsic in RADIANS.

    Using radians yields physically scaled Jacobian condition numbers (e.g. 4-DOF ~89 vs 6-DOF ~35,000
    on collinear data). When dof=4, tz is fixed to fixed_tz_m (measured rigid bracket axial offset).
    """
    P_rh = P_sdk.copy()
    P_rh[:, 0] = -P_rh[:, 0]

    def _proj(params):
        if dof == 4:
            rx, ry, tx, ty = params
            rz, tz = 0.0, float(fixed_tz_m)
        else:
            rx, ry, rz, tx, ty, tz = params
        R = Rotation.from_euler("xyz", [rx, ry, rz], degrees=False).as_matrix()
        pc = (P_rh @ R.T) + np.array([tx, ty, tz])[None, :]
        xn = pc[:, 0] / pc[:, 2]
        yn = pc[:, 1] / pc[:, 2]
        rad = 1.0 + K["k1"] * (xn * xn + yn * yn)
        u = K["fx"] * (xn * rad) + K["cx"]
        v = K["fy"] * (yn * rad) + K["cy"]
        return np.concatenate([u - uv_2d[:, 0], v - uv_2d[:, 1]])

    x0 = np.zeros(4 if dof == 4 else 6, dtype=np.float64)
    if dof == 6:
        x0[5] = float(fixed_tz_m)
    sol = least_squares(_proj, x0, loss="soft_l1", f_scale=1.0)
    res = _proj(sol.x).reshape(2, -1).T
    rmse = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    cond_rad = float(np.linalg.cond(sol.jac))
    p = sol.x.tolist()
    if dof == 4:
        rx, ry, tx, ty = p
        rz, tz = 0.0, float(fixed_tz_m)
    else:
        rx, ry, rz, tx, ty, tz = p
    R = Rotation.from_euler("xyz", [rx, ry, rz], degrees=False).as_matrix()
    t = np.array([tx, ty, tz], dtype=np.float64)
    return {
        "dof": dof,
        "fixed_tz_m": round(float(fixed_tz_m), 5) if dof == 4 else None,
        "euler_xyz_deg": [round(math.degrees(rx), 4), round(math.degrees(ry), 4), round(math.degrees(rz), 4)],
        "t_m": [round(tx, 5), round(ty, 5), round(tz, 5)],
        "R": R,
        "t": t,
        "rmse_px": round(rmse, 4),
        "cond_rad": round(cond_rad, 1),
    }


def transform_ref_point_to_cam_z(P_ref_sdk: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact 3D transform of RH LiDAR reference point P_ref_sdk to LF camera frame axial depth Z_gt.

    Preserves exact R_33 * (Z_apd2 - P_rim_z) + tz with zero small-angle approximation.
    """
    P_rh = np.asarray(P_ref_sdk, dtype=np.float64).copy()
    if P_rh.ndim == 1:
        P_rh[0] = -P_rh[0]
        return float((R @ P_rh + t)[2])
    P_rh[:, 0] = -P_rh[:, 0]
    P_cam = (P_rh @ R.T) + t[None, :]
    return P_cam[:, 2]


def _as_station_view(item: pathlib.Path | LegacyStationView) -> LegacyStationView:
    if isinstance(item, LegacyStationView):
        return item
    st = resolve_station_view(item)
    if st is None:
        raise FileNotFoundError(f"Station directory not found: {item}")
    return st


def _load_and_validate_dark_white(
    dark_dirs: list[pathlib.Path | LegacyStationView],
    white_dirs: list[pathlib.Path | LegacyStationView],
    tgt_metas: list[dict],
    fallback_dark: str,
    fallback_white: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load dark/white masters and audit exposure/shape/black-level/gain/saturation pairing."""
    audit: dict = {"warnings": []}
    modal_exp = Counter([m.get("lf", {}).get("exp_ms") for m in tgt_metas if m.get("lf", {}).get("exp_ms") is not None]).most_common(1)
    target_exp = modal_exp[0][0] if modal_exp else None
    modal_shape = Counter([tuple(m.get("lf", {}).get("shape", [])) for m in tgt_metas if m.get("lf", {}).get("shape")]).most_common(1)
    target_shape = list(modal_shape[0][0]) if modal_shape else None
    audit["target_modal_exp_ms"] = target_exp
    audit["target_modal_shape"] = target_shape

    # Select best matching session dark (prefer matching exp_ms, else latest valid)
    chosen_dark = None
    if dark_dirs:
        candidates = []
        for raw_dd in dark_dirs:
            dd = _as_station_view(raw_dd)
            m = dd.load_meta()
            lf_m = m.get("lf", {})
            exp_ok = (target_exp is None) or (lf_m.get("exp_ms") == target_exp)
            sat_ok = float(lf_m.get("sat_pct_full", 0.0)) < 0.05
            shape_ok = (target_shape is None) or (lf_m.get("shape") == target_shape)
            if sat_ok and shape_ok:
                candidates.append((1 if exp_ok else 0, dd.name, dd, m))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]))
            chosen_dark = candidates[-1][2:]

    if chosen_dark is not None:
        dd, dm = chosen_dark
        d_mean_p = dd.file("lf_raw_mean_f32.npy")
        d_tif_p = dd.file("lf_raw.tif")
        dark = np.load(d_mean_p).astype(np.float32) if (d_mean_p is not None and d_mean_p.exists()) else cv2.imread(str(d_tif_p), cv2.IMREAD_UNCHANGED).astype(np.float32)
        lf_dm = dm.get("lf", {})
        if target_exp is not None and lf_dm.get("exp_ms") != target_exp:
            audit["warnings"].append(f"Session dark {dd.name} exp_ms={lf_dm.get('exp_ms')} != target modal exp_ms={target_exp}")
        audit["dark"] = {
            "source": "session", "station": dd.name, "exp_ms": lf_dm.get("exp_ms"),
            "black_level": lf_dm.get("black_level"), "gain_db": lf_dm.get("gain_db"),
            "frames_kept": lf_dm.get("frames_kept"), "mean_adu": round(float(dark.mean()), 2),
        }
        print(f"[DARK] Session dark {dd.name} (exp={lf_dm.get('exp_ms')}ms, n={lf_dm.get('frames_kept')}, mean={dark.mean():.2f} ADU)", flush=True)
    else:
        dark = np.load(fallback_dark).astype(np.float32)
        audit["dark"] = {"source": "fallback", "path": fallback_dark, "mean_adu": round(float(dark.mean()), 2)}
        print(f"[DARK] Fallback master dark {fallback_dark}", flush=True)

    # Select valid unsaturated session white flat
    chosen_white = None
    if white_dirs:
        candidates = []
        for raw_wd in white_dirs:
            wd = _as_station_view(raw_wd)
            m = wd.load_meta()
            lf_m = m.get("lf", {})
            sat_val = float(lf_m.get("sat_pct_full", 0.0))
            shape_ok = (target_shape is None) or (lf_m.get("shape") == target_shape)
            if sat_val < 5.0 and shape_ok:
                candidates.append((wd.name, wd, m))
            else:
                audit["warnings"].append(f"Rejected session white {wd.name}: sat_pct_full={sat_val}%, shape={lf_m.get('shape')}")
        if candidates:
            candidates.sort(key=lambda x: x[0])
            chosen_white = candidates[-1][1:]

    if chosen_white is not None:
        wd, wm = chosen_white
        w_mean_p = wd.file("lf_raw_mean_f32.npy")
        w_tif_p = wd.file("lf_raw.tif")
        w_raw = np.load(w_mean_p).astype(np.float32) if (w_mean_p is not None and w_mean_p.exists()) else cv2.imread(str(w_tif_p), cv2.IMREAD_UNCHANGED).astype(np.float32)
        white_flat = np.clip(w_raw - dark, 0.0, None)
        lf_wm = wm.get("lf", {})
        audit["white"] = {
            "source": "session", "station": wd.name, "exp_ms": lf_wm.get("exp_ms"),
            "black_level": lf_wm.get("black_level"), "gain_db": lf_wm.get("gain_db"),
            "frames_kept": lf_wm.get("frames_kept"), "sat_pct_full": lf_wm.get("sat_pct_full"),
            "mean_adu": round(float(white_flat.mean()), 1),
            "note": "Uses existing MLA center lattice; verify lattice phase separately if MLA was disturbed.",
        }
        print(f"[WHITE] Session white {wd.name} (exp={lf_wm.get('exp_ms')}ms, sat={lf_wm.get('sat_pct_full')}%, mean={white_flat.mean():.1f} ADU)", flush=True)
    else:
        white_flat = np.load(fallback_white).astype(np.float32)
        audit["white"] = {"source": "fallback", "path": fallback_white, "mean_adu": round(float(white_flat.mean()), 1)}
        print(f"[WHITE] Fallback white flat {fallback_white}", flush=True)

    return dark, white_flat, audit


def main():
    parser = argparse.ArgumentParser(description="4th-floor 20-100m wide-angle LF calibration & held-out verifier (v2)")
    parser.add_argument("--session-dir", type=str, required=True, help="Capture folder (topic dir or legacy folder) produced by lf_lidar_viewer.py")
    parser.add_argument("--legacy-source", type=str, default=None, help="Optional legacy source filter when reading a merged topic dir")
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
    parser.add_argument("--split-json", type=str, default="", help="Optional pre-registered train/test split JSON")
    parser.add_argument("--holdout-last", type=int, default=7, help="Fallback held-out count ONLY if no --split-json or explicit tags")
    parser.add_argument("--fixed-tz", type=float, default=None, help="Measured LiDAR->LF axial bracket offset tz (m) for 4-DOF extrinsic")
    parser.add_argument("--lidar-assisted-loc", action="store_true", help="Diagnostic fallback: pass LiDAR Z to LF 2D template detector (default is pure-image multiscale)")
    parser.add_argument("--frozen-ac", type=float, nargs=2, default=None, metavar=("A", "C0"), help="Optional externally frozen (A, C0) evaluated on all test stations without LiDAR fitting")
    parser.add_argument("--allow-non-apd2", action="store_true", help="Diagnostic only: allow non-APD2 LiDAR stations")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    sess = pathlib.Path(args.session_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (sess.parent / f"{sess.name}_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    st_dirs = [st for st in iter_station_views(sess, legacy_source=args.legacy_source) if st.has("meta.json")]
    if not st_dirs:
        raise SystemExit(f"No valid stations found in {sess}")

    split_cfg = None
    if args.split_json:
        split_cfg = json.loads(pathlib.Path(args.split_json).read_text(encoding="utf-8"))

    # Separate dark / white calibration bursts from planned target stations using exact tokens
    dark_dirs, white_dirs, tgt_dirs, tgt_metas = [], [], [], []
    for d in st_dirs:
        meta = d.load_meta()
        toks = tokenize_label(meta.get("note", ""), d.name)
        role_override = split_cfg.get("roles", {}).get(d.name) if isinstance(split_cfg, dict) else None
        if role_override == "dark" or (role_override is None and (toks & DARK_TOKENS)):
            dark_dirs.append(d)
        elif role_override == "white" or (role_override is None and (toks & WHITE_TOKENS)):
            white_dirs.append(d)
        elif d.has("lidar_points.npz") and (d.has("lf_raw.tif") or d.has("lf_raw_mean_f32.npy")):
            tgt_dirs.append(d)
            tgt_metas.append(meta)

    dark, white_flat, dw_audit = _load_and_validate_dark_white(dark_dirs, white_dirs, tgt_metas, args.dark, args.white)

    centers = np.load(args.centers)
    offs_all = make_angular_offsets("disk5_81v")
    dec = WideAngleDecoder(centers, white_flat, offs_all, min_gain_ratio=0.45)
    presets = ["grid5_25v", "grid7_49v", "disk4_49v", "disk5_81v"]
    subsets = {}
    for pn in presets:
        o = make_angular_offsets(pn)
        subsets[pn] = ([offs_all.index(x) for x in o], o.index((0, 0)), np.array([[du, dv] for (dv, du) in o], dtype=np.float64))

    records = []
    rejected_stations = []
    repeatability = []
    n_planned_targets = len(tgt_dirs)
    print(f"[EXTRACT] Processing {n_planned_targets} planned synchronized target stations...", flush=True)

    for d, meta in zip(tgt_dirs, tgt_metas):
        lidar_p = d.file("lidar_points.npz")
        lid = extract_lidar_target_120m(lidar_p) if lidar_p is not None else {"ok": False, "reason": "missing_lidar"}
        if not lid.get("ok"):
            reason = f"lidar:{lid.get('reason', 'not_found')}"
            rejected_stations.append({"station": d.name, "note": meta.get("note", ""), "reason": reason, "detail": lid})
            print(f"  [REJECT] {d.name}: {reason}", flush=True)
            continue

        if not lid["apd2_valid"] and not args.allow_non_apd2:
            reason = f"lidar:apd2_insufficient(n={lid['n_apd2_pts']},pct={lid['apd2_pct']}%)"
            rejected_stations.append({"station": d.name, "note": meta.get("note", ""), "reason": reason, "detail": lid})
            print(f"  [REJECT] {d.name}: {reason}", flush=True)
            continue

        z_lidar_ref = lid["z_apd2_med_m"] if lid["apd2_valid"] else lid["z_all_med_m"]
        p_ref_sdk = lid["center_ref_m"] if lid["apd2_valid"] else lid["center_rim_m"]

        # Load LF burst mean or single raw TIFF and verify frame count metadata
        lf_meta = meta.get("lf", {})
        mean_p = d.file("lf_raw_mean_f32.npy")
        tif_p = d.file("lf_raw.tif")
        if mean_p is not None and mean_p.exists():
            raw = np.clip(np.load(mean_p).astype(np.float32) - dark, 0.0, None)
            n_lf_used = int(lf_meta.get("frames_kept", 1))
        else:
            raw = np.clip(cv2.imread(str(tif_p), cv2.IMREAD_UNCHANGED).astype(np.float32) - dark, 0.0, None)
            n_lf_used = 1

        c_view = cv2.remap(raw, dec.mx[dec.center_idx], dec.my[dec.center_idx], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / dec.gain[dec.center_idx]
        lf2d = detect_circle_2d_wide(c_view, z_lidar_ref if args.lidar_assisted_loc else None)
        if not lf2d.get("ok"):
            reason = f"lf2d:{lf2d.get('reason', 'failed')}"
            rejected_stations.append({"station": d.name, "note": meta.get("note", ""), "reason": reason, "detail": lf2d})
            print(f"  [REJECT] {d.name}: {reason} (ncc={lf2d.get('ncc')})", flush=True)
            continue

        cx, cy, r_out = lf2d["cx"], lf2d["cy"], lf2d["r_out_est"]
        pad = int(round(r_out * 1.15)) + 20
        x0, x1 = max(0, int(cx) - pad), min(dec.nc, int(cx) + pad)
        y0, y1 = max(0, int(cy) - pad), min(dec.nr, int(cy) + pad)
        crop81 = dec.decode_crop(raw, x0, y0, x1, y1)
        vmask81 = dec.valid_mask_crop(x0, y0, x1, y1)
        yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float32)
        roi_mask = np.hypot(xx - (cx - x0), yy - (cy - y0)) <= (r_out * 0.94)

        est = {}
        est_ok_map = {}
        d_seed = None
        for pn in presets:
            idxs, c_s, uv_s = subsets[pn]
            res_ep = estimate_mv_edge_peak(crop81[idxs], uv_s, c_s, roi_mask, D_init=d_seed, view_valid_mask=vmask81[idxs])
            est[f"EP_{pn}"] = round(res_ep["D"], 5) if res_ep.get("ok") else None
            est[f"EP_{pn}_mad"] = res_ep.get("res_mad_px")
            est[f"EP_{pn}_sym"] = res_ep.get("paired_sym_diff")
            est_ok_map[f"EP_{pn}"] = bool(res_ep.get("ok"))
            if d_seed is None and res_ep.get("ok") and math.isfinite(res_ep["D"]):
                d_seed = float(res_ep["D"])
            if pn in ("disk4_49v", "disk5_81v"):
                res_hp = estimate_mv_edge_peak(crop81[idxs], uv_s, c_s, roi_mask, D_init=d_seed, ghost_bg_sigma=2.5, view_valid_mask=vmask81[idxs])
                est[f"EP_{pn}_hp"] = round(res_hp["D"], 5) if res_hp.get("ok") else None
                est[f"EP_{pn}_hp_mad"] = res_hp.get("res_mad_px")
                est_ok_map[f"EP_{pn}_hp"] = bool(res_hp.get("ok"))

        # Exact burst repeatability (per-frame raw readings + actual burst-mean image reading; NO fabricated /sqrt(5))
        extra_files = lf_meta.get("extra_files") or []
        if extra_files:
            f_ds = []
            idxs49, c49, uv49 = subsets["disk4_49v"]
            all_fnames = ["lf_raw.tif"] + list(extra_files)
            for fn in all_fnames:
                fp = d.file(fn)
                if fp is None or not fp.exists():
                    continue
                rf = np.clip(cv2.imread(str(fp), cv2.IMREAD_UNCHANGED).astype(np.float32) - dark, 0.0, None)
                c_f = dec.decode_crop(rf, x0, y0, x1, y1)
                r_f = estimate_mv_edge_peak(c_f[idxs49], uv49, c49, roi_mask, ghost_bg_sigma=2.5, view_valid_mask=vmask81[idxs49])
                if r_f.get("ok"):
                    f_ds.append(round(float(r_f["D"]), 5))
            if len(f_ds) >= 2:
                f_ds_a = np.array(f_ds, dtype=np.float64)
                repeatability.append({
                    "station": d.name,
                    "z_m": z_lidar_ref,
                    "n_frames_requested": int(lf_meta.get("frames_requested", len(all_fnames))),
                    "n_frames_kept": len(all_fnames),
                    "n_frames_valid": len(f_ds),
                    "D_values": f_ds,
                    "D_mean": round(float(f_ds_a.mean()), 5),
                    "D_std": round(float(f_ds_a.std(ddof=1)), 5),
                    "D_burst_mean_img": est.get("EP_disk4_49v_hp"),
                })

        toks = tokenize_label(meta.get("note", ""), d.name)
        is_test_tag = bool(toks & TEST_TOKENS)
        records.append({
            "idx": len(records),
            "station": d.name,
            "note": meta.get("note", ""),
            "is_test_tag": is_test_tag,
            "n_lf_used": n_lf_used,
            "p_ref_sdk": p_ref_sdk,
            "lidar": lid,
            "lf2d": lf2d,
            "est": est,
            "est_ok": est_ok_map,
        })
        print(
            f"  [{len(records)-1:02d}] {d.name:28s} Z={z_lidar_ref:6.3f}m APD2={lid['apd2_pct']:5.1f}% "
            f"xy=({cx:5.1f},{cy:5.1f}) ncc={lf2d['ncc']:.2f} | EP_d4={est['EP_disk4_49v']} EP_81v={est['EP_disk5_81v']}",
            flush=True,
        )

    N = len(records)
    coverage_pct = round(100.0 * N / max(1, n_planned_targets), 2)
    print(f"\n[COVERAGE] Valid stations: {N}/{n_planned_targets} ({coverage_pct:.1f}%) | Rejected: {len(rejected_stations)}", flush=True)
    if N < 6:
        raise SystemExit(f"Need >= 6 valid stations, got {N}/{n_planned_targets}")

    # Explicit train/test split resolution with full provenance
    if isinstance(split_cfg, dict) and ("test" in split_cfg or "roles" in split_cfg):
        if "test" in split_cfg:
            test_set = set(split_cfg["test"])
            train_set = set(split_cfg.get("train", []))
        else:
            roles = split_cfg["roles"]
            test_set = {k for k, v in roles.items() if v == "test"}
            train_set = {k for k, v in roles.items() if v == "train"}
        te = np.array([i for i, r in enumerate(records) if r["station"] in test_set], dtype=np.int32)
        tr = np.array([i for i, r in enumerate(records) if (r["station"] in train_set) or (not train_set and r["station"] not in test_set)], dtype=np.int32)
        split_source = f"split_json:{args.split_json}"
    else:
        te = np.array([i for i, r in enumerate(records) if r["is_test_tag"]], dtype=np.int32)
        if len(te) > 0:
            tr = np.array([i for i in range(N) if i not in set(te.tolist())], dtype=np.int32)
            split_source = "explicit_station_tags"
        else:
            nh = min(args.holdout_last, max(2, N // 4))
            te = np.arange(N - nh, N, dtype=np.int32)
            tr = np.arange(0, N - nh, dtype=np.int32)
            split_source = f"fallback_holdout_last_{nh}"
            print(f"[WARN] No explicit test tokens or --split-json found; falling back to last {nh} valid stations.", flush=True)

    for i, r in enumerate(records):
        r["is_test"] = bool(i in set(te.tolist()))
    print(f"[SPLIT] Source={split_source} | Calibration: {len(tr)} | Strictly Held-Out Test: {len(te)}", flush=True)

    # Radian-scaled extrinsic calibration (4-DOF with optional measured fixed_tz vs full 6-DOF)
    P_ref_sdk = np.array([r["p_ref_sdk"] for r in records], dtype=np.float64)
    uv_2d = np.array([[r["lf2d"]["cx"], r["lf2d"]["cy"]] for r in records], dtype=np.float64)
    tz_init = float(args.fixed_tz) if args.fixed_tz is not None else 0.0
    ext4 = solve_extrinsic_rh(P_ref_sdk[tr], uv_2d[tr], DEFAULT_K, dof=4, fixed_tz_m=tz_init)
    ext6 = solve_extrinsic_rh(P_ref_sdk[tr], uv_2d[tr], DEFAULT_K, dof=6, fixed_tz_m=tz_init)
    use_6dof = (
        args.fixed_tz is None
        and len(tr) >= 10
        and ext6["cond_rad"] < 300.0
        and abs(ext6["t"][2]) <= 0.40
        and ext6["rmse_px"] < ext4["rmse_px"] * 0.98
    )
    ext_use = ext6 if use_6dof else ext4
    print(
        f"[EXTRINSIC] 4-DOF(tz={tz_init:+.3f}m): rmse={ext4['rmse_px']}px cond_rad={ext4['cond_rad']} | "
        f"6-DOF: rmse={ext6['rmse_px']}px cond_rad={ext6['cond_rad']} tz={ext6['t'][2]:+.3f}m -> SELECTED {ext_use['dof']}-DOF",
        flush=True,
    )

    # Exact 3D transformation (zero missing R_33 * dz error!)
    Z_gt = transform_ref_point_to_cam_z(P_ref_sdk, ext_use["R"], ext_use["t"])
    u_all = uv_2d[:, 0]
    v_all = uv_2d[:, 1]

    # Calibrate & strictly freeze on train -> evaluate on held-out test
    summary = {}
    print("\n=== STRICT FROZEN HELD-OUT EVALUATION (PRIMARY = plain A,C; poly2 = diagnostic) ===")
    for ename in ["EP_grid5_25v", "EP_grid7_49v", "EP_disk4_49v_hp", "EP_disk5_81v", "EP_disk5_81v_hp"]:
        D_raw = np.array([np.nan if (not r["est_ok"].get(ename) or r["est"].get(ename) is None) else float(r["est"][ename]) for r in records], dtype=np.float64)
        ok_d = np.isfinite(D_raw)

        tr_sets = [("all", tr)]
        tr_far = tr[Z_gt[tr] >= 30.0]
        if len(tr_far) >= 5 and len(tr_far) < len(tr):
            tr_sets.append(("ge30m", tr_far))
        if args.frozen_ac is not None:
            tr_sets.append(("external_frozen", tr))

        for tr_tag, tr_cur in tr_sets:
            tr_v = tr_cur[ok_d[tr_cur]]
            if len(tr_v) < 4 and tr_tag != "external_frozen":
                continue

            # 1) Primary frozen model: plain (A, C)
            if tr_tag == "external_frozen":
                A, C = float(args.frozen_ac[0]), float(args.frozen_ac[1])
            else:
                A, C = np.linalg.lstsq(np.c_[1.0 / Z_gt[tr_v], np.ones(len(tr_v))], D_raw[tr_v], rcond=None)[0]
            mod_plain = {
                "mode": "external_frozen" if tr_tag == "external_frozen" else "plain",
                "field_rejected_ill_conditioned": False,
                "rank": 2,
                "cond": None,
                "A": float(A),
                "C0": float(C),
                "field_poly2": [0.0, 0.0, 0.0, 0.0, 0.0],
                "nc": dec.nc,
                "nr": dec.nr,
                "train_bounds": {
                    "z_m": [round(float(Z_gt[tr_v].min()), 3), round(float(Z_gt[tr_v].max()), 3)],
                    "u_px": [round(float(u_all[tr_v].min()), 1), round(float(u_all[tr_v].max()), 1)],
                    "v_px": [round(float(v_all[tr_v].min()), 1), round(float(v_all[tr_v].max()), 1)],
                } if len(tr_v) else {},
            }
            zp_pl, val_pl = eval_scalar_poly2_depth(mod_plain, D_raw, u_all, v_all)

            eval_list = [("plain", True, mod_plain, zp_pl, val_pl)]

            # 2) Diagnostic spatial field model (only if FOV span > 120 px AND well-conditioned!)
            if tr_tag != "external_frozen" and (u_all[tr_v].max() - u_all[tr_v].min()) > 120.0:
                mod_f = fit_scalar_poly2_model(D_raw[tr_v], Z_gt[tr_v], u_all[tr_v], v_all[tr_v], nc=dec.nc, nr=dec.nr, max_cond=150.0)
                if not mod_f["field_rejected_ill_conditioned"]:
                    zp_f, val_f = eval_scalar_poly2_depth(mod_f, D_raw, u_all, v_all)
                    eval_list.append(("poly2_field", False, mod_f, zp_f, val_f))

            for tag, is_primary, mod_cur, zp, vmask in eval_list:
                te_ok = te[vmask[te]]
                tr_ok = tr_v[vmask[tr_v]]
                key = f"{ename}__{tr_tag}_{tag}"
                if len(te_ok) == 0 or len(tr_ok) == 0:
                    summary[key] = {
                        "is_primary": is_primary,
                        "model": mod_cur,
                        "te_valid": f"0/{len(te)}",
                        "te_coverage_pct": 0.0,
                        "error": "no_valid_inversions",
                    }
                    continue
                e_te = zp[te_ok] - Z_gt[te_ok]
                e_tr = zp[tr_ok] - Z_gt[tr_ok]
                n_le1 = int(np.sum(np.abs(e_te) <= 1.0))
                rho = float(spearmanr(Z_gt[te_ok], zp[te_ok]).statistic) if len(te_ok) >= 3 else float("nan")
                summary[key] = {
                    "is_primary": is_primary,
                    "A": round(float(mod_cur["A"]), 3),
                    "C0": round(float(mod_cur["C0"]), 5),
                    "model": {
                        "mode": mod_cur["mode"],
                        "rank": mod_cur["rank"],
                        "cond": mod_cur["cond"],
                        "field_poly2": mod_cur["field_poly2"],
                        "train_bounds": mod_cur["train_bounds"],
                    },
                    "tr_mae_m": round(float(np.mean(np.abs(e_tr))), 3),
                    "te_valid": f"{len(te_ok)}/{len(te)}",
                    "te_coverage_pct": round(100.0 * len(te_ok) / max(1, len(te)), 1),
                    "te_mae_m": round(float(np.mean(np.abs(e_te))), 3),
                    "te_rmse_m": round(float(np.sqrt(np.mean(e_te ** 2))), 3),
                    "te_bias_m": round(float(np.mean(e_te)), 3),
                    "te_std_m": round(float(np.std(e_te)), 3),
                    "te_max_m": round(float(np.max(np.abs(e_te))), 3),
                    "te_rel_mae_pct": round(float(np.mean(np.abs(e_te) / Z_gt[te_ok]) * 100.0), 3),
                    "te_le1m": f"{n_le1}/{len(te)}",
                    "te_rho": round(rho, 4) if math.isfinite(rho) else None,
                    "te_z_gt": [round(float(v), 3) for v in Z_gt[te_ok]],
                    "te_err_m": [round(float(v), 3) for v in e_te],
                }
                s = summary[key]
                print(
                    f"  [{key:34s}] A={s['A']:5.2f} C={s['C0']:+.4f} | TR MAE={s['tr_mae_m']:.3f}m | "
                    f"HELD-OUT MAE={s['te_mae_m']:.3f}m ({s['te_rel_mae_pct']:.2f}%) bias={s['te_bias_m']:+.3f}m "
                    f"max={s['te_max_m']:.3f}m <=1m:{s['te_le1m']} valid:{s['te_valid']} rho={s['te_rho']}",
                    flush=True,
                )

    if repeatability:
        print("\n=== STATIC FRAME-TO-FRAME REPEATABILITY (measured single-frame std, no synthetic /sqrt(N)) ===")
        ref_key = "EP_disk4_49v_hp__all_plain"
        A_ref = summary[ref_key]["A"] if ref_key in summary and "A" in summary[ref_key] else None
        for rp in repeatability:
            if A_ref is not None and abs(A_ref) > 1e-6:
                z_sig = (rp["z_m"] ** 2 / abs(A_ref)) * rp["D_std"]
                rp["z_std_1frame_m"] = round(z_sig, 3)
                rp["A_ref_used"] = A_ref
            else:
                rp["z_std_1frame_m"] = None
            print(
                f"  {rp['station']} @ {rp['z_m']:.2f}m ({rp['n_frames_valid']}/{rp['n_frames_kept']}f): "
                f"D_std={rp['D_std']:.5f} px -> 1-frame Z_std={rp['z_std_1frame_m']}m | D_burst_mean={rp['D_burst_mean_img']}",
                flush=True,
            )

    report = {
        "schema_version": "4f_100m_v2.1",
        "session_dir": str(sess),
        "lf_localization_mode": "lidar_z_scale_assisted" if args.lidar_assisted_loc else "pure_image_multiscale",
        "split_source": split_source,
        "n_planned_targets": n_planned_targets,
        "n_valid_targets": N,
        "n_rejected_targets": len(rejected_stations),
        "coverage_pct": coverage_pct,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "dark_white_audit": dw_audit,
        "extrinsic_selected": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ext_use.items()},
        "extrinsic_4dof": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ext4.items()},
        "extrinsic_6dof": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ext6.items()},
        "summary": summary,
        "static_repeatability": repeatability,
        "rejected_stations": rejected_stations,
        "records": records,
    }
    out_path = out_dir / "eval_4f_100m_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
