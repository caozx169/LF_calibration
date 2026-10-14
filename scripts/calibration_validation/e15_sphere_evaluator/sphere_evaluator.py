# -*- coding: utf-8 -*-
"""E15: sphere evaluation module (R14 protocol) + synthetic controlled-perturbation
validation. Offline only; no camera/robot, no real sphere capture yet (R14: real
capture waits for lab conditions).

Two evaluation regimes are reported SIDE BY SIDE (never merged):

  A. system-level, FIXED extrinsics: the reconstructed points are compared against
     the reference sphere exactly where the calibration chain places it. Sphere
     center error (center_err_sys; NOTE: renamed 2026-10-04 -- this is the sphere
     CENTER localization error ||c_fit - c_ref||, NOT a point-cloud Chamfer
     distance: two concentric spheres with different radii have zero center error
     but nonzero Chamfer), fitted radius vs nominal, per-point radial residual to
     the REFERENCE sphere (RMS / P95 / 10%-trimmed RMS / signed bias), coverage,
     and a true bidirectional point-cloud Chamfer distance (below).

  B. shape-level, RIGID-ONLY alignment: the point cloud is aligned to the reference
     sphere surface with translation only -- for an ideal sphere the rotation degree
     of freedom is unconstrained by the surface (R14: a single ideal sphere cannot
     constrain the full rotation extrinsics; sphere ICP cannot prove T correct).
     Scale is NOT fitted (no free-scale registration). Residuals after alignment
     measure shape fidelity; center error after alignment is near zero by
     construction and is reported only as an alignment sanity value.

Point-cloud Chamfer distance (reworked 2026-10-05 after review): the CORE function
`chamfer_core(P, Q)` computes the bidirectional nearest-neighbor EUCLIDEAN
distances in mm (NOT squared) of the two clouds exactly as given -- it never
resamples its inputs (the earlier version drew independent random per-bin
subsets of P and Q, which makes chamfer(P, P) nonzero: 1.344 mm at 8 pts/bin,
0.330 mm at 32, only 0.000 mm with all points kept). The common-visible-region
selection is an EXPLICIT preprocessing step `common_cap_region`: both clouds are
binned on the fixed 12(theta) x 24(phi) cap grid around the camera->center axis
and only points in bins occupied by BOTH clouds are kept; the coverage loss of
this selection is reported alongside. At the current ~10^4-point scale the
Chamfer is computed on the FULL common-region clouds; a nested per-bin
subsample convergence table (2/4/8/16/32/all) is reported as a sampling
diagnostic for the baseline pair, and the legacy 8-pts/bin numbers are kept as
a diagnostic only. Q is a deterministic dense Fibonacci-direction sampling
(200000 directions, front cap) of the reference sphere. Chamfer is reported in
BOTH regimes: fixed extrinsics (P vs Q) and after the translation-only
alignment (P+t vs Q). For an ideal complete sphere, radial residuals cannot
identify rotation; for a finite visible cap the two regimes are not
automatically equivalent either -- Chamfer is sensitive to lateral
displacements that pure radial residuals absorb. Note: a mean Chamfer is NOT a
variance-like quantity -- it cannot in general be combined with, or
"de-floored" by, a baseline value in quadrature; report values and plain
differences against the baseline row instead.

Fixed rules (reported, not tuned per experiment): outlier handling = 10% trimmed RMS
alongside full RMS; coverage = occupied fraction of a fixed 12(theta) x 24(phi) bin
grid over the camera-facing cap (theta <= 90 deg from the camera->center axis);
sampling density reported as points per bin.

Synthetic validation generates an ideal sphere observed through the real fold-0
center-view K (pinhole; D unused in synthesis) with ray-sphere intersection at a
fixed pixel stride, then applies one controlled perturbation at a time:
  T translation error / T rotation error (moves the reference sphere),
  focal scale error (an ARTIFICIAL perturbation model: triangulated z is scaled by
  (1+eps), lateral cancels to first order -- the numbers are this model's response,
  NOT a measured calibration uncertainty), principal-point shift, and a field-like
  distortion built from the ACTUAL frozen E13 field view-mean block map (production
  bilinear upsample) mapped through the frozen model curve D=a/z+c (a<0, c>0).
Expected responses that validate the evaluator: translation -> center error
one-to-one and Chamfer_sys likewise, shape regime invariant; rotation about the
camera origin -> |c|*sin(dtheta) sphere-center displacement; focal z-scaling ->
center error along z ~ eps*z with radius ~unchanged and small shape distortion;
field -> shape residual and Chamfer grow with small center-error change.

Usage: python sphere_evaluator.py --synthetic [--out tmp/calibration/20261004_sphere_evaluator]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DEFAULT = 'runs/calibration/20261004_sphere_evaluator'
MODELS = 'runs/calibration/20260930_all_sl/20251222/extrinsic_verified/models.json'
PKG_PNP = 'runs/calibration/20261004_pointboard_independent/package_pnp.json'
FIELDS_NPZ = 'runs/calibration/20261004_pointboard_independent/e13_fields.npz'
IMG_H, IMG_W = 768, 1024
TRIM = 0.10
COV_BINS = (12, 24)


# ------------------------------------------------------------------- core metrics

def fit_sphere(points: np.ndarray):
    """Algebraic least-squares sphere fit. Returns center, radius, radial residuals."""
    p = np.asarray(points, float)
    A = np.c_[2.0 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = float(np.sqrt(max(x[3] + c @ c, 0.0)))
    resid = np.linalg.norm(p - c[None, :], axis=1) - r
    return c, r, resid


def align_translation_to_sphere(points: np.ndarray, c_ref: np.ndarray, r_ref: float):
    """Rigid alignment to the reference sphere surface, translation only (rotation is
    unconstrained for an ideal sphere, scale fixed at 1). Returns the translation."""
    p = np.asarray(points, float)
    t0 = c_ref - p.mean(0)

    def cost(t):
        return np.linalg.norm(p + t[None, :] - c_ref[None, :], axis=1) - r_ref

    res = scipy.optimize.least_squares(cost, t0, method="lm")
    return res.x


def _cap_coords(points: np.ndarray, c_ref: np.ndarray):
    """Per-point (theta, phi) on the cap around the camera->center axis (camera at
    origin) plus the front-cap mask (surface normal toward the camera)."""
    d = points - c_ref[None, :]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    axis = c_ref / np.linalg.norm(c_ref)
    # camera-facing cap: surface normals point TOWARD the camera, i.e. -axis
    theta = np.arccos(np.clip(-(d @ axis), -1.0, 1.0))       # 0..pi, 0 = facing camera
    u = d - (d @ axis)[:, None] * axis[None, :]
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.cross(axis, [0.0, 1.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    phi = np.arctan2(u @ e2, u @ e1)                          # -pi..pi
    cap = theta <= np.pi / 2 + 1e-9
    return theta, phi, cap


def coverage_fraction(points: np.ndarray, c_ref: np.ndarray, bins=COV_BINS):
    """Occupied fraction of a fixed theta(12) x phi(24) grid over the camera-facing
    cap (theta <= 90 deg from camera->center axis, camera at origin)."""
    theta, phi, cap = _cap_coords(points, c_ref)
    nt, np_ = bins
    ti = np.clip((theta[cap] / (np.pi / 2) * nt).astype(int), 0, nt - 1)
    pi_ = np.clip(((phi[cap] + np.pi) / (2 * np.pi) * np_).astype(int), 0, np_ - 1)
    occ = np.zeros((nt, np_), bool)
    occ[ti, pi_] = True
    return float(occ.mean()), int(cap.sum()), int(nt * np_)


def reference_cap_cloud(c_ref: np.ndarray, r_ref: float, n_dirs=200000, seed=7):
    """Deterministic dense Fibonacci-direction sampling of the reference sphere's
    camera-facing cap (theta <= 90 deg). Fixed seed -> reproducible Q. Dense on
    purpose: Q is the analytic reference, so its sampling should not set the
    nearest-neighbor floor (the p_to_q direction then reflects P's own noise,
    while the q_to_p direction still reflects P's finite density)."""
    rng = np.random.default_rng(seed)
    i = np.arange(n_dirs) + 0.5
    phi_f = np.pi * (1.0 + 5.0 ** 0.5) * i
    zf = 1.0 - 2.0 * i / n_dirs
    rad = np.sqrt(np.clip(1.0 - zf ** 2, 0.0, None))
    dirs = np.c_[rad * np.cos(phi_f), rad * np.sin(phi_f), zf]
    q = np.asarray(c_ref, float)[None, :] + r_ref * dirs
    theta, _phi, cap = _cap_coords(q, c_ref)
    q = q[cap]
    rng.shuffle(q)
    return q


def chamfer_core(P: np.ndarray, Q: np.ndarray):
    """Bidirectional point-cloud Chamfer distance (mm, plain EUCLIDEAN nearest-
    neighbor distance, NOT squared) of the two clouds EXACTLY as given. No
    resampling inside: chamfer_core(P, P) is exactly 0. Anchor property checked
    in main()."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if len(P) == 0 or len(Q) == 0:
        return dict(n_p=int(len(P)), n_q=int(len(Q)))
    d_pq = cKDTree(Q).query(P)[0]
    d_qp = cKDTree(P).query(Q)[0]
    return dict(
        n_p=int(len(P)), n_q=int(len(Q)),
        p_to_q_mean_mm=float(d_pq.mean()),
        q_to_p_mean_mm=float(d_qp.mean()),
        symmetric_mean_mm=float(0.5 * (d_pq.mean() + d_qp.mean())),
        symmetric_rms_mm=float(np.sqrt(0.5 * (np.mean(d_pq ** 2) + np.mean(d_qp ** 2)))),
    )


def common_cap_region(P: np.ndarray, Q: np.ndarray, c_ref: np.ndarray, bins=COV_BINS):
    """Explicit shared preprocessing (fixed, reused by every candidate): bin both
    clouds on the fixed 12x24 cap grid around c_ref and keep ALL points in bins
    occupied by BOTH clouds (no subsampling). Returns the kept clouds, their bin
    ids over the common bins, and coverage-loss statistics."""
    def capped(pts):
        theta, phi, cap = _cap_coords(np.asarray(pts, float), c_ref)
        nt, np_ = bins
        ti = np.clip((theta[cap] / (np.pi / 2) * nt).astype(int), 0, nt - 1)
        pi_ = np.clip(((phi[cap] + np.pi) / (2 * np.pi) * np_).astype(int), 0, np_ - 1)
        return np.asarray(pts, float)[cap], ti * np_ + pi_, int(cap.sum())

    P_c, bid_p, n_cap_p = capped(P)
    Q_c, bid_q, n_cap_q = capped(Q)
    common = np.intersect1d(np.unique(bid_p), np.unique(bid_q))
    keep_p = np.isin(bid_p, common)
    keep_q = np.isin(bid_q, common)
    stats = dict(
        n_common_bins=int(len(common)),
        n_bins_p=int(len(np.unique(bid_p))), n_bins_q=int(len(np.unique(bid_q))),
        n_cap_p=n_cap_p, n_cap_q=n_cap_q,
        frac_p_kept=float(keep_p.mean()) if len(keep_p) else 0.0,
        frac_q_kept=float(keep_q.mean()) if len(keep_q) else 0.0,
    )
    return P_c[keep_p], bid_p[keep_p], Q_c[keep_q], bid_q[keep_q], common, stats


def subsample_common_bins(P_c, bid_p, Q_c, bid_q, common, per_bin, seed=3):
    """DIAGNOSTIC ONLY (density convergence / legacy continuity): nested per-bin
    subsampling -- one fixed shuffle order per bin and per cloud, so a larger
    per_bin is a strict superset of a smaller one. Never used for reported
    Chamfer values."""
    rng = np.random.default_rng(seed)

    def sub(pts, bid):
        keep = []
        for b in common:
            idx = np.where(bid == b)[0]
            if len(idx) > per_bin:
                idx = idx[rng.permutation(len(idx))[:per_bin]]
            keep.append(idx)
        return pts[np.concatenate(keep)] if keep else np.empty((0, 3))

    return sub(P_c, bid_p), sub(Q_c, bid_q)


def chamfer_bidirectional(P: np.ndarray, Q: np.ndarray, c_ref: np.ndarray,
                          bins=COV_BINS, per_bin=8, seed=3):
    """LEGACY sparse-sampling variant (independent random per-bin subsets of P
    and Q, at most per_bin points per bin). Kept for continuity diagnostics
    only: chamfer_bidirectional(P, P, c_ref) != 0 by construction, so reported
    Chamfer values come from common_cap_region + chamfer_core instead."""
    P_c, bid_p, Q_c, bid_q, common, stats = common_cap_region(P, Q, c_ref, bins)
    rng = np.random.default_rng(seed)

    def sub(pts, bid):
        keep = []
        for b in common:
            idx = np.where(bid == b)[0]
            if len(idx) > per_bin:
                idx = rng.choice(idx, per_bin, replace=False)
            keep.append(idx)
        return pts[np.concatenate(keep)] if keep else np.empty((0, 3))

    out = chamfer_core(sub(P_c, bid_p), sub(Q_c, bid_q))
    out["n_common_bins"] = stats["n_common_bins"]
    return out


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def _trimmed_rms(x, trim=TRIM):
    if len(x) < 10:
        return float("nan")
    a = np.sort(np.abs(x))
    return _rms(a[: int(len(a) * (1.0 - trim))])


def _chamfer_pipeline(points, q_ref, c_ref, bins):
    """Reported Chamfer path: explicit common-cap-region selection (coverage loss
    reported) + chamfer_core on the FULL kept clouds (no subsampling)."""
    P_c, _bp, Q_c, _bq, _common, stats = common_cap_region(points, q_ref, c_ref, bins)
    out = chamfer_core(P_c, Q_c)
    out.update({f"region_{k}": v for k, v in stats.items()})
    return out


def evaluate_sphere(points: np.ndarray, c_ref, r_ref: float, trim=TRIM, bins=COV_BINS):
    """R14 two-regime evaluation. points: (N,3) reconstructed, same frame as the
    reference sphere (center c_ref, radius r_ref). Reports sphere-center error
    (NOT a Chamfer distance) alongside a true bidirectional point-cloud Chamfer
    in both regimes."""
    points = np.asarray(points, float)
    c_ref = np.asarray(c_ref, float)
    c_fit, r_fit, resid_fit = fit_sphere(points)
    resid_ref = np.linalg.norm(points - c_ref[None, :], axis=1) - r_ref
    t = align_translation_to_sphere(points, c_ref, r_ref)
    pa = points + t[None, :]
    resid_shape = np.linalg.norm(pa - c_ref[None, :], axis=1) - r_ref
    cov, n_cap, n_bins = coverage_fraction(points, c_ref, bins)
    q_ref = reference_cap_cloud(c_ref, r_ref)
    return dict(
        n_points=int(len(points)),
        system=dict(
            sphere_center_error_mm=float(np.linalg.norm(c_fit - c_ref)),
            center_fit_mm=[float(v) for v in c_fit],
            radius_fit_mm=float(r_fit),
            radius_error_mm=float(r_fit - r_ref),
            resid_to_reference_rms_mm=_rms(resid_ref),
            resid_to_reference_p95_mm=float(np.percentile(np.abs(resid_ref), 95)),
            resid_to_reference_trimmed_rms_mm=_trimmed_rms(resid_ref, trim),
            resid_to_reference_bias_mm=float(np.mean(resid_ref)),
            chamfer=_chamfer_pipeline(points, q_ref, c_ref, bins),
        ),
        shape_rigid_only=dict(
            translation_applied_mm=[float(v) for v in t],
            sphere_center_error_after_align_mm=float(np.linalg.norm(c_fit + t - c_ref)),
            resid_shape_rms_mm=_rms(resid_shape),
            resid_shape_p95_mm=float(np.percentile(np.abs(resid_shape), 95)),
            resid_shape_trimmed_rms_mm=_trimmed_rms(resid_shape, trim),
            resid_shape_bias_mm=float(np.mean(resid_shape)),
            chamfer=_chamfer_pipeline(pa, q_ref, c_ref, bins),
        ),
        coverage=dict(fraction=cov, n_cap_points=n_cap, n_bins=int(np.prod(bins)),
                      points_per_bin=float(n_cap / np.prod(bins))),
    )


# ------------------------------------------------------------------- synthesis

def load_center_K():
    models = json.loads(Path(MODELS).read_text(encoding="utf-8"))
    e = [x for x in models if x["kd_mode"] == "train_radial2"
         and x["scheme"] == "interleaved5" and x["fold"] == 0][0]
    return np.asarray(e["K"], float)


def sphere_points(K, center, radius, stride=4, noise_z_mm=0.0, seed=0):
    """Ideal sphere observed from the origin through pinhole K: pixel grid at the
    given stride, ray-sphere intersection (near root), optional iid z noise.
    Returns points (N,3), pixels (N,2), z_true (N,)."""
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us = np.arange(stride / 2, IMG_W, stride)
    vs = np.arange(stride / 2, IMG_H, stride)
    uu, vv = np.meshgrid(us, vs)
    rays = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    rays = rays.reshape(-1, 3)
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    oc = -np.asarray(center, float)[None, :]
    b = rays @ np.asarray(center, float)
    disc = b ** 2 - (np.sum(oc ** 2, axis=1) - radius ** 2)
    hit = disc >= 0
    t = b[hit] - np.sqrt(disc[hit])
    z = t  # rays are unit; depth along ray ~ z since ray_z<=1; use z-coordinate:
    pts = rays[hit] * t[:, None]
    zcoord = pts[:, 2]
    if noise_z_mm > 0:
        scale = 1.0 + rng.normal(0.0, noise_z_mm, len(pts)) / zcoord
        pts = pts * scale[:, None]
    pix = np.stack([uu.reshape(-1)[hit], vv.reshape(-1)[hit]], axis=1)
    return pts, pix, zcoord


def field_offset_map(package_path=PKG_PNP, fields_npz=FIELDS_NPZ):
    """Bilinear-upsampled (H,W) view-mean D offset map from the frozen E13 package
    (production upsample semantics, cv2.resize INTER_LINEAR on the transposed 4x3)."""
    import cv2
    pkg = json.loads(Path(package_path).read_text(encoding="utf-8"))
    off_mean = np.asarray(pkg["field_off_mean_views"], float)  # (4,3) [bx,by]
    return cv2.resize(off_mean.T, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)


def apply_field_distortion(points, pixels, off_hw, a, c, alpha=1.0):
    """z_rec = a / (D_true + alpha*off(x,y) - c) with D_true = a/z + c (a<0, c>0)."""
    z = points[:, 2]
    xi = np.clip(np.round(pixels[:, 0]).astype(int), 0, IMG_W - 1)
    yi = np.clip(np.round(pixels[:, 1]).astype(int), 0, IMG_H - 1)
    off = off_hw[yi, xi] * alpha
    D_true = a / z + c
    z_rec = a / (D_true + off - c)
    scale = z_rec / z
    return points * scale[:, None]


def rodrigues(axis, theta):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * Kx @ Kx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--noise-z-mm", type=float, default=1.0)
    args = ap.parse_args()
    if not args.synthetic:
        ap.error("only --synthetic validation is implemented (no real sphere data yet)")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    K = load_center_K()
    pkg = json.loads(Path(PKG_PNP).read_text(encoding="utf-8"))
    a_curve = pkg["model"]["a_raw"]
    c_curve = pkg["model"]["c_raw"]
    off_hw = field_offset_map()
    print(f"center K fx={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}; "
          f"frozen model curve a={a_curve:.2f} c={c_curve:.4f}", flush=True)

    c0 = np.array([0.0, 0.0, 1500.0])
    R0 = 60.0
    base_pts, base_pix, _z = sphere_points(K, c0, R0, stride=args.stride,
                                           noise_z_mm=args.noise_z_mm)
    print(f"synthetic sphere: {len(base_pts)} points on the visible cap", flush=True)

    rows = []
    full = []

    def run(tag, points, c_ref, r_ref):
        m = evaluate_sphere(points, c_ref, r_ref)
        rows.append(dict(perturbation=tag, **{
            "center_err_sys_mm": m["system"]["sphere_center_error_mm"],
            "chamfer_sys_mm": m["system"]["chamfer"]["symmetric_mean_mm"],
            "chamfer_sys_rms_mm": m["system"]["chamfer"]["symmetric_rms_mm"],
            "chamfer_shape_mm": m["shape_rigid_only"]["chamfer"]["symmetric_mean_mm"],
            "radius_err_mm": m["system"]["radius_error_mm"],
            "resid_sys_rms_mm": m["system"]["resid_to_reference_rms_mm"],
            "resid_sys_trim_mm": m["system"]["resid_to_reference_trimmed_rms_mm"],
            "resid_shape_rms_mm": m["shape_rigid_only"]["resid_shape_rms_mm"],
            "resid_shape_trim_mm": m["shape_rigid_only"]["resid_shape_trimmed_rms_mm"],
            "coverage": m["coverage"]["fraction"],
            "n_common_cap_bins": m["system"]["chamfer"]["region_n_common_bins"],
            "chamfer_keep_p": m["system"]["chamfer"]["region_frac_p_kept"],
            "n_points": m["n_points"],
        }))
        full.append(dict(perturbation=tag, metrics=m))
        r = rows[-1]
        print(f"{tag:28s} center_err {r['center_err_sys_mm']:8.3f}  "
              f"chamfer_sys {r['chamfer_sys_mm']:7.3f}  chamfer_shape {r['chamfer_shape_mm']:7.3f}  "
              f"r_err {r['radius_err_mm']:+7.3f}  resid_sys {r['resid_sys_rms_mm']:7.3f}  "
              f"resid_shape {r['resid_shape_rms_mm']:7.3f}  cov {r['coverage']:.3f}", flush=True)

    run("baseline(noise only)", base_pts, c0, R0)

    # ---- Chamfer sampling anchors / diagnostics (fixed rules, not tuned) ----
    ident = chamfer_core(base_pts, base_pts)
    print(f"anchor chamfer(P,P) symmetric mean = {ident['symmetric_mean_mm']:.3e} mm", flush=True)
    q_ref0 = reference_cap_cloud(c0, R0)
    P_c, bid_p, Q_c, bid_q, common, region_stats = common_cap_region(base_pts, q_ref0, c0)
    conv = []
    for pb in (2, 4, 8, 16, 32):
        Ps, Qs = subsample_common_bins(P_c, bid_p, Q_c, bid_q, common, pb)
        conv.append(dict(per_bin=pb, n_p=len(Ps), n_q=len(Qs),
                         symmetric_mean_mm=chamfer_core(Ps, Qs)["symmetric_mean_mm"]))
    full_pair = chamfer_core(P_c, Q_c)
    conv.append(dict(per_bin="all", n_p=len(P_c), n_q=len(Q_c),
                     symmetric_mean_mm=full_pair["symmetric_mean_mm"]))
    legacy8 = chamfer_bidirectional(base_pts, q_ref0, c0)
    print("baseline density convergence (nested per-bin caps): "
          + "  ".join(f"{c['per_bin']}:{c['symmetric_mean_mm']:.3f}" for c in conv)
          + f"  | legacy-sparse8(independent subsets): {legacy8['symmetric_mean_mm']:.3f}",
          flush=True)

    # T translation error: reference believed at c0 + dt (reconstruction unchanged)
    for dt in (0.5, 1.0, 2.0, 5.0):
        run(f"T trans x +{dt}mm", base_pts, c0 + np.array([dt, 0, 0]), R0)

    # T rotation error about camera y-axis through the origin
    for deg in (0.05, 0.1, 0.2, 0.5):
        dR = rodrigues([0, 1, 0], np.radians(deg))
        run(f"T rot y +{deg}deg", base_pts, dR @ c0, R0)

    # focal scale error: z scales by (1+eps), lateral ~cancels to first order
    for eps in (0.001, 0.0025, 0.005, 0.01):
        pts = base_pts.copy()
        pts[:, 2] *= (1.0 + eps)
        run(f"focal eps={eps * 1e3:.2f}e-3", pts, c0, R0)

    # principal point shift: lateral shear dx = dcx * z / fx
    for dpx in (0.5, 1.0, 2.0):
        pts = base_pts.copy()
        pts[:, 0] += dpx * pts[:, 2] / K[0, 0]
        pts[:, 1] += dpx * pts[:, 2] / K[1, 1]
        run(f"pp shift +{dpx}px", pts, c0, R0)

    # field-like distortion from the actual frozen E13 field, scaled
    for alpha in (0.25, 0.5, 1.0, 2.0):
        pts = apply_field_distortion(base_pts, base_pix, off_hw, a_curve, c_curve, alpha)
        run(f"field alpha={alpha}", pts, c0, R0)

    # combined example: field alpha=1 + focal 2.5e-3 + T rot 0.1deg
    pts = apply_field_distortion(base_pts, base_pix, off_hw, a_curve, c_curve, 1.0)
    pts = pts.copy()
    pts[:, 2] *= 1.0025
    run("combined field+foc+Trot", pts, rodrigues([0, 1, 0], np.radians(0.1)) @ c0, R0)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "synthetic_sweep.csv", index=False)

    # figure: center error / Chamfer / shape residual per perturbation family
    families = ["baseline", "T trans", "T rot", "focal", "pp shift", "field", "combined"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col, ttl in ((axes[0], "center_err_sys_mm",
                          "system-level sphere-center error (fixed extrinsics)"),
                         (axes[1], "chamfer_sys_mm",
                          "point-cloud Chamfer, symmetric mean (fixed extrinsics)"),
                         (axes[2], "resid_shape_rms_mm",
                          "shape-level residual (rigid-only align)")):
        for fam in families:
            sel = df[df.perturbation.str.startswith(fam)]
            if len(sel) == 0:
                continue
            ax.plot(range(len(sel)), sel[col], "o-", label=fam)
        ax.set_ylabel("mm")
        ax.set_title(ttl)
        ax.legend(fontsize=7)
        ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(outdir / "e15_synthetic_sweep.png", dpi=120)
    plt.close(fig)

    summary = dict(
        method=("E15 sphere evaluator synthetic validation (R14). Two regimes reported side "
                "by side: system-level with fixed extrinsics (sphere-center error "
                "||c_fit - c_ref|| -- NOT a Chamfer distance --, radius error, residual to the "
                "reference sphere, and a true bidirectional point-cloud Chamfer distance) and "
                "shape-level after translation-only rigid alignment to the reference sphere "
                "surface (rotation unconstrained for an ideal sphere; no scale fit; Chamfer "
                "recomputed on the aligned cloud). Chamfer definition: symmetric bidirectional "
                "mean of nearest-neighbor EUCLIDEAN distances in mm (not squared); the core "
                "function never resamples its inputs (chamfer(P,P)=0 anchor checked), and the "
                "common visible region is an explicit preprocessing step -- both clouds binned "
                "on the fixed 12(theta)x24(phi) cap grid around the camera->center axis, only "
                "jointly occupied bins kept, FULL points used (coverage loss reported per row); "
                "reference cloud Q = deterministic dense Fibonacci sampling (200000 directions, "
                "front cap) of the reference sphere. Legacy 8-pts/bin sparse numbers are kept "
                "as diagnostics only, and mean Chamfer is not quadrature-combinable with a "
                "baseline. "
                "Fixed rules: 10% trimmed RMS alongside full RMS; coverage on the same 12x24 "
                "grid. Synthesis through the fold-0 center-view pinhole K; field perturbation "
                "uses the frozen E13 field view-mean block map (production bilinear upsample) "
                "through the frozen model curve."),
        boundaries=("Synthetic pinhole only (no D, no MLA, no noise model beyond iid z noise). "
                    "Sensitivity numbers quantify THIS evaluator's response to controlled "
                    "perturbations: the T-rotation response is a sphere-center displacement "
                    "response (|c|*sin(dtheta)), and the focal experiment applies an ARTIFICIAL "
                    "z-scaling perturbation model -- they are not measured calibration "
                    "uncertainties and not point-cloud-CD sensitivities of any real capture. "
                    "For an ideal complete sphere, radial residuals cannot identify rotation; "
                    "for the finite visible cap the fixed-extrinsics and rigid-aligned regimes "
                    "are not automatically equivalent (Chamfer stays sensitive to lateral "
                    "displacement that radial residuals absorb). A single ideal sphere cannot "
                    "constrain full rotation extrinsics."),
        sphere=dict(center_mm=[float(v) for v in c0], radius_mm=R0,
                    stride_px=args.stride, noise_z_mm=args.noise_z_mm),
        center_K=K.tolist(),
        curve=dict(a=a_curve, c=c_curve),
        field_off_map_range_mm_dspace=[float(off_hw.min()), float(off_hw.max())],
        chamfer_sampling_diagnostics=dict(
            anchor_identical_clouds_symmetric_mean_mm=ident["symmetric_mean_mm"],
            baseline_region_stats=region_stats,
            baseline_nested_subsample_convergence=conv,
            baseline_legacy_sparse8_independent_subsets_mm=legacy8["symmetric_mean_mm"],
            note=("Nested caps share one fixed shuffle order per bin/cloud, so larger caps are "
                  "strict supersets. The legacy per-bin-8 variant draws INDEPENDENT subsets of "
                  "P and Q and is kept for continuity only; it makes chamfer(P,P) != 0 and its "
                  "floor must not be subtracted from, or quadrature-combined with, mean Chamfer "
                  "values."),
        ),
        sweep=rows,
        sweep_full_metrics=full,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("wrote", outdir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
