# -*- coding: utf-8 -*-
"""E16: whole-board distance-trend attribution for the 20251222 family.

Three bounded experiments around the observed -10.4 mm/m PnP-minus-SL
distance trend (E14). Goal: rule out candidates / state what stays
unidentifiable -- NOT to find a parameter that zeroes the slope and declare it
the cause.

  E16-1  Pose/FOV-controlled trend: does the trend survive controlling board
         tilt and board-center FOV position? (existing per-frame records only)
  E16-2  Paired fixed-T vs refit-T sensitivity: perturb focal length, nominal
         board pitch, SL native z-scale (and a t_z control); watch whole-board
         Z offset, lateral XY residual, reprojection RMS, and T compensation.
  E16-3  SL-native grid metric stability: adjacent-corner lengths and row/col
         endpoint spans in SL's OWN coordinates (no LF extrinsics involved)
         against distance and SL-image FOV radius.

Anchors: rebuilt baseline chain must reproduce the protocol frame-equal Z MAE
6.983 mm and the E14 trend slope -10.38 mm/m (43 common frames, 00028 annex
reported separately everywhere).

Usage: python distance_trend_attribution.py [--out tmp/calibration/20261005_distance_trend_attribution]
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs  # noqa: E402
from scripts.calibration_validation.common.validate_pnp_sl_reference import evaluate, fit_extrinsic, orientations  # noqa: E402

MODELS = 'runs/calibration/20260930_all_sl/20251222/extrinsic_verified/models.json'
PER_FRAME = 'runs/calibration/20260930_all_sl/20251222/extrinsic_verified/per_frame.json'
OBS = 'runs/calibration/20260930_all_sl/camera_observations.json'
SL_DIR = 'runs/calibration/20260930_all_sl/20251222/sl_native'
DATASET = "20251222"
ANNEX = "checkerboard/00028"  # model-only annex frame, reported separately
EXPECTED_MAE = 6.983
EXPECTED_SLOPE = -10.38
NOMINAL_PITCH = 25.0  # mm, independent nominal (hasIndependentNominalSquare=True)
IMG_CENTER = np.array([512.5, 384.5])  # MATLAB 1-based center of 1024x768


def linfit(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    a = np.c_[x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    ss = 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    r = np.corrcoef(x, y)[0, 1]
    return float(coef[0]), float(coef[1]), float(ss), float(r)


def ols_multi(y, X, names):
    """y ~ [1, X]; returns coef table + partial correlation of each column."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    A = np.c_[np.ones(n), X]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    dof = max(n - k - 1, 1)
    sigma2 = float(resid @ resid / dof)
    XtX_inv = np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 0.0))
    out = {"n": int(n), "r2": float(1 - (resid @ resid) / np.sum((y - y.mean()) ** 2)),
           "terms": {}}
    for j, name in enumerate(names):
        xj = X[:, j]
        # partial correlation of xj with y given the other columns
        others = np.delete(X, j, axis=1)
        Ao = np.c_[np.ones(n), others]
        ry = y - Ao @ np.linalg.lstsq(Ao, y, rcond=None)[0]
        rx = xj - Ao @ np.linalg.lstsq(Ao, xj, rcond=None)[0]
        pc = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 else float("nan")
        out["terms"][name] = dict(coef=float(coef[j + 1]), se=float(se[j + 1]),
                                  t=float(coef[j + 1] / se[j + 1]) if se[j + 1] > 0 else float("nan"),
                                  partial_corr=pc)
    return out


# ------------------------------------------------------------------- E16-1

def part1_pose_controlled(outdir):
    rows = [r for r in json.loads(Path(PER_FRAME).read_text(encoding="utf-8"))
            if r["kd_mode"] == "train_radial2" and r["scheme"] == "interleaved5"
            and r["mode"] == "pixel"]
    main_rows = [r for r in rows if r["key"] != ANNEX]
    annex_rows = [r for r in rows if r["key"] == ANNEX]

    def unpack(rr):
        mu = np.array([r["mean_z_difference_mm"] for r in rr])
        zbar = np.array([r["mean_sl_z_mm"] for r in rr])
        tilt = np.array([r["board_tilt_from_optical_axis_deg"] for r in rr])
        cx = np.array([r["center_image_xy_matlab"][0] for r in rr]) - IMG_CENTER[0]
        cy = np.array([r["center_image_xy_matlab"][1] for r in rr]) - IMG_CENTER[1]
        rfov = np.hypot(cx, cy)
        return mu, zbar, tilt, cx, cy, rfov

    mu, zbar, tilt, cx, cy, rfov = unpack(main_rows)
    slope0_raw, intercept0, r2_0, r_0 = linfit(zbar, mu)
    slope0 = slope0_raw * 1000.0  # zbar in mm -> slope per meter

    names = ["zbar", "tilt", "cx", "cy", "rfov"]
    vars_ = [zbar, tilt, cx, cy, rfov]
    corr = {f"mu_vs_{n}": float(np.corrcoef(mu, v)[0, 1]) for n, v in zip(names, vars_)}
    corr.update({f"zbar_vs_{n}": float(np.corrcoef(zbar, v)[0, 1]) for n, v in zip(names[1:], vars_[1:])})
    multi = ols_multi(mu, np.c_[zbar, tilt, cx, cy], ["zbar", "tilt", "cx", "cy"])
    multi["terms"]["zbar"]["coef_mm_per_m"] = multi["terms"]["zbar"]["coef"] * 1000.0

    # matched subsets: narrow tilt band and/or narrow FOV band
    def subset_report(sel, tag):
        n = int(sel.sum())
        out = {"n": n, "zbar_range_mm": float(zbar[sel].max() - zbar[sel].min()) if n else 0.0,
               "tilt_range_deg": float(tilt[sel].max() - tilt[sel].min()) if n else 0.0,
               "rfov_range_px": float(rfov[sel].max() - rfov[sel].min()) if n else 0.0}
        if n >= 6 and out["zbar_range_mm"] > 50:
            s, i, r2, r = linfit(zbar[sel], mu[sel])
            out.update(slope_mm_per_m=s * 1000.0, intercept=i, r2=r2, r=r)
        else:
            out["slope_mm_per_m"] = None  # not decidable in this subset
        return {tag: out}

    subsets = {}
    t_med = np.median(tilt)
    r_med = np.median(rfov)
    subsets.update(subset_report(np.abs(tilt - t_med) <= 2.0, "tilt_within_pm2deg_of_median"))
    subsets.update(subset_report(np.abs(tilt - t_med) <= 1.0, "tilt_within_pm1deg_of_median"))
    subsets.update(subset_report(rfov <= r_med, "fov_inner_half"))
    subsets.update(subset_report((np.abs(tilt - t_med) <= 2.0) & (rfov <= r_med),
                                 "tilt_pm2deg_and_fov_inner"))
    # reverse control: does mu follow tilt within narrow DEPTH bands?
    depth_bands = {}
    edges = np.quantile(zbar, [0, 1 / 3, 2 / 3, 1])
    for b in range(3):
        sel = (zbar >= edges[b]) & (zbar <= edges[b + 1])
        n = int(sel.sum())
        ent = {"n": n, "zbar_range_mm": float(zbar[sel].max() - zbar[sel].min()),
               "tilt_range_deg": float(tilt[sel].max() - tilt[sel].min())}
        if n >= 6 and tilt[sel].max() - tilt[sel].min() > 1.0:
            s, i, r2, r = linfit(tilt[sel], mu[sel])
            ent.update(mu_vs_tilt_slope_mm_per_deg=s, r=r)
        depth_bands[f"depth_tertile_{b}"] = ent

    annex = {}
    if annex_rows:
        mu_a, zbar_a, tilt_a, cx_a, cy_a, rfov_a = unpack(annex_rows)
        annex = dict(mu=float(mu_a[0]), zbar=float(zbar_a[0]), tilt=float(tilt_a[0]),
                     rfov=float(rfov_a[0]))

    return dict(
        n_main=len(main_rows), annex=annex,
        anchor_slope_mm_per_m=slope0, anchor_intercept=intercept0, anchor_r=r_0,
        ranges=dict(zbar_mm=[float(zbar.min()), float(zbar.max())],
                    tilt_deg=[float(tilt.min()), float(tilt.max())],
                    rfov_px=[float(rfov.min()), float(rfov.max())]),
        correlations=corr, ols_multi=multi,
        matched_subsets=subsets, depth_tertiles=depth_bands,
        per_frame=[dict(key=r["key"], fold=r["fold"], mu=r["mean_z_difference_mm"],
                        zbar=r["mean_sl_z_mm"], tilt=r["board_tilt_from_optical_axis_deg"],
                        cx=r["center_image_xy_matlab"][0] - IMG_CENTER[0],
                        cy=r["center_image_xy_matlab"][1] - IMG_CENTER[1])
                   for r in main_rows],
    )


# ------------------------------------------------------------------- E16-2

def eval_fold_frames(frames_by_key, keys, board, K, D, R, t, perm_frozen, fold):
    """evaluate() on given frames with frozen baseline orientation; returns per-frame
    aggregates incl. lateral residuals (whole-board Z / XY / reprojection)."""
    out = []
    for key in keys:
        f = frames_by_key[key]
        frozen = dict(f, perms=[perm_frozen[key]])
        rec, det = evaluate(frozen, board, K, D, R, t, "pixel", fold)
        m = det["valid_mask"]
        dxyz = det["pnp_xyz_lf_mm"][m] - det["sl_xyz_lf_mm"][m]
        out.append(dict(
            key=key, mu=float(dxyz[:, 2].mean()),
            zbar=float(det["sl_xyz_lf_mm"][m, 2].mean()),
            dx=float(dxyz[:, 0].mean()), dy=float(dxyz[:, 1].mean()),
            lat_mae=float(np.mean(np.hypot(dxyz[:, 0], dxyz[:, 1]))),
            z_mae=float(np.mean(np.abs(dxyz[:, 2]))),
            pnp_reproj_rms_px=float(rec["pnp_reprojection_rms_px"]),
            sl_lf_reproj_rms_px=float(rec["sl_to_lf_reprojection_rms_px"]),
        ))
    return out


def aggregate_variant(per_frame_rows):
    main_rows = [r for r in per_frame_rows if r["key"] != ANNEX]
    mu = np.array([r["mu"] for r in main_rows])
    zbar = np.array([r["zbar"] for r in main_rows])
    slope, intercept, r2, r = linfit(zbar, mu)
    return dict(
        n=len(main_rows),
        slope_mm_per_m=slope * 1000.0, const_offset_mm=float(mu.mean()),
        z_mae_mm=float(np.mean([r["z_mae"] for r in main_rows])),
        lat_mae_mm=float(np.mean([r["lat_mae"] for r in main_rows])),
        dx_mean_mm=float(np.mean([r["dx"] for r in main_rows])),
        dy_mean_mm=float(np.mean([r["dy"] for r in main_rows])),
        pnp_reproj_rms_px_med=float(np.median([r["pnp_reproj_rms_px"] for r in main_rows])),
        sl_lf_reproj_rms_px_med=float(np.median([r["sl_lf_reproj_rms_px"] for r in main_rows])),
        annex_mu=[r["mu"] for r in per_frame_rows if r["key"] == ANNEX],
    )


def part2_perturbations():
    _d, board, frames = load_inputs(Path(OBS), Path(SL_DIR), DATASET)
    by_key = {f["key"]: f for f in frames}
    models = json.loads(Path(MODELS).read_text(encoding="utf-8"))
    entries = [e for e in models if e["kd_mode"] == "train_radial2"
               and e["scheme"] == "interleaved5"]
    entries.sort(key=lambda e: e["fold"])
    assert len(entries) == 5

    perturbations = []
    for eps in (-0.01, -0.0025, 0.0025, 0.01):
        perturbations.append(("focal", eps))
    for s in (-0.01, -0.005, 0.005, 0.01):
        perturbations.append(("board", s))
    for s in (-0.01, -0.005, 0.005, 0.01):
        perturbations.append(("sl_z", s))
    perturbations.append(("t_z_control", 5.0))

    # baseline structures per fold: frozen orientation + baseline T from models.json
    base = {}
    for e in entries:
        fold = int(e["fold"])
        K0 = np.asarray(e["K"], float)
        D0 = np.asarray(e["D"], float)
        R0 = np.asarray(e["pixel_R"], float)
        t0 = np.asarray(e["pixel_t_mm"], float)
        perm_frozen = {}
        for key in e["train_keys"] + e["test_keys"]:
            o = orientations(by_key[key], R0, t0, K0, D0)
            perm_frozen[key] = (o["label"], o["perm"])
        base[fold] = dict(K0=K0, D0=D0, R0=R0, t0=t0, perm_frozen=perm_frozen,
                          train_keys=e["train_keys"], test_keys=e["test_keys"])

    # baseline anchor run
    base_rows = []
    for e in entries:
        fold = int(e["fold"])
        b = base[fold]
        base_rows += eval_fold_frames(by_key, b["test_keys"], board, b["K0"], b["D0"],
                                      b["R0"], b["t0"], b["perm_frozen"], fold)
    baseline = aggregate_variant(base_rows)

    results = []
    for kind, level in perturbations:
        for variant in ("fixedT", "refitT"):
            rows = []
            t_comp = []
            for e in entries:
                fold = int(e["fold"])
                b = base[fold]
                K = b["K0"].copy()
                D = b["D0"].copy()
                bd = board.copy()
                fmap = by_key
                R0, t0 = b["R0"], b["t0"]
                if kind == "focal":
                    K[0, 0] *= 1.0 + level
                    K[1, 1] *= 1.0 + level
                elif kind == "board":
                    bd = board * (1.0 + level)
                elif kind == "sl_z":
                    fmap = {k: (dict(f, sl_xyz=f["sl_xyz"] * [1.0, 1.0, 1.0 + level])
                                if k in set(b["train_keys"] + b["test_keys"]) else f)
                            for k, f in by_key.items()}
                elif kind == "t_z_control":
                    t0 = t0 + np.array([0.0, 0.0, level])
                if variant == "refitT":
                    train_frames = [fmap[k] for k in b["train_keys"]]
                    R, t, _info = fit_extrinsic(train_frames, bd, K, D)
                else:
                    R, t = R0, t0
                dR = R @ b["R0"].T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
                t_comp.append(dict(fold=fold, dt_mm=(t - b["t0"]).tolist(),
                                   dt_norm_mm=float(np.linalg.norm(t - b["t0"])),
                                   dangle_deg=ang))
                rows += eval_fold_frames(fmap, b["test_keys"], bd, K, D, R, t,
                                         b["perm_frozen"], fold)
            agg = aggregate_variant(rows)
            agg.update(kind=kind, level=level, variant=variant,
                       t_compensation=t_comp)
            results.append(agg)
            print(f"{kind} {level:+.4g} {variant}: slope {agg['slope_mm_per_m']:+7.2f} mm/m  "
                  f"const {agg['const_offset_mm']:+7.2f}  zMAE {agg['z_mae_mm']:6.3f}  "
                  f"latMAE {agg['lat_mae_mm']:6.3f}  reproj {agg['pnp_reproj_rms_px_med']:.4f}/"
                  f"{agg['sl_lf_reproj_rms_px_med']:.4f}px  "
                  f"dT {max(c['dt_norm_mm'] for c in t_comp):.3f}mm/"
                  f"{max(c['dangle_deg'] for c in t_comp):.4f}deg", flush=True)
    return baseline, results


# ------------------------------------------------------------------- E16-3

def part3_sl_native():
    sl_summary = json.loads((Path(SL_DIR) / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for sm in sl_summary["samples"]:
        if not sm.get("detected") or not sm.get("output_npz"):
            continue
        with np.load(resolve_runtime_path(sm["output_npz"])) as z:
            adj = z["adjacency"]
            lengths = z["adjacent_lengths"]
            row_ep = z["row_endpoint_distances"]
            col_ep = z["col_endpoint_distances"]
            pix = z["pixel_xy"]
            xyz = z["xyz_cache_observed"]
            valid = z["valid_bilinear_support"]
            pc = z["plane_center"]
            pn = z["plane_normal"]
        ok = np.isfinite(lengths)
        # edge FOV radius from SL pixel coordinates of the endpoints
        if np.isfinite(pix).all(axis=1).sum() >= 6:
            center = np.nanmedian(pix, axis=0)
            rad = np.linalg.norm(pix - center[None, :], axis=1)
            edge_rad = 0.5 * (rad[adj[ok, 0]] + rad[adj[ok, 1]])
        else:
            center, edge_rad = None, None
        zmean = float(np.nanmean(xyz[valid, 2]))
        tilt = float(np.degrees(np.arccos(np.clip(abs(pn[2]), 0, 1))))
        ent = dict(key=sm["key"], z_sl_mm=zmean, tilt_deg=tilt,
                   pitch_med_mm=float(np.median(lengths[ok])),
                   pitch_iqr_mm=float(np.percentile(lengths[ok], 75) - np.percentile(lengths[ok], 25)),
                   pitch_scale_ratio=float(np.median(lengths[ok]) / NOMINAL_PITCH),
                   row_span_ratio=float(np.median(row_ep) / (10 * NOMINAL_PITCH)),
                   col_span_ratio=float(np.median(col_ep) / (7 * NOMINAL_PITCH)),
                   n_edges=int(ok.sum()))
        if edge_rad is not None and len(edge_rad) >= 20:
            s, i, r2, r = linfit(edge_rad, lengths[ok])
            ent.update(within_frame_pitch_vs_radius_mm_per_kpx=float(s * 1000.0),
                       within_frame_pitch_radius_r=float(r),
                       fov_center_empirical=center.tolist())
        rows.append(ent)
    main_rows = [r for r in rows if r["key"] != ANNEX.replace("checkerboard/", "checkerboard2/")
               and r["key"] != ANNEX]
    # note: SL keys may use a different set name (checkerboard2); match annex by stem
    main_rows = [r for r in rows if not r["key"].endswith("/00028")]
    annex_rows = [r for r in rows if r["key"].endswith("/00028")]

    z_sl = np.array([r["z_sl_mm"] for r in main_rows])
    ratio = np.array([r["pitch_scale_ratio"] for r in main_rows])
    tilt = np.array([r["tilt_deg"] for r in main_rows])
    s_z, i_z, r2_z, r_z = linfit(z_sl, ratio)
    s_t, i_t, r2_t, r_t = linfit(tilt, ratio)
    within = np.array([r["within_frame_pitch_vs_radius_mm_per_kpx"] for r in main_rows
                       if "within_frame_pitch_vs_radius_mm_per_kpx" in r])
    return dict(
        n_main=len(main_rows),
        annex=[dict(key=r["key"], ratio=r["pitch_scale_ratio"], z_sl_mm=r["z_sl_mm"])
               for r in annex_rows],
        pitch_scale_ratio_stats=dict(median=float(np.median(ratio)),
                                     iqr=float(np.percentile(ratio, 75) - np.percentile(ratio, 25)),
                                     min=float(ratio.min()), max=float(ratio.max())),
        pitch_scale_vs_distance=dict(slope_per_m=s_z * 1000.0, intercept=i_z, r2=r2_z, r=r_z),
        pitch_scale_vs_tilt=dict(slope_per_deg=s_t, r=r_t),
        row_span_ratio_median=float(np.median([r["row_span_ratio"] for r in main_rows])),
        col_span_ratio_median=float(np.median([r["col_span_ratio"] for r in main_rows])),
        within_frame_pitch_vs_radius_mm_per_kpx=dict(
            median=float(np.median(within)),
            sign_consistency=float(np.mean(np.sign(within) == np.sign(np.median(within)))),
            iqr=float(np.percentile(within, 75) - np.percentile(within, 25))),
        z_sl_range_mm=[float(z_sl.min()), float(z_sl.max())],
        tilt_range_deg=[float(tilt.min()), float(tilt.max())],
        per_frame=main_rows,
    )


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default='runs/calibration/20261005_distance_trend_attribution')
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=== E16-1 pose/FOV-controlled trend ===", flush=True)
    p1 = part1_pose_controlled(outdir)
    print(f"anchor slope {p1['anchor_slope_mm_per_m']:+.2f} mm/m "
          f"(E14: {EXPECTED_SLOPE}); n={p1['n_main']}", flush=True)
    for tag, s in p1["matched_subsets"].items():
        sl_ = s.get("slope_mm_per_m")
        print(f"  subset {tag}: n={s['n']} zrange={s['zbar_range_mm']:.0f}mm "
              f"slope={None if sl_ is None else round(sl_, 2)}", flush=True)

    print("=== E16-2 fixed-T vs refit-T perturbations ===", flush=True)
    baseline, p2 = part2_perturbations()
    print(f"baseline anchor: zMAE {baseline['z_mae_mm']:.3f} mm (expect {EXPECTED_MAE}), "
          f"slope {baseline['slope_mm_per_m']:+.2f} mm/m (expect {EXPECTED_SLOPE})", flush=True)

    print("=== E16-3 SL-native grid stability ===", flush=True)
    p3 = part3_sl_native()
    print(f"pitch scale ratio median {p3['pitch_scale_ratio_stats']['median']:.5f} "
          f"(IQR {p3['pitch_scale_ratio_stats']['iqr']:.5f}); "
          f"vs distance slope {p3['pitch_scale_vs_distance']['slope_per_m']:+.5f} /m "
          f"(r={p3['pitch_scale_vs_distance']['r']:+.3f})", flush=True)

    summary = dict(
        method=("E16 distance-trend attribution. E16-1: per-frame whole-board offset mu "
                "(PnP-SL, pixel-T chain) against mean SL depth with board tilt and FOV "
                "position controlled (subsets + joint OLS). E16-2: parameter perturbations "
                "(focal scale / nominal board pitch / SL native z-scale / t_z control) with "
                "T fixed vs T refit on the perturbed training frames; per-fold K/D and the "
                "five-fold roster reused from extrinsic_verified/models.json; baseline frame "
                "orientations frozen in ALL perturbed evaluations so differences come only "
                "from the perturbation and T refit. E16-3: SL-native adjacent-corner lengths "
                "and row/col endpoint spans (no LF extrinsics) against SL-native distance, "
                "tilt, and within-frame SL-pixel radius (empirical FOV center = per-frame "
                "median corner pixel). Goal: exclude candidates / state unidentifiability, "
                "NOT to crown whichever parameter can zero the slope."),
        anchors=dict(baseline_z_mae_mm=baseline["z_mae_mm"], expected_mae=EXPECTED_MAE,
                     baseline_slope_mm_per_m=baseline["slope_mm_per_m"],
                     e14_slope_mm_per_m=EXPECTED_SLOPE,
                     e16_1_slope_mm_per_m=p1["anchor_slope_mm_per_m"]),
        e16_1_pose_controlled=p1,
        e16_2_perturbations=p2,
        e16_3_sl_native=p3,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    import pandas as pd
    pd.DataFrame(p1["per_frame"]).to_csv(outdir / "e16_1_per_frame.csv", index=False)
    pd.DataFrame(p3["per_frame"]).to_csv(outdir / "e16_3_per_frame.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "t_compensation" and k != "annex_mu"}
                  for r in p2]).to_csv(outdir / "e16_2_variants.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    pf1 = p1["per_frame"]
    sc = ax.scatter([r["zbar"] for r in pf1], [r["mu"] for r in pf1],
                    c=[r["tilt"] for r in pf1], cmap="viridis", s=28)
    fig.colorbar(sc, ax=ax, label="board tilt (deg)")
    ax.set_xlabel("mean SL Z (mm)")
    ax.set_ylabel("mu = PnP - SL whole-board offset (mm)")
    ax.set_title(f"E16-1 trend slope {p1['anchor_slope_mm_per_m']:+.2f} mm/m, color=tilt")
    ax.grid(alpha=0.3)

    ax = axes[1]
    for kind, marker in (("focal", "o"), ("board", "s"), ("sl_z", "^")):
        for variant, ls in (("fixedT", "-"), ("refitT", "--")):
            sel = [r for r in p2 if r["kind"] == kind and r["variant"] == variant]
            sel.sort(key=lambda r: r["level"])
            ax.plot([r["level"] * 100 for r in sel], [r["slope_mm_per_m"] for r in sel],
                    marker + ls, label=f"{kind} {variant}")
    ax.axhline(EXPECTED_SLOPE, color="red", lw=1, ls=":", label="observed -10.38")
    ax.axhline(p2 and baseline["slope_mm_per_m"] or 0, color="gray", lw=0.5)
    ax.set_xlabel("perturbation level (%)")
    ax.set_ylabel("distance trend slope (mm/m)")
    ax.set_title("E16-2 paired fixed-T vs refit-T sensitivity")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    pf3 = p3["per_frame"]
    ax.scatter([r["z_sl_mm"] for r in pf3], [r["pitch_scale_ratio"] for r in pf3], s=28)
    ax.set_xlabel("SL-native mean Z (mm)")
    ax.set_ylabel("SL-native pitch / nominal 25mm")
    ax.set_title(f"E16-3 SL-native scale vs distance "
                 f"({p3['pitch_scale_vs_distance']['slope_per_m']:+.5f}/m)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / "e16_panels.png", dpi=130)
    plt.close(fig)
    print("wrote", outdir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
