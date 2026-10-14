# -*- coding: utf-8 -*-
"""Corner-observer half-table of the 2x2 depth-calibration experiment (dataset 20251222).

Half-table = corner disparity observer x {PnP reference, SL reference}, in three field
states: prefield (raw per-view corners), dspace_infold (折内D空间校正: simplified D-space
block-median correction refit inside each training fold -- NOT the same protocol as the
image-domain `_interp` field; do not merge results across these protocols),
postfield_asset (production photometric field asset -- fit on ALL frames with an
SL-projected reference, reported only as a leakage diagnostic). Each (state, training reference, fold) fits its own
curve D = a/z + c (b locked 0, MATLAB sign a<0, c>0; robust soft_l1, f_scale=0.3,
depth gate 1000..2600 mm) on TRAIN frames only. Held-out corners are converted
z_hat = a/(D_mean - c) and scored against BOTH held-out references (cross table).
Raw-disparity (curve-free) section and a rigid3d-T sensitivity annex included.

Fold roster and per-fold train-only K/D/T come from the extrinsic_verified models.json
(train_radial2 / interleaved5). Per-corner reference z is recomputed per fold with the
reference chain's evaluate() (pairing frozen to the pixel-T 2D ordering). Observer
corners come from the production field_calibration.mat impts2d_valid (first 3784 rows
= 43 full boards; checkerboard/00028 was rejected by the production detector and sits
in the fold-0 test roster -- counted as coverage loss).

Reads source assets only; writes only to --out. No MATLAB, no model inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import evaluate, orientations
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs

DATASET = "20251222"
FIELD_CAL = r"D:\BBNC\Dataset\20251222\field_calib_assets\field_calibration.mat"
FIELD_PHOTO = r"D:\BBNC\Dataset\20251222\field_calib_assets\field_calibration_photometric.mat"
MODELS = 'runs/calibration/20260930_all_sl/20251222/extrinsic_verified/models.json'
OBS = 'runs/calibration/20260930_all_sl/camera_observations.json'
SL_DIR = 'runs/calibration/20260930_all_sl/20251222/sl_native'
CENTER_LOCAL = 18  # 0-based local index of the center view inside the 37-view circle
STORED_A_LEGACY = 16516.42667218405   # coef.mat (SL-ref, all-frames; diagnostic only)
STORED_C_LEGACY = -8.300164241996741
DEPTH_GATE = (1000.0, 2600.0)
MIN_VIEWS_CORNER = 18
IMG_H, IMG_W = 768, 1024
BLOCK = 256  # px; 4 x-blocks x 3 y-blocks
EXPECTED_MAE = 6.983  # current 1222 protocol frame-equal Z MAE (sanity)
VIEW_IDX = [v for v in range(37) if v != CENTER_LOCAL]


# ---------------------------------------------------------------- references

def load_references(models_path, obs_path, sl_dir):
    """refs5[(fold, key)] -> per-corner reference arrays under that fold's train-only
    K/D and both T objectives. evaluate() also runs on train frames (references for
    fitting are computed with the same train-fitted K/D/T; no test contact)."""
    d, board, frames = load_inputs(Path(obs_path), Path(sl_dir), DATASET)
    by_key = {f["key"]: f for f in frames}
    models = json.loads(Path(models_path).read_text(encoding="utf-8"))
    entries = [e for e in models if e["kd_mode"] == "train_radial2" and e["scheme"] == "interleaved5"]
    entries.sort(key=lambda e: e["fold"])
    assert len(entries) == 5
    refs5 = {}
    fold_of = {}
    for e in entries:
        fold = int(e["fold"])
        K = np.asarray(e["K"], float)
        D = np.asarray(e["D"], float)
        Rp, tp = np.asarray(e["pixel_R"], float), np.asarray(e["pixel_t_mm"], float)
        Rm, tm = np.asarray(e["rigid3d_R"], float), np.asarray(e["rigid3d_t_mm"], float)
        for key in e["test_keys"]:
            fold_of[key] = fold
        for key in e["train_keys"] + e["test_keys"]:
            f = by_key[key]
            o = orientations(f, Rp, tp, K, D)
            frozen = dict(f, perms=[(o["label"], o["perm"])])
            _, det = evaluate(frozen, board, K, D, Rp, tp, "pixel", fold)
            _, det3d = evaluate(frozen, board, K, D, Rm, tm, "rigid3d", fold)
            refs5[(fold, key)] = dict(xy=det["lf_image_xy_matlab"].astype(float),
                                      valid_mask=np.asarray(det["valid_mask"], bool),
                                      pnp_z=det["pnp_xyz_lf_mm"][:, 2].astype(float),
                                      sl_z=det["sl_xyz_lf_mm"][:, 2].astype(float),
                                      sl_z_rigidT=det3d["sl_xyz_lf_mm"][:, 2].astype(float))
    # sanity: frame-equal Z MAE over test frames must match the current protocol
    maes = []
    for key, fold in fold_of.items():
        r = refs5[(fold, key)]
        m = r["valid_mask"] & np.isfinite(r["pnp_z"]) & np.isfinite(r["sl_z"])
        maes.append(float(np.mean(np.abs(r["pnp_z"][m] - r["sl_z"][m]))))
    return refs5, fold_of, float(np.mean(maes))


# ------------------------------------------------------------------ observer

def compute_D(pts, uv_offsets):
    """pts (..., 2, 37) -> (..., 37): view-minus-center displacement projected onto
    the view-offset direction, px per view-step (production convention)."""
    n = pts.shape[-1]
    D = np.full(pts.shape[:-2] + (n,), np.nan)
    center = pts[..., CENTER_LOCAL]
    for v in range(n):
        dv, du = uv_offsets[v]
        L2 = dv * dv + du * du
        if L2 == 0:
            continue
        delta = pts[..., v] - center  # (..., 2) as (dx, dy)
        D[..., v] = (delta[..., 0] * du + delta[..., 1] * dv) / L2
    return D


def corner_disparity(board_pts, uv_offsets):
    """(88,2,37) -> (88,37); NaN where the center or the view corner is missing."""
    D = compute_D(board_pts, uv_offsets)
    center_ok = np.isfinite(board_pts[:, :, CENTER_LOCAL]).all(1)  # (88,)
    view_ok = np.isfinite(board_pts).all(1)                        # (88,37)
    D[~center_ok] = np.nan
    D[~view_ok] = np.nan
    return D


def load_observer(field_cal_path):
    fc = sio.loadmat(field_cal_path, squeeze_me=False)
    im = fc["impts2d_valid"].astype(float)  # (5092, 2, 37), MATLAB 1-based
    uv_offsets = fc["uv_offsets"].astype(float)  # (37,2) [dv, du]
    assert abs(uv_offsets[CENTER_LOCAL]).max() == 0
    vfp = [str(x[0]) for x in fc["valid_files_path"].ravel()]
    cb = [p for p in vfp if "checkboard_remap" in p and "checkboard2" not in p]
    keys = ["checkerboard/" + Path(p).stem for p in cb]
    assert len(keys) == 43 and "checkerboard/00028" not in keys
    boards = im[:3784].reshape(43, 88, 2, 37)
    # validate the disparity implementation against the mat's own norm_disparitys
    nd = fc["norm_disparitys"].astype(float)[:, :3784].T        # (3784, 37)
    ndv = fc["norm_disparitys_valid"].astype(bool)[:, :3784].T
    mine = compute_D(im[:3784], uv_offsets)
    m = ndv & np.isfinite(nd) & np.isfinite(mine)
    max_diff = float(np.abs(mine[m] - nd[m]).max())
    return keys, boards, uv_offsets, max_diff


def bilinear_sample(map_hw, x0, y0):
    h, w = map_hw.shape
    x0 = min(max(x0, 0.0), w - 1.001)
    y0 = min(max(y0, 0.0), h - 1.001)
    xi, yi = int(np.floor(x0)), int(np.floor(y0))
    fx, fy = x0 - xi, y0 - yi
    return ((1 - fx) * (1 - fy) * map_hw[yi, xi] + fx * (1 - fy) * map_hw[yi, xi + 1]
            + (1 - fx) * fy * map_hw[yi + 1, xi] + fx * fy * map_hw[yi + 1, xi + 1])


def asset_field_shifts(photo_path):
    """Per-view upsampled shift maps (37,2,H,W), exactly the quality evaluator's
    cv2.resize(fieldoffset[:,:,view,comp].T, (W,H), INTER_LINEAR)."""
    fp = sio.loadmat(photo_path, squeeze_me=False)
    fo = fp["fieldoffset"].astype(float)  # (4,3,37,2) [blockX, blockY, view, (dx,dy)]
    shifts = np.zeros((37, 2, IMG_H, IMG_W))
    for v in range(37):
        for comp in range(2):
            shifts[v, comp] = cv2.resize(fo[:, :, v, comp].T, (IMG_W, IMG_H),
                                         interpolation=cv2.INTER_LINEAR)
    return shifts


def apply_asset_field(board_pts, shifts):
    """p_v += shift sampled at the corner's own position in that view (image-warp
    semantics). Center view unchanged. board_pts (88,2,37) MATLAB 1-based."""
    out = board_pts.copy()
    for v in VIEW_IDX:
        for i in range(board_pts.shape[0]):
            x, y = board_pts[i, 0, v], board_pts[i, 1, v]
            if not np.isfinite([x, y]).all():
                continue
            out[i, 0, v] = x + bilinear_sample(shifts[v, 0], x - 1.0, y - 1.0)
            out[i, 1, v] = y + bilinear_sample(shifts[v, 1], x - 1.0, y - 1.0)
    return out


def block_ids(xy_center):
    """Center-view MATLAB 1-based (N,2) -> (bx, by) in 0..3 / 0..2 over 256px blocks."""
    bx = np.clip(np.floor((xy_center[:, 0] - 1.0) / BLOCK), 0, 3).astype(int)
    by = np.clip(np.floor((xy_center[:, 1] - 1.0) / BLOCK), 0, 2).astype(int)
    return bx, by


# -------------------------------------------------------------------- curve

def fit_curve(z, d):
    """Robust fit D = a/z + c (b=0), soft_l1 f_scale=0.3, depth gate. MATLAB signs."""
    m = np.isfinite(z) & np.isfinite(d) & (z >= DEPTH_GATE[0]) & (z <= DEPTH_GATE[1])
    z, d = z[m], d[m]
    if len(z) < 50:
        return np.nan, np.nan, int(len(z)), np.nan
    res = scipy.optimize.least_squares(lambda p: p[0] / z + p[1] - d,
                                       [-STORED_A_LEGACY, -STORED_C_LEGACY],
                                       loss="soft_l1", f_scale=0.3)
    a, c = float(res.x[0]), float(res.x[1])
    r = a / z + c - d
    return a, c, int(len(z)), float(np.sqrt(np.median(r ** 2)))


def fit_trainfold_field(D, z, xy_center, n_iter=2, min_samples=10):
    """Simplified D-space block-median field (NOT the production GA chain).
    D (N,37), z (N,), xy_center (N,2). Returns total offset (4,3,37) in D units
    (subtract as D_corr = D - offset[bx,by,v]) and the final curve on corrected D."""
    off = np.zeros((4, 3, 37))
    bx, by = block_ids(xy_center)
    Dc = D.copy()
    for _ in range(n_iter):
        a, c, _, _ = fit_curve(np.repeat(z, 37), Dc.ravel())
        resid = Dc - (a / z[:, None] + c)
        for bxi in range(4):
            for byi in range(3):
                sel = (bx == bxi) & (by == byi)
                if sel.sum() == 0:
                    continue
                r = resid[sel]
                cnt = np.isfinite(r).sum(0)
                med = np.nanmedian(np.where(np.isfinite(r), r, np.nan), axis=0)
                delta = np.where(cnt >= min_samples, np.nan_to_num(med, nan=0.0), 0.0)
                off[bxi, byi] += delta
                Dc[sel] -= delta[None, :]
    a, c, n_fit, rms = fit_curve(np.repeat(z, 37), Dc.ravel())
    return off, a, c, n_fit, rms


# -------------------------------------------------------------- evaluation

def metrics_of(z_ref, z_hat):
    m = np.isfinite(z_ref) & np.isfinite(z_hat)
    if m.sum() < 10:
        return dict(n=int(m.sum()))
    dz = z_hat[m] - z_ref[m]
    return dict(n=int(m.sum()), mae=float(np.mean(np.abs(dz))), bias=float(np.mean(dz)),
                slope_mm_per_m=float(1000 * np.polyfit(z_ref[m], dz, 1)[0]),
                p95_abs=float(np.percentile(np.abs(dz), 95)))


def grouped_mae(z_ref, z_hat, keys):
    m = np.isfinite(z_ref) & np.isfinite(z_hat) & np.isfinite(keys)
    if m.sum() < 30:
        return {}
    order = np.argsort(keys[m], kind="stable")
    dz = np.abs(z_hat[m] - z_ref[m])
    return {f"g{gi}": float(np.mean(dz[sel])) for gi, sel in enumerate(np.array_split(order, 3))}


# -------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default='runs/calibration/20260930_corner_2x2_half_table')
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: frame-equal test Z MAE = {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards; disparity vs mat norm_disparitys max|diff| = {disp_check:.2e}", flush=True)
    shifts = asset_field_shifts(FIELD_PHOTO)

    # per-frame observer arrays paired to reference corner order (correspondence via
    # the center view, fold-independent observation xy)
    frames = []
    match_dists = []
    for bi, key in enumerate(keys43):
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]  # (88,2,37)
        center_pts = pts[:, :, CENTER_LOCAL]
        cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        perm = cols[np.argsort(rows)]  # observer corner i -> reference corner index
        dm = cost[rows, cols]
        match_dists.append(dict(key=key, median=float(np.median(dm)), max=float(dm.max())))
        frames.append(dict(key=key, fold=fold, pts=pts, perm=perm))
    md_max = max(m["max"] for m in match_dists)
    print(f"corner correspondence: max match distance {md_max:.3f} px", flush=True)

    for f in frames:
        f["D_prefield"] = corner_disparity(f["pts"], uv_offsets)
        f["D_asset"] = corner_disparity(apply_asset_field(f["pts"], shifts), uv_offsets)
    print("disparities computed", flush=True)

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ------------------------------------------------- fit all combinations
    fits = {}
    for state in ("prefield", "dspace_infold", "postfield_asset"):
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                train = [f for f in frames if fold_of[f["key"]] != fold]
                if state == "dspace_infold":
                    D_tr = np.concatenate([f["D_prefield"] for f in train])
                    z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
                    xy_tr = np.concatenate([f["pts"][:, :, CENTER_LOCAL] for f in train])
                    ok = np.isfinite(z_tr)
                    if rname == "sl":
                        ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
                    off, a, c, n_fit, rms = fit_trainfold_field(D_tr[ok], z_tr[ok], xy_tr[ok])
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n_fit, rms=rms, offset=off)
                else:
                    Dkey = "D_prefield" if state == "prefield" else "D_asset"
                    D_tr = np.concatenate([f[Dkey] for f in train])
                    z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
                    ok = np.isfinite(z_tr)
                    if rname == "sl":
                        ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
                    a, c, n_fit, rms = fit_curve(np.repeat(z_tr[ok], 37), D_tr[ok].ravel())
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n_fit, rms=rms, offset=None)
        print(f"fits done: {state}", flush=True)

    # trainfold corrected D per frame (own fold's offset, per training reference)
    for f in frames:
        bx, by = block_ids(f["pts"][:, :, CENTER_LOCAL])
        for rname in ("pnp", "sl"):
            off = fits[("dspace_infold", rname, f["fold"])]["offset"]
            Dc = f["D_prefield"].copy()
            for i in range(88):
                Dc[i] -= off[bx[i], by[i]]
            f[f"D_dspace_{rname}"] = Dc

    def zhat(f, state, rname):
        fit = fits[(state, rname, f["fold"])]
        a, c = fit["a"], fit["c"]
        D = {"prefield": f["D_prefield"], "postfield_asset": f["D_asset"],
             "dspace_infold": f[f"D_dspace_{rname}"]}[state]
        Dv = D[:, VIEW_IDX]
        n_views = np.isfinite(Dv).sum(1)
        Dm = np.where(n_views >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        z = a / (Dm - c)
        z[Dm >= c] = np.nan  # non-positive depth side of the curve
        return z, n_views

    # ------------------------------------------------- evaluate on held-out
    results = {}
    per_frame_rows = []
    for state in ("prefield", "dspace_infold", "postfield_asset"):
        for rname in ("pnp", "sl"):
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                zs, zr, xs = [], [], []
                for f in frames:
                    fold = f["fold"]
                    z, _ = zhat(f, state, rname)  # observer order
                    zr_f = ref_of(f, fold, ecol)  # reordered to observer order
                    if ename == "eval_sl":
                        zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                    zs.append(z)
                    zr.append(zr_f)
                    xs.append(refs5[(fold, f["key"])]["xy"][f["perm"], 0])
                    m2 = np.isfinite(z) & np.isfinite(zr_f)
                    if m2.sum() > 0:
                        per_frame_rows.append(dict(key=f["key"], fold=fold, state=state,
                                                   train_ref=rname, eval_ref=ename,
                                                   n=int(m2.sum()),
                                                   mae=float(np.mean(np.abs(z[m2] - zr_f[m2])))))
                zs = np.concatenate(zs)
                zr = np.concatenate(zr)
                xs = np.concatenate(xs)
                met = metrics_of(zr, zs)
                met["mae_by_z_third"] = grouped_mae(zr, zs, zr)
                met["mae_by_x_third"] = grouped_mae(zr, zs, xs)
                pf = [r for r in per_frame_rows
                      if r["state"] == state and r["train_ref"] == rname and r["eval_ref"] == ename]
                met["per_frame_mae_median"] = float(np.median([r["mae"] for r in pf])) if pf else np.nan
                results[f"{state}|{rname}|{ename}"] = met
        print(f"eval done: {state} x {rname}", flush=True)

    # ------------------------------------------------- raw disparity (curve-free)
    raw = {}
    for state, Dkey in (("prefield", "D_prefield"), ("postfield_asset", "D_asset")):
        D_all = np.concatenate([f[Dkey] for f in frames])[:, VIEW_IDX]
        raw[f"{state}_view_std_median"] = float(np.nanmedian(np.nanstd(D_all, axis=1)))
    delta = np.concatenate([f["D_asset"] - f["D_prefield"] for f in frames])
    xy_all = np.concatenate([f["pts"][:, :, CENTER_LOCAL] for f in frames])
    bx, by = block_ids(xy_all)
    block_delta = np.full((4, 3), np.nan)
    block_delta_abs = np.full((4, 3), np.nan)
    for bxi in range(4):
        for byi in range(3):
            sel = (bx == bxi) & (by == byi)
            if sel.sum():
                block_delta[bxi, byi] = float(np.nanmean(delta[sel]))
                block_delta_abs[bxi, byi] = float(np.nanmean(np.abs(delta[sel])))
    raw["asset_minus_prefield_block_mean"] = block_delta.tolist()
    raw["asset_minus_prefield_block_mean_abs"] = block_delta_abs.tolist()
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        D_all = np.concatenate([f["D_prefield"] for f in frames])[:, VIEW_IDX].ravel()
        z_all = np.repeat(np.concatenate([ref_of(f, f["fold"], rcol) for f in frames]), 36)
        m = np.isfinite(D_all) & np.isfinite(z_all) & (z_all >= DEPTH_GATE[0]) & (z_all <= DEPTH_GATE[1])
        r = float(np.corrcoef(D_all[m], 1.0 / z_all[m])[0, 1])
        resid = D_all[m] - (-STORED_A_LEGACY / z_all[m] + (-STORED_C_LEGACY))
        raw[f"prefield_vs_inv_{rname}"] = dict(
            pearson_r=r, stored_coef_resid_median=float(np.median(resid)),
            stored_coef_resid_mad=float(np.median(np.abs(resid - np.median(resid)))))
    raw["note"] = "curve-free diagnostics over all 43 frames; stored coef (SL-ref, all-frames) is only a fixed reference line"

    # ------------------------------------------------- two-T annex
    annex = {}
    for fold in range(5):
        train = [f for f in frames if fold_of[f["key"]] != fold]
        D_tr = np.concatenate([f["D_prefield"] for f in train])
        z_tr = np.concatenate([ref_of(f, fold, "sl_z_rigidT") for f in train])
        ok = np.isfinite(z_tr) & np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
        a, c, n_fit, rms = fit_curve(np.repeat(z_tr[ok], 37), D_tr[ok].ravel())
        fits[("prefield", "sl_rigidT", fold)] = dict(a=a, c=c, n=n_fit, rms=rms, offset=None)
    for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl_pixelT", "sl_z"), ("eval_sl_rigidT", "sl_z_rigidT")):
        zs, zr = [], []
        for f in frames:
            fold = f["fold"]
            fit = fits[("prefield", "sl_rigidT", fold)]
            Dv = f["D_prefield"][:, VIEW_IDX]
            n_views = np.isfinite(Dv).sum(1)
            Dm = np.where(n_views >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
            z = fit["a"] / (Dm - fit["c"])
            z[Dm >= fit["c"]] = np.nan
            zr_f = ref_of(f, fold, ecol)
            if ename != "eval_pnp":
                zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
            zs.append(z)
            zr.append(zr_f)
        annex[f"prefield|sl_rigidT|{ename}"] = metrics_of(np.concatenate(zr), np.concatenate(zs))

    # ------------------------------------------------- per-corner parquet
    recs = []
    for f in frames:
        ref = refs5[(f["fold"], f["key"])]
        perm = f["perm"]
        zh = {}
        for state in ("prefield", "postfield_asset", "dspace_infold"):
            for rname in ("pnp", "sl"):
                zh[(state, rname)] = zhat(f, state, rname)[0]
        for i in range(88):
            ri = int(perm[i])
            rec = dict(key=f["key"], fold=f["fold"], is_test=True,
                       corner_ref_index=ri, x=ref["xy"][ri, 0], y=ref["xy"][ri, 1],
                       pnp_z=ref["pnp_z"][ri], sl_z=ref["sl_z"][ri],
                       ref_valid=bool(ref["valid_mask"][ri]),
                       n_views=int(np.isfinite(f["D_prefield"][i][VIEW_IDX]).sum()),
                       D_prefield_mean=float(np.nanmean(f["D_prefield"][i][VIEW_IDX])),
                       D_asset_mean=float(np.nanmean(f["D_asset"][i][VIEW_IDX])))
            for state in ("prefield", "postfield_asset", "dspace_infold"):
                for rname in ("pnp", "sl"):
                    rec[f"z_{state}_{rname}"] = float(zh[(state, rname)][i])
            recs.append(rec)
    pd.DataFrame(recs).to_parquet(outdir / "per_corner.parquet", index=False)
    pd.DataFrame(per_frame_rows).to_csv(outdir / "per_frame_metrics.csv", index=False)

    # ------------------------------------------------- figures
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (state, Dkey) in zip(axes, (("prefield", "D_prefield"), ("postfield_asset", "D_asset"))):
        D_all = np.concatenate([f[Dkey] for f in frames])[:, VIEW_IDX].ravel()
        z_all = np.repeat(np.concatenate([ref_of(f, f["fold"], "sl_z") for f in frames]), 36)
        m = np.isfinite(D_all) & np.isfinite(z_all)
        idx = np.where(m)[0]
        sel = rng.choice(idx, min(20000, len(idx)), replace=False)
        ax.plot(1.0 / z_all[sel], D_all[sel], ",", alpha=0.2)
        zz = np.linspace(1200, 2400, 50)
        ax.plot(1 / zz, -STORED_A_LEGACY / zz + (-STORED_C_LEGACY), "r-", lw=1, label="stored coef (SL-ref)")
        ax.set_title(f"{state}: D vs 1/z (SL ref)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "raw_disparity_vs_invz.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    vmax = np.nanmax(np.abs(block_delta))
    im0 = axes[0].imshow(block_delta.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0].set_title("mean ΔD (asset−prefield) px/step")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(block_delta_abs.T, cmap="viridis")
    axes[1].set_title("mean |ΔD| (asset−prefield)")
    fig.colorbar(im1, ax=axes[1])
    for ax in axes:
        ax.set_xlabel("blockX")
        ax.set_ylabel("blockY")
    fig.tight_layout()
    fig.savefig(outdir / "asset_field_deltaD_blocks.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for row, state in enumerate(("prefield", "dspace_infold")):
        for col, rname in enumerate(("pnp", "sl")):
            ax = axes[row, col]
            for ename, ecol, marker in (("eval_pnp", "pnp_z", "."), ("eval_sl", "sl_z", "x")):
                zs, zr = [], []
                for f in frames:
                    fold = f["fold"]
                    z, _ = zhat(f, state, rname)
                    zr_f = ref_of(f, fold, ecol)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                    zs.append(z)
                    zr.append(zr_f)
                zs = np.concatenate(zs)
                zr = np.concatenate(zr)
                m = np.isfinite(zs) & np.isfinite(zr)
                idx = np.where(m)[0]
                sel = rng.choice(idx, min(8000, len(idx)), replace=False)
                ax.plot(zr[sel], (zs - zr)[sel], marker, ms=1, alpha=0.15, label=ename)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{state} × train {rname}: dz vs z_ref")
            ax.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(outdir / "cross_eval_dz_vs_z.png", dpi=120)
    plt.close(fig)

    labels, maes_pnp, maes_sl = [], [], []
    for state in ("prefield", "dspace_infold", "postfield_asset"):
        for rname in ("pnp", "sl"):
            labels.append(f"{state[:8]}\n{rname}")
            maes_pnp.append(results[f"{state}|{rname}|eval_pnp"].get("mae", np.nan))
            maes_sl.append(results[f"{state}|{rname}|eval_sl"].get("mae", np.nan))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, maes_pnp, 0.4, label="eval PnP")
    ax.bar(x + 0.2, maes_sl, 0.4, label="eval SL")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("held-out Z MAE (mm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "cross_table_mae.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------- summary json
    fit_report = {}
    for (state, rname, fold), fit in fits.items():
        fit_report.setdefault(f"{state}|{rname}", []).append(
            dict(fold=fold, a=fit["a"], c=fit["c"], a_legacy=-fit["a"], c_legacy=-fit["c"],
                 n_samples=fit["n"], train_robust_rms=fit["rms"]))
    coverage = {}
    for state, Dkey in (("prefield", "D_prefield"), ("postfield_asset", "D_asset")):
        nv = np.stack([np.isfinite(f[Dkey][:, VIEW_IDX]).sum(1) for f in frames])
        coverage[state] = dict(frames=len(frames), corners=int(nv.size),
                               corners_ge_1_view=int((nv >= 1).sum()),
                               corners_ge_12=int((nv >= 12).sum()),
                               corners_ge_18=int((nv >= 18).sum()),
                               median_views=float(np.median(nv)))
    summary = dict(
        method=("Corner half-table: disparity = view-minus-center projected px/view-step over the 36 non-center "
                "circle3.5 views (production definition, validated against field_calibration.mat norm_disparitys); "
                "curve D = a/z + c, b locked 0, MATLAB signs, robust soft_l1 f_scale=0.3, depth gate [1000,2600] mm, "
                "fit per (state, train reference, fold) on TRAIN frames only; conversion z = a/(D_mean - c) with "
                ">=18/36 valid views per corner; folds and train-only K/D/T from extrinsic_verified models.json "
                "(train_radial2/interleaved5); postfield_asset = production photometric field (all-frames SL-z_proj "
                "reference) = leakage diagnostic; dspace_infold = 折内D空间校正: simplified D-space 4x3-block "
                "median correction refit per fold per training reference (2 iterations), NOT the production GA "
                "chain and NOT the same protocol as image-domain _interp results; never merge the two as one protocol."),
        boundaries=("Corner observer covers 43/44 frames (00028 rejected by the production detector; in the fold-0 "
                    "test roster, counted as coverage loss). References are not truth: PnP uses the nominal 25 mm "
                    "board, SL uses SDK cache sampling; cross-table differences inside the reference-chain "
                    "equivalence band (~10 mm/m slope per 1% fx; board-scale and SL-Z-scale first-order equivalent) "
                    "cannot rank observers. The asset-field rows carry all-frames SL-reference leakage and are "
                    "diagnostics only."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        corner_match_distance_px=dict(max=md_max, median=float(np.median([m["median"] for m in match_dists]))),
        fits=fit_report, results=results, two_T_annex=annex, raw_disparity=raw, coverage=coverage)
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== cross table (held-out Z MAE mm / slope mm-per-m) ===")
    for state in ("prefield", "dspace_infold", "postfield_asset"):
        for rname in ("pnp", "sl"):
            rp = results[f"{state}|{rname}|eval_pnp"]
            rs = results[f"{state}|{rname}|eval_sl"]
            tag = " [diagnostic_leaky]" if state == "postfield_asset" else ""
            print(f"{state:20s} train={rname:3s} | eval PnP MAE {rp.get('mae', float('nan')):7.3f} "
                  f"slope {rp.get('slope_mm_per_m', float('nan')):7.2f}"
                  f" | eval SL MAE {rs.get('mae', float('nan')):7.3f} "
                  f"slope {rs.get('slope_mm_per_m', float('nan')):7.2f}{tag}")
    print("\n=== two-T annex (prefield x SL-rigid3d) ===")
    for k, v in annex.items():
        print(f"{k}: MAE {v.get('mae', float('nan')):.3f} slope {v.get('slope_mm_per_m', float('nan')):.2f}")


if __name__ == "__main__":
    main()
