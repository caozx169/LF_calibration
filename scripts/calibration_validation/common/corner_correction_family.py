# -*- coding: utf-8 -*- noqa
"""E19 work-3 extension stage A: corner-observer correction comparison on the
20260526 and 20260524 families (continuing the E18 first batch, which covered
20260526_2).

Same protocol as corner_correction_0526_2.py (itself the E09/E11 1222 protocol):
- disparity = view-minus-center projected px/view-step over the 36 non-center
  views of the production field_calibration.mat (37-view circle, center local 18)
- per-fold train-only K/D/T from extrinsic_verified models.json
  (train_radial2 / interleaved5, 5 folds)
- curve D = a/z + c robust fit (b=0, soft_l1 f_scale=0.3), family-adaptive depth gate
- dspace_infold = simplified block-median D-space correction refit per fold per
  train reference (2 iterations), NOT the production GA chain

Family-general differences from the 0526_2 script:
- boards are NOT assumed to be full 88-corner blocks in the mat (20260526 has one
  73-corner reference frame; 20260524's mat rows are not a multiple of the file
  count). Pairing instead matches mat rows directly to each roster frame's
  reference-chain corner xy (Hungarian, acceptance gate MATCH_TOL_PX; the 0526_2
  anchor showed mat center-view xy identical to reference xy, max 0.0 px).
- block grid keeps the 4x3 partition semantics but adapts block size to the
  family image size (20260526: 1024x768 -> 256px blocks, identical to 1222;
  20260524: 608x400 -> 152x133.3px blocks).

Frames are the statistical unit. Writes only to --out. No MATLAB, no model
inference, no file mutation outside --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.optimize
import scipy.stats

import scripts.calibration_validation.common.corner_2x2_half_table as C  # noqa: E402

FAMILIES = {
    "20251222": dict(
        field_cal=r"D:\BBNC\Dataset\20251222\field_calib_assets\field_calibration.mat",
        family_label="65MP 9x9 105mm no-mirror (main line)",
        depth_gate=(1000.0, 2600.0),  # E09/E11 gate; SL z span ~1000..2026 mm
        expected_mae=6.983,
        img_w=1024, img_h=768,
    ),
    # regression config: must reproduce the E18 stage-A numbers
    # (tmp/calibration/20261005_0526_2_corner_field/summary.json)
    "20260526_2": dict(
        field_cal=r"D:\BBNC\Dataset\20260526_2\field_calib_assets\field_calibration.mat",
        family_label="65MP 9x9 50mm lens",
        depth_gate=(650.0, 1450.0),   # SL z span 720..1279 mm
        expected_mae=2.398,
        img_w=1024, img_h=768,
    ),
    "20260526": dict(
        field_cal=r"D:\BBNC\Dataset\20260526\field_calib_assets\field_calibration.mat",
        family_label="65MP 9x9 25mm lens",
        depth_gate=(800.0, 1600.0),   # SL z span 859..1508 mm
        expected_mae=2.855,           # all-SL extrinsic table frame-equal Z MAE
        img_w=1024, img_h=768,
    ),
    "20260524": dict(
        field_cal=r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat",
        family_label="small-format (0319/0524 line)",
        depth_gate=(1000.0, 2000.0),  # SL z span 1064..1893 mm
        expected_mae=2.179,
        img_w=608, img_h=400,
    ),
    # detection-source families (E23): no production field_calibration.mat;
    # observer rows come from traceable re-detection mats (E22/E23 anchors).
    "20260319": dict(
        detect_mat='D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20261007_0319_detect_anchor\\detect\\e22_detect_raw.mat',
        family_label="small-format (0319/0524 line), detection anchor",
        depth_gate=(1000.0, 2000.0),  # SL z span 1126..1831 mm
        expected_mae=2.975,           # all-SL extrinsic table frame-equal Z MAE
        img_w=609, img_h=407,
    ),
    "20250903": dict(
        detect_mat='D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20261008_0903_detect_anchor\\detect\\e23_detect_raw.mat',
        family_label="65MP 9x9 (2025 September H/D line), detection anchor",
        depth_gate=(1450.0, 2700.0),  # SL z span 1484..2677 mm
        expected_mae=5.21,
        img_w=3111, img_h=2328,
    ),
}
MODELS = 'runs\\calibration\\20260930_all_sl\\{ds}\\extrinsic_verified\\models.json'
OBS = 'runs\\calibration\\20260930_all_sl\\camera_observations.json'
SL_DIR = 'runs\\calibration\\20260930_all_sl\\{ds}\\sl_native'
MATCH_TOL_PX = 0.75
GRID_NX, GRID_NY = 4, 3


def grid_shape(img_w, img_h, block_px):
    """(nx, ny, bx_size, by_size): relative 4x3 partition by default; absolute
    block_px grid (production block size sensitivity) when given."""
    if block_px:
        import math
        nx = max(1, math.ceil(img_w / block_px))
        ny = max(1, math.ceil(img_h / block_px))
        return nx, ny, float(block_px), float(block_px)
    return GRID_NX, GRID_NY, img_w / GRID_NX, img_h / GRID_NY


def block_ids_family(xy_center, img_w, img_h, block_px=None):
    """Center-view MATLAB 1-based (N,2) -> (bx, by) over the family image grid."""
    nx, ny, bsx, bsy = grid_shape(img_w, img_h, block_px)
    bx = np.clip(np.floor((xy_center[:, 0] - 1.0) / bsx), 0, nx - 1).astype(int)
    by = np.clip(np.floor((xy_center[:, 1] - 1.0) / bsy), 0, ny - 1).astype(int)
    return bx, by


def fit_trainfold_field_family(D, z, xy_center, img_w, img_h, block_px=None,
                               n_iter=2, min_samples=10):
    """C.fit_trainfold_field generalized to the family block grid."""
    nx, ny, _, _ = grid_shape(img_w, img_h, block_px)
    off = np.zeros((nx, ny, 37))
    bx, by = block_ids_family(xy_center, img_w, img_h, block_px)
    Dc = D.copy()
    for _ in range(n_iter):
        a, c, _, _ = C.fit_curve(np.repeat(z, 37), Dc.ravel())
        resid = Dc - (a / z[:, None] + c)
        for bxi in range(nx):
            for byi in range(ny):
                sel = (bx == bxi) & (by == byi)
                if sel.sum() == 0:
                    continue
                r = resid[sel]
                cnt = np.isfinite(r).sum(0)
                med = np.nanmedian(np.where(np.isfinite(r), r, np.nan), axis=0)
                delta = np.where(cnt >= min_samples, np.nan_to_num(med, nan=0.0), 0.0)
                off[bxi, byi] += delta
                Dc[sel] -= delta[None, :]
    a, c, n_fit, rms = C.fit_curve(np.repeat(z, 37), Dc.ravel())
    return off, a, c, n_fit, rms


def load_observer_rows(field_cal_path):
    """Load all mat corner rows; validate the disparity implementation against the
    mat's own norm_disparitys. Returns (im_rows (N,2,37), uv_offsets, max_diff)."""
    fc = sio.loadmat(field_cal_path, squeeze_me=False)
    im = fc["impts2d_valid"].astype(float)           # (N, 2, 37), MATLAB 1-based
    uv_offsets = fc["uv_offsets"].astype(float)      # (37,2) [dv, du]
    assert abs(uv_offsets[C.CENTER_LOCAL]).max() == 0
    n_rows = im.shape[0]
    nd = fc["norm_disparitys"].astype(float)[:, :n_rows].T
    ndv = fc["norm_disparitys_valid"].astype(bool)[:, :n_rows].T
    mine = C.compute_D(im, uv_offsets)
    m = ndv & np.isfinite(nd) & np.isfinite(mine)
    max_diff = float(np.abs(mine[m] - nd[m]).max())
    n_files = len(fc["valid_files_path"].ravel())
    return im, uv_offsets, max_diff, n_files


def load_observer_rows_detect(detect_mat_path):
    """Detection-source observer rows (E22/E23 anchors): pts_all (nf,88,2,37)
    MATLAB 1-based from the traceable re-detection mat (v7.3), filtered to valid
    frames. Returns (det_frames list of (name, pts (88,2,37)), uv_offsets, None,
    n_valid_frames). uv_offsets come from the shared 9x9 circle3.5 layout
    (20260524 production mat; row order verified identical to the detection page
    order on 2026-10-07). Disparity self-check is not available (no
    norm_disparitys in the detection mat); the anchor check vs the reference
    chain is recorded in the detection product dirs."""
    import h5py
    with h5py.File(detect_mat_path, "r") as f:
        pts = np.transpose(f["pts_all"][()], (3, 2, 1, 0))   # (nf,88,2,37)
        valid = f["valid"][()].ravel().astype(bool)
        names = []
        for ref in f["frames"][()].ravel():
            names.append("".join(chr(c) for c in f[ref][()].ravel()))
    det_frames = [(names[i], pts[i]) for i in range(len(names)) if valid[i]]
    fc = sio.loadmat(FAMILIES["20260524"]["field_cal"], squeeze_me=False)
    uv_offsets = fc["uv_offsets"].astype(float)
    assert abs(uv_offsets[C.CENTER_LOCAL]).max() == 0
    return det_frames, uv_offsets, None, len(det_frames)


def detect_key_map(ds):
    """stem -> roster key, from the camera_observations poses (sourceFile stems
    map to slKey-style keys used by models.json)."""
    obs = json.loads(Path(OBS).read_text(encoding="utf-8"))
    entry = [x for x in obs["datasets"] if x["dataset"] == ds][0]
    out = {}
    for p in entry["poses"]:
        stem = Path(p["sourceFile"]).stem
        out[stem] = p["slKey"]
    return out


def pair_detect_frames(det_frames, refs5, fold_of, ds):
    """Detection-source pairing: frame identity is KNOWN from the detection mat,
    so rows are matched only within their own frame (Hungarian vs that frame's
    reference corners, acceptance MATCH_TOL_PX). The generic pooled xy pairing
    is NOT used: with missing detections it can steal rows across near-identical
    poses (observed 2026-10-08: 20260319 pooled pairing produced 37 frames with
    0.744px matches instead of the anchored 33 frames at 0.000px)."""
    key_of = detect_key_map(ds)
    frames = []
    missed = []
    match_costs = []
    for name, pts in det_frames:
        key = key_of.get(name)
        if key is None or key not in fold_of:
            missed.append(name)
            continue
        fold = fold_of[key]
        xy = refs5[(fold, key)]["xy"]                     # (N_ref,2) center view
        cost = np.linalg.norm(pts[:, :, C.CENTER_LOCAL][:, None, :] - xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        accept = cost[rows, cols] <= MATCH_TOL_PX
        rows, cols = rows[accept], cols[accept]
        if len(cols) == 0:
            missed.append(name)
            continue
        match_costs.append(float(cost[rows, cols].max()))
        order = np.argsort(cols)
        frames.append(dict(key=key, fold=fold,
                           pts=pts[rows[order]],
                           ref_idx=cols[order],
                           n_ref=int(xy.shape[0])))
    return frames, missed, match_costs


def pair_rows_to_frames(im_rows, refs5, fold_of):
    """Match mat rows to roster frames via the reference-chain corner xy
    (center view). Returns frames list (each with pts in ref-corner order and
    ref_idx) and matching diagnostics.

    Not a general pairing interface (errata ER-13). Rows are pooled across frames,
    so with missing detections a frame can take rows from a near-identical pose:
    on 20260319 this gave 37 frames at 0.744 px instead of the anchored 33 (E23).
    E33 confirmed that its output on the four production MAT chains (1222, 0524,
    0526_2, 0526) is identical to strict per-source-file pairing, so it is kept
    only for those chains and for reproducing archived results. Detection-source
    families use pair_detect_frames; any new family must bind each roster key to
    its source file first and match only within that block (E33 section 4)."""
    center_xy = im_rows[:, :, C.CENTER_LOCAL]        # (N,2)
    pool = np.arange(im_rows.shape[0])
    frames = []
    match_costs = []
    for key in sorted(fold_of):
        ref = refs5[(fold_of[key], key)]
        xy = ref["xy"]                               # (N_ref,2)
        cost = np.linalg.norm(center_xy[pool][:, None, :] - xy[None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows_loc, cols = scipy.optimize.linear_sum_assignment(cost)
        accept = cost[rows_loc, cols] <= MATCH_TOL_PX
        rows_loc, cols = rows_loc[accept], cols[accept]
        if len(cols) == 0:
            match_costs.append(np.nan)
            continue                    # roster frame absent from the mat = coverage loss
        match_costs.append(float(cost[rows_loc, cols].max()))
        rows_glob = pool[rows_loc]
        keep = np.ones(len(pool), bool)
        keep[rows_loc] = False
        pool = pool[keep]
        order = np.argsort(cols)                     # pts in ref-corner order
        frames.append(dict(key=key, fold=fold_of[key],
                           pts=im_rows[rows_glob[order]],
                           ref_idx=cols[order],
                           n_ref=int(xy.shape[0])))
    leftover = pool
    return frames, leftover, match_costs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--block-px", type=float, default=None,
                    help="absolute block size sensitivity (default: relative 4x3 grid)")
    args = ap.parse_args()
    ds = args.dataset
    cfg = FAMILIES[ds]
    outdir = Path(args.out or rf"'runs\\calibration\\20261007_'{ds}_corner_field")
    outdir.mkdir(parents=True, exist_ok=True)

    C.DATASET = ds
    C.DEPTH_GATE = cfg["depth_gate"]

    refs5, fold_of, sanity = C.load_references(
        MODELS.format(ds=ds), OBS, SL_DIR.format(ds=ds))
    print(f"[{ds}] reference sanity: frame-equal test Z MAE = {sanity:.3f} mm "
          f"(expect ~{cfg['expected_mae']})", flush=True)

    if "detect_mat" in cfg:
        det_frames, uv_offsets, disp_check, n_files = load_observer_rows_detect(cfg["detect_mat"])
        n_rows_total = int(sum(p.shape[0] for _, p in det_frames))
        print(f"[{ds}] observer: {len(det_frames)} detected frames ({n_rows_total} corner rows; "
              f"detection anchor; disparity self-check n/a)", flush=True)
    else:
        im_rows, uv_offsets, disp_check, n_files = load_observer_rows(cfg["field_cal"])
        n_rows_total = int(im_rows.shape[0])
        print(f"[{ds}] observer: {n_rows_total} rows over {n_files} mat files; "
              f"disparity check max|diff| = {disp_check:.2e}", flush=True)

    # data-driven init for the robust curve fit (module globals feed fit_curve)
    if "detect_mat" in cfg:
        D_all = C.compute_D(np.concatenate([p for _, p in det_frames]), uv_offsets)
    else:
        D_all = C.compute_D(im_rows, uv_offsets)
    Dv = D_all[:, C.VIEW_IDX].ravel()
    Dv = Dv[np.isfinite(Dv)]
    a0 = float(np.median(np.abs(Dv))) * 1000.0
    C.STORED_A_LEGACY = -a0
    C.STORED_C_LEGACY = 1.0
    print(f"[{ds}] curve init: a0={-a0:.1f}", flush=True)

    if "detect_mat" in cfg:
        frames, leftover, match_costs = pair_detect_frames(det_frames, refs5, fold_of, ds)
        leftover_desc = f"unpaired detected frames: {len(leftover)} {leftover}"
    else:
        frames, leftover, match_costs = pair_rows_to_frames(im_rows, refs5, fold_of)
        leftover_desc = f"leftover (non-roster) rows: {len(leftover)}"
    md_max = float(np.nanmax(match_costs))
    print(f"[{ds}] paired frames: {len(frames)} (roster {len(fold_of)}); "
          f"matched corners per frame "
          f"{[len(f['ref_idx']) for f in frames]}; max match {md_max:.3f} px; "
          f"{leftover_desc}", flush=True)

    for f in frames:
        f["D_prefield"] = C.corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, C.CENTER_LOCAL]

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["ref_idx"]]

    # ---------------- fits: per (state, train reference, fold), train only
    fits = {}
    for state in ("prefield", "dspace_infold"):
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                train = [f for f in frames if f["fold"] != fold]
                D_tr = np.concatenate([f["D_prefield"] for f in train])
                z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
                xy_tr = np.concatenate([f["xy_center"] for f in train])
                ok = np.isfinite(z_tr)
                if rname == "sl":
                    ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
                if state == "dspace_infold":
                    off, a, c, n, rms = fit_trainfold_field_family(
                        D_tr[ok], z_tr[ok], xy_tr[ok], cfg["img_w"], cfg["img_h"],
                        block_px=args.block_px)
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n, rms=rms, offset=off)
                else:
                    a, c, n, rms = C.fit_curve(np.repeat(z_tr[ok], 37), D_tr[ok].ravel())
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n, rms=rms, offset=None)
        print(f"[{ds}] fits done: {state}", flush=True)

    for f in frames:
        bx, by = block_ids_family(f["xy_center"], cfg["img_w"], cfg["img_h"],
                                  block_px=args.block_px)
        for rname in ("pnp", "sl"):
            off = fits[("dspace_infold", rname, f["fold"])]["offset"]
            Dc = f["D_prefield"].copy()
            for i in range(Dc.shape[0]):
                Dc[i] -= off[bx[i], by[i]]
            f[f"D_dspace_{rname}"] = Dc

    def zhat(f, state, rname):
        fit = fits[(state, rname, f["fold"])]
        D = f["D_prefield"] if state == "prefield" else f[f"D_dspace_{rname}"]
        Dv = D[:, C.VIEW_IDX]
        n_views = np.isfinite(Dv).sum(1)
        Dm = np.where(n_views >= C.MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        z = fit["a"] / (Dm - fit["c"])
        z[Dm >= fit["c"]] = np.nan
        return z

    # ---------------- held-out cross evaluation + frame-level paired stats
    results = {}
    per_frame = []
    for state in ("prefield", "dspace_infold"):
        for rname in ("pnp", "sl"):
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                zs, zr = [], []
                for f in frames:
                    z = zhat(f, state, rname)
                    zr_f = ref_of(f, f["fold"], ecol)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_of(f, f["fold"], "valid_mask"), zr_f, np.nan)
                    zs.append(z)
                    zr.append(zr_f)
                    m = np.isfinite(z) & np.isfinite(zr_f)
                    if m.sum() > 0:
                        per_frame.append(dict(key=f["key"], fold=f["fold"], state=state,
                                              train_ref=rname, eval_ref=ename,
                                              n=int(m.sum()),
                                              mae=float(np.mean(np.abs(z[m] - zr_f[m]))),
                                              bias=float(np.mean(z[m] - zr_f[m]))))
                zs = np.concatenate(zs)
                zr = np.concatenate(zr)
                met = C.metrics_of(zr, zs)
                results[f"{state}|{rname}|{ename}"] = met
        print(f"[{ds}] eval done: {state}", flush=True)

    pf = pd.DataFrame(per_frame)
    pf.to_csv(outdir / "per_frame_metrics.csv", index=False)

    paired = {}
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            a = pf[(pf.state == "prefield") & (pf.train_ref == rname) & (pf.eval_ref == ename)]
            b = pf[(pf.state == "dspace_infold") & (pf.train_ref == rname) & (pf.eval_ref == ename)]
            mg = a.merge(b, on=["key", "fold"], suffixes=("_pre", "_dspace"))
            diff = mg.mae_dspace - mg.mae_pre
            wins = int((diff < 0).sum())
            stat, p = scipy.stats.wilcoxon(diff) if len(mg) >= 8 else (np.nan, np.nan)
            paired[f"{rname}|{ename}"] = dict(
                n_frames=int(len(mg)), frame_mean_diff_mm=float(diff.mean()),
                frame_median_diff_mm=float(diff.median()), wins=wins,
                wilcoxon_p=float(p) if np.isfinite(p) else None)
    with open(outdir / "paired_dspace_vs_prefield.json", "w", encoding="utf-8") as fh:
        json.dump(paired, fh, ensure_ascii=False, indent=1)

    fit_report = {}
    for (state, rname, fold), fit in fits.items():
        fit_report.setdefault(f"{state}|{rname}", []).append(
            dict(fold=fold, a=fit["a"], c=fit["c"], n_samples=fit["n"],
                 train_robust_rms=fit["rms"],
                 offset_abs_max=(None if fit["offset"] is None
                                 else float(np.abs(fit["offset"]).max()))))
    summary = dict(
        dataset=ds, family=cfg["family_label"],
        method=("Corner observer, same protocol as E09/E11/E18-stageA: disparity = "
                "view-minus-center projected px/view-step over the 36 non-center views; "
                "curve D=a/z+c (b=0, robust soft_l1 f_scale=0.3, family-adaptive depth "
                f"gate {list(cfg['depth_gate'])} mm); dspace_infold = simplified "
                "block D-space median correction refit per fold "
                f"per training reference (2 iterations); block grid {grid_shape(cfg['img_w'], cfg['img_h'], args.block_px)[:2]} over the family "
                f"image {cfg['img_w']}x{cfg['img_h']} (block "
                f"{grid_shape(cfg['img_w'], cfg['img_h'], args.block_px)[2]:.1f}x{grid_shape(cfg['img_w'], cfg['img_h'], args.block_px)[3]:.1f} px). "
                "Mat rows paired directly to roster-frame reference corners "
                f"(Hungarian, acceptance <= {MATCH_TOL_PX} px). "
                f"Frames are the statistical unit (n={len(frames)})."),
        block_px=args.block_px,
        boundaries=("Only roster frames carry SL references; non-roster mat rows are "
                    "coverage loss. References are not truth; cross cells inside the "
                    "reference-chain equivalence band cannot rank observers."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        corner_match_distance_px_max=md_max,
        matched_corners_per_frame={f["key"]: int(len(f["ref_idx"])) for f in frames},
        leftover_nonroster_rows=int(len(leftover)),
        mat_files=int(n_files), mat_rows=n_rows_total,
        fits=fit_report, results=results, paired=paired)
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)

    print(f"\n=== {ds} corner cross table (held-out Z MAE mm / slope mm-per-m) ===")
    for state in ("prefield", "dspace_infold"):
        for rname in ("pnp", "sl"):
            rp = results[f"{state}|{rname}|eval_pnp"]
            rs = results[f"{state}|{rname}|eval_sl"]
            print(f"{state:14s} train={rname:3s} | eval PnP MAE {rp.get('mae', float('nan')):6.3f} "
                  f"slope {rp.get('slope_mm_per_m', float('nan')):6.2f}"
                  f" | eval SL MAE {rs.get('mae', float('nan')):6.3f} "
                  f"slope {rs.get('slope_mm_per_m', float('nan')):6.2f}")
    print(f"\n=== paired dspace - prefield (frame level, {ds}) ===")
    for k, v in paired.items():
        print(f"{k}: mean {v['frame_mean_diff_mm']:+.3f} mm, median "
              f"{v['frame_median_diff_mm']:+.3f}, wins {v['wins']}/{v['n_frames']}, "
              f"p={v['wilcoxon_p']}")
    print("wrote", outdir)


if __name__ == "__main__":
    main()
