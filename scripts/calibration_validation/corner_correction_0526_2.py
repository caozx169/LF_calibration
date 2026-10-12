# -*- coding: utf-8 -*- noqa
"""E18 work-3 stage A: corner-observer correction comparison on dataset 20260526_2
(the first non-1222 family; 65MP 9x9, 50mm lens, 25 paired frames).

Reuses the 1222 corner pipeline (corner_2x2_half_table) with family config:
- same 81x768x1024 stacks, 37-view circle (center local 18), 88-corner board,
  nominal pitch 25 mm (SL long-span 25.053 mm -- separate observation, not a
  scale correction)
- per-fold train-only K/D/T from extrinsic_verified models.json
  (train_radial2 / interleaved5, 5 folds, 25 frames)
- depth gate widened to [650, 1450] mm (0526_2 SL depths span 720..1279 mm)
- observer corners from the production field_calib_assets/field_calibration.mat
  (32 boards; only the 25 roster frames carry SL references -- 7 boards are
  coverage loss for this experiment)

States: prefield (raw) and dspace_infold (输出域折内D空间校正, same simplified
block-median protocol as E09/E11 -- NOT the production GA chain). Curves fit on
TRAIN folds only, per (state, train reference, fold); held-out evaluation against
BOTH references (cross table), plus frame-level paired stats (n=25 frames is the
statistical unit).

Writes only to --out. No MATLAB, no model inference, no file mutation outside --out.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corner_2x2_half_table as C  # noqa: E402

DATASET = "20260526_2"
FIELD_CAL = r"D:\BBNC\Dataset\20260526_2\field_calib_assets\field_calibration.mat"
MODELS = r"tmp\calibration\20260930_all_sl\20260526_2\extrinsic_verified\models.json"
OBS = r"tmp\calibration\20260930_all_sl\camera_observations.json"
SL_DIR = r"tmp\calibration\20260930_all_sl\20260526_2\sl_native"
DEPTH_GATE = (650.0, 1450.0)
EXPECTED_MAE = 2.398  # 0526_2 protocol frame-equal Z MAE (all-SL extrinsic table)


def load_observer_family(field_cal_path):
    """Family-general version of load_observer: all boards in the mat, keys from
    valid_files_path stems; disparity implementation validated against the mat's
    own norm_disparitys."""
    fc = sio.loadmat(field_cal_path, squeeze_me=False)
    im = fc["impts2d_valid"].astype(float)          # (32*88, 2, 37)
    uv_offsets = fc["uv_offsets"].astype(float)     # (37,2) [dv, du]
    assert abs(uv_offsets[C.CENTER_LOCAL]).max() == 0
    vfp = [str(x[0]) for x in fc["valid_files_path"].ravel()]
    keys = ["checker_remap/" + Path(p).stem for p in vfp]
    n_boards = len(keys)
    boards = im[: n_boards * 88].reshape(n_boards, 88, 2, 37)
    nd = fc["norm_disparitys"].astype(float)[:, : n_boards * 88].T
    ndv = fc["norm_disparitys_valid"].astype(bool)[:, : n_boards * 88].T
    mine = C.compute_D(im[: n_boards * 88], uv_offsets)
    m = ndv & np.isfinite(nd) & np.isfinite(mine)
    max_diff = float(np.abs(mine[m] - nd[m]).max())
    return keys, boards, uv_offsets, max_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"tmp\calibration\20261005_0526_2_corner_field")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # family config into the shared module (globals are read at call time)
    C.DATASET = DATASET
    C.DEPTH_GATE = DEPTH_GATE

    refs5, fold_of, sanity = C.load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: frame-equal test Z MAE = {sanity:.3f} mm "
          f"(expect ~{EXPECTED_MAE})", flush=True)

    keys_all, boards, uv_offsets, disp_check = load_observer_family(FIELD_CAL)
    print(f"observer: {len(keys_all)} boards in mat; disparity check max|diff| = "
          f"{disp_check:.2e}", flush=True)

    # data-driven init for the robust curve fit (module globals feed fit_curve)
    D_all = C.compute_D(boards.reshape(-1, 2, 37), uv_offsets)
    Dv = D_all[:, C.VIEW_IDX].ravel()
    Dv = Dv[np.isfinite(Dv)]
    a0 = float(np.median(np.abs(Dv))) * 1000.0  # order-of-magnitude init
    C.STORED_A_LEGACY = -a0
    C.STORED_C_LEGACY = 1.0
    print(f"curve init: a0={-a0:.1f}", flush=True)

    # pair observer boards to roster frames (only roster frames have references)
    frames = []
    dropped = []
    for bi, key in enumerate(keys_all):
        if key not in fold_of:
            dropped.append(key)
            continue
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        cost = np.linalg.norm(pts[:, None, :, C.CENTER_LOCAL] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        perm = cols[np.argsort(rows)]
        frames.append(dict(key=key, fold=fold, pts=pts, perm=perm,
                           match_med=float(np.median(cost[rows, cols])),
                           match_max=float(cost[rows, cols].max())))
    md_max = max(f["match_max"] for f in frames)
    print(f"paired frames: {len(frames)}/{len(keys_all)} (dropped {len(dropped)}: "
          f"{[d.split('/')[-1] for d in dropped]}); max corner match {md_max:.3f} px",
          flush=True)

    for f in frames:
        f["D_prefield"] = C.corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, C.CENTER_LOCAL]

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- fits: per (state, train reference, fold), train only
    fits = {}
    for state in ("prefield", "dspace_infold"):
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                train = [f for f in frames if fold_of[f["key"]] != fold]
                D_tr = np.concatenate([f["D_prefield"] for f in train])
                z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
                xy_tr = np.concatenate([f["xy_center"] for f in train])
                ok = np.isfinite(z_tr)
                if rname == "sl":
                    ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
                if state == "dspace_infold":
                    off, a, c, n, rms = C.fit_trainfold_field(D_tr[ok], z_tr[ok], xy_tr[ok])
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n, rms=rms, offset=off)
                else:
                    a, c, n, rms = C.fit_curve(np.repeat(z_tr[ok], 37), D_tr[ok].ravel())
                    fits[(state, rname, fold)] = dict(a=a, c=c, n=n, rms=rms, offset=None)
        print(f"fits done: {state}", flush=True)

    for f in frames:
        bx, by = C.block_ids(f["xy_center"])
        for rname in ("pnp", "sl"):
            off = fits[("dspace_infold", rname, f["fold"])]["offset"]
            Dc = f["D_prefield"].copy()
            for i in range(88):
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
        print(f"eval done: {state}", flush=True)

    pf = pd.DataFrame(per_frame)
    pf.to_csv(outdir / "per_frame_metrics.csv", index=False)

    # frame-level paired comparison dspace vs prefield (same train/eval ref)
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
        dataset=DATASET, family="65MP 9x9 50mm lens",
        method=("Corner observer on 0526_2, same protocol as E09/E11: disparity = "
                "view-minus-center projected px/view-step over the 36 non-center views; "
                "curve D=a/z+c (b=0, robust soft_l1 f_scale=0.3, depth gate "
                "[650,1450] mm for this family); dspace_infold = simplified 4x3-block "
                "D-space median correction refit per fold per training reference "
                "(2 iterations). Frames are the statistical unit (n=25)."),
        boundaries=("Only 25/32 mat boards carry SL references (roster frames); "
                    "references are not truth; cross cells inside the reference-chain "
                    "equivalence band (~10 mm/m per 1% scale) cannot rank observers."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        corner_match_distance_px_max=md_max,
        dropped_boards=[d.split("/")[-1] for d in dropped],
        fits=fit_report, results=results, paired=paired)
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)

    print("\n=== 0526_2 corner cross table (held-out Z MAE mm / slope mm-per-m) ===")
    for state in ("prefield", "dspace_infold"):
        for rname in ("pnp", "sl"):
            rp = results[f"{state}|{rname}|eval_pnp"]
            rs = results[f"{state}|{rname}|eval_sl"]
            print(f"{state:14s} train={rname:3s} | eval PnP MAE {rp.get('mae', float('nan')):6.3f} "
                  f"slope {rp.get('slope_mm_per_m', float('nan')):6.2f}"
                  f" | eval SL MAE {rs.get('mae', float('nan')):6.3f} "
                  f"slope {rs.get('slope_mm_per_m', float('nan')):6.2f}")
    print("\n=== paired dspace - prefield (frame level) ===")
    for k, v in paired.items():
        print(f"{k}: mean {v['frame_mean_diff_mm']:+.3f} mm, median "
              f"{v['frame_median_diff_mm']:+.3f}, wins {v['wins']}/{v['n_frames']}, "
              f"p={v['wilcoxon_p']}")
    print("wrote", outdir)


if __name__ == "__main__":
    main()
