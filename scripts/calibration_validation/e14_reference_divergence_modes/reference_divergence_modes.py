# -*- coding: utf-8 -*-
"""E14: PnP-vs-SL reference divergence mode decomposition (dataset 20251222).

The cross cells of the E09-E12 tables (train PnP / eval SL and vice versa) carry a
systematic divergence between the two held-out references. This script localizes the
PATTERN of delta_i = pnp_z_i - sl_z_i (per-corner, held-out frames, fold-specific
train-only K/D/T -- the same reference chain as E09-E12) without adding any fitting
degrees of freedom aimed at removing it:

  1. whole-board mean offset per frame (between-frame component), incl. by-fold spread
     (each fold uses its own train-fitted K/D/T draw);
  2. distance trend: frame mean offset vs frame mean depth (between-frame), and
     within-frame per-corner depth slope;
  3. FOV trend: per-frame and pooled plane fit of the frame-demeaned residual in
     center-view pixel coordinates; radial profile from the principal point;
  4. board-position vs FOV-position discrimination: per-corner-index template (corner
     order == board grid order) vs pooled FOV plane -- per-frame variance explained by
     each template answers whether the residual follows the physical board or the
     camera field (corner index and pixel position are partially collinear here;
     their coupling is reported as a caveat);
  5. variance budget: total = between-frame + within-frame (plane + residual);
  6. cross-cell identity decomposition: for the RAW observer state (model and corner),
     err_cross = zhat - z_eval = (zhat - z_train) + (z_train - z_eval) = res + delta.
     RMS terms and the cross term are reported so the cross-cell error is NOT booked
     wholesale as a reference-chain error: it still contains the observer residual.
     This is an algebraic decomposition, not a causal attribution.

Statistical unit = independent frame (43 common frames; checkerboard/00028 sits in the
fold-0 test roster without production corners -- it is included in the reference-only
analyses 1-5 and flagged as annex). No pointwise p-values.

Reads source assets + E10 raw model npz cache; writes only to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.corner_2x2_half_table import (  # noqa: E402
    CENTER_LOCAL, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR, VIEW_IDX,
    block_ids, corner_disparity, fit_trainfold_field, load_observer, load_references,
)
from scripts.calibration_validation.common.model_2x2_column import load_model_disp, sample_model_D, zhat_from_D  # noqa: E402
from scripts.calibration_validation.common.model_dspace_correction import fit_trainfold_field_1d  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_eval import MIN_VIEWS_CORNER, load_detect_corners  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_strict_eval import NPZ_RAW, fit_one, load_model_disp_subset  # noqa: E402
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs  # noqa: E402

OUT_DEFAULT = 'runs/calibration/20261004_reference_divergence_modes'
E12 = Path('runs/calibration/20261004_image_domain_field')
ANNEX_KEY = "checkerboard/00028"
IMG_CX, IMG_CY = 512.5, 384.5  # MATLAB 1-based center of the 1024 x 768 center view
MIN_CORNERS_FIT = 20


def plane_g(x, y, r):
    """Least-squares r ~ gx*(x-cx) + gy*(y-cy) (no intercept; r is pre-demeaned)."""
    A = np.c_[x - IMG_CX, y - IMG_CY]
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    pred = A @ coef
    return coef[0], coef[1], pred


def frame_stats(ref):
    """Per-frame divergence stats from one reference entry (88-corner board order)."""
    m = ref["valid_mask"] & np.isfinite(ref["pnp_z"]) & np.isfinite(ref["sl_z"])
    n = int(m.sum())
    if n < MIN_CORNERS_FIT:
        return dict(n=n)
    d = ref["pnp_z"][m] - ref["sl_z"][m]
    zc = 0.5 * (ref["pnp_z"][m] + ref["sl_z"][m])
    xy = ref["xy"][m]
    mu = float(d.mean())
    r = d - mu
    zslope = float(np.polyfit(zc - zc.mean(), d, 1)[0] * 1000.0)  # mm per m, within frame
    gx, gy, pred = plane_g(xy[:, 0], xy[:, 1], r)
    resid = r - pred
    return dict(n=n, mu=mu, zbar=float(zc.mean()),
                within_zslope_mm_per_m=zslope,
                gx_mm_per_kpx=float(gx * 1000.0), gy_mm_per_kpx=float(gy * 1000.0),
                plane_rms=float(np.sqrt(np.mean(pred ** 2))),
                resid_rms=float(np.sqrt(np.mean(resid ** 2))),
                within_rms=float(np.sqrt(np.mean(r ** 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    d_in, board, _frames = load_inputs(Path(OBS), Path(SL_DIR), "20251222")
    board = np.asarray(board, float)
    assert board.shape == (88, 3)
    del d_in

    keys_all = sorted(fold_of.keys())
    keys43 = [k for k in keys_all if k != ANNEX_KEY]
    print(f"frames: {len(keys_all)} total, {len(keys43)} common, annex={ANNEX_KEY}", flush=True)

    # ---------------------------------------------------------------- modes 1-5
    rows = {}
    for key in keys_all:
        rows[key] = dict(key=key, fold=fold_of[key], **frame_stats(refs5[(fold_of[key], key)]))
    pf = pd.DataFrame(rows.values()).set_index("key")
    pf.to_csv(outdir / "per_frame.csv")
    pa = pf.loc[keys43].dropna(subset=["mu"])
    print(f"mode frames with enough corners: {len(pa)}/43 (+annex)", flush=True)

    mu = pa["mu"].to_numpy()
    zbar = pa["zbar"].to_numpy()
    folds = pa["fold"].to_numpy()
    dist_slope, dist_intercept = np.polyfit(zbar, mu, 1)
    dist_r = float(np.corrcoef(zbar, mu)[0, 1])

    # pooled frame-demeaned residuals (43 frames); raw deltas kept for the budget
    d_all, draw_all, xy_all, zc_all, idx_all, rad_all = [], [], [], [], [], []
    per_frame_resid = {}
    for key in keys43:
        ref = refs5[(fold_of[key], key)]
        m = ref["valid_mask"] & np.isfinite(ref["pnp_z"]) & np.isfinite(ref["sl_z"])
        if m.sum() < MIN_CORNERS_FIT:
            continue
        dd = ref["pnp_z"][m] - ref["sl_z"][m]
        rr = dd - dd.mean()
        d_all.append(rr)
        draw_all.append(dd)
        xy_all.append(ref["xy"][m])
        zc_all.append(0.5 * (ref["pnp_z"][m] + ref["sl_z"][m]))
        idx_all.append(np.where(m)[0])
        per_frame_resid[key] = (np.where(m)[0], rr)
    r_pool = np.concatenate(d_all)
    xy_pool = np.concatenate(xy_all)
    idx_pool = np.concatenate(idx_all)
    gx_p, gy_p, pred_pool = plane_g(xy_pool[:, 0], xy_pool[:, 1], r_pool)
    rad = np.hypot(xy_pool[:, 0] - IMG_CX, xy_pool[:, 1] - IMG_CY)
    rad_bins = np.linspace(0, rad.max(), 9)
    rad_profile = [float(np.median(r_pool[(rad >= lo) & (rad < hi)]))
                   for lo, hi in zip(rad_bins[:-1], rad_bins[1:])]

    # board-index template vs FOV plane: per-frame variance explained
    template = np.full(88, np.nan)
    for i in range(88):
        vals = r_pool[idx_pool == i]
        if len(vals) >= 10:
            template[i] = np.median(vals)
    vb, vf, coupling = [], [], []
    for key, (cidx, rr) in per_frame_resid.items():
        tb = template[cidx]
        ok = np.isfinite(tb)
        if ok.sum() < MIN_CORNERS_FIT:
            continue
        a_b = float(rr[ok] @ tb[ok] / (tb[ok] @ tb[ok]))
        vb.append(1.0 - np.var(rr[ok] - a_b * tb[ok]) / np.var(rr[ok]))
        ref = refs5[(fold_of[key], key)]
        xy_f = ref["xy"][cidx]
        pred_f = np.c_[xy_f[:, 0] - IMG_CX, xy_f[:, 1] - IMG_CY] @ [gx_p, gy_p]
        vf.append(1.0 - np.var(rr - pred_f) / np.var(rr))
        xb = board[cidx, 0]
        coupling.append(float(np.corrcoef(xb, xy_f[:, 0])[0, 1]))
    vb, vf, coupling = np.asarray(vb), np.asarray(vf), np.asarray(coupling)

    # variance budget (pooled over corners, 43 frames): mean(d^2) = between + within
    n_pool = sum(len(v) for v in d_all)
    tot = float(np.mean(np.concatenate(draw_all) ** 2))
    between = float(np.sum(pa["n"] * pa["mu"] ** 2) / np.sum(pa["n"]))
    within = max(tot - between, 0.0)
    plane_part = float(np.sum(pred_pool ** 2) / n_pool)
    resid_part = max(within - plane_part, 0.0)

    budget = dict(
        total_rms_mm=float(np.sqrt(tot)),
        between_frame_rms_mm=float(np.sqrt(between)),
        within_frame_rms_mm=float(np.sqrt(within)),
        within_plane_rms_mm=float(np.sqrt(max(plane_part, 0.0))),
        within_residual_rms_mm=float(np.sqrt(max(resid_part, 0.0))),
    )

    modes = dict(
        n_frames=int(len(pa)),
        whole_board_offset_mm=dict(
            median=float(np.median(mu)), mad=float(np.median(np.abs(mu - np.median(mu)))),
            min=float(mu.min()), max=float(mu.max()),
            by_fold={f"f{g}": dict(n=int((folds == g).sum()),
                                   median=float(np.median(mu[folds == g])),
                                   mean=float(mu[folds == g].mean())) for g in range(5)},
        ),
        distance_trend=dict(
            between_frame_slope_mm_per_m=float(dist_slope * 1000.0),
            between_frame_intercept_mm=float(dist_intercept),
            between_frame_corr=dist_r,
            within_frame_slope_median_mm_per_m=float(pa["within_zslope_mm_per_m"].median()),
            within_frame_slope_iqr_mm_per_m=[
                float(np.percentile(pa["within_zslope_mm_per_m"], 25)),
                float(np.percentile(pa["within_zslope_mm_per_m"], 75))],
        ),
        fov_trend=dict(
            pooled_gx_mm_per_kpx=float(gx_p * 1000.0),
            pooled_gy_mm_per_kpx=float(gy_p * 1000.0),
            pooled_gx_mm_full_width=float(gx_p * 1024.0),
            pooled_gy_mm_full_height=float(gy_p * 768.0),
            per_frame_gx_median_mm_per_kpx=float(pa["gx_mm_per_kpx"].median()),
            per_frame_gy_median_mm_per_kpx=float(pa["gy_mm_per_kpx"].median()),
            per_frame_gx_same_sign_frac=float(np.mean(np.sign(pa["gx_mm_per_kpx"]) == np.sign(gx_p))),
            per_frame_gy_same_sign_frac=float(np.mean(np.sign(pa["gy_mm_per_kpx"]) == np.sign(gy_p))),
            radial_profile_bins_px=[float(0.5 * (lo + hi)) for lo, hi in zip(rad_bins[:-1], rad_bins[1:])],
            radial_profile_median_mm=rad_profile,
        ),
        board_vs_fov=dict(
            per_frame_var_explained_board_template_median=float(np.median(vb)),
            per_frame_var_explained_fov_plane_median=float(np.median(vf)),
            board_x_vs_pixel_x_corr_median=float(np.median(coupling)),
            template_iqr_mm=float(np.subtract(*np.percentile(template[np.isfinite(template)], [75, 25]))),
            template_absmax_mm=float(np.nanmax(np.abs(template))),
        ),
        variance_budget=budget,
        annex_00028=rows[ANNEX_KEY],
    )

    # ------------------------------------------------------- cross-cell decomposition
    keys_obs, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer loaded (43 boards; disparity anchor {disp_check:.2e})", flush=True)
    disp = load_model_disp(NPZ_RAW)
    frames = []
    for bi, key in enumerate(keys_obs):
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        cost = np.linalg.norm(pts[:, None, :, CENTER_LOCAL] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        r_, c_ = scipy.optimize.linear_sum_assignment(cost)
        perm = c_[np.argsort(r_)]
        frames.append(dict(key=key, fold=fold, pts=pts, perm=perm,
                           D_corner=corner_disparity(pts, uv_offsets),
                           D_model=sample_model_D(disp[key.split("/")[1]], pts[:, :, CENTER_LOCAL])))

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    fits = {}
    for obs in ("model", "corner"):
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                train = [f for f in frames if fold_of[f["key"]] != fold]
                fits[(obs, rname, fold)] = fit_one(train, obs, rname, rcol, fold, ref_of, fold_of)
    print("raw-group curve fits done (2 observers x 2 refs x 5 folds)", flush=True)

    def zhat_reforder(f, obs, rname):
        fit = fits[(obs, rname, f["fold"])]
        if obs == "model":
            z = zhat_from_D(f["D_model"], fit["a"], fit["c"])
        else:
            Dv = f["D_corner"][:, VIEW_IDX]
            nv = np.isfinite(Dv).sum(1)
            Dm = np.where(nv >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
            z = zhat_from_D(Dm, fit["a"], fit["c"])
        out = np.full(88, np.nan)
        out[f["perm"]] = z
        return out

    decomp = {}
    anchor = 0.0
    for obs in ("model", "corner"):
        for tr, ev in (("pnp", "sl"), ("sl", "pnp")):
            res_l, d_l, err_l = [], [], []
            for f in frames:
                ref = refs5[(f["fold"], f["key"])]
                zhat = zhat_reforder(f, obs, tr)
                zt = ref[f"{tr}_z"].astype(float)
                ze = ref[f"{ev}_z"].astype(float)
                m = ref["valid_mask"] & np.isfinite(zhat) & np.isfinite(zt) & np.isfinite(ze)
                res = zhat[m] - zt[m]
                dd = zt[m] - ze[m]
                err = zhat[m] - ze[m]
                anchor = max(anchor, float(np.abs(err - (res + dd)).max()))
                res_l.append(res)
                d_l.append(dd)
                err_l.append(err)
            res = np.concatenate(res_l)
            dd = np.concatenate(d_l)
            err = np.concatenate(err_l)
            decomp[f"{obs}|train_{tr}|eval_{ev}"] = dict(
                n=int(err.size),
                rms_err_cross_mm=float(np.sqrt(np.mean(err ** 2))),
                rms_res_trainref_mm=float(np.sqrt(np.mean(res ** 2))),
                rms_delta_refs_mm=float(np.sqrt(np.mean(dd ** 2))),
                mean_err_mm=float(err.mean()),
                mean_res_mm=float(res.mean()),
                mean_delta_mm=float(dd.mean()),
                cross_term_2mean_res_delta=float(2.0 * np.mean(res * dd)),
                corr_res_delta=float(np.corrcoef(res, dd)[0, 1]),
                share_delta_sq=float(np.mean(dd ** 2) / np.mean(err ** 2)),
                share_res_sq=float(np.mean(res ** 2) / np.mean(err ** 2)),
            )
    print(f"identity anchor: max|err-(res+delta)| = {anchor:.2e}", flush=True)

    # ---------------- corrected-state decomposition (2026-10-04 review fix)
    # The claim "after field correction delta dominates the cross cell" must be COMPUTED,
    # not inferred from comparing corrected MAE with the delta RMS. For each corrected
    # observer state below, e = zhat_corr - z_eval, res = zhat_corr - z_train, and
    # delta = z_train - z_eval (unchanged by the correction); the identity e = res + delta
    # still holds pointwise and MSE(e) = MSE(res) + MSE(delta) + 2E[res*delta].
    # States (all local, no new inference):
    #   corner|E09_dspace        : E09 fold-wise corner field + corrected corner A/C;
    #   model|E11_dspace_own     : E11 scalar block-median field on the model's own
    #                              train-fold D + refit curve;
    #   model|E11_dspace_transfer: corner field view-mean + corner curve on model D;
    #   corner|E12_imgfield_strict / model|E12_imgfield_strict: E12 strict image-domain
    #                              field state (redetected corners, per-fold same-field
    #                              train/test inputs, train-side A/C refit).

    corr_fits = {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        for fold in range(5):
            train = [f for f in frames if fold_of[f["key"]] != fold]
            z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
            xy_tr = np.concatenate([f["pts"][:, :, CENTER_LOCAL] for f in train])
            ok = np.isfinite(z_tr)
            if rname == "sl":
                ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
            D_tr = np.concatenate([f["D_corner"] for f in train])
            off, a, c, n_c, rms_c = fit_trainfold_field(D_tr[ok], z_tr[ok], xy_tr[ok])
            Dm_tr = np.concatenate([f["D_model"] for f in train])
            offm, am, cm, n_m, rms_m = fit_trainfold_field_1d(Dm_tr[ok], z_tr[ok], xy_tr[ok])
            corr_fits[(rname, fold)] = dict(off=off, a=a, c=c, n_corner=n_c, rms_corner=rms_c,
                                            offm=offm, am=am, cm=cm, n_model=n_m, rms_model=rms_m)
    print("corrected dspace fits done (2 refs x 5 folds)", flush=True)

    def zhat_corr_dspace(f, obs, rname, variant):
        cf = corr_fits[(rname, f["fold"])]
        bx, by = block_ids(f["pts"][:, :, CENTER_LOCAL])
        if obs == "corner":
            Dc = f["D_corner"] - cf["off"][bx, by, :]
            Dv = Dc[:, VIEW_IDX]
            nv = np.isfinite(Dv).sum(1)
            with np.errstate(invalid="ignore"):
                Dm = np.where(nv >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
            z = zhat_from_D(Dm, cf["a"], cf["c"])
        elif variant == "own":
            z = zhat_from_D(f["D_model"] - cf["offm"][bx, by], cf["am"], cf["cm"])
        else:  # transfer: corner field view-mean + corner curve
            off_mean = cf["off"][:, :, VIEW_IDX].mean(axis=2)
            z = zhat_from_D(f["D_model"] - off_mean[bx, by], cf["a"], cf["c"])
        out = np.full(88, np.nan)
        out[f["perm"]] = z
        return out

    def decompose_state(zhat_of, tag):
        """zhat_of(f, obs, rname) -> ref-order zhat. Same identity decomposition as raw."""
        out_d, anch = {}, 0.0
        for obs in ("model", "corner"):
            for tr, ev in (("pnp", "sl"), ("sl", "pnp")):
                res_l, d_l, err_l = [], [], []
                for f in frames:
                    ref = refs5[(f["fold"], f["key"])]
                    zhat = zhat_of(f, obs, tr)
                    zt = ref[f"{tr}_z"].astype(float)
                    ze = ref[f"{ev}_z"].astype(float)
                    m = ref["valid_mask"] & np.isfinite(zhat) & np.isfinite(zt) & np.isfinite(ze)
                    res = zhat[m] - zt[m]
                    dd = zt[m] - ze[m]
                    err = zhat[m] - ze[m]
                    anch = max(anch, float(np.abs(err - (res + dd)).max()))
                    res_l.append(res)
                    d_l.append(dd)
                    err_l.append(err)
                res = np.concatenate(res_l)
                dd = np.concatenate(d_l)
                err = np.concatenate(err_l)
                out_d[f"{obs}|{tag}|train_{tr}|eval_{ev}"] = dict(
                    n=int(err.size),
                    rms_err_cross_mm=float(np.sqrt(np.mean(err ** 2))),
                    rms_res_trainref_mm=float(np.sqrt(np.mean(res ** 2))),
                    rms_delta_refs_mm=float(np.sqrt(np.mean(dd ** 2))),
                    mean_err_mm=float(err.mean()),
                    mean_res_mm=float(res.mean()),
                    mean_delta_mm=float(dd.mean()),
                    cross_term_2mean_res_delta=float(2.0 * np.mean(res * dd)),
                    corr_res_delta=float(np.corrcoef(res, dd)[0, 1]),
                    share_delta_sq=float(np.mean(dd ** 2) / np.mean(err ** 2)),
                    share_res_sq=float(np.mean(res ** 2) / np.mean(err ** 2)),
                )
        return out_d, anch

    decomp_corr = {}
    corr_anchor = 0.0
    d_c, a_c = decompose_state(lambda f, obs, tr: zhat_corr_dspace(f, obs, tr, "own"),
                               "E09_dspace(corner)/E11_own(model)")
    # the lambda above is per-observer correct: corner -> corner dspace, model -> own
    decomp_corr.update(d_c)
    corr_anchor = max(corr_anchor, a_c)
    d_t, a_t = decompose_state(
        lambda f, obs, tr: zhat_corr_dspace(f, obs, tr, "transfer")
        if obs == "model" else zhat_reforder(f, obs, tr), "E11_transfer(model only; corner=raw)")
    decomp_corr.update({k: v for k, v in d_t.items() if k.startswith("model|")})
    corr_anchor = max(corr_anchor, a_t)

    # E12 strict image-domain corrected state (redetected corners + warped npz, all local)
    img_ok = True
    try:
        c_te = {b: load_detect_corners(E12 / "detect" / f"e12_detect_{b}.mat")[0]
                for b in ("field_pnp", "field_sl")}
        for b in ("field_pnp", "field_sl"):
            miss = [k for k in keys_obs if k not in c_te[b]]
            if miss:
                raise RuntimeError(f"{b} test-side detection missing: {miss}")
    except Exception as exc:  # assets absent -> skip this state, record why
        print(f"E12 strict image-domain state skipped: {exc}", flush=True)
        img_ok = False

    if img_ok:
        def build_frames_g(corners, disp, keys):
            out_f = []
            for key in keys:
                fold = fold_of[key]
                ref = refs5[(fold, key)]
                pts = corners[key]
                center_pts = pts[:, :, CENTER_LOCAL]
                cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
                cost[~np.isfinite(cost)] = 1e6
                rows_, cols_ = scipy.optimize.linear_sum_assignment(cost)
                out_f.append(dict(
                    key=key, fold=fold, pts=pts, perm=cols_[np.argsort(rows_)],
                    D_corner=corner_disparity(pts, uv_offsets),
                    D_model=sample_model_D(disp[key.split("/")[1]], center_pts)))
            return out_f

        fits_img, frames_img_test = {}, {}
        for b in ("field_pnp", "field_sl"):
            fids43 = [k.split("/")[1] for k in keys_obs]
            disp_te = load_model_disp_subset(E12 / f"npz_{b}", fids43)
            frames_img_test[b] = build_frames_g(c_te[b], disp_te, list(keys_obs))
            for fold in range(5):
                tkeys = [k for k in keys_obs if fold_of[k] != fold]
                c_tr, _why = load_detect_corners(
                    E12 / "detect_strict" / f"e12_detect_cb44tr_f{fold}_{b}.mat")
                have = [k for k in tkeys if k in c_tr]
                d_tr = load_model_disp_subset(E12 / f"npz_cb44tr_f{fold}_{b}",
                                              [k.split("/")[1] for k in have])
                tr_frames = build_frames_g(c_tr, d_tr, have)
                for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
                    fits_img[(b, "model", rname, fold)] = fit_one(tr_frames, "model", rname,
                                                                  rcol, fold, ref_of, fold_of)
                    fits_img[(b, "corner", rname, fold)] = fit_one(tr_frames, "corner", rname,
                                                                   rcol, fold, ref_of, fold_of)
            print(f"E12 strict state loaded: {b} "
                  f"({len(frames_img_test[b])} test frames)", flush=True)

        # field branch matched to the train reference (field_pnp with pnp, field_sl with sl)
        fits_img_m = {}   # (obs, rname, fold) with branch = field_<rname>
        for rname in ("pnp", "sl"):
            for fold in range(5):
                for obs in ("model", "corner"):
                    fits_img_m[(obs, rname, fold)] = fits_img[(f"field_{rname}", obs, rname, fold)]

        def zhat_img(f, obs, rname):
            fit = fits_img_m[(obs, rname, f["fold"])]
            if obs == "model":
                z = zhat_from_D(f["D_model"], fit["a"], fit["c"])
            else:
                Dv = f["D_corner"][:, VIEW_IDX]
                nv = np.isfinite(Dv).sum(1)
                with np.errstate(invalid="ignore"):
                    Dm = np.where(nv >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
                z = zhat_from_D(Dm, fit["a"], fit["c"])
            out = np.full(88, np.nan)
            out[f["perm"]] = z
            return out

        # the decomposition must run over the WARPED-state frames, not the raw ones:
        def decompose_img():
            out_d, anch = {}, 0.0
            for obs in ("model", "corner"):
                for tr, ev in (("pnp", "sl"), ("sl", "pnp")):
                    res_l, d_l, err_l = [], [], []
                    for f in frames_img_test[f"field_{tr}"]:
                        ref = refs5[(f["fold"], f["key"])]
                        zhat = zhat_img(f, obs, tr)
                        zt = ref[f"{tr}_z"].astype(float)
                        ze = ref[f"{ev}_z"].astype(float)
                        m = ref["valid_mask"] & np.isfinite(zhat) & np.isfinite(zt) & np.isfinite(ze)
                        res = zhat[m] - zt[m]
                        dd = zt[m] - ze[m]
                        err = zhat[m] - ze[m]
                        anch = max(anch, float(np.abs(err - (res + dd)).max()))
                        res_l.append(res)
                        d_l.append(dd)
                        err_l.append(err)
                    res = np.concatenate(res_l)
                    dd = np.concatenate(d_l)
                    err = np.concatenate(err_l)
                    out_d[f"{obs}|E12_imgfield_strict|train_{tr}|eval_{ev}"] = dict(
                        n=int(err.size),
                        rms_err_cross_mm=float(np.sqrt(np.mean(err ** 2))),
                        rms_res_trainref_mm=float(np.sqrt(np.mean(res ** 2))),
                        rms_delta_refs_mm=float(np.sqrt(np.mean(dd ** 2))),
                        mean_err_mm=float(err.mean()),
                        mean_res_mm=float(res.mean()),
                        mean_delta_mm=float(dd.mean()),
                        cross_term_2mean_res_delta=float(2.0 * np.mean(res * dd)),
                        corr_res_delta=float(np.corrcoef(res, dd)[0, 1]),
                        share_delta_sq=float(np.mean(dd ** 2) / np.mean(err ** 2)),
                        share_res_sq=float(np.mean(res ** 2) / np.mean(err ** 2)),
                    )
            return out_d, anch

        d_img, a_img = decompose_img()
        decomp_corr.update(d_img)
        corr_anchor = max(corr_anchor, a_img)
    print(f"corrected-state identity anchor: {corr_anchor:.2e}", flush=True)

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    for g in range(5):
        sel = folds == g
        ax.scatter(zbar[sel], mu[sel], s=18, label=f"fold {g}")
    zz = np.linspace(zbar.min(), zbar.max(), 10)
    ax.plot(zz, dist_slope * zz + dist_intercept, "k--", lw=1,
            label=f"OLS {dist_slope * 1000:+.2f} mm/m")
    ax.set_xlabel("frame mean depth (mm)")
    ax.set_ylabel("PnP - SL board mean offset (mm)")
    ax.legend(fontsize=7)
    ax.set_title("whole-board offset vs depth")

    ax = axes[1]
    ax.scatter(pa["gx_mm_per_kpx"], pa["gy_mm_per_kpx"], s=18, c=folds, cmap="tab10")
    ax.scatter([gx_p * 1000], [gy_p * 1000], marker="*", s=120, c="k", label="pooled")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("gx (mm per 1000 px)")
    ax.set_ylabel("gy (mm per 1000 px)")
    ax.set_title("per-frame FOV plane gradient")
    ax.legend(fontsize=7)

    ax = axes[2]
    centers = [0.5 * (lo + hi) for lo, hi in zip(rad_bins[:-1], rad_bins[1:])]
    ax.plot(centers, rad_profile, "o-")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("radius from principal point (px)")
    ax.set_ylabel("median frame-demeaned delta (mm)")
    ax.set_title("radial FOV profile")
    fig.tight_layout()
    fig.savefig(outdir / "e14_offset_distance_fov.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    sc = ax.scatter(board[:, 0], board[:, 1], c=template, cmap="RdBu_r",
                    vmin=-np.nanmax(np.abs(template)), vmax=np.nanmax(np.abs(template)), s=40)
    ax.set_title("board-index template (median frame-demeaned delta, mm)")
    ax.set_xlabel("board x (mm)")
    ax.set_ylabel("board y (mm)")
    fig.colorbar(sc, ax=ax, shrink=0.8)

    ax = axes[1]
    xyc = refs5[(fold_of[keys43[0]], keys43[0])]["xy"]
    sc = ax.scatter(xyc[:, 0], xyc[:, 1], c=template, cmap="RdBu_r",
                    vmin=-np.nanmax(np.abs(template)), vmax=np.nanmax(np.abs(template)), s=40)
    ax.set_title("same template in FOV pixels (frame 0 pose)")
    ax.set_xlabel("x (px, MATLAB 1-based)")
    ax.set_ylabel("y (px)")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, shrink=0.8)

    ax = axes[2]
    labels = ["total", "between\nframes", "within\nframes", "within:\nFOV plane", "within:\nresidual"]
    vals = [budget["total_rms_mm"], budget["between_frame_rms_mm"], budget["within_frame_rms_mm"],
            budget["within_plane_rms_mm"], budget["within_residual_rms_mm"]]
    ax.bar(labels, vals, color=["0.4", "tab:blue", "tab:orange", "tab:green", "tab:red"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("RMS (mm)")
    ax.set_title("delta variance budget")
    fig.tight_layout()
    fig.savefig(outdir / "e14_template_budget.png", dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------------- summary
    summary = dict(
        method=("E14 reference divergence mode decomposition: delta = pnp_z - sl_z per corner "
                "on held-out frames under each fold's train-only K/D/T reference chain. Modes: "
                "whole-board offset, distance trend (between/within frame), FOV plane + radial "
                "profile, board-index template vs FOV plane per-frame variance explained, "
                "variance budget, and cross-cell identity decomposition err = res + delta. "
                "The decomposition is computed for the RAW observer state AND for corrected "
                "states (E09 corner dspace, E11 model dspace own/transfer, E12 strict "
                "image-domain field, all local refits of field+A/C on train folds only): "
                "MSE(e) = MSE(res) + MSE(delta) + 2E[res*delta] with delta unchanged by "
                "correction. Algebraic decomposition only; the observer residual still "
                "contains unlocated physical error, so the delta term must not be booked "
                "wholesale as a reference-chain error. Frame = statistical unit (n=43; "
                "00028 annex)."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        identity_anchor_max_abs=anchor,
        corrected_identity_anchor_max_abs=corr_anchor,
        modes=modes,
        cross_cell_decomposition=decomp,
        cross_cell_decomposition_corrected=decomp_corr,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== E14 modes (delta = PnP - SL, 43 frames) ===")
    mo = modes
    print(f"whole-board offset: median {mo['whole_board_offset_mm']['median']:+.3f} mm, "
          f"range [{mo['whole_board_offset_mm']['min']:+.2f}, {mo['whole_board_offset_mm']['max']:+.2f}]")
    for g, v in mo["whole_board_offset_mm"]["by_fold"].items():
        print(f"  {g}: n={v['n']} median {v['median']:+.3f}")
    print(f"distance trend between-frame: {mo['distance_trend']['between_frame_slope_mm_per_m']:+.2f} mm/m "
          f"(r={mo['distance_trend']['between_frame_corr']:+.2f}); "
          f"within-frame slope median {mo['distance_trend']['within_frame_slope_median_mm_per_m']:+.2f} mm/m")
    print(f"FOV pooled plane: gx {mo['fov_trend']['pooled_gx_mm_per_kpx']:+.2f} mm/kpx "
          f"({mo['fov_trend']['pooled_gx_mm_full_width']:+.2f} mm full width), "
          f"gy {mo['fov_trend']['pooled_gy_mm_per_kpx']:+.2f} mm/kpx; "
          f"sign stability gx {mo['fov_trend']['per_frame_gx_same_sign_frac']:.2f} "
          f"gy {mo['fov_trend']['per_frame_gy_same_sign_frac']:.2f}")
    print(f"board template: IQR {mo['board_vs_fov']['template_iqr_mm']:.2f} mm, "
          f"|max| {mo['board_vs_fov']['template_absmax_mm']:.2f} mm; "
          f"per-frame var explained board {mo['board_vs_fov']['per_frame_var_explained_board_template_median']:.2f} "
          f"vs FOV plane {mo['board_vs_fov']['per_frame_var_explained_fov_plane_median']:.2f} "
          f"(board-x~pixel-x corr {mo['board_vs_fov']['board_x_vs_pixel_x_corr_median']:+.2f})")
    print(f"variance budget (RMS mm): {budget}")
    print("\n=== cross-cell identity decomposition (raw state) ===")
    for k, v in decomp.items():
        print(f"{k}: RMS err {v['rms_err_cross_mm']:.3f} = res {v['rms_res_trainref_mm']:.3f} "
              f"+ delta {v['rms_delta_refs_mm']:.3f} (cross {v['cross_term_2mean_res_delta']:+.2f}, "
              f"corr {v['corr_res_delta']:+.2f})")
    print("\n=== cross-cell identity decomposition (corrected states; MSE shares) ===")
    for k, v in decomp_corr.items():
        print(f"{k}: RMS err {v['rms_err_cross_mm']:.3f}; MSE shares res "
              f"{v['share_res_sq']:.3f} / delta {v['share_delta_sq']:.3f} "
              f"(rms res {v['rms_res_trainref_mm']:.3f}, rms delta {v['rms_delta_refs_mm']:.3f}, "
              f"cross {v['cross_term_2mean_res_delta']:+.2f}, corr {v['corr_res_delta']:+.2f})")


if __name__ == "__main__":
    main()
