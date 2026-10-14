# -*- coding: utf-8 -*-
"""E11: in-fold D-space correction on MODEL (V6) disparity output, dataset 20251222.

Two correction variants, both inside the E10 protocol (same 43-frame common eval set,
fold roster, corner correspondence, A/C refit on TRAIN frames only):

- model_dspace_transfer: apply the CORNER-trained dspace package (per-fold per-reference
  4x3x37 block-median offsets, refit here exactly as the corner half-table did) to the
  model's single dense D per corner. The corner pipeline converts z from the view-mean
  corrected D, so the equivalent aggregate correction is the view-mean offset over the
  36 non-center views: D_corr = D_model - mean_v(off[bx,by,v]); z = a_corner/(D_corr - c_corner).
  Answers: is the spatial residual structure shared between observers?
- model_dspace_own: fit the same 2-iteration block-median correction on the model's own
  train-fold D (one value per corner -> 4x3 block offsets, no view axis), then refit the
  curve on corrected D. Answers: does the model output itself carry a correctable
  in-fold spatial residual, and how big is the gain compared with the corner observer?

Control variants (task A, 2026-10-04) to decompose field vs curve contributions:

- curve_only: no spatial correction; apply only the corner package curve (a_corner,
  c_corner) to the RAW model D. Isolates the A/C-mismatch contribution.
- transfer_field_refit_model_curve: keep the corner-trained field (view-mean aggregate
  as in model_dspace_transfer) but refit the curve on the CORRECTED MODEL train D of the
  same fold; apply field+new curve to test. Isolates whether matching A/C to the model
  (not re-fitting the field) already reaches the model_dspace_own level.

Anchor: the corner dspace refit is applied back to corner D and compared against the
half-table parquet z_dspace_infold_* columns (must reproduce to ~1e-6).

Effect sizes are reported at frame level (n=43): per-frame MAE diff mean/median, win
counts, frame-level Wilcoxon. Point-wise Wilcoxon p over 3784 correlated corners is NOT
an experiment-level significance and is not used.

Reads source assets + downloaded npz predictions; writes only to --out.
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
    block_ids, corner_disparity, fit_curve, fit_trainfold_field, grouped_mae,
    load_observer, load_references, metrics_of,
)
from scripts.calibration_validation.common.model_2x2_column import (  # noqa: E402
    NPZ_DIR, load_model_disp, sample_model_D, zhat_from_D,
)


def fit_trainfold_field_1d(D, z, xy_center, n_iter=2, min_samples=10):
    """Block-median D-space correction for a single D value per corner.
    Returns off (4,3) in D units (subtract as D_corr = D - off[bx,by]), final curve."""
    off = np.zeros((4, 3))
    bx, by = block_ids(xy_center)
    Dc = D.copy()
    for _ in range(n_iter):
        a, c, _, _ = fit_curve(z, Dc)
        resid = Dc - (a / z + c)
        for bxi in range(4):
            for byi in range(3):
                sel = (bx == bxi) & (by == byi)
                r = resid[sel]
                r = r[np.isfinite(r)]
                d = float(np.median(r)) if r.size >= min_samples else 0.0
                off[bxi, byi] += d
                Dc[sel] -= d
    a, c, n, rms = fit_curve(z, Dc)
    return off, a, c, n, rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(NPZ_DIR))
    ap.add_argument("--out", default='runs/calibration/20261002_model_dspace_correction')
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- inputs identical to E10
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: frame-equal test Z MAE = {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards; disparity vs mat max|diff| = {disp_check:.2e}", flush=True)

    frames = []
    for bi, key in enumerate(keys43):
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        cost = np.linalg.norm(pts[:, None, :, CENTER_LOCAL] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        frames.append(dict(key=key, fold=fold, pts=pts, perm=cols[np.argsort(rows)]))
    for f in frames:
        f["D_prefield"] = corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, CENTER_LOCAL]
    disp_maps = load_model_disp(Path(args.npz))
    for f in frames:
        f["D_model"] = sample_model_D(disp_maps[f["key"].split("/")[1]], f["xy_center"])

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    def train_stack(rname, rcol, fold, get_D):
        train = [f for f in frames if fold_of[f["key"]] != fold]
        D_tr = np.concatenate([get_D(f) for f in train])
        z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
        xy_tr = np.concatenate([f["xy_center"] for f in train])
        ok = np.isfinite(z_tr)
        if rname == "sl":
            ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
        return D_tr[ok], z_tr[ok], xy_tr[ok]

    # ---------------- fits per (variant, train reference, fold)
    corner_fits, own_fits, plain_fits, refit_fits = {}, {}, {}, {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        for fold in range(5):
            D_tr, z_tr, xy_tr = train_stack(rname, rcol, fold, lambda f: f["D_prefield"])
            off, a, c, n, rms = fit_trainfold_field(D_tr, z_tr, xy_tr)
            corner_fits[(rname, fold)] = dict(offset=off, a=a, c=c, n=n, rms=rms)
            Dm_tr, zm_tr, xym_tr = train_stack(rname, rcol, fold, lambda f: f["D_model"])
            offm, am, cm, nm, rmsm = fit_trainfold_field_1d(Dm_tr, zm_tr, xym_tr)
            own_fits[(rname, fold)] = dict(offset=offm, a=am, c=cm, n=nm, rms=rmsm)
            a0, c0, n0, rms0 = fit_curve(zm_tr, Dm_tr)
            plain_fits[(rname, fold)] = dict(a=a0, c=c0, n=n0, rms=rms0)
            # A2 control: corner field applied to model train D, curve refit on it
            off_mean = off[:, :, VIEW_IDX].mean(axis=2)  # (4,3)
            bx, by = block_ids(xym_tr)
            Dm_corr = Dm_tr - np.array([off_mean[bx[i], by[i]] for i in range(len(Dm_tr))])
            a2, c2, n2, rms2 = fit_curve(zm_tr, Dm_corr)
            refit_fits[(rname, fold)] = dict(a=a2, c=c2, n=n2, rms=rms2)
        print(f"fits done: {rname}", flush=True)

    # ---------------- anchor: corner dspace refit must reproduce the half-table parquet
    corner_pc = pd.read_parquet('runs/calibration/20260930_corner_2x2_half_table/per_corner.parquet')
    anchor = 0.0
    for f in frames:
        bx, by = block_ids(f["xy_center"])
        sub = corner_pc[corner_pc["key"] == f["key"]].set_index("corner_ref_index")
        for rname in ("pnp", "sl"):
            fit = corner_fits[(rname, f["fold"])]
            Dc = f["D_prefield"].copy()
            for i in range(88):
                Dc[i] -= fit["offset"][bx[i], by[i]]
            Dv = Dc[:, VIEW_IDX]
            nv = np.isfinite(Dv).sum(1)
            Dm = np.where(nv >= 18, np.nanmean(Dv, axis=1), np.nan)
            z = zhat_from_D(Dm, fit["a"], fit["c"])
            zref = sub[f"z_dspace_infold_{rname}"].loc[list(f["perm"])].to_numpy()
            m = np.isfinite(z) & np.isfinite(zref)
            anchor = max(anchor, float(np.abs(z[m] - zref[m]).max()))
    print(f"anchor: corner dspace refit vs half-table parquet max|dz| = {anchor:.2e}", flush=True)

    # ---------------- model z per state
    def zhat_model_state(f, rname, state):
        bx, by = block_ids(f["xy_center"])
        if state == "model_prefield":
            fit = plain_fits[(rname, f["fold"])]
            return zhat_from_D(f["D_model"], fit["a"], fit["c"])
        if state == "curve_only":
            fit = corner_fits[(rname, f["fold"])]
            return zhat_from_D(f["D_model"], fit["a"], fit["c"])
        if state == "model_dspace_transfer":
            fit = corner_fits[(rname, f["fold"])]
            off_mean = fit["offset"][:, :, VIEW_IDX].mean(axis=2)  # (4,3)
            Dcorr = f["D_model"] - np.array([off_mean[bx[i], by[i]] for i in range(88)])
            return zhat_from_D(Dcorr, fit["a"], fit["c"])
        if state == "transfer_field_refit_model_curve":
            fit_c = corner_fits[(rname, f["fold"])]
            fit_r = refit_fits[(rname, f["fold"])]
            off_mean = fit_c["offset"][:, :, VIEW_IDX].mean(axis=2)
            Dcorr = f["D_model"] - np.array([off_mean[bx[i], by[i]] for i in range(88)])
            return zhat_from_D(Dcorr, fit_r["a"], fit_r["c"])
        if state == "model_dspace_own":
            fit = own_fits[(rname, f["fold"])]
            Dcorr = f["D_model"] - np.array([fit["offset"][bx[i], by[i]] for i in range(88)])
            return zhat_from_D(Dcorr, fit["a"], fit["c"])
        raise ValueError(state)

    def zhat_corner_dspace(f, rname):
        sub = corner_pc[corner_pc["key"] == f["key"]].set_index("corner_ref_index")
        return sub[f"z_dspace_infold_{rname}"].loc[list(f["perm"])].to_numpy()

    # ---------------- cross evaluation
    states = ("model_prefield", "curve_only", "model_dspace_transfer",
              "transfer_field_refit_model_curve", "model_dspace_own")
    results, per_frame_rows = {}, []
    zstore = {}
    for state in states:
        for rname in ("pnp", "sl"):
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                zs, zr, xs = [], [], []
                for f in frames:
                    fold = f["fold"]
                    z = zhat_model_state(f, rname, state)
                    zr_f = ref_of(f, fold, ecol)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                    zs.append(z)
                    zr.append(zr_f)
                    xs.append(refs5[(fold, f["key"])]["xy"][f["perm"], 0])
                    m2 = np.isfinite(z) & np.isfinite(zr_f)
                    per_frame_rows.append(dict(key=f["key"], fold=fold, state=state,
                                               train_ref=rname, eval_ref=ename, n=int(m2.sum()),
                                               mae=float(np.mean(np.abs(z[m2] - zr_f[m2])))))
                zs, zr, xs = np.concatenate(zs), np.concatenate(zr), np.concatenate(xs)
                zstore[(state, rname, ename)] = (zs, zr)
                met = metrics_of(zr, zs)
                met["mae_by_z_third"] = grouped_mae(zr, zs, zr)
                met["mae_by_x_third"] = grouped_mae(zr, zs, xs)
                results[f"{state}|{rname}|{ename}"] = met
        print(f"eval done: {state}", flush=True)

    # corner dspace reference rows (from parquet, for comparison only)
    corner_dspace_mae = {}
    for rname in ("pnp", "sl"):
        for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
            zs, zr = [], []
            for f in frames:
                fold = f["fold"]
                z = zhat_corner_dspace(f, rname)
                zr_f = ref_of(f, fold, ecol)
                if ename == "eval_sl":
                    zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                zs.append(z)
                zr.append(zr_f)
            corner_dspace_mae[f"corner_dspace_infold|{rname}|{ename}"] = metrics_of(
                np.concatenate(zr), np.concatenate(zs))

    # ---------------- frame-level paired comparisons (unit = frame, n=43)
    pf = pd.DataFrame(per_frame_rows)

    def frame_compare(state_a, state_b, rname, ename):
        """per-frame MAE diff a - b (negative = a better)."""
        a = pf[(pf.state == state_a) & (pf.train_ref == rname) & (pf.eval_ref == ename)].set_index("key")["mae"]
        b = pf[(pf.state == state_b) & (pf.train_ref == rname) & (pf.eval_ref == ename)].set_index("key")["mae"]
        d = (a - b).dropna()
        return dict(n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                    a_wins=int((d < 0).sum()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue))

    def point_compare(state_a, state_b, rname, ename):
        """pointwise |dz| diff a - b plus predicted-depth diff; effect sizes only."""
        za, zr = zstore[(state_a, rname, ename)]
        zb, _ = zstore[(state_b, rname, ename)]
        m = np.isfinite(za) & np.isfinite(zb) & np.isfinite(zr)
        da = np.abs(za[m] - zr[m]) - np.abs(zb[m] - zr[m])
        return dict(n=int(m.sum()), diff_median=float(np.median(da)),
                    diff_abs_median=float(np.median(np.abs(da))),
                    pred_depth_absdiff_median=float(np.median(np.abs(za[m] - zb[m]))))

    compares = {}
    corr_states = ("curve_only", "model_dspace_transfer",
                   "transfer_field_refit_model_curve", "model_dspace_own")
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            tag = f"{rname}|{ename}"
            for state in corr_states:
                compares[f"{state} - model_prefield | {tag}"] = dict(
                    frame=frame_compare(state, "model_prefield", rname, ename),
                    point=point_compare(state, "model_prefield", rname, ename))
                compares[f"{state} - corner_dspace | {tag}"] = dict(frame=None, point=None)
            # decomposition: field contribution at fixed corner curve, and curve-matching
            compares["model_dspace_transfer - curve_only | " + tag] = dict(
                frame=frame_compare("model_dspace_transfer", "curve_only", rname, ename),
                point=point_compare("model_dspace_transfer", "curve_only", rname, ename))
            compares["transfer_field_refit_model_curve - model_dspace_transfer | " + tag] = dict(
                frame=frame_compare("transfer_field_refit_model_curve", "model_dspace_transfer", rname, ename),
                point=point_compare("transfer_field_refit_model_curve", "model_dspace_transfer", rname, ename))
            compares["model_dspace_own - transfer_field_refit_model_curve | " + tag] = dict(
                frame=frame_compare("model_dspace_own", "transfer_field_refit_model_curve", rname, ename),
                point=point_compare("model_dspace_own", "transfer_field_refit_model_curve", rname, ename))
    # corner_dspace frame rows live in the half-table csv, not in pf
    corner_pf = pd.read_csv('runs/calibration/20260930_corner_2x2_half_table/per_frame_metrics.csv')
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            tag = f"{rname}|{ename}"
            cref = corner_pf[(corner_pf.state == "dspace_infold") &
                             (corner_pf.train_ref == rname) &
                             (corner_pf.eval_ref == ename)].set_index("key")["mae"]
            for state in corr_states:
                a = pf[(pf.state == state) & (pf.train_ref == rname) & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (a - cref).dropna()
                compares[f"{state} - corner_dspace | {tag}"]["frame"] = dict(
                    n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                    a_wins=int((d < 0).sum()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue))

    # ---------------- offset magnitudes
    offsets = {}
    for rname in ("pnp", "sl"):
        for fold in range(5):
            offc = corner_fits[(rname, fold)]["offset"][:, :, VIEW_IDX].mean(axis=2)
            offm = own_fits[(rname, fold)]["offset"]
            offsets[f"{rname}|fold{fold}"] = dict(
                corner_viewmean_abs_median=float(np.median(np.abs(offc))),
                corner_viewmean_abs_max=float(np.abs(offc).max()),
                model_own_abs_median=float(np.median(np.abs(offm))),
                model_own_abs_max=float(np.abs(offm).max()))

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    short = {"model_prefield": "pre", "curve_only": "curve",
             "model_dspace_transfer": "transfer", "transfer_field_refit_model_curve": "tf+refit",
             "model_dspace_own": "own"}
    for ax, ename in zip(axes, ("eval_pnp", "eval_sl")):
        labels, vals = [], []
        for state in states:
            for rname in ("pnp", "sl"):
                labels.append(f"{short[state]}\n{rname}")
                vals.append(results[f"{state}|{rname}|{ename}"]["mae"])
        for rname in ("pnp", "sl"):
            labels.append(f"corner\ndspace {rname}")
            vals.append(corner_dspace_mae[f"corner_dspace_infold|{rname}|{ename}"]["mae"])
        bars = ax.bar(range(len(vals)), vals)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(vals)), labels, fontsize=8)
        ax.set_title(f"held-out Z MAE ({ename})")
        ax.set_ylabel("mm")
    fig.tight_layout()
    fig.savefig(outdir / "dspace_states_mae.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, state in zip(axes.ravel(), corr_states):
        for rname, ename, marker in (("pnp", "eval_pnp", "."), ("sl", "eval_sl", "x")):
            cmp_ = compares[f"{state} - model_prefield | {rname}|{ename}"]["frame"]
            a = pf[(pf.state == state) & (pf.train_ref == rname) & (pf.eval_ref == ename)].set_index("key")["mae"]
            b = pf[(pf.state == "model_prefield") & (pf.train_ref == rname) & (pf.eval_ref == ename)].set_index("key")["mae"]
            d = (a - b).dropna()
            ax.plot(np.full(len(d), 0 if rname == "pnp" else 1), sorted(d), marker, ms=5,
                    label=f"{rname}/{ename} (median {cmp_['median']:+.2f})")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([0, 1], ["pnp/pnp", "sl/sl"])
        ax.set_ylabel("per-frame MAE diff vs model_prefield (mm)")
        ax.set_title(short[state])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "frame_diff_vs_prefield.png", dpi=120)
    plt.close(fig)

    pf.to_csv(outdir / "per_frame_dspace.csv", index=False)

    # ---------------- summary
    fit_report = {}
    for rname in ("pnp", "sl"):
        fit_report[f"model_dspace_own|{rname}"] = [
            dict(fold=fold, a=own_fits[(rname, fold)]["a"], c=own_fits[(rname, fold)]["c"],
                 a_legacy=-own_fits[(rname, fold)]["a"], c_legacy=-own_fits[(rname, fold)]["c"],
                 n_samples=own_fits[(rname, fold)]["n"],
                 train_robust_rms=own_fits[(rname, fold)]["rms"]) for fold in range(5)]
        fit_report[f"model_dspace_transfer(corner_package)|{rname}"] = [
            dict(fold=fold, a=corner_fits[(rname, fold)]["a"], c=corner_fits[(rname, fold)]["c"],
                 a_legacy=-corner_fits[(rname, fold)]["a"], c_legacy=-corner_fits[(rname, fold)]["c"],
                 n_samples=corner_fits[(rname, fold)]["n"],
                 train_robust_rms=corner_fits[(rname, fold)]["rms"]) for fold in range(5)]
        fit_report[f"transfer_field_refit_model_curve|{rname}"] = [
            dict(fold=fold, a=refit_fits[(rname, fold)]["a"], c=refit_fits[(rname, fold)]["c"],
                 a_legacy=-refit_fits[(rname, fold)]["a"], c_legacy=-refit_fits[(rname, fold)]["c"],
                 n_samples=refit_fits[(rname, fold)]["n"],
                 train_robust_rms=refit_fits[(rname, fold)]["rms"]) for fold in range(5)]

    # external cross-check values (Codex ad-hoc recomputation on the same assets,
    # 2026-10-04, handed over as reproduction clues -- verified here, not targets)
    codex_clues = {
        "curve_only": {"pnp|eval_pnp": 12.7390, "pnp|eval_sl": 13.9550,
                       "sl|eval_pnp": 14.3359, "sl|eval_sl": 12.8714},
        "transfer_field_refit_model_curve": {"pnp|eval_pnp": 6.8109, "pnp|eval_sl": 9.6435,
                                             "sl|eval_pnp": 9.0572, "sl|eval_sl": 6.8174},
    }
    clue_check = {}
    for state, clues in codex_clues.items():
        for tag, clue in clues.items():
            rname, ename = tag.split("|")
            got = results[f"{state}|{rname}|{ename}"]["mae"]
            clue_check[f"{state}|{tag}"] = dict(clue=clue, ours=got, abs_diff=abs(got - clue))
    max_clue_diff = max(v["abs_diff"] for v in clue_check.values())
    print(f"codex clue cross-check: max|diff| = {max_clue_diff:.4f} mm", flush=True)
    summary = dict(
        method=("E11: in-fold D-space correction on V6 model disparity (prefield stacks, E10 protocol). "
                "model_dspace_transfer = corner-trained 4x3x37 block-median offsets aggregated to the "
                "view-mean over the 36 non-center views + corner package curve (a,c); "
                "model_dspace_own = same 2-iteration block-median scheme fit on the model's own "
                "train-fold D (4x3 blocks, one D value per corner) with its own refit curve; "
                "curve_only = corner package curve applied to RAW model D (no spatial correction); "
                "transfer_field_refit_model_curve = corner field aggregate applied to model D with "
                "the curve refit on the corrected model train D of the same fold. "
                "All fits per (train reference, fold), train frames only; eval on the 43-frame "
                "common set against both references. Effect sizes at frame level (n=43); point-wise "
                "Wilcoxon over correlated corners not used."),
        boundaries=("Correction targets are fit against each training reference, so each variant "
                    "partially absorbs that reference's spatial bias; transfer-vs-own separates "
                    "shared spatial residual from observer-specific residual. Does not adjudicate "
                    "K/board/SL scale. Model column remains prefield; image-domain in-fold field "
                    "is a separate later experiment. Gains are measured on this dataset/protocol/"
                    "reference only; no extrapolation to other sessions, natural scenes or sphere "
                    "evaluation."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        corner_dspace_refit_anchor_max_abs_diff=anchor,
        codex_clue_crosscheck=clue_check,
        offset_magnitudes=offsets,
        fits=fit_report,
        results=results,
        corner_dspace_reference=corner_dspace_mae,
        compares=compares,
        coverage=dict(common_eval_frames=43, corner_missing=["checkerboard/00028"]),
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== E11 cross table (held-out Z MAE mm) ===")
    for state in states:
        for rname in ("pnp", "sl"):
            rp = results[f"{state}|{rname}|eval_pnp"]
            rs = results[f"{state}|{rname}|eval_sl"]
            print(f"{state:22s} train={rname} | eval PnP {rp['mae']:7.3f} | eval SL {rs['mae']:7.3f}")
    for k, v in corner_dspace_mae.items():
        print(f"{k}: {v['mae']:.3f}")
    print("\n=== frame-level comparisons (n=43) ===")
    for k, v in compares.items():
        f_ = v["frame"]
        p_ = v["point"]
        line = f"{k}: frame mean {f_['mean']:+.3f} median {f_['median']:+.3f} wins {f_['a_wins']}/{f_['n']} p={f_['wilcoxon_p']:.2e}"
        if p_:
            line += f" | point diff median {p_['diff_median']:+.3f} |diff| median {p_['diff_abs_median']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
