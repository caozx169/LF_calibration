# -*- coding: utf-8 -*-
"""E12 strict recheck: image-domain in-fold field with SAME-FIELD train/test inputs.

The first E12 run (image_domain_field_eval.py, results preserved as protocol record)
had a cross-fold field dependency: the A/C fit for fold f consumed TRAIN frames warped
with each frame's OWN fold field (field_g, g != f), whose fitting set contains the
fold-f test frames' corner observations. Here, for each eval fold f and field branch
b in (field_pnp, field_sl), the fold-f train frames are warped with F_b[f] -- the SAME
field applied to the fold-f test frames -- then re-inferred (V6, A1003) and
re-detected (MATLAB production recipe). A/C is refit per (b, observer, train ref,
fold) on these same-field train inputs only; test inputs are unchanged from E12
(fold-f test frames warped with F_b[f], field_f never touched them).

raw/zero rows are recomputed exactly as E12 (no field anywhere) and must reproduce
the E12 summary to ~0 (anchor). Main table, frame-level comparisons, pointwise
triple, common-mask comparison and the E11 output-domain comparison are recomputed
with the strict fits. A frame-level "strict - original E12" comparison quantifies
the impact of the dependency.

Reads source assets + npz + detection mats; writes only to --out.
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
    corner_disparity, fit_curve, grouped_mae, load_observer, load_references,
    metrics_of,
)
from scripts.calibration_validation.common.model_2x2_column import load_model_disp, sample_model_D, zhat_from_D  # noqa: E402
from scripts.calibration_validation.common.image_domain_field_eval import (  # noqa: E402
    E12, GROUPS, MIN_VIEWS_CORNER, load_detect_corners,
)

BRANCHES = ("field_pnp", "field_sl")
NPZ_RAW = Path('runs/calibration/20261002_model_2x2_column/npz_prefield')
E12_EVAL = E12 / "eval"


def load_model_disp_subset(npz_dir: Path, fids: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for fid in fids:
        p = npz_dir / f"checkerboard_{fid}_data.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        out[fid] = np.load(p)["pred_disp"].astype(np.float64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E12 / "eval_strict"))
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards_prod, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards; disparity anchor {disp_check:.2e}", flush=True)

    def build_frames(corners: dict, disp: dict, keys: list[str]):
        frames = []
        for key in keys:
            fold = fold_of[key]
            ref = refs5[(fold, key)]
            pts = corners[key]
            center_pts = pts[:, :, CENTER_LOCAL]
            cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
            cost[~np.isfinite(cost)] = 1e6
            rows, cols = scipy.optimize.linear_sum_assignment(cost)
            perm = cols[np.argsort(rows)]
            xy_c = pts[:, :, CENTER_LOCAL]
            frames.append(dict(
                key=key, fold=fold, pts=pts, perm=perm,
                match_max=float(cost[rows, cols].max()),
                D_corner=corner_disparity(pts, uv_offsets),
                D_model=sample_model_D(disp[key.split("/")[1]], xy_c)))
        return frames

    # ---------------- test-side frames per group (unchanged from E12)
    corners_g = {"raw": dict(zip(keys43, boards_prod)),
                 "zero": load_detect_corners(E12 / "detect" / "e12_detect_zero.mat")[0],
                 "field_pnp": load_detect_corners(E12 / "detect" / "e12_detect_field_pnp.mat")[0],
                 "field_sl": load_detect_corners(E12 / "detect" / "e12_detect_field_sl.mat")[0]}
    disp_g = {"raw": load_model_disp(NPZ_RAW),
              "zero": load_model_disp(E12 / "npz_zero"),
              "field_pnp": load_model_disp(E12 / "npz_field_pnp"),
              "field_sl": load_model_disp(E12 / "npz_field_sl")}
    valid43 = {g: [k for k in keys43 if k in corners_g[g]] for g in GROUPS}
    test_frames = {g: build_frames(corners_g[g], disp_g[g], valid43[g]) for g in GROUPS}
    for g in GROUPS:
        print(f"test side {g}: {len(test_frames[g])} frames, "
              f"max match {max(f['match_max'] for f in test_frames[g]):.3f} px", flush=True)

    # ---------------- strict train-side frames per (branch, fold)
    train_frames = {}
    strict_coverage = {}
    for b in BRANCHES:
        for fold in range(5):
            tkeys = [k for k in valid43[b] if fold_of[k] != fold]
            fids = [k.split("/")[1] for k in tkeys]
            c_tr, why = load_detect_corners(
                E12 / "detect_strict" / f"e12_detect_cb44tr_f{fold}_{b}.mat")
            missing = [k for k in tkeys if k not in c_tr]
            strict_coverage[f"f{fold}_{b}"] = dict(
                expected=len(tkeys), detected=len(c_tr), missing=missing,
                reasons={k: why.get(k) for k in missing})
            d_tr = load_model_disp_subset(E12 / f"npz_cb44tr_f{fold}_{b}", fids)
            train_frames[(b, fold)] = build_frames(c_tr, d_tr, [k for k in tkeys if k in c_tr])
            print(f"train side f{fold}_{b}: {len(train_frames[(b, fold)])}/{len(tkeys)} frames",
                  flush=True)

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- fits: raw/zero from own train pool; field_b from strict train pool
    fits = {}
    for g in ("raw", "zero"):
        for obs in ("model", "corner"):
            for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
                for fold in range(5):
                    train = [f for f in test_frames[g] if fold_of[f["key"]] != fold]
                    fits[(g, obs, rname, fold)] = fit_one(train, obs, rname, rcol, fold, ref_of, fold_of)
        print(f"fits done: {g}", flush=True)
    for b in BRANCHES:
        for obs in ("model", "corner"):
            for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
                for fold in range(5):
                    fits[(b, obs, rname, fold)] = fit_one(
                        train_frames[(b, fold)], obs, rname, rcol, fold, ref_of, fold_of)
        print(f"fits done (strict): {b}", flush=True)

    # ---------------- held-out evaluation (z in reference corner order)
    def zhat(f, g, obs, rname):
        fit = fits[(g, obs, rname, f["fold"])]
        if obs == "model":
            return zhat_from_D(f["D_model"], fit["a"], fit["c"])
        Dv = f["D_corner"][:, VIEW_IDX]
        nv = np.isfinite(Dv).sum(1)
        Dm = np.where(nv >= MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        return zhat_from_D(Dm, fit["a"], fit["c"])

    def zhat_reforder(f, g, obs, rname):
        z = np.full(88, np.nan)
        z[f["perm"]] = zhat(f, g, obs, rname)
        return z

    def ref_direct(f, col):
        return refs5[(f["fold"], f["key"])][col]

    results, per_frame_rows, zstore = {}, [], {}
    for g in GROUPS:
        for obs in ("model", "corner"):
            for rname in ("pnp", "sl"):
                for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                    zs, zr, xs = [], [], []
                    for f in test_frames[g]:
                        fold = f["fold"]
                        z = zhat_reforder(f, g, obs, rname)
                        zr_f = ref_direct(f, ecol).astype(float)
                        if ename == "eval_sl":
                            zr_f = np.where(ref_direct(f, "valid_mask"), zr_f, np.nan)
                        zs.append(z)
                        zr.append(zr_f)
                        xs.append(ref_direct(f, "xy")[:, 0])
                        m2 = np.isfinite(z) & np.isfinite(zr_f)
                        per_frame_rows.append(dict(
                            key=f["key"], fold=fold, group=g, observer=obs,
                            train_ref=rname, eval_ref=ename, n=int(m2.sum()),
                            mae=float(np.mean(np.abs(z[m2] - zr_f[m2]))) if m2.sum() else np.nan))
                    zs, zr, xs = np.concatenate(zs), np.concatenate(zr), np.concatenate(xs)
                    zstore[(g, obs, rname, ename)] = (zs, zr)
                    met = metrics_of(zr, zs)
                    met["mae_by_z_third"] = grouped_mae(zr, zs, zr)
                    met["mae_by_x_third"] = grouped_mae(zr, zs, xs)
                    results[f"{g}|{obs}|{rname}|{ename}"] = met
        print(f"eval done: {g}", flush=True)

    pf = pd.DataFrame(per_frame_rows)
    pf.to_csv(outdir / "per_frame.csv", index=False)

    # ---------------- anchor: raw/zero rows must reproduce the E12 summary
    e12_summary = json.loads((E12_EVAL / "summary.json").read_text(encoding="utf-8"))
    anchor_rawzero = {}
    for g in ("raw", "zero"):
        for obs in ("model", "corner"):
            for rname in ("pnp", "sl"):
                for ename in ("eval_pnp", "eval_sl"):
                    tag = f"{g}|{obs}|{rname}|{ename}"
                    anchor_rawzero[tag] = dict(
                        e12=e12_summary["results"][tag]["mae"], strict=results[tag]["mae"],
                        abs_diff=abs(e12_summary["results"][tag]["mae"] - results[tag]["mae"]))
    anchor_max = max(v["abs_diff"] for v in anchor_rawzero.values())
    print(f"anchor raw/zero vs E12 summary: max|diff| = {anchor_max:.2e}", flush=True)

    # ---------------- common-mask comparison over the four groups' test predictions
    common_mask_results = {}
    for obs in ("model", "corner"):
        for rname in ("pnp", "sl"):
            for ename in ("eval_pnp", "eval_sl"):
                common_keys = [k for k in keys43
                               if all(k in {f["key"] for f in test_frames[g]} for g in GROUPS)]
                zc = {}
                for g in GROUPS:
                    fmap = {f["key"]: f for f in test_frames[g]}
                    zlist, zrlist = [], []
                    for k in common_keys:
                        f = fmap[k]
                        zlist.append(zhat_reforder(f, g, obs, rname))
                        zr_f = ref_direct(f, "pnp_z" if ename == "eval_pnp" else "sl_z").astype(float)
                        if ename == "eval_sl":
                            zr_f = np.where(ref_direct(f, "valid_mask"), zr_f, np.nan)
                        zrlist.append(zr_f)
                    zc[g] = (np.concatenate(zlist), np.concatenate(zrlist))
                m = np.ones(len(common_keys) * 88, bool)
                for g in GROUPS:
                    m &= np.isfinite(zc[g][0])
                m &= np.isfinite(zc["raw"][1])
                common_mask_results[f"{obs}|{rname}|{ename}"] = {
                    g: dict(n=int(m.sum()),
                            mae=float(np.mean(np.abs(zc[g][0][m] - zc[g][1][m]))))
                    for g in GROUPS}
                common_mask_results[f"{obs}|{rname}|{ename}"]["n_common_frames"] = len(common_keys)

    # ---------------- comparisons
    def frame_compare(ga, gb, obs, rname, ename, frame_col="mae"):
        a = pf[(pf.group == ga) & (pf.observer == obs) & (pf.train_ref == rname)
               & (pf.eval_ref == ename)].set_index("key")[frame_col]
        b = pf[(pf.group == gb) & (pf.observer == obs) & (pf.train_ref == rname)
               & (pf.eval_ref == ename)].set_index("key")[frame_col]
        d = (a - b).dropna()
        if d.size < 5:
            return dict(n=int(d.size))
        if (d == 0).all():
            return dict(n=int(d.size), mean=0.0, median=0.0, a_wins=0,
                        wilcoxon_p=float("nan"))
        return dict(n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                    a_wins=int((d < 0).sum()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue))

    def point_compare(ga, gb, obs, rname, ename):
        za, zr = zstore[(ga, obs, rname, ename)]
        zb, _ = zstore[(gb, obs, rname, ename)]
        m = np.isfinite(za) & np.isfinite(zb) & np.isfinite(zr)
        da = np.abs(za[m] - zr[m]) - np.abs(zb[m] - zr[m])
        return dict(n=int(m.sum()),
                    err_diff_median=float(np.median(da)),
                    err_diff_abs_median=float(np.median(np.abs(da))),
                    pred_depth_absdiff_median=float(np.median(np.abs(za[m] - zb[m]))))

    compares = {}
    for obs in ("model", "corner"):
        for rname in ("pnp", "sl"):
            for ename in ("eval_pnp", "eval_sl"):
                tag = f"{obs}|{rname}|{ename}"
                for ga, gb in (("zero", "raw"), ("field_pnp", "zero"), ("field_sl", "zero")):
                    compares[f"{ga} - {gb} | {tag}"] = dict(
                        frame=frame_compare(ga, gb, obs, rname, ename),
                        point=point_compare(ga, gb, obs, rname, ename))
    for g in ("raw", "field_pnp", "field_sl"):
        for rname in ("pnp", "sl"):
            for ename in ("eval_pnp", "eval_sl"):
                tag = f"{rname}|{ename}"
                a = pf[(pf.group == g) & (pf.observer == "model") & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                b = pf[(pf.group == g) & (pf.observer == "corner") & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (a - b).dropna()
                compares[f"model - corner | {g} | {tag}"] = dict(
                    frame=dict(n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                               a_wins=int((d < 0).sum()),
                               wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue)),
                    point=None)

    # ---------------- strict vs original E12 field rows (frame level)
    pf_orig = pd.read_csv(E12_EVAL / "per_frame.csv")
    strict_vs_orig = {}
    for b in BRANCHES:
        for obs in ("model", "corner"):
            for rname in ("pnp", "sl"):
                for ename in ("eval_pnp", "eval_sl"):
                    a = pf[(pf.group == b) & (pf.observer == obs) & (pf.train_ref == rname)
                           & (pf.eval_ref == ename)].set_index("key")["mae"]
                    o = pf_orig[(pf_orig.group == b) & (pf_orig.observer == obs)
                                & (pf_orig.train_ref == rname)
                                & (pf_orig.eval_ref == ename)].set_index("key")["mae"]
                    d = (a - o).dropna()  # strict - original; >0 = strict worse
                    strict_vs_orig[f"{b}|{obs}|{rname}|{ename}"] = dict(
                        n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                        strict_worse=int((d > 0).sum()),
                        wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue) if not (d == 0).all() else float("nan"),
                        mae_orig=float(o.mean()), mae_strict=float(a.mean()))

    # ---------------- A/C tables
    ac_table = {f"{g}|{obs}|{rname}": [dict(fold=fold, **fits[(g, obs, rname, fold)])
                                       for fold in range(5)]
                for g in GROUPS for obs in ("model", "corner") for rname in ("pnp", "sl")}

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, ename in zip(axes, ("eval_pnp", "eval_sl")):
        labels, vals, colors = [], [], []
        cmap = {"raw": "0.6", "zero": "0.8", "field_pnp": "tab:blue", "field_sl": "tab:orange"}
        for obs in ("model", "corner"):
            for g in GROUPS:
                for rname in ("pnp", "sl"):
                    labels.append(f"{obs[:3]}\n{g.replace('field_', 'f_')}\n{rname}")
                    vals.append(results[f"{g}|{obs}|{rname}|{ename}"]["mae"])
                    colors.append(cmap[g])
        bars = ax.bar(range(len(vals)), vals, color=colors)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", fontsize=6)
        ax.set_xticks(range(len(vals)), labels, fontsize=6)
        ax.set_title(f"E12-strict held-out Z MAE ({ename})")
        ax.set_ylabel("mm")
    fig.tight_layout()
    fig.savefig(outdir / "e12_strict_states_mae.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, obs in zip(axes, ("model", "corner")):
        for rname, ename, mk in (("pnp", "eval_pnp", "."), ("sl", "eval_sl", "x")):
            for g, lbl in (("field_pnp", "f_pnp"), ("field_sl", "f_sl")):
                a = pf[(pf.group == g) & (pf.observer == obs) & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                b_ = pf[(pf.group == "zero") & (pf.observer == obs) & (pf.train_ref == rname)
                        & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (a - b_).dropna()
                ax.plot(np.full(len(d), 0 if rname == "pnp" else 1) + (0.15 if g == "field_sl" else -0.15),
                        sorted(d), mk, ms=4,
                        label=f"{lbl} {rname}/{ename} (med {d.median():+.2f})")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([0, 1], ["pnp/pnp", "sl/sl"])
        ax.set_title(f"{obs}: strict per-frame MAE diff vs zero (mm)")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "e12_strict_frame_diff_vs_zero.png", dpi=120)
    plt.close(fig)

    # ---------------- summary
    summary = dict(
        method=("E12 strict recheck: image-domain in-fold field with SAME-FIELD train/test "
                "inputs. For eval fold f and branch b, fold-f train frames warped with F_b[f] "
                "(re-inferred + re-detected); A/C refit per (b, observer, train ref, fold) on "
                "these train inputs only; test inputs identical to E12 (fold-f test frames "
                "warped with F_b[f]). Fixes the cross-fold field dependency of the first E12 "
                "run (train frames had been warped with each frame's own fold field, whose "
                "fitting set contains the fold-f test frames). raw/zero rows recomputed as in "
                "E12 and anchored against its summary. Frame-level effect sizes (n=43); "
                "pointwise triple reported separately; common-mask comparison included."),
        boundaries=("Minimal-displacement 2D shift construction is a candidate, not an "
                    "identified optical distortion. Zero group validates the identity resample "
                    "pipeline only; the non-zero-field treatment includes sub-pixel bicubic "
                    "resampling smoothing that cannot be separated from the displacement in "
                    "this three-group design. Cross-cell residuals = inter-reference systematic "
                    "divergence (unlocated source: K/board/SL/reference chain) + train-ref "
                    "absorption; not attributable to a reference-chain error term. Gains "
                    "measured on this dataset/protocol/reference only; no extrapolation. "
                    "Image-domain field is a CANDIDATE processing branch for the sphere "
                    "experiment with raw kept as control; it does not replace the deployment "
                    "calibration package."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        anchor_rawzero_vs_e12=anchor_rawzero,
        anchor_rawzero_max_abs_diff=anchor_max,
        strict_train_coverage=strict_coverage,
        fits=ac_table,
        results=results,
        common_mask_results=common_mask_results,
        compares=compares,
        strict_vs_original=strict_vs_orig,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== E12-strict held-out Z MAE (mm) ===")
    for obs in ("model", "corner"):
        for g in GROUPS:
            row = []
            for rname in ("pnp", "sl"):
                for ename in ("eval_pnp", "eval_sl"):
                    row.append(results[f"{g}|{obs}|{rname}|{ename}"]["mae"])
            print(f"{obs:6s} {g:10s} " + " | ".join(f"{v:7.3f}" for v in row))
    print("\n=== strict vs original (field rows; >0 = strict worse) ===")
    for k, v in strict_vs_orig.items():
        print(f"{k}: orig {v['mae_orig']:.3f} -> strict {v['mae_strict']:.3f} "
              f"(frame mean {v['mean']:+.3f}, worse {v['strict_worse']}/{v['n']})")
    print("\n=== frame-level field - zero ===")
    for k, v in compares.items():
        if "field" in k and " - zero" in k:
            f_ = v["frame"]
            print(f"{k}: mean {f_['mean']:+.3f} median {f_['median']:+.3f} "
                  f"wins {f_['a_wins']}/{f_['n']} p={f_['wilcoxon_p']:.2e}")


def fit_one(train, obs, rname, rcol, fold, ref_of, fold_of):
    """Plain robust curve D = a/z + c on the given train frames (no spatial correction)."""
    if obs == "model":
        D_tr = np.concatenate([f["D_model"] for f in train])
        z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
    else:
        D_tr = np.concatenate([f["D_corner"] for f in train]).ravel()
        z_tr = np.concatenate([np.repeat(ref_of(f, fold, rcol), 37) for f in train])
    ok = np.isfinite(z_tr) & np.isfinite(D_tr)
    if rname == "sl":
        if obs == "model":
            ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
        else:
            ok &= np.concatenate([np.repeat(ref_of(f, fold, "valid_mask"), 37) for f in train])
    a, c, n, rms = fit_curve(z_tr[ok], D_tr[ok])
    return dict(a=a, c=c, n=n, rms=rms)


if __name__ == "__main__":
    main()
