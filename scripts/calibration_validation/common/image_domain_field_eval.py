# -*- coding: utf-8 -*-
"""E12: image-domain in-fold field on the V6 model input, dataset 20251222.

Four image groups, all derived from the same 44 prefield stacks:
- raw:       original prefield stacks (model npz reused from E10; corners = production
             impts2d_valid, exactly the E9/E10/E11 corner observer).
- zero:      zero-displacement resample through the IDENTICAL warp path (uint8
             roundtrip, bicubic grid_sample, same dtype/boundary). Identity control:
             verifies the read/write/resample pipeline itself; does NOT isolate
             sub-pixel interpolation smoothing of the non-zero groups.
- field_pnp: per-fold field fitted on train-fold corner observations against the PnP
             reference, converted to per-view 2D shifts by the MINIMAL-DISPLACEMENT
             candidate construction (D-space scalar -> shift along the view-offset
             direction; center view fixed). Not an identified optical distortion.
- field_sl:  same, fitted against the SL reference.

Warp semantics follow pipelines/run_apply_fieldoffset.py exactly (4x3 block field,
bilinear upsample align_corners=False, corrected(y,x)=input(y-shift), grid_sample
bicubic/border/align_corners=True, uint8 roundtrip). The field is the E11-style
in-fold dspace offset (fit_trainfold_field on corner disparities, train frames only),
converted per view: F[...,v,0] = -off*du, F[...,v,1] = -off*dv. Per-fold |shift| max
0.61-0.82 px (sub-pixel; interpolation smoothing is part of the treatment).

Model: V6 version_4 last.ckpt inference on A1003 per group (same weights/config/
preprocessing; only the input stacks differ). Model D sampled at the GROUP's detected
center-view corner positions. Corners: MATLAB detectCheckerboardPoints re-run per
group with the production detection recipe (anchor: raw group must reproduce the
production 43-frame valid set and points).

Per (group, observer, train reference, fold): plain robust curve D = a/z + c fitted
on TRAIN frames only. Held-out evaluation on the 43-frame common set against BOTH
references. Effect sizes at frame level (n=43): per-frame MAE diff mean/median, win
counts, Wilcoxon; pointwise triple reported separately (error-diff median, |error
diff| median, predicted-depth |diff| median). Fixed common-mask comparison (corners
finite in ALL four groups) plus per-group full-domain coverage.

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

E12 = Path('runs/calibration/20261004_image_domain_field')
GROUPS = ("raw", "zero", "field_pnp", "field_sl")
NPZ_OF = {
    "raw": Path('runs/calibration/20261002_model_2x2_column/npz_prefield'),
    "zero": E12 / "npz_zero",
    "field_pnp": E12 / "npz_field_pnp",
    "field_sl": E12 / "npz_field_sl",
}
DETECT_MAT_OF = {g: E12 / "detect" / f"e12_detect_{g}.mat" for g in GROUPS}
MIN_VIEWS_CORNER = 18


def load_detect_corners(mat_path: Path):
    """-> (dict key -> (88,2,37) MATLAB 1-based, dict key -> reason).
    v7.3 (HDF5) mat; MATLAB dims come back reversed."""
    import h5py
    with h5py.File(mat_path, "r") as d:
        pts = np.asarray(d["pts_all"]).transpose(3, 2, 1, 0).astype(float)  # (44,88,2,37)
        valid = np.asarray(d["valid"]).ravel().astype(bool)
        frames = ["".join(chr(c) for c in np.asarray(d[ref]).ravel())
                  for ref in np.asarray(d["frames"]).ravel()]
        reasons = ["".join(chr(c) for c in np.asarray(d[ref]).ravel())
                   for ref in np.asarray(d["reasons"]).ravel()]
    boards, why = {}, {}
    for i, fid in enumerate(frames):
        key = f"checkerboard/{fid}"
        why[key] = reasons[i]
        if valid[i]:
            boards[key] = pts[i]
    return boards, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E12 / "eval"))
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- shared reference chain + folds (identical to E9/E10/E11)
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: frame-equal test Z MAE = {sanity:.3f} mm (expect ~{EXPECTED_MAE})",
          flush=True)
    keys43, boards_prod, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards; disparity vs mat max|diff| = {disp_check:.2e}", flush=True)

    # ---------------- load per-group corners and model disp
    corners, detect_reasons = {"raw": dict(zip(keys43, boards_prod))}, {"raw": None}
    for g in ("zero", "field_pnp", "field_sl"):
        corners[g], detect_reasons[g] = load_detect_corners(DETECT_MAT_OF[g])
    disp = {g: load_model_disp(NPZ_OF[g]) for g in GROUPS}
    print("corners + model disp loaded for 4 groups", flush=True)

    # ---------------- anchor 1: zero-vs-raw model output identity
    ident = {}
    for fid in [k.split("/")[1] for k in keys43]:
        d = np.abs(disp["zero"][fid] - disp["raw"][fid])
        ident[fid] = float(d.max())
    ident_max = float(max(ident.values()))
    ident_med = float(np.median(list(ident.values())))
    print(f"anchor zero-vs-raw model disp: max|dD| = {ident_max:.3e} (median {ident_med:.3e})",
          flush=True)

    # ---------------- anchor 2: independent raw re-detection must reproduce production
    raw_re, _ = load_detect_corners(DETECT_MAT_OF["raw"])
    anchor_det = {"valid_sets_equal": set(raw_re) == set(keys43), "max_abs_diff": None}
    if anchor_det["valid_sets_equal"]:
        md = 0.0
        for key in keys43:
            a, b = raw_re[key], corners["raw"][key]
            m = np.isfinite(a) & np.isfinite(b)
            md = max(md, float(np.abs(a[m] - b[m]).max()))
        anchor_det["max_abs_diff"] = md
    print(f"anchor raw re-detection: {anchor_det}", flush=True)

    # ---------------- per-(group, frame) pairing + D
    valid43 = {g: [k for k in keys43 if k in corners[g]] for g in GROUPS}
    coverage = {g: dict(valid_in_43=len(valid43[g]),
                        missing_in_43=[k for k in keys43 if k not in corners[g]],
                        extra_detected=sorted(set(corners[g]) - set(keys43)))
                for g in GROUPS}
    frames = {g: [] for g in GROUPS}
    for g in GROUPS:
        for key in valid43[g]:
            fold = fold_of[key]
            ref = refs5[(fold, key)]
            pts = corners[g][key]
            center_pts = pts[:, :, CENTER_LOCAL]
            cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
            cost[~np.isfinite(cost)] = 1e6
            rows, cols = scipy.optimize.linear_sum_assignment(cost)
            perm = cols[np.argsort(rows)]
            fid = key.split("/")[1]
            xy_c = pts[:, :, CENTER_LOCAL]
            frames[g].append(dict(
                key=key, fold=fold, pts=pts, perm=perm,
                match_max=float(cost[rows, cols].max()),
                D_corner=corner_disparity(pts, uv_offsets),
                D_model=sample_model_D(disp[g][fid], xy_c)))
        mm = max(f["match_max"] for f in frames[g])
        print(f"{g}: {len(frames[g])} frames paired, max match dist {mm:.3f} px", flush=True)

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- curve fits per (group, observer, train ref, fold) -- train only
    fits = {}
    for g in GROUPS:
        for obs in ("model", "corner"):
            for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
                for fold in range(5):
                    train = [f for f in frames[g] if fold_of[f["key"]] != fold]
                    if obs == "model":
                        D_tr = np.concatenate([f["D_model"] for f in train])
                        z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
                    else:
                        D_tr = np.concatenate([f["D_corner"] for f in train]).ravel()
                        z_tr = np.concatenate(
                            [np.repeat(ref_of(f, fold, rcol), 37) for f in train])
                    ok = np.isfinite(z_tr) & np.isfinite(D_tr)
                    if rname == "sl":
                        if obs == "model":
                            ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
                        else:
                            ok &= np.concatenate(
                                [np.repeat(ref_of(f, fold, "valid_mask"), 37) for f in train])
                    a, c, n, rms = fit_curve(z_tr[ok], D_tr[ok])
                    fits[(g, obs, rname, fold)] = dict(a=a, c=c, n=n, rms=rms)
        print(f"fits done: {g}", flush=True)

    # ---------------- held-out evaluation (z reordered to REFERENCE corner order, so
    # flat indices are the same physical corners across groups with different perms)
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
                    for f in frames[g]:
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

    # ---------------- fixed common-mask comparison (all four groups finite)
    common_mask_results = {}
    for obs in ("model", "corner"):
        for rname in ("pnp", "sl"):
            for ename in ("eval_pnp", "eval_sl"):
                zs = {g: zstore[(g, obs, rname, ename)] for g in GROUPS}
                # frames may differ per group; rebuild on the intersection of keys
                common_keys = [k for k in keys43
                               if all(k in {f["key"] for f in frames[g]} for g in GROUPS)]
                zc = {}
                for g in GROUPS:
                    fmap = {f["key"]: f for f in frames[g]}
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

    # ---------------- frame-level + pointwise comparisons
    def frame_compare(ga, gb, obs, rname, ename):
        a = pf[(pf.group == ga) & (pf.observer == obs) & (pf.train_ref == rname)
               & (pf.eval_ref == ename)].set_index("key")["mae"]
        b = pf[(pf.group == gb) & (pf.observer == obs) & (pf.train_ref == rname)
               & (pf.eval_ref == ename)].set_index("key")["mae"]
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
    # cross-observer within field groups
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

    # ---------------- A/C tables + field magnitudes
    ac_table = {f"{g}|{obs}|{rname}": [dict(fold=fold, **fits[(g, obs, rname, fold)])
                                       for fold in range(5)]
                for g in GROUPS for obs in ("model", "corner") for rname in ("pnp", "sl")}
    fields = np.load(E12 / "fields.npz")
    field_mag = {}
    for g, arr in (("field_pnp", "F_pnp"), ("field_sl", "F_sl")):
        F = fields[arr]  # (5,4,3,37,2)
        mag = np.linalg.norm(F, axis=-1)  # (5,4,3,37)
        field_mag[g] = dict(per_fold_max=[float(mag[f].max()) for f in range(5)],
                            per_fold_median=[float(np.median(mag[f])) for f in range(5)])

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
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", fontsize=6)
        ax.set_xticks(range(len(vals)), labels, fontsize=6)
        ax.set_title(f"E12 held-out Z MAE ({ename})")
        ax.set_ylabel("mm")
    fig.tight_layout()
    fig.savefig(outdir / "e12_states_mae.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, obs in zip(axes, ("model", "corner")):
        for rname, ename, mk in (("pnp", "eval_pnp", "."), ("sl", "eval_sl", "x")):
            for g, lbl in (("field_pnp", "f_pnp"), ("field_sl", "f_sl")):
                a = pf[(pf.group == g) & (pf.observer == obs) & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                b = pf[(pf.group == "zero") & (pf.observer == obs) & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (a - b).dropna()
                ax.plot(np.full(len(d), 0 if rname == "pnp" else 1) + (0.15 if g == "field_sl" else -0.15),
                        sorted(d), mk, ms=4,
                        label=f"{lbl} {rname}/{ename} (med {d.median():+.2f})")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([0, 1], ["pnp/pnp", "sl/sl"])
        ax.set_title(f"{obs}: per-frame MAE diff vs zero (mm)")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "e12_frame_diff_vs_zero.png", dpi=120)
    plt.close(fig)

    # ---------------- summary
    summary = dict(
        method=("E12: image-domain in-fold field on V6 model input. Four groups (raw / zero "
                "identity-resample / field_pnp / field_sl) through the production warp path; "
                "field = corner-observer in-fold dspace offsets converted to per-view 2D shifts "
                "by the minimal-displacement candidate construction (center view fixed); per-fold "
                "train-only fits. Per (group, observer, train ref, fold) plain robust curve on "
                "train frames; held-out eval on the 43-frame common set vs both references. "
                "Frame-level effect sizes (n=43); pointwise triple reported separately; fixed "
                "common-mask comparison included."),
        boundaries=("Minimal-displacement 2D shift construction is a candidate, not an identified "
                    "optical distortion. Zero group validates the resample pipeline only; it does "
                    "not isolate sub-pixel interpolation smoothing of the non-zero groups (per-fold "
                    "|shift| max 0.61-0.82 px). Gains measured on this dataset/protocol/reference "
                    "only; no extrapolation to other sessions, natural scenes or sphere evaluation. "
                    "Does not adjudicate K/board/SL scale."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        anchor_zero_vs_raw_model_disp=dict(max_abs=ident_max, median_abs=ident_med),
        anchor_raw_redetection=anchor_det,
        detection_coverage=coverage,
        field_magnitudes_px=field_mag,
        fits=ac_table,
        results=results,
        common_mask_results=common_mask_results,
        compares=compares,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== E12 held-out Z MAE (mm) ===")
    for obs in ("model", "corner"):
        for g in GROUPS:
            row = []
            for rname in ("pnp", "sl"):
                for ename in ("eval_pnp", "eval_sl"):
                    row.append(results[f"{g}|{obs}|{rname}|{ename}"]["mae"])
            print(f"{obs:6s} {g:10s} " + " | ".join(f"{v:7.3f}" for v in row))
    print("\n=== frame-level comparisons ===")
    for k, v in compares.items():
        f_ = v["frame"]
        line = f"{k}: n={f_.get('n')} mean {f_.get('mean', float('nan')):+.3f} " \
               f"median {f_.get('median', float('nan')):+.3f} wins {f_.get('a_wins')} " \
               f"p={f_.get('wilcoxon_p', float('nan')):.2e}"
        if v.get("point"):
            p_ = v["point"]
            line += f" | errdiff med {p_['err_diff_median']:+.3f} |errdiff| med {p_['err_diff_abs_median']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
