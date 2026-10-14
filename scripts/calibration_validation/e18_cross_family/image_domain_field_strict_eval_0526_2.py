# -*- coding: utf-8 -*-
"""E18 work-3 stage B: strict image-domain in-fold field evaluation on 20260526_2
(corner observer only; no model inference in this family).

Same strict protocol as the E12 strict recheck (image_domain_field_strict_eval.py),
adapted to 0526_2 and corner-only:
- For eval fold f and branch b in (field_pnp, field_sl), corners are detected on
  fold-f TRAIN frames warped with F_b[f] (the SAME field as the fold-f test frames);
  A/C is refit per (b, train ref, fold) on these strict train inputs only.
- raw/zero fits use their own group's train frames (raw = production stacks,
  zero = identity-resampling control through the identical warp path).
- Cross evaluation against both references (eval_pnp / eval_sl); frames (n=25) are
  the statistical unit; pointwise triple reported separately and never mixed with
  frame-level inference.

Anchors:
1. raw-group detection must reproduce the production field_calibration.mat corners
   (median / max distance over matched points).
2. The raw row must reproduce the stage-A prefield MAE (corner_correction_0526_2.py)
   within tolerance (same corners after anchor 1, same fit code path).

Writes only to --out.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scripts.calibration_validation.common.corner_2x2_half_table as C  # noqa: E402
from scripts.calibration_validation.common.corner_correction_0526_2 import (  # noqa: E402
    DATASET, DEPTH_GATE, EXPECTED_MAE, FIELD_CAL, MODELS, OBS, SL_DIR,
    load_observer_family,
)

E18 = Path('runs/calibration/20261005_0526_2_image_field')
STAGE_A = Path('runs/calibration/20261005_0526_2_corner_field')
GROUPS = ("raw", "zero", "field_pnp", "field_sl")
BRANCHES = ("field_pnp", "field_sl")


def load_detect(mat_path: Path):
    """-> (dict key 'checker_remap/NNNNN' -> (88,2,37) MATLAB 1-based px, dict key ->
    reason). v7.3 (HDF5) mat; MATLAB dims come back reversed (same loader convention
    as E12 image_domain_field_eval.load_detect_corners)."""
    import h5py
    with h5py.File(mat_path, "r") as d:
        pts = np.asarray(d["pts_all"]).transpose(3, 2, 1, 0).astype(float)  # (nf,88,2,37)
        valid = np.asarray(d["valid"]).ravel().astype(bool)
        frames = ["".join(chr(c) for c in np.asarray(d[ref]).ravel())
                  for ref in np.asarray(d["frames"]).ravel()]
        reasons = ["".join(chr(c) for c in np.asarray(d[ref]).ravel())
                   for ref in np.asarray(d["reasons"]).ravel()]
    corners, why = {}, {}
    for i, fid in enumerate(frames):
        key = f"checker_remap/{fid}"
        if valid[i]:
            corners[key] = pts[i]
        else:
            why[key] = reasons[i]
    return corners, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E18 / "eval_strict"))
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    C.DATASET = DATASET
    C.DEPTH_GATE = DEPTH_GATE
    refs5, fold_of, sanity = C.load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys_all, boards_prod, uv_offsets, disp_check = load_observer_family(FIELD_CAL)
    # data-driven curve init, same as stage A (corner_correction_0526_2.py), so the
    # raw row anchors to the stage-A prefield row; verified init-invariant for the
    # field fits (max|doff|=1.7e-9 over all folds/refs), plain fits converge to the
    # same point only with matching init.
    D_all = C.compute_D(boards_prod.reshape(-1, 2, 37), uv_offsets)
    Dv = D_all[:, C.VIEW_IDX].ravel()
    a0 = float(np.median(np.abs(Dv[np.isfinite(Dv)]))) * 1000.0
    C.STORED_A_LEGACY = -a0
    C.STORED_C_LEGACY = 1.0
    roster = [k for k in keys_all if k in fold_of]
    assert len(roster) == 25
    prod_by_key = {k: boards_prod[bi] for bi, k in enumerate(keys_all)}

    # ---------------- anchor 1: raw detection vs production mat ----------------
    det_raw, why_raw = load_detect(E18 / "detect" / "e18_detect_raw.mat")
    dmed, dmax = [], []
    for k in roster:
        a, b = det_raw[k], prod_by_key[k]
        d = np.linalg.norm(a - b, axis=1)  # (88,37) per corner/view
        m = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        dmed.append(float(np.median(d[m])))
        dmax.append(float(d[m].max()))
    anchor_det = dict(median_of_frame_medians_px=float(np.median(dmed)),
                      max_px=float(np.max(dmax)),
                      n_valid_raw=len(det_raw), reasons=why_raw)
    print(f"anchor raw-detection vs production mat: med {anchor_det['median_of_frame_medians_px']:.4f} px, "
          f"max {anchor_det['max_px']:.4f} px, valid {len(det_raw)}/25", flush=True)

    # ---------------- build frames per group ----------------
    def build_frames(corners, keys):
        frames = []
        for key in keys:
            if key not in corners:
                continue
            fold = fold_of[key]
            ref = refs5[(fold, key)]
            pts = corners[key]
            center_pts = pts[:, :, C.CENTER_LOCAL]
            cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
            cost[~np.isfinite(cost)] = 1e6
            rows, cols = scipy.optimize.linear_sum_assignment(cost)
            perm = cols[np.argsort(rows)]
            frames.append(dict(
                key=key, fold=fold, pts=pts, perm=perm,
                match_max=float(cost[rows, cols].max()),
                D_corner=C.corner_disparity(pts, uv_offsets),
                xy_center=pts[:, :, C.CENTER_LOCAL]))
        return frames

    corners_g = {"raw": det_raw}
    for g in ("zero", "field_pnp", "field_sl"):
        corners_g[g], _ = load_detect(E18 / "detect" / f"e18_detect_{g}.mat")
    coverage = {}
    test_frames = {}
    for g in GROUPS:
        test_frames[g] = build_frames(corners_g[g], roster)
        coverage[g] = dict(valid=len(test_frames[g]),
                           missing=[k.split("/")[1] for k in roster
                                    if k not in {f["key"] for f in test_frames[g]}])
        mmax = max((f["match_max"] for f in test_frames[g]), default=float("nan"))
        print(f"test side {g}: {len(test_frames[g])}/25 frames, max match {mmax:.3f} px",
              flush=True)

    train_frames = {}
    strict_coverage = {}
    for b in BRANCHES:
        for fold in range(5):
            tkeys = [k for k in roster if fold_of[k] != fold]
            c_tr, why = load_detect(E18 / "detect" / f"e18_detect_cb25tr_f{fold}_{b}.mat")
            train_frames[(b, fold)] = build_frames(c_tr, tkeys)
            strict_coverage[f"f{fold}_{b}"] = dict(
                expected=len(tkeys), detected=len(train_frames[(b, fold)]),
                missing=[k.split("/")[1] for k in tkeys if k not in c_tr],
                reasons={k.split("/")[1]: why.get(k) for k in tkeys if k not in c_tr})
            print(f"train side f{fold}_{b}: {len(train_frames[(b, fold)])}/{len(tkeys)}",
                  flush=True)

    def ref_of(f, fold, col):
        # fold-f references (train-fitted K/D/T of the EVAL fold) for every frame in
        # the fold-f fit -- same convention as stage A and the E12 strict eval
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- fits (corner observer only) ----------------
    def fit_one(train, rname, rcol, fold):
        D_tr = np.concatenate([f["D_corner"] for f in train]).ravel()
        z_tr = np.concatenate([np.repeat(ref_of(f, fold, rcol), 37) for f in train])
        ok = np.isfinite(z_tr) & np.isfinite(D_tr)
        if rname == "sl":
            ok &= np.concatenate([np.repeat(ref_of(f, fold, "valid_mask"), 37) for f in train])
        a, c, n, rms = C.fit_curve(z_tr[ok], D_tr[ok])
        return dict(a=a, c=c, n=n, rms=rms)

    fits = {}
    for g in ("raw", "zero"):
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                train = [f for f in test_frames[g] if fold_of[f["key"]] != fold]
                fits[(g, rname, fold)] = fit_one(train, rname, rcol, fold)
        print(f"fits done: {g}", flush=True)
    for b in BRANCHES:
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for fold in range(5):
                fits[(b, rname, fold)] = fit_one(train_frames[(b, fold)], rname, rcol, fold)
        print(f"fits done (strict): {b}", flush=True)

    # ---------------- held-out evaluation ----------------
    def zhat(f, g, rname):
        fit = fits[(g, rname, f["fold"])]
        Dv = f["D_corner"][:, C.VIEW_IDX]
        nv = np.isfinite(Dv).sum(1)
        Dm = np.where(nv >= C.MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        z = fit["a"] / (Dm - fit["c"])
        z[Dm >= fit["c"]] = np.nan
        return z

    def zhat_reforder(f, g, rname):
        z = np.full(88, np.nan)
        z[f["perm"]] = zhat(f, g, rname)
        return z

    def ref_direct(f, col):
        return refs5[(f["fold"], f["key"])][col]

    results, per_frame_rows, zstore = {}, [], {}
    for g in GROUPS:
        for rname in ("pnp", "sl"):
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                zs, zr, xs, dep = [], [], [], []
                for f in test_frames[g]:
                    z = zhat_reforder(f, g, rname)
                    zr_f = ref_direct(f, ecol).astype(float)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_direct(f, "valid_mask"), zr_f, np.nan)
                    zs.append(z)
                    zr.append(zr_f)
                    xs.append(ref_direct(f, "xy")[:, 0])
                    m2 = np.isfinite(z) & np.isfinite(zr_f)
                    if m2.sum():
                        per_frame_rows.append(dict(
                            key=f["key"], fold=f["fold"], group=g, train_ref=rname,
                            eval_ref=ename, n=int(m2.sum()),
                            mae=float(np.mean(np.abs(z[m2] - zr_f[m2]))),
                            bias=float(np.mean(z[m2] - zr_f[m2]))))
                zs, zr, xs = np.concatenate(zs), np.concatenate(zr), np.concatenate(xs)
                zstore[(g, rname, ename)] = (zs, zr)
                met = C.metrics_of(zr, zs)
                met["mae_by_z_third"] = C.grouped_mae(zr, zs, zr)
                met["mae_by_x_third"] = C.grouped_mae(zr, zs, xs)
                results[f"{g}|{rname}|{ename}"] = met
        print(f"eval done: {g}", flush=True)

    pf = pd.DataFrame(per_frame_rows)
    pf.to_csv(outdir / "per_frame.csv", index=False)

    # ---------------- anchor 2: raw row vs stage-A prefield ----------------
    sa = json.loads((STAGE_A / "summary.json").read_text(encoding="utf-8"))
    anchor_stageA = {}
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            a_mae = sa["results"][f"prefield|{rname}|{ename}"]["mae"]
            r_mae = results[f"raw|{rname}|{ename}"]["mae"]
            anchor_stageA[f"{rname}|{ename}"] = dict(stageA_prefield=a_mae, raw=r_mae,
                                                     abs_diff=abs(a_mae - r_mae))
    anchor_max = max(v["abs_diff"] for v in anchor_stageA.values())
    print(f"anchor raw vs stage-A prefield: max|diff| = {anchor_max:.2e}", flush=True)

    # ---------------- comparisons ----------------
    def frame_compare(ga, gb, rname, ename):
        a = pf[(pf.group == ga) & (pf.train_ref == rname)
               & (pf.eval_ref == ename)].set_index("key")["mae"]
        b = pf[(pf.group == gb) & (pf.train_ref == rname)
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

    def point_compare(ga, gb, rname, ename):
        za, zr = zstore[(ga, rname, ename)]
        zb, _ = zstore[(gb, rname, ename)]
        m = np.isfinite(za) & np.isfinite(zb) & np.isfinite(zr)
        da = np.abs(za[m] - zr[m]) - np.abs(zb[m] - zr[m])
        return dict(n=int(m.sum()),
                    err_diff_median=float(np.median(da)),
                    err_diff_abs_median=float(np.median(np.abs(da))),
                    pred_depth_absdiff_median=float(np.median(np.abs(za[m] - zb[m]))))

    compares = {}
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            tag = f"{rname}|{ename}"
            for ga, gb in (("zero", "raw"), ("field_pnp", "zero"), ("field_sl", "zero"),
                           ("field_pnp", "raw"), ("field_sl", "raw")):
                compares[f"{ga} - {gb} | {tag}"] = dict(
                    frame=frame_compare(ga, gb, rname, ename),
                    point=point_compare(ga, gb, rname, ename))

    # frame-level comparison vs stage-A output-domain dspace_infold
    pf_a = pd.read_csv(STAGE_A / "per_frame_metrics.csv")
    dspace_compare = {}
    for rname in ("pnp", "sl"):
        for ename in ("eval_pnp", "eval_sl"):
            a = pf_a[(pf_a.state == "dspace_infold") & (pf_a.train_ref == rname)
                     & (pf_a.eval_ref == ename)].set_index("key")["mae"]
            for g in BRANCHES:
                b = pf[(pf.group == g) & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (b - a).dropna()  # image-domain minus output-domain; >0 = image worse
                dspace_compare[f"{g} - dspace_infold | {rname}|{ename}"] = dict(
                    n=int(d.size), mean=float(d.mean()), median=float(d.median()),
                    image_worse=int((d > 0).sum()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue) if not (d == 0).all()
                    else float("nan"))

    # ---------------- common-mask comparison ----------------
    common_mask_results = {}
    for rname in ("pnp", "sl"):
        for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
            common_keys = [k for k in roster
                           if all(k in {f["key"] for f in test_frames[g]} for g in GROUPS)]
            zc = {}
            for g in GROUPS:
                fmap = {f["key"]: f for f in test_frames[g]}
                zlist, zrlist = [], []
                for k in common_keys:
                    f = fmap[k]
                    zlist.append(zhat_reforder(f, g, rname))
                    zr_f = ref_direct(f, ecol).astype(float)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_direct(f, "valid_mask"), zr_f, np.nan)
                    zrlist.append(zr_f)
                zc[g] = (np.concatenate(zlist), np.concatenate(zrlist))
            m = np.ones(len(common_keys) * 88, bool)
            for g in GROUPS:
                m &= np.isfinite(zc[g][0])
            m &= np.isfinite(zc["raw"][1])
            common_mask_results[f"{rname}|{ename}"] = {
                g: dict(n=int(m.sum()),
                        mae=float(np.mean(np.abs(zc[g][0][m] - zc[g][1][m]))))
                for g in GROUPS}
            common_mask_results[f"{rname}|{ename}"]["n_common_frames"] = len(common_keys)

    # ---------------- A/C table ----------------
    ac_table = {f"{g}|{rname}": [dict(fold=fold, **fits[(g, rname, fold)]) for fold in range(5)]
                for g in GROUPS for rname in ("pnp", "sl")}

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, ename in zip(axes, ("eval_pnp", "eval_sl")):
        labels, vals, colors = [], [], []
        cmap = {"raw": "0.6", "zero": "0.85", "field_pnp": "tab:blue", "field_sl": "tab:orange"}
        for g in GROUPS:
            for rname in ("pnp", "sl"):
                labels.append(f"{g.replace('field_', 'f_')}\n{rname}")
                vals.append(results[f"{g}|{rname}|{ename}"]["mae"])
                colors.append(cmap[g])
        bars = ax.bar(range(len(vals)), vals, color=colors)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(vals)), labels, fontsize=6)
        ax.set_title(f"0526_2 image-domain strict held-out Z MAE ({ename})")
        ax.set_ylabel("mm")
    fig.tight_layout()
    fig.savefig(outdir / "e18_0526_2_states_mae.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ename in zip(axes, ("eval_pnp", "eval_sl")):
        for rname in ("pnp", "sl"):
            for g, lbl in (("field_pnp", "f_pnp"), ("field_sl", "f_sl")):
                a = pf[(pf.group == g) & (pf.train_ref == rname)
                       & (pf.eval_ref == ename)].set_index("key")["mae"]
                b_ = pf[(pf.group == "zero") & (pf.train_ref == rname)
                        & (pf.eval_ref == ename)].set_index("key")["mae"]
                d = (a - b_).dropna()
                ax.plot(np.full(len(d), 0 if rname == "pnp" else 1)
                        + (0.15 if g == "field_sl" else -0.15),
                        sorted(d), ".", ms=4,
                        label=f"{lbl} {rname}/{ename} (med {d.median():+.2f})")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([0, 1], ["pnp", "sl"])
        ax.set_title(f"per-frame MAE diff vs zero ({ename}), mm")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "e18_0526_2_frame_diff_vs_zero.png", dpi=120)
    plt.close(fig)

    # ---------------- summary ----------------
    summary = dict(
        dataset=DATASET, family="65MP 9x9 50mm lens", n_frames=25,
        method=("E18 work-3 stage B strict protocol, corner observer only: for eval fold f "
                "and branch b, fold-f train frames warped with F_b[f] (same field as test), "
                "re-detected (MATLAB production recipe), A/C refit per (b, train ref, fold) "
                "on strict train inputs only. raw = production stacks; zero = identity "
                "resampling through the identical warp path. Minimal-displacement 2D shift "
                "construction is a CANDIDATE, not an identified optical distortion. Frames "
                "(n=25) are the statistical unit; pointwise triple reported separately."),
        boundaries=("Zero group validates the identity resample pipeline only; the non-zero "
                    "field treatment includes sub-pixel bicubic resampling smoothing that "
                    "cannot be separated from the displacement in this design. References "
                    "are not truth; cross cells inside the reference-chain equivalence band "
                    "cannot rank train references. Output-domain (stage A) and image-domain "
                    "corrections are not claimed equivalent; their frame-level comparison is "
                    "reported descriptively. Gains measured on this dataset/protocol/reference "
                    "only; no extrapolation to other sessions, natural scenes, or sphere."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        anchor_detection_vs_production=anchor_det,
        anchor_raw_vs_stageA_prefield=anchor_stageA,
        anchor_raw_vs_stageA_max_abs_diff=anchor_max,
        coverage=coverage,
        strict_train_coverage=strict_coverage,
        fits=ac_table,
        results=results,
        compares=compares,
        dspace_compare=dspace_compare,
        common_mask_results=common_mask_results,
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json", flush=True)

    print("\n=== 0526_2 strict held-out Z MAE (mm) ===")
    for g in GROUPS:
        row = []
        for rname in ("pnp", "sl"):
            for ename in ("eval_pnp", "eval_sl"):
                row.append(results[f"{g}|{rname}|{ename}"]["mae"])
        print(f"{g:10s} " + " | ".join(f"{v:7.3f}" for v in row))
    print("\n=== frame-level field - zero ===")
    for k, v in compares.items():
        if "field" in k and " - zero" in k:
            f_ = v["frame"]
            print(f"{k}: mean {f_['mean']:+.3f} median {f_['median']:+.3f} "
                  f"wins {f_['a_wins']}/{f_['n']} p={f_['wilcoxon_p']:.2e}")
    print("\n=== image-domain vs stage-A output-domain dspace ===")
    for k, v in dspace_compare.items():
        print(f"{k}: mean {v['mean']:+.3f} median {v['median']:+.3f} "
              f"image_worse {v['image_worse']}/{v['n']}")


if __name__ == "__main__":
    main()
