# -*- coding: utf-8 -*-
"""Model (V6) column of the 20251222 prefield 2x2: model disparity sampled at the
corner positions, fitted and cross-evaluated exactly like the corner half-table.

Protocol (locked with the corner half-table scripts/calibration_validation/corner_2x2_half_table.py):
- same 43-frame common eval set, same interleaved5 fold roster, same train-only K/D/T
  reference chain (load_references), same corner correspondence (Hungarian on the
  center view, max 0.000 px);
- coverage denominator stays 44: the model ran on all 44 prefield stacks
  (checkerboard/00028 included -- the model needs no corner detection); the paired
  comparison against the corner observer uses the 43-frame intersection, and 00028
  is reported as a model-only annex;
- model disparity semantics verified on A1003 against the version_4 backup src:
  pred_disp = a/(z+b)+c with coef.mat (a=+16516.43, c=-8.30016), i.e. LEGACY sign,
  px per adjacent 9x9-grid step, full 768x1024 resolution; converted here to the
  MATLAB sign used by the corner observer (D_matlab = -pred_disp);
- per-corner model D = bilinear sample of pred_disp at the corner's center-view xy
  (MATLAB 1-based -> 0-based); curve D = a/z + c refit per (training reference, fold)
  on TRAIN frames only, same soft_l1 f_scale=0.3 and depth gate [1000,2600] mm;
  conversion z_hat = a/(D - c) (no per-view averaging -- the model gives one dense
  value per corner);
- deliverables: paired per-corner error differences vs the corner observer
  (median/IQR, Wilcoxon signed-rank, win fraction), rankings under BOTH eval
  references (do they flip?), depth-third and FOV-x-third groups, coverage 43/44.

Reads source assets and the downloaded npz predictions; writes only to --out.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corner_2x2_half_table import (  # noqa: E402
    CENTER_LOCAL, DEPTH_GATE, EXPECTED_MAE, FIELD_CAL, IMG_H, IMG_W, MODELS, OBS, SL_DIR,
    VIEW_IDX, bilinear_sample, corner_disparity, fit_curve, grouped_mae,
    load_observer, load_references, metrics_of,
)

NPZ_DIR = Path(r"tmp/calibration/20261002_model_2x2_column/npz_prefield")
ALL44 = [f"{i:05d}" for i in (2, 3, *range(5, 47))]


def load_model_disp(npz_dir: Path) -> dict[str, np.ndarray]:
    """frame id -> (768,1024) float32 legacy-sign disp; asserts all 44 present."""
    out = {}
    for fid in ALL44:
        p = npz_dir / f"checkerboard_{fid}_data.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        d = np.load(p)["pred_disp"].astype(np.float64)
        assert d.shape == (IMG_H, IMG_W), (fid, d.shape)
        out[fid] = d
    return out


def sample_model_D(disp_map: np.ndarray, xy_matlab: np.ndarray) -> np.ndarray:
    """xy (N,2) MATLAB 1-based -> bilinear-sampled MATLAB-sign D (negated legacy)."""
    vals = np.full(len(xy_matlab), np.nan)
    ok = np.isfinite(xy_matlab).all(1)
    vals[ok] = [bilinear_sample(disp_map, x - 1.0, y - 1.0) for x, y in xy_matlab[ok]]
    return -vals


def zhat_from_D(D: np.ndarray, a: float, c: float) -> np.ndarray:
    z = a / (D - c)
    z[D >= c] = np.nan  # MATLAB sign: a<0 needs D<c for positive z
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(NPZ_DIR))
    ap.add_argument("--out", default="tmp/calibration/20261002_model_2x2_column")
    args = ap.parse_args()
    npz_dir = Path(args.npz)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- reference chain + corner observer (identical to half-table)
    refs5, fold_of, sanity = load_references(MODELS, OBS, SL_DIR)
    print(f"reference sanity: frame-equal test Z MAE = {sanity:.3f} mm (expect ~{EXPECTED_MAE})", flush=True)
    keys43, boards, uv_offsets, disp_check = load_observer(FIELD_CAL)
    print(f"observer: 43 boards; disparity vs mat max|diff| = {disp_check:.2e}", flush=True)

    frames = []
    match_dists = []
    for bi, key in enumerate(keys43):
        fold = fold_of[key]
        ref = refs5[(fold, key)]
        pts = boards[bi]
        center_pts = pts[:, :, CENTER_LOCAL]
        cost = np.linalg.norm(center_pts[:, None, :] - ref["xy"][None, :, :], axis=2)
        cost[~np.isfinite(cost)] = 1e6
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        perm = cols[np.argsort(rows)]
        dm = cost[rows, cols]
        match_dists.append(dict(key=key, median=float(np.median(dm)), max=float(dm.max())))
        frames.append(dict(key=key, fold=fold, pts=pts, perm=perm))
    md_max = max(m["max"] for m in match_dists)
    print(f"corner correspondence: max match distance {md_max:.3f} px", flush=True)

    for f in frames:
        f["D_prefield"] = corner_disparity(f["pts"], uv_offsets)
        Dv = f["D_prefield"][:, VIEW_IDX]
        n_views = np.isfinite(Dv).sum(1)
        f["D_corner_mean"] = np.where(n_views >= 18, np.nanmean(Dv, axis=1), np.nan)

    # ---------------- model predictions
    disp_maps = load_model_disp(npz_dir)
    print(f"model npz: {len(disp_maps)}/44 stacks loaded", flush=True)
    for f in frames:
        fid = f["key"].split("/")[1]
        f["D_model"] = sample_model_D(disp_maps[fid], f["pts"][:, :, CENTER_LOCAL])

    # per-frame sanity: model D vs corner-mean D (both MATLAB sign)
    sanity_rows = []
    for f in frames:
        dm, dc = f["D_model"], f["D_corner_mean"]
        m = np.isfinite(dm) & np.isfinite(dc)
        r = float(np.corrcoef(dm[m], dc[m])[0, 1])
        off = dm[m] - dc[m]
        sanity_rows.append(dict(key=f["key"], pearson=r, offset_median=float(np.median(off)),
                                offset_mad=float(np.median(np.abs(off - np.median(off))))))
    worst = max(sanity_rows, key=lambda r: abs(r["offset_median"]))
    print(f"model-vs-corner D sanity: worst-frame median offset {worst['offset_median']:+.4f} px/step "
          f"({worst['key']}); median over frames {np.median([r['offset_median'] for r in sanity_rows]):+.4f}",
          flush=True)

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["perm"]]

    # ---------------- fits: model_prefield x {pnp, sl} x fold (train frames only)
    fits = {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        for fold in range(5):
            train = [f for f in frames if fold_of[f["key"]] != fold]
            D_tr = np.concatenate([f["D_model"] for f in train])
            z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
            ok = np.isfinite(z_tr) & np.isfinite(D_tr)
            if rname == "sl":
                ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
            a, c, n_fit, rms = fit_curve(z_tr[ok], D_tr[ok])
            fits[(rname, fold)] = dict(a=a, c=c, n=n_fit, rms=rms)

    def zhat_model(f, rname):
        fit = fits[(rname, f["fold"])]
        return zhat_from_D(f["D_model"], fit["a"], fit["c"])

    # ---------------- cross evaluation on the 43-frame common set
    results = {}
    per_frame_rows = []
    for rname in ("pnp", "sl"):
        for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
            zs, zr, xs = [], [], []
            for f in frames:
                fold = f["fold"]
                z = zhat_model(f, rname)
                zr_f = ref_of(f, fold, ecol)
                if ename == "eval_sl":
                    zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                zs.append(z)
                zr.append(zr_f)
                xs.append(refs5[(fold, f["key"])]["xy"][f["perm"], 0])
                m2 = np.isfinite(z) & np.isfinite(zr_f)
                if m2.sum() > 0:
                    per_frame_rows.append(dict(key=f["key"], fold=fold, state="model_prefield",
                                               train_ref=rname, eval_ref=ename, n=int(m2.sum()),
                                               mae=float(np.mean(np.abs(z[m2] - zr_f[m2])))))
            zs, zr, xs = np.concatenate(zs), np.concatenate(zr), np.concatenate(xs)
            met = metrics_of(zr, zs)
            met["mae_by_z_third"] = grouped_mae(zr, zs, zr)
            met["mae_by_x_third"] = grouped_mae(zr, zs, xs)
            pf = [r for r in per_frame_rows if r["train_ref"] == rname and r["eval_ref"] == ename]
            met["per_frame_mae_median"] = float(np.median([r["mae"] for r in pf])) if pf else np.nan
            results[f"model_prefield|{rname}|{ename}"] = met
    print("model cross-eval done", flush=True)

    # ---------------- paired differences vs corner observer (same corners, same refs)
    corner_dir = Path("tmp/calibration/20260930_corner_2x2_half_table")
    corner_pc = pd.read_parquet(corner_dir / "per_corner.parquet")
    half_summary = json.loads((corner_dir / "summary.json").read_text(encoding="utf-8"))
    half_fits = half_summary["fits"]

    def corner_z(f, state, rname):
        """Corner-observer z_hat in OBSERVER corner order (aligns with D_model / ref[perm])."""
        if state == "prefield":
            # exact recompute from the half-table fit of this frame's fold
            fit = next(e for e in half_fits[f"prefield|{rname}"] if e["fold"] == f["fold"])
            return zhat_from_D(f["D_corner_mean"], fit["a"], fit["c"])
        col = f"z_{state}_{rname}"
        sub = corner_pc[corner_pc["key"] == f["key"]].set_index("corner_ref_index")
        assert sorted(sub.index) == list(range(88))
        # parquet row corner_ref_index=ri holds observer corner i with perm[i]=ri,
        # so .loc[perm] yields observer order
        return sub[col].loc[list(f["perm"])].to_numpy()

    # validate the parquet ordering path used for dspace against the exact recompute
    pq_check = 0.0
    for f in frames:
        for rname in ("pnp", "sl"):
            a = corner_z(f, "prefield", rname)
            sub = corner_pc[corner_pc["key"] == f["key"]].set_index("corner_ref_index")
            b = sub[f"z_prefield_{rname}"].loc[list(f["perm"])].to_numpy()
            m = np.isfinite(a) & np.isfinite(b)
            pq_check = max(pq_check, float(np.abs(a[m] - b[m]).max()))
    print(f"parquet-vs-recompute prefield corner z max|diff| = {pq_check:.2e}", flush=True)

    paired = {}
    corner_states = ("prefield", "dspace_infold")
    corner_pf = pd.read_csv(corner_dir / "per_frame_metrics.csv")
    for cstate in corner_states:
        for rname in ("pnp", "sl"):
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                dz_m, dz_c, z_m, z_c = [], [], [], []
                fr_m, fr_c = [], []
                for f in frames:
                    fold = f["fold"]
                    zm = zhat_model(f, rname)
                    zc = corner_z(f, cstate, rname)
                    zr_f = ref_of(f, fold, ecol)
                    if ename == "eval_sl":
                        zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                    m = np.isfinite(zm) & np.isfinite(zc) & np.isfinite(zr_f)
                    dz_m.append(np.abs(zm[m] - zr_f[m]))
                    dz_c.append(np.abs(zc[m] - zr_f[m]))
                    z_m.append(zm[m])
                    z_c.append(zc[m])
                    fr_m.append(float(dz_m[-1].mean()))
                    fr_c.append(float(dz_c[-1].mean()))
                dz_m = np.concatenate(dz_m)
                dz_c = np.concatenate(dz_c)
                z_m = np.concatenate(z_m)
                z_c = np.concatenate(z_c)
                diff = dz_m - dz_c  # >0: model worse on this corner
                fr_m = np.asarray(fr_m)
                fr_c = np.asarray(fr_c)
                fdiff = fr_m - fr_c  # >0: model frame-MAE worse
                # sanity: recomputed corner frame MAE must match the half-table csv
                ref_pf = corner_pf[(corner_pf["state"] == cstate) &
                                   (corner_pf["train_ref"] == rname) &
                                   (corner_pf["eval_ref"] == ename)].set_index("key")["mae"]
                assert np.allclose(fr_c, ref_pf.loc[[f["key"] for f in frames]].to_numpy(), atol=1e-9)
                paired[f"corner_{cstate}|model_train_{rname}|{ename}"] = dict(
                    n=int(diff.size),
                    diff_median=float(np.median(diff)),
                    diff_iqr=float(np.percentile(diff, 75) - np.percentile(diff, 25)),
                    diff_mean=float(diff.mean()),
                    diff_abs_median=float(np.median(np.abs(diff))),
                    pred_depth_absdiff_median=float(np.median(np.abs(z_m - z_c))),
                    model_wins_frac=float((diff < 0).mean()),
                    wilcoxon_p=float(scipy.stats.wilcoxon(dz_m, dz_c).pvalue),
                    frame_mae_diff_median=float(np.median(fdiff)),
                    frame_model_wins=int((fdiff < 0).sum()),
                    frame_n=int(fdiff.size),
                    frame_wilcoxon_p=float(scipy.stats.wilcoxon(fr_m, fr_c).pvalue),
                )
    print("paired diffs done", flush=True)

    # ---------------- rankings under each eval reference (MAE over the common 43)
    ranking = {}
    for ename in ("eval_pnp", "eval_sl"):
        rows = []
        for k, v in half_summary["results"].items():
            if k.endswith(ename) and not k.startswith("postfield_asset"):
                rows.append((f"corner:{k}", v["mae"]))
        for rname in ("pnp", "sl"):
            rows.append((f"model_prefield|{rname}", results[f"model_prefield|{rname}|{ename}"]["mae"]))
        rows.append(("corner:postfield_asset(leak-diag) train matching eval",
                     half_summary["results"][f"postfield_asset|{ename.split('_')[1]}|{ename}"]["mae"]))
        rows.sort(key=lambda t: t[1])
        ranking[ename] = [dict(row=name, mae=mae, rank=i + 1) for i, (name, mae) in enumerate(rows)]

    # ---------------- 00028 model-only annex (44th frame; fold-0 test member)
    annex28 = {}
    key28 = "checkerboard/00028"
    if key28 in fold_of:
        fold28 = fold_of[key28]
        ref28 = refs5[(fold28, key28)]
        xy28 = ref28["xy"]
        D28 = sample_model_D(disp_maps["00028"], xy28)
        for rname in ("pnp", "sl"):
            fit = fits[(rname, fold28)]
            z28 = zhat_from_D(D28, fit["a"], fit["c"])
            for ename, ecol in (("eval_pnp", "pnp_z"), ("eval_sl", "sl_z")):
                zr = ref28[ecol].astype(float)
                if ename == "eval_sl":
                    zr = np.where(ref28["valid_mask"], zr, np.nan)
                annex28[f"train_{rname}|{ename}"] = metrics_of(zr, z28)
        annex28["note"] = ("00028 is in the fold-0 test roster; the corner observer missed it "
                           "(79-pt detection rejected); model row uses reference-chain corner xy "
                           "directly. Annex only -- not merged into the 43-frame common-set stats.")

    # ---------------- per-corner parquet + per-frame csv
    recs = []
    for f in frames:
        ref = refs5[(f["fold"], f["key"])]
        perm = f["perm"]
        for i in range(88):
            ri = int(perm[i])
            rec = dict(key=f["key"], fold=f["fold"], corner_ref_index=ri,
                       x=ref["xy"][ri, 0], y=ref["xy"][ri, 1],
                       pnp_z=ref["pnp_z"][ri], sl_z=ref["sl_z"][ri],
                       ref_valid=bool(ref["valid_mask"][ri]),
                       D_corner_mean=f["D_corner_mean"][i], D_model=f["D_model"][i],
                       z_model_trainpnp=float(zhat_model(f, "pnp")[i]),
                       z_model_trainsl=float(zhat_model(f, "sl")[i]))
            recs.append(rec)
    pd.DataFrame(recs).to_parquet(outdir / "per_corner_model.parquet", index=False)
    pd.DataFrame(per_frame_rows).to_csv(outdir / "per_frame_model.csv", index=False)
    pd.DataFrame(sanity_rows).to_csv(outdir / "model_vs_corner_D_sanity.csv", index=False)

    # ---------------- figures
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, rname in zip(axes, ("pnp", "sl")):
        for ename, ecol, marker in (("eval_pnp", "pnp_z", "."), ("eval_sl", "sl_z", "x")):
            zs, zr = [], []
            for f in frames:
                fold = f["fold"]
                z = zhat_model(f, rname)
                zr_f = ref_of(f, fold, ecol)
                if ename == "eval_sl":
                    zr_f = np.where(ref_of(f, fold, "valid_mask"), zr_f, np.nan)
                zs.append(z)
                zr.append(zr_f)
            zs, zr = np.concatenate(zs), np.concatenate(zr)
            m = np.isfinite(zs) & np.isfinite(zr)
            idx = np.where(m)[0]
            sel = rng.choice(idx, min(8000, len(idx)), replace=False)
            ax.plot(zr[sel], (zs - zr)[sel], marker, ms=1, alpha=0.15, label=ename)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"model_prefield x train {rname}: dz vs z_ref")
        ax.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(outdir / "model_cross_eval_dz_vs_z.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, rname in enumerate(("pnp", "sl")):
        for i, ename in enumerate(("eval_pnp", "eval_sl")):
            ax = axes[i, j]
            for cstate in corner_states:
                pdiff = paired[f"corner_{cstate}|model_train_{rname}|{ename}"]
                ax.bar(f"corner\n{cstate}", [pdiff["diff_median"]],
                       yerr=[[pdiff["diff_iqr"] / 2], [pdiff["diff_iqr"] / 2]], alpha=0.7)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"paired |dz| diff (model - corner), train {rname} / {ename}")
            ax.set_ylabel("mm (median, IQR/2)")
    fig.tight_layout()
    fig.savefig(outdir / "paired_absdiff.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ename in zip(axes, ("eval_pnp", "eval_sl")):
        rows = ranking[ename]
        ax.barh([r["row"] for r in rows][::-1], [r["mae"] for r in rows][::-1])
        ax.set_title(f"ranking by held-out MAE ({ename})")
        ax.set_xlabel("mm")
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "rankings.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    dm_all = np.concatenate([f["D_model"] for f in frames])
    dc_all = np.concatenate([f["D_corner_mean"] for f in frames])
    m = np.isfinite(dm_all) & np.isfinite(dc_all)
    sel = rng.choice(np.where(m)[0], min(20000, int(m.sum())), replace=False)
    ax.plot(dc_all[sel], dm_all[sel], ",", alpha=0.2)
    lim = [min(dc_all[sel].min(), dm_all[sel].min()), max(dc_all[sel].max(), dm_all[sel].max())]
    ax.plot(lim, lim, "r-", lw=1)
    ax.set_xlabel("corner observer D (MATLAB sign, px/step)")
    ax.set_ylabel("model D sampled at corner (MATLAB sign)")
    ax.set_title("model vs corner disparity identity check")
    fig.tight_layout()
    fig.savefig(outdir / "model_vs_corner_D.png", dpi=120)
    plt.close(fig)

    # ---------------- summary
    fit_report = {}
    for (rname, fold), fit in fits.items():
        fit_report.setdefault(f"model_prefield|{rname}", []).append(
            dict(fold=fold, a=fit["a"], c=fit["c"], a_legacy=-fit["a"], c_legacy=-fit["c"],
                 n_samples=fit["n"], train_robust_rms=fit["rms"]))
    summary = dict(
        method=("Model column (V6Pretrain/version_4 last.ckpt, sha256 dbdf8c4d...) on 44 prefield "
                "checkerboard stacks; inference on A1003 with the version_4 backup src via src/eval.py "
                "(RealMetaDataset, 9-view axial cross from the 81-page 9x9 stacks, full-frame 768x1024, "
                "eval protocol identical to the existing pointboard eval; pipeline reproduced the "
                "existing pointboard predictions as sanity). pred_disp = legacy-sign px/grid-step "
                "(depth2disp: a/(z+b)+c, coef.mat a=+16516.43 c=-8.30016); converted to MATLAB sign "
                "(D=-pred_disp) and bilinearly sampled at the corner center-view xy. Curve D=a/z+c "
                "refit per (train reference, fold) on TRAIN frames only, soft_l1 f_scale=0.3, depth "
                "gate [1000,2600] mm; conversion z=a/(D-c). No per-view averaging (dense map gives "
                "one value per corner). Same 43-frame common eval set, fold roster and corner "
                "correspondence as the corner half-table; coverage denominator stays 44."),
        boundaries=("References are not truth (PnP: nominal 25 mm board; SL: SDK cache sampling). "
                    "Model column is prefield-only; the D-space in-fold correction and the "
                    "image-domain in-fold field on model output are separate later experiments. "
                    "The 2x2 does not adjudicate K, board scale or SL scale (first-order "
                    "equivalence, see C package)."),
        reference_sanity_frame_equal_test_mae_mm=sanity,
        disparity_implementation_check_max_abs_diff=disp_check,
        corner_match_distance_px=dict(max=md_max, median=float(np.median([m["median"] for m in match_dists]))),
        parquet_ordering_check_max_abs_diff=pq_check,
        model_vs_corner_D_sanity=dict(
            per_frame=sanity_rows,
            worst_frame=worst,
            median_frame_offset=float(np.median([r["offset_median"] for r in sanity_rows])),
        ),
        fits=fit_report,
        results=results,
        paired_diffs=paired,
        rankings=ranking,
        annex_00028=annex28,
        coverage=dict(
            model_frames_inferred=44, model_frames_expected=44,
            common_eval_frames=43, corner_missing=["checkerboard/00028"],
        ),
    )
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote", outdir / "summary.json")

    print("\n=== model cross table (held-out Z MAE mm / slope mm-per-m) ===")
    for rname in ("pnp", "sl"):
        rp = results[f"model_prefield|{rname}|eval_pnp"]
        rs = results[f"model_prefield|{rname}|eval_sl"]
        print(f"model_prefield train={rname:3s} | eval PnP MAE {rp.get('mae', float('nan')):7.3f} "
              f"slope {rp.get('slope_mm_per_m', float('nan')):7.2f}"
              f" | eval SL MAE {rs.get('mae', float('nan')):7.3f} "
              f"slope {rs.get('slope_mm_per_m', float('nan')):7.2f}")
    print("\n=== paired |dz| diffs (model - corner; negative = model better) ===")
    for k, v in paired.items():
        print(f"{k}: median {v['diff_median']:+.3f} mm, |diff| median {v['diff_abs_median']:.3f}, "
              f"|dZpred| median {v['pred_depth_absdiff_median']:.3f}, "
              f"frame wins {v['frame_model_wins']}/{v['frame_n']} "
              f"(frame median {v['frame_mae_diff_median']:+.3f}, frame wilcoxon p={v['frame_wilcoxon_p']:.2e})")
    print("\n=== rankings ===")
    for ename, rows in ranking.items():
        print(ename)
        for r in rows:
            print(f"  {r['rank']}. {r['row']}: {r['mae']:.3f}")


if __name__ == "__main__":
    main()
