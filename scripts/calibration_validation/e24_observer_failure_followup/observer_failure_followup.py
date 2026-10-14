"""E24: offline tail diagnosis and a matched three-observer comparison.

Writes only to --out; source data and existing calibration packages stay read-only.
The 0319 alternative estimators are exploratory, fixed before their evaluation:
half-strength median field, and frame-balanced median field with >=3 frame support.
No hyperparameter is selected from held-out error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import cv2
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay
from scipy.stats import spearmanr, wilcoxon

import scripts.calibration_validation.common.corner_2x2_half_table as C
import scripts.calibration_validation.common.corner_correction_family as F
import scripts.calibration_validation.common.residual_structure_4family as R


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def save_json(path, obj):
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=np.mean(x), median=np.median(x),
                p05=np.percentile(x, 5), p95=np.percentile(x, 95),
                max_abs=np.max(np.abs(x))) if len(x) else dict(n=0)


def stats(diff):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    p = wilcoxon(diff).pvalue if len(diff) >= 8 and np.any(diff) else np.nan
    return dict(n=len(diff), mean=np.mean(diff), median=np.median(diff),
                wins=int((diff < 0).sum()), p=p)


def load(ds):
    frames, meta = R.load_family_frames(ds)
    refs, folds, sanity = C.load_references(F.MODELS.format(ds=ds), F.OBS,
                                           F.SL_DIR.format(ds=ds))
    return frames, meta, refs


def field_apply(D, xy, off, cfg):
    bx, by = F.block_ids_family(xy, cfg["img_w"], cfg["img_h"])
    return D - off[bx, by]


def balanced_field(D, z, xy, ids, cfg):
    """Equal median weight per training frame, with >=3 distinct training frames."""
    bx, by = F.block_ids_family(xy, cfg["img_w"], cfg["img_h"])
    off = np.zeros((4, 3, 37))
    dc = D.copy()
    for _ in range(2):
        a, c, _, _ = C.fit_curve(np.repeat(z, 37), dc.ravel())
        resid = dc - (a / z[:, None] + c)
        for i in range(4):
            for j in range(3):
                sel = (bx == i) & (by == j)
                frame_medians = [np.nanmedian(resid[sel & (ids == k)], axis=0)
                                 for k in np.unique(ids[sel])]
                if len(frame_medians) < 3:
                    continue
                med = np.asarray(frame_medians)
                delta = np.where(np.isfinite(med).sum(0) >= 3,
                                 np.nan_to_num(np.nanmedian(med, axis=0)), 0.0)
                off[i, j] += delta
                dc[sel] -= delta
    a, c, n, rms = C.fit_curve(np.repeat(z, 37), dc.ravel())
    return off, a, c, n, rms


def predict(D, a, c, min_views=18, indices=None):
    vv = C.VIEW_IDX if indices is None else indices
    dv = D[:, vv]
    mean = np.nanmean(dv, axis=1)
    z = a / (mean - c)
    z[(np.isfinite(dv).sum(1) < min_views) | (mean >= c)] = np.nan
    return z


def run_0319(out):
    ds = "20260319"
    frames, meta, refs = load(ds)
    cfg = meta["cfg"]
    fm = R.frame_meta(ds)
    uv = F.load_observer_rows_detect(cfg["detect_mat"])[1]
    fits, cells = {}, []
    for fold in range(5):
        train = [f for f in frames if f["fold"] != fold]
        D = np.concatenate([f["D_prefield"] for f in train])
        xy = np.concatenate([f["xy_center"] for f in train])
        ids = np.concatenate([np.full(len(f["ref_idx"]), i) for i, f in enumerate(train)])
        bx, by = F.block_ids_family(xy, cfg["img_w"], cfg["img_h"])
        for rn, col in (("pnp", "pnp_z"), ("sl", "sl_z")):
            z = np.concatenate([refs[(fold, f["key"])][col][f["ref_idx"]] for f in train])
            valid = np.isfinite(z)
            if rn == "sl":
                valid &= np.concatenate([refs[(fold, f["key"])]["valid_mask"][f["ref_idx"]]
                                         for f in train])
            off, a, c, n, rms = F.fit_trainfold_field_family(D[valid], z[valid], xy[valid],
                                                           cfg["img_w"], cfg["img_h"])
            fits[(fold, rn, "standard")] = dict(off=off, a=a, c=c, n=n, rms=rms)
            half = off * .5
            dc = field_apply(D[valid], xy[valid], half, cfg)
            ah, ch, nh, rh = C.fit_curve(np.repeat(z[valid], 37), dc.ravel())
            fits[(fold, rn, "half")] = dict(off=half, a=ah, c=ch, n=nh, rms=rh)
            ob, ab, cb, nb, rb = balanced_field(D[valid], z[valid], xy[valid], ids[valid], cfg)
            fits[(fold, rn, "frame_balanced")] = dict(off=ob, a=ab, c=cb, n=nb, rms=rb)
        for i in range(4):
            for j in range(3):
                sel = (bx == i) & (by == j)
                selected = np.unique(ids[sel])
                # Actual per-cell z range (both x and y membership).
                zall = np.concatenate([refs[(fold, f["key"])]["pnp_z"][f["ref_idx"]] for f in train])
                zcell = zall[sel]
                cells.append(dict(fold=fold, bx=i, by=j, n_corners=int(sel.sum()),
                                  n_frames=len(selected), zmin=np.min(zcell) if len(zcell) else np.nan,
                                  zmax=np.max(zcell) if len(zcell) else np.nan))
    cell_lookup = {(r["fold"], r["bx"], r["by"]): r for r in cells}
    rows, points, evaluations = [], [], []
    for f in frames:
        fold, key = f["fold"], f["key"]
        ref = refs[(fold, key)]
        zref = ref["pnp_z"][f["ref_idx"]]
        bx, by = F.block_ids_family(f["xy_center"], cfg["img_w"], cfg["img_h"])
        zraw = predict(f["D_prefield"], **{k: meta["fits"][f"pnp|{fold}"][k] for k in ("a", "c")})
        standard = fits[(fold, "pnp", "standard")]
        dc = field_apply(f["D_prefield"], f["xy_center"], standard["off"], cfg)
        zstd = predict(dc, standard["a"], standard["c"])
        zoff_only = predict(dc, meta["fits"][f"pnp|{fold}"]["a"],
                            meta["fits"][f"pnp|{fold}"]["c"])
        zcurve_only = predict(f["D_prefield"], standard["a"], standard["c"])
        dm = np.nanmean(f["D_prefield"][:, C.VIEW_IDX], axis=1)
        offv = standard["off"][bx, by][:, C.VIEW_IDX]
        offm = np.nanmean(np.where(np.isfinite(f["D_prefield"][:, C.VIEW_IDX]), offv, np.nan), axis=1)
        rawfit = meta["fits"][f"pnp|{fold}"]
        expected = rawfit["a"] / zref + rawfit["c"]
        resid = dm - expected
        curve_change = (standard["a"] - rawfit["a"]) / zref + standard["c"] - rawfit["c"]
        effective = offm + curve_change
        direct_resid_after = np.nanmean(dc[:, C.VIEW_IDX], axis=1) - (standard["a"] / zref + standard["c"])
        identity_diff = float(np.nanmax(np.abs(direct_resid_after - (resid-effective))))
        assert identity_diff < 1e-12, (key, identity_diff)
        support = np.asarray([cell_lookup[(fold, i, j)]["n_frames"] for i, j in zip(bx, by)])
        extrap = np.asarray([z < cell_lookup[(fold, i, j)]["zmin"] or
                             z > cell_lookup[(fold, i, j)]["zmax"]
                             for i, j, z in zip(bx, by, zref)])
        trainxy = np.concatenate([g["xy_center"] for g in frames if g["fold"] != fold])
        hull_inside = Delaunay(trainxy).find_simplex(f["xy_center"]) >= 0
        actual_pos = f["pts"] - f["xy_center"][:, :, None]
        duv = np.column_stack((uv[:, 1], uv[:, 0]))
        linear = dm[:, None, None] * duv[None, :, :]
        angular_rms = np.sqrt(np.nanmean((actual_pos.transpose(0, 2, 1)[:, C.VIEW_IDX] -
                                          linear[:, C.VIEW_IDX]) ** 2, axis=(1, 2)))
        rawmae, stdmae = np.mean(np.abs(zraw - zref)), np.mean(np.abs(zstd - zref))
        rows.append(dict(key=key, fold=fold, **fm[key], raw_mae=rawmae,
                         standard_mae=stdmae, delta_mae=stdmae-rawmae,
                         offset_only_mae=np.mean(np.abs(zoff_only-zref)),
                         curve_only_mae=np.mean(np.abs(zcurve_only-zref)),
                         raw_bias=np.mean(zraw-zref), standard_bias=np.mean(zstd-zref),
                         raw_d_resid=np.mean(resid), effective_field=np.mean(effective),
                         mean_offset=np.mean(offm), mean_curve_change=np.mean(curve_change),
                         d_resid_after=np.mean(resid-effective),
                         residual_identity_max_abs=identity_diff,
                         correction_opposed_fraction=np.mean(resid * effective < 0),
                         train_frames_support_min=support.min(),
                         train_frames_support_median=np.median(support),
                         depth_cell_extrap_fraction=extrap.mean(),
                         spatial_hull_extrap_fraction=1-hull_inside.mean(),
                         view_linear_rms_median=np.median(angular_rms),
                         n_finite_views_min=np.isfinite(f["D_prefield"][:, C.VIEW_IDX]).sum(1).min()))
        for i in range(len(zref)):
            points.append(dict(key=key, fold=fold, corner_ref=int(f["ref_idx"][i]),
                               x=f["xy_center"][i, 0], y=f["xy_center"][i, 1],
                               zref=zref[i], raw_z=zraw[i], standard_z=zstd[i],
                               resid_D=resid[i], correction_D=effective[i], offset_D=offm[i],
                               support_frames=int(support[i]), depth_extrap=bool(extrap[i]),
                               spatial_extrap=bool(not hull_inside[i]), angular_rms=angular_rms[i]))
        for rn in ("pnp", "sl"):
            for state in ("raw", "standard", "half", "frame_balanced"):
                fit = meta["fits"][f"{rn}|{fold}"] if state == "raw" else fits[(fold, rn, state)]
                dd = f["D_prefield"] if state == "raw" else field_apply(f["D_prefield"],
                                                                               f["xy_center"], fit["off"], cfg)
                zh = predict(dd, fit["a"], fit["c"])
                for en, col in (("pnp", "pnp_z"), ("sl", "sl_z")):
                    zz = ref[col][f["ref_idx"]]
                    m = np.isfinite(zh) & np.isfinite(zz)
                    if en == "sl":
                        m &= ref["valid_mask"][f["ref_idx"]]
                    evaluations.append(dict(key=key, fold=fold, state=state, train_ref=rn,
                                            eval_ref=en, n=int(m.sum()),
                                            mae=np.mean(np.abs(zh[m]-zz[m]))))
    pf, pp, ev = pd.DataFrame(rows), pd.DataFrame(points), pd.DataFrame(evaluations)
    pf.to_csv(out / "0319_frame_diagnosis.csv", index=False)
    pp.to_csv(out / "0319_point_diagnosis.csv", index=False)
    ev.to_csv(out / "0319_candidates_per_frame.csv", index=False)
    pd.DataFrame(cells).to_csv(out / "0319_training_cells.csv", index=False)
    anchors = {}
    baseline = pd.read_csv('runs/calibration/20261008_20260319_corner_field/per_frame_metrics.csv')
    for state, old_state in (("raw", "prefield"), ("standard", "dspace_infold")):
        now = ev[ev.state == state]
        before = baseline[baseline.state == old_state].copy()
        before["eval_ref"] = before.eval_ref.str.replace("eval_", "", regex=False)
        both = now.merge(before, on=["key", "fold", "train_ref", "eval_ref"], suffixes=("_new", "_old"))
        anchors[state] = dict(n=len(both), max_abs_mae_diff=np.max(np.abs(both.mae_new-both.mae_old)))
    table, paired = {}, {}
    for rn in ("pnp", "sl"):
        for en in ("pnp", "sl"):
            subset = ev[(ev.train_ref == rn) & (ev.eval_ref == en)].pivot(index="key", columns="state", values="mae")
            table[f"{rn}/{en}"] = subset.mean().to_dict()
            for state in ("standard", "half", "frame_balanced"):
                paired[f"{rn}/{en}/{state}"] = stats(subset[state]-subset.raw)
    corr = {}
    for col in ("zbar", "tilt", "cx", "cy", "depth_cell_extrap_fraction",
                "spatial_hull_extrap_fraction", "train_frames_support_min", "view_linear_rms_median"):
        rr = spearmanr(pf[col], pf.delta_mae)
        corr[col] = dict(r=rr.statistic, p=rr.pvalue)
    # Descriptive only: last four images were identified as tails in E23 before this run.
    tails = pf[pf.key.str[-5:].isin(["00036", "00037", "00038", "00039"])]
    res = dict(dataset=ds, n_frames=len(frames), reference_sanity=meta["sanity"],
               corner_identity_max_px=meta["match_max"], anchors=anchors,
               residual_identity_max_abs=pf.residual_identity_max_abs.max(),
               table_frame_equal_mae=table, paired=paired,
               spearman_descriptive= corr, last_four=tails.to_dict("records"),
               fit_parameters={f"{k[0]}|{k[1]}|{k[2]}": {n: f[n] for n in ("a", "c", "n", "rms")}
                               for k, f in fits.items()})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    colors = np.where(pf.delta_mae > 25, "tab:red", "tab:blue")
    ax[0, 0].scatter(pf.raw_mae, pf.standard_mae, c=colors)
    lim = max(pf.raw_mae.max(), pf.standard_mae.max()) * 1.05
    ax[0, 0].plot([0, lim], [0, lim], "k--", lw=1)
    ax[0, 0].set(xlabel="Raw MAE (mm)", ylabel="Corrected MAE (mm)")
    for aa, col in zip(ax.ravel()[1:5], ("zbar", "cx", "depth_cell_extrap_fraction", "view_linear_rms_median")):
        aa.scatter(pf[col], pf.delta_mae, c=colors)
        aa.axhline(0, color="k", lw=.5)
        aa.set(xlabel=col, ylabel="Corrected - raw MAE (mm)")
    for state in ("raw", "standard", "half", "frame_balanced"):
        vals = ev[(ev.train_ref == "pnp") & (ev.eval_ref == "pnp") & (ev.state == state)]
        ax[1, 2].plot(np.arange(len(vals)), vals.mae, label=state)
    ax[1, 2].set(xlabel="Frame order", ylabel="MAE (mm)")
    ax[1, 2].legend(fontsize=8)
    fig.savefig(out / "0319_tail_panels.png", dpi=150)
    plt.close(fig)
    save_json(out / "0319_summary.json", res)
    print("0319", clean(res["table_frame_equal_mae"]), flush=True)
    return res


def run_0524(out):
    ds = "20260524"
    C.DATASET, C.DEPTH_GATE = ds, F.FAMILIES[ds]["depth_gate"]
    refs, folds, sanity = C.load_references(F.MODELS.format(ds=ds), F.OBS,
                                           F.SL_DIR.format(ds=ds))
    fc = sio.loadmat(F.FAMILIES[ds]["field_cal"])
    im, uv = fc["impts2d_valid"].astype(float), fc["uv_offsets"].astype(float)
    paths = [str(p[0]) for p in fc["valid_files_path"].ravel()]
    stem_key = F.detect_key_map(ds)
    # Fixed source-frame row boundaries, verified independently of pooled xy matching.
    mats, anch = {}, []
    for i in range(27):
        stem = Path(paths[i]).stem
        assert stem == f"{i+1:05d}", (i, paths[i])
        key = stem_key[stem]
        pts = im[i*88:(i+1)*88]
        xy = refs[(folds[key], key)]["xy"]
        cost = np.linalg.norm(pts[:, :, 18][:, None, :] - xy[None, :, :], axis=2)
        rr, cc = linear_sum_assignment(cost)
        assert cost[rr, cc].max() < 1e-8, (stem, cost[rr, cc].max())
        mats[stem] = dict(pts=pts, ref_idx=cc[np.argsort(rr)])
        anch.append(dict(stem=stem, match_max_px=float(cost[rr, cc].max())))
    raw_vid = ((uv[:, 0]+4)*9+uv[:, 1]+4).astype(int)
    selected = np.flatnonzero((np.abs(uv).max(1) <= 3) &
                             ((uv[:, 0] == 0) ^ (uv[:, 1] == 0)))
    assert len(selected) == 12
    frames, pointrows, diffrows = [], [], []
    for path in sorted(Path('runs/calibration/20261008_0524_method_compare/intermediates').glob("*.npz")):
        z = np.load(path)
        stem, center = path.stem, z["center_corners"]
        key, mat = stem_key[stem], mats[stem]
        cost = np.linalg.norm((center+1)[:, None, :] - mat["pts"][:, :, 18][None, :, :], axis=2)
        ar, cr = linear_sum_assignment(cost)
        assert np.max(cost[ar, cr]) < 3, (stem, np.max(cost[ar, cr]))
        order = ar[np.argsort(cr)]
        det = z["det_map"].copy()
        repaired = 0
        # Repair per-view index reversal using only image positions, without depth labels.
        for v in raw_vid[selected]:
            c = np.linalg.norm(det[v][:, None, :] - center[None, :, :], axis=2)
            r, ci = linear_sum_assignment(c)
            assert c[r, ci].max() < 12, (stem, v, c[r, ci].max())
            remapped = np.empty_like(det[v])
            remapped[ci] = det[v, r]
            repaired += int(np.any(r != ci))
            det[v] = remapped
        DD = {name: np.full((88, 37), np.nan) for name in ("A", "B", "C")}
        for v in selected:
            dv, du = uv[v]
            if dv == 0:
                bdx, bdy = z["sh_x"][:, int(du+4)], z["sh_y"][:, int(du+4)]
                ok = z["sc_h"][:, int(du+4)] > .3
            else:
                bdx, bdy = z["sv_x"][:, int(dv+4)], z["sv_y"][:, int(dv+4)]
                ok = z["sc_v"][:, int(dv+4)] > .3
            deltaA = det[raw_vid[v]] - center
            DD["A"][:, v] = ((deltaA[:, 0]*du+deltaA[:, 1]*dv)/(du*du+dv*dv))[order]
            DD["B"][:, v] = np.where(ok, (bdx*du+bdy*dv)/(du*du+dv*dv), np.nan)[order]
        DD["C"] = C.compute_D(mat["pts"], uv)
        common = np.ones(88, bool)
        for dd in DD.values():
            common &= np.isfinite(dd[:, selected]).all(1)
        ref_idx = mat["ref_idx"]
        f = dict(key=key, stem=stem, fold=folds[key], ref_idx=ref_idx,
                 D={k: np.nanmean(v[:, selected], axis=1) for k, v in DD.items()}, common=common)
        frames.append(f)
        for cid in range(88):
            pointrows.append(dict(key=key, fold=folds[key], cid=cid, ref_idx=int(ref_idx[cid]),
                                  common=bool(common[cid]), center_match_px=cost[order[cid], cid],
                                  A=f["D"]["A"][cid], B=f["D"]["B"][cid], C=f["D"]["C"][cid]))
        diffrows.append(dict(key=key, fold=folds[key], n_common=int(common.sum()),
                             **{f"n_full_views_{o}": int(np.isfinite(DD[o][:, selected]).all(1).sum())
                                for o in ("A", "B", "C")},
                             center_match_p95_px=np.percentile(cost[order, np.arange(88)], 95),
                             repaired_views=repaired,
                             pnp_z_median_mm=np.median(refs[(folds[key], key)]["pnp_z"][ref_idx][common]),
                             **{f"median_D_{o}": np.median(f["D"][o][common]) for o in ("A", "B", "C")},
                             **{f"{a}_minus_{b}": np.median((f["D"][a]-f["D"][b])[common])
                                for a, b in (("A", "B"), ("A", "C"), ("B", "C"))}))
    evaluations, fits = [], {}
    for fold in range(5):
        train = [f for f in frames if f["fold"] != fold]
        for rn, col in (("pnp", "pnp_z"), ("sl", "sl_z")):
            for observer in ("A", "B", "C"):
                dtrain, ztrain = [], []
                for f in train:
                    zz = refs[(fold, f["key"])][col][f["ref_idx"]]
                    ok = f["common"] & np.isfinite(zz)
                    if rn == "sl":
                        ok &= refs[(fold, f["key"])]["valid_mask"][f["ref_idx"]]
                    dtrain.extend(f["D"][observer][ok])
                    ztrain.extend(zz[ok])
                C.STORED_A_LEGACY, C.STORED_C_LEGACY = -1000., 1.
                a, c, n, rms = C.fit_curve(np.asarray(ztrain), np.asarray(dtrain))
                fits[f"{fold}|{rn}|{observer}"] = dict(a=a, c=c, n=n, rms=rms,
                                                       n_train_frames=len(train))
                for f in frames:
                    if f["fold"] != fold:
                        continue
                    zh = a / (f["D"][observer]-c)
                    for en, ecol in (("pnp", "pnp_z"), ("sl", "sl_z")):
                        zz = refs[(fold, f["key"])][ecol][f["ref_idx"]]
                        ok = f["common"] & np.isfinite(zz) & np.isfinite(zh)
                        if en == "sl":
                            ok &= refs[(fold, f["key"])]["valid_mask"][f["ref_idx"]]
                        evaluations.append(dict(key=f["key"], fold=fold, observer=observer,
                                                train_ref=rn, eval_ref=en, n=int(ok.sum()),
                                                mae=np.mean(np.abs(zh[ok]-zz[ok])),
                                                bias=np.mean(zh[ok]-zz[ok]), a=a, c=c))
    ev, dr, pr = pd.DataFrame(evaluations), pd.DataFrame(diffrows), pd.DataFrame(pointrows)
    ev.to_csv(out / "0524_three_observers_per_frame.csv", index=False)
    dr.to_csv(out / "0524_three_observers_disparity.csv", index=False)
    pr.to_csv(out / "0524_three_observers_points.csv", index=False)
    table, paired = {}, {}
    for rn in ("pnp", "sl"):
        for en in ("pnp", "sl"):
            subset = ev[(ev.train_ref == rn) & (ev.eval_ref == en)].pivot(index="key", columns="observer", values="mae")
            table[f"{rn}/{en}"] = subset.mean().to_dict()
            for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
                paired[f"{rn}/{en}/{a}-{b}"] = stats(subset[a]-subset[b])
    res = dict(dataset=ds, n_frames=len(frames), n_common_points=int(pr.common.sum()),
               n_initial_full_view_points={o: int(dr[f"n_full_views_{o}"].sum()) for o in ("A", "B", "C")},
               reference_sanity=sanity, mat_frame_identity_anchors=anch,
               shared_views_0based_local=selected, uv_offsets=uv[selected],
               raw_stack_views_0based=raw_vid[selected],
               disparity_difference={c: summary(dr[c]) for c in ("A_minus_B", "A_minus_C", "B_minus_C")},
               table_frame_equal_mae=table, paired=paired, fits=fits,
               boundary="Third observer C is production MATLAB detector, not ground truth. "
                        "Fits use selected 12 frames, common 12 noncentral cross views, "
                        "and identical complete-view common masks. A/C are fit separately "
                        "inside each outer fold with that fold's train-fitted K/D/T references.")
    save_json(out / "0524_summary.json", res)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for c in ("A_minus_B", "A_minus_C", "B_minus_C"):
        ax[0].plot(np.arange(len(dr)), dr[c], marker="o", label=c)
    ax[0].set(xlabel="Selected frame order", ylabel="Median difference (px/view-step)")
    ax[0].legend(fontsize=8)
    ax[1].scatter(pr.loc[pr.common, "A"], pr.loc[pr.common, "C"], s=3, label="A vs C")
    ax[1].scatter(pr.loc[pr.common, "B"], pr.loc[pr.common, "C"], s=3, label="B vs C")
    ax[1].set(xlabel="A or B disparity", ylabel="C disparity")
    ax[1].legend(fontsize=8)
    subset = ev[(ev.train_ref == "pnp") & (ev.eval_ref == "pnp")]
    for observer, g in subset.groupby("observer"):
        g = g.sort_values("key")
        ax[2].plot(np.arange(len(g)), g.mae, marker="o", label=observer)
    ax[2].set(xlabel="Selected frame order", ylabel="Held-out MAE (mm)")
    ax[2].legend()
    fig.savefig(out / "0524_three_observers.png", dpi=150)
    plt.close(fig)
    print("0524", clean(table), flush=True)
    return res


def run_0319_quality(out):
    """Reference-free angular linearity and image quality; no error-based exclusion."""
    ds = "20260319"
    cfg = F.FAMILIES[ds]
    det_frames, uv, _, _ = F.load_observer_rows_detect(cfg["detect_mat"])
    selected = np.flatnonzero(((uv[:, 0] == 0) & (np.abs(uv[:, 1]) == 3)) |
                             ((uv[:, 1] == 0) & (np.abs(uv[:, 0]) == 3)) |
                             (np.abs(uv).sum(1) == 0))
    vidx = ((uv[selected, 0] + 4)*9 + uv[selected, 1] + 4).astype(int)
    U = np.column_stack((uv[:, 1], uv[:, 0]))[C.VIEW_IDX]
    rows, views = [], []
    for stem, pts in det_frames:
        delta = (pts - pts[:, :, 18, None]).transpose(0, 2, 1)[:, C.VIEW_IDX]
        errs = np.full((88, 36), np.nan)
        for i in range(88):
            m = np.isfinite(delta[i]).all(1)
            if m.sum() >= 6:
                fit = np.linalg.lstsq(U[m], delta[i, m], rcond=None)[0]
                errs[i, m] = np.linalg.norm(delta[i, m] - U[m] @ fit, axis=1)
        image_records = []
        with tifffile.TiffFile(Path("D:/BBNC/Dataset/20260319/checker_remap") / f"{stem}.tif") as tf:
            for vi, li in zip(vidx, selected):
                gray = tf.pages[int(vi)].asarray().astype(np.float32)
                p1, p99 = np.percentile(gray, [1, 99])
                gray = np.clip((gray-p1) / max(p99-p1, 1e-6), 0, 1)
                eig = cv2.cornerMinEigenVal(gray, blockSize=5, ksize=3)
                quality, contrast = [], []
                edge = []
                for xy in pts[:, :, li] - 1:
                    if not np.isfinite(xy).all():
                        continue
                    quality.append(float(cv2.getRectSubPix(eig, (5, 5), tuple(xy)).max()))
                    contrast.append(float(cv2.getRectSubPix(gray, (17, 17), tuple(xy)).std()))
                    edge.append(min(xy[0], xy[1], gray.shape[1]-1-xy[0], gray.shape[0]-1-xy[1]) < 12)
                record = dict(key=f"checker_remap/{stem}", local_view=int(li), raw_page_0based=int(vi),
                              eig_median=float(np.median(quality)), contrast_median=float(np.median(contrast)),
                              edge_fraction=float(np.mean(edge)), raw_p99_minus_p01=float(p99-p1))
                views.append(record)
                image_records.append(record)
        center = next(r for r in image_records if r["local_view"] == 18)
        noncenter = [r for r in image_records if r["local_view"] != 18]
        rows.append(dict(key=f"checker_remap/{stem}",
                         affine_angular_error_median_px=float(np.nanmedian(errs)),
                         affine_angular_error_p95_px=float(np.nanpercentile(errs, 95)),
                         affine_angular_gt2px_fraction=float(np.nanmean(errs > 2)),
                         center_eig_median=center["eig_median"],
                         center_contrast_median=center["contrast_median"],
                         angular_eig_ratio=float(np.median([r["eig_median"] for r in noncenter]) / center["eig_median"]),
                         center_edge_fraction=center["edge_fraction"]))
    pf = pd.DataFrame(rows)
    pd.DataFrame(views).to_csv(out / "0319_image_quality_by_view.csv", index=False)
    pf.to_csv(out / "0319_image_angular_quality.csv", index=False)
    diag = pd.read_csv(out / "0319_frame_diagnosis.csv").merge(pf, on="key")
    corr = {col: dict(zip(("r", "p"), spearmanr(diag[col], diag.delta_mae)))
            for col in pf.columns if col != "key"}
    res = dict(n_frames=len(pf), views_per_frame=len(selected),
               spearman_descriptive=corr,
               last_four=diag[diag.key.str[-5:].isin(["00036", "00037", "00038", "00039"])].to_dict("records"),
               boundary="Corner eigenvalue/contrast use per-view 1..99 percentile normalization, "
                        "so these are relative localization/texture proxies, not photon efficiency or noise truth. "
                        "Angular residual allows a full 2x2 linear mapping per corner, unlike the isotropic D model.")
    save_json(out / "0319_quality_summary.json", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path('runs/calibration/20261009_observer_failure_followup'))
    ap.add_argument("--part", choices=("all", "0319", "0524"), default="all")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "protocol.json", dict(
        date="2026-10-09", references="PnP and SL, neither treated as truth",
        candidates_0319=["standard field (E23 regression)",
                         "fixed 0.5 offset strength, then train-only A/C refit",
                         "equal per-frame median field with minimum 3 distinct training frames"],
        candidate_status="Exploratory fixed before execution; no held-out selection",
        matched_0524="Known source-frame rows, common cross offsets +/-1,+/-2,+/-3; "
                     "all 12 views finite for each of A/B/C, same point mask and curve objective",
        write_scope=str(args.out)))
    results = {}
    if args.part in ("all", "0319"):
        results["0319"] = run_0319(args.out)
        results["0319_quality"] = run_0319_quality(args.out)
    if args.part in ("all", "0524"):
        results["0524"] = run_0524(args.out)
    save_json(args.out / f"summary_{args.part}.json", results)
    combined = {name: json.loads((args.out / filename).read_text(encoding="utf-8"))
                for name, filename in (("0319", "0319_summary.json"),
                                       ("0319_quality", "0319_quality_summary.json"),
                                       ("0524", "0524_summary.json"))
                if (args.out / filename).exists()}
    save_json(args.out / "summary.json", combined)


if __name__ == "__main__":
    main()
