# -*- coding: utf-8 -*- noqa
"""E20: direct four-family comparison of corner disparity-residual structure
(1222, 0526_2, 0526, 0524) -- work-1 of the 2026-10-07 batch, answering why the
output-domain in-fold D-space correction helps 1222/0526_2/0526 but shows no
detectable benefit on 0524 (E19).

SAME residual definition for all families:
    resid_{c,v} = D_{c,v} - (a_fold / z_c + c_fold)
per roster frame, with its OWN fold's train-only prefield fit (a, c) and its own
fold's reference chain (held-out frame every time; no train contact). Primary
reference = PnP z; SL z (valid-masked) computed as sensitivity. Units: px of
disparity per view-step (production convention).

Per family metrics (frames are the statistical unit):
1. per-view mean residual profile and robust dispersion (MAD*1.4826)
2. static-field split-half stability: 200 random frame-halves, per-(block,view)
   cell medians per half, Pearson correlation between halves over cells
   (directly: does a stable per-(block,view) field exist = the correction target)
3. descriptive variance split: RMS of cell-median field vs within-cell robust
   std (algebraic split, NOT independent physical contributions)
4. depth dependence: frame-level mean-resid vs zbar OLS; pooled resid vs z
   binned profile
5. pose/position dependence: frame-level mean-resid vs tilt / cx / cy OLS t-stats
6. noise amplification: |dZ/dD| = Z^2/|A| per corner (A = fold prefield fit),
   within-cell disparity noise -> implied Z noise; compared to observed
   held-out prefield MAE

Reads source assets only; writes only to --out. No MATLAB, no model inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scripts.calibration_validation.common.corner_2x2_half_table as C  # noqa: E402
import scripts.calibration_validation.common.corner_correction_family as F  # noqa: E402

FAMILY_LIST = ["20251222", "20260526_2", "20260526", "20260524"]
N_SPLITS = 200
MIN_CELL = 8          # min samples for a (block,view) cell median
RNG = np.random.default_rng(20261007)

PER_FRAME_JSON = 'runs\\calibration\\20260930_all_sl\\{ds}\\extrinsic_verified\\per_frame.json'


def robust_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def load_family_frames(ds):
    """Mirror corner_correction_family.main up to prefield fits; return frames
    with per-corner residuals (both references) attached."""
    cfg = F.FAMILIES[ds]
    C.DATASET = ds
    C.DEPTH_GATE = cfg["depth_gate"]
    refs5, fold_of, sanity = C.load_references(
        F.MODELS.format(ds=ds), F.OBS, F.SL_DIR.format(ds=ds))
    if "detect_mat" in cfg:
        det_frames, uv_offsets, disp_check, n_files = F.load_observer_rows_detect(cfg["detect_mat"])
        D_all = C.compute_D(np.concatenate([p for _, p in det_frames]), uv_offsets)
    else:
        im_rows, uv_offsets, disp_check, n_files = F.load_observer_rows(cfg["field_cal"])
        D_all = C.compute_D(im_rows, uv_offsets)
    Dv = D_all[:, C.VIEW_IDX].ravel()
    a0 = float(np.median(np.abs(Dv[np.isfinite(Dv)]))) * 1000.0
    C.STORED_A_LEGACY = -a0
    C.STORED_C_LEGACY = 1.0

    if "detect_mat" in cfg:
        frames, leftover, match_costs = F.pair_detect_frames(det_frames, refs5, fold_of, ds)
    else:
        frames, leftover, match_costs = F.pair_rows_to_frames(im_rows, refs5, fold_of)
    for f in frames:
        f["D_prefield"] = C.corner_disparity(f["pts"], uv_offsets)
        f["xy_center"] = f["pts"][:, :, C.CENTER_LOCAL]

    def ref_of(f, fold, col):
        return refs5[(fold, f["key"])][col][f["ref_idx"]]

    fits = {}
    for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
        for fold in range(5):
            train = [f for f in frames if f["fold"] != fold]
            D_tr = np.concatenate([f["D_prefield"] for f in train])
            z_tr = np.concatenate([ref_of(f, fold, rcol) for f in train])
            ok = np.isfinite(z_tr)
            if rname == "sl":
                ok &= np.concatenate([ref_of(f, fold, "valid_mask") for f in train])
            a, c, n, rms = C.fit_curve(np.repeat(z_tr[ok], 37), D_tr[ok].ravel())
            fits[(rname, fold)] = dict(a=a, c=c, n=n, rms=rms)

    for f in frames:
        for rname, rcol in (("pnp", "pnp_z"), ("sl", "sl_z")):
            z = ref_of(f, f["fold"], rcol).astype(float)
            if rname == "sl":
                z = np.where(ref_of(f, f["fold"], "valid_mask"), z, np.nan)
            a, c = fits[(rname, f["fold"])]["a"], fits[(rname, f["fold"])]["c"]
            f[f"resid_{rname}"] = f["D_prefield"] - (a / z[:, None] + c)
            f[f"z_{rname}"] = z
    meta = dict(cfg=cfg, sanity=sanity, disp_check=disp_check, n_files=n_files,
                leftover_rows=len(leftover),
                match_max=float(np.nanmax(match_costs)),
                fits={f"{k[0]}|{k[1]}": v for k, v in fits.items()})
    return frames, meta


def frame_meta(ds):
    """Per-frame tilt/cx/cy/zbar from the all-SL per_frame.json (pixel primary)."""
    rows = json.loads(Path(PER_FRAME_JSON.format(ds=ds)).read_text(encoding="utf-8"))
    out = {}
    for e in rows:
        if (e["kd_mode"], e["scheme"], e["mode"]) != ("train_radial2", "interleaved5", "pixel"):
            continue
        out[e["key"]] = dict(
            tilt=float(e["board_tilt_from_optical_axis_deg"]),
            cx=float(e["grouping_center_x"]), cy=float(e["grouping_center_y"]),
            zbar=float(e["mean_pnp_z_mm"]))
    return out


def cell_medians(resid, bx, by, nx, ny):
    """Per-(block,view) median residual; (nx,ny,37) with NaN where <MIN_CELL."""
    med = np.full((nx, ny, 37), np.nan)
    cnt = np.zeros((nx, ny, 37), int)
    for bxi in range(nx):
        for byi in range(ny):
            sel = (bx == bxi) & (by == byi)
            if sel.sum() == 0:
                continue
            r = resid[sel]
            for v in range(37):
                rv = r[:, v]
                rv = rv[np.isfinite(rv)]
                cnt[bxi, byi, v] = len(rv)
                if len(rv) >= MIN_CELL:
                    med[bxi, byi, v] = np.median(rv)
    return med, cnt


def analyze_family(ds, frames, meta):
    cfg = meta["cfg"]
    nx, ny, _, _ = F.grid_shape(cfg["img_w"], cfg["img_h"], None)
    fm = frame_meta(ds)

    # pooled arrays (primary pnp)
    R = np.concatenate([f["resid_pnp"] for f in frames])       # (N,37)
    Z = np.concatenate([f["z_pnp"] for f in frames])
    XY = np.concatenate([f["xy_center"] for f in frames])
    key_of = np.concatenate([[f["key"]] * f["resid_pnp"].shape[0] for f in frames])
    bx, by = F.block_ids_family(XY, cfg["img_w"], cfg["img_h"])

    # 1. per-view profile / dispersion
    view_mean = np.array([np.nanmean(R[:, v]) for v in range(37)])
    view_std = np.array([robust_std(R[:, v]) for v in range(37)])

    # 2. split-half stability of the (block,view) median field
    keys = np.array(sorted(set(key_of)))
    corrs = []
    for _ in range(N_SPLITS):
        half = set(RNG.choice(keys, size=len(keys) // 2, replace=False))
        m1 = np.array([k in half for k in key_of])
        med1, _ = cell_medians(R[m1], bx[m1], by[m1], nx, ny)
        med2, _ = cell_medians(R[~m1], bx[~m1], by[~m1], nx, ny)
        ok = np.isfinite(med1) & np.isfinite(med2)
        ok[:, :, C.CENTER_LOCAL] = False
        if ok.sum() < 20:
            continue
        corrs.append(float(np.corrcoef(med1[ok], med2[ok])[0, 1]))
    split_half = dict(n_splits=len(corrs), median=float(np.median(corrs)),
                      q05=float(np.percentile(corrs, 5)),
                      q95=float(np.percentile(corrs, 95)))

    # 3. descriptive variance split (all frames)
    med_all, cnt = cell_medians(R, bx, by, nx, ny)
    cell_field = med_all[bx, by]                              # (N,37)
    resid_v = R[:, C.VIEW_IDX].ravel()
    field_v = cell_field[:, C.VIEW_IDX].ravel()
    okv = np.isfinite(resid_v) & np.isfinite(field_v)
    total_std = robust_std(resid_v[okv])
    static_rms = float(np.sqrt(np.nanmean(field_v[okv] ** 2)))
    within_std = robust_std((resid_v - field_v)[okv])
    var_split = dict(total_robust_std=total_std, static_field_rms=static_rms,
                     within_cell_robust_std=within_std,
                     static_rms_over_within=static_rms / within_std if within_std else np.nan)

    # 4. depth dependence: frame-level mean resid vs zbar; pooled binned profile
    fr_rows = []
    for f in frames:
        k = f["key"]
        if k not in fm:
            continue
        fr_rows.append(dict(key=k, fold=f["fold"], **fm[k],
                            resid_mean=float(np.nanmean(f["resid_pnp"][:, C.VIEW_IDX]))))
    fd = pd.DataFrame(fr_rows)
    depth_ols = dict()
    if len(fd) >= 8:
        sl, ic, r, p, se = scipy.stats.linregress(fd.zbar, fd.resid_mean)
        depth_ols = dict(slope_px_per_m=float(sl * 1000), t=float(sl / se),
                         n=int(len(fd)))
    zb = np.asarray(fd.zbar) if len(fd) else np.array([])

    # 5. pose/position dependence (frame level)
    pose_ols = {}
    for name in ("tilt", "cx", "cy"):
        if len(fd) >= 8:
            sl, ic, r, p, se = scipy.stats.linregress(fd[name], fd.resid_mean)
            pose_ols[name] = dict(slope=float(sl), t=float(sl / se), n=int(len(fd)))

    # 6. noise amplification: |dZ/dD| = Z^2/|A|, within-cell noise -> Z noise
    A = np.array([abs(meta["fits"][f"pnp|{f['fold']}"]["a"]) for f in frames])
    a_per_corner = np.concatenate([np.full(f["resid_pnp"].shape[0], A[i])
                                   for i, f in enumerate(frames)])
    sens = Z ** 2 / a_per_corner                              # mm per px
    sens_v = np.repeat(sens, len(C.VIEW_IDX))
    sens_med = float(np.nanmedian(sens))
    z_noise = sens * within_std                               # per-corner implied
    # observed held-out prefield MAE per frame (exact same formula as stage A)
    maes = []
    for f in frames:
        fit = meta["fits"][f"pnp|{f['fold']}"]
        Dv = f["D_prefield"][:, C.VIEW_IDX]
        nv = np.isfinite(Dv).sum(1)
        Dm = np.where(nv >= C.MIN_VIEWS_CORNER, np.nanmean(Dv, axis=1), np.nan)
        zh = fit["a"] / (Dm - fit["c"])
        zh[Dm >= fit["c"]] = np.nan
        m = np.isfinite(zh) & np.isfinite(f["z_pnp"])
        maes.append(float(np.mean(np.abs(zh[m] - f["z_pnp"][m]))))
    obs_mae = float(np.mean(maes))

    # SL-reference sensitivity: same split-half on resid_sl (quick check only)
    Rs = np.concatenate([f["resid_sl"] for f in frames])
    med_all_sl, _ = cell_medians(Rs, bx, by, nx, ny)
    field_sl = med_all_sl[bx, by][:, C.VIEW_IDX].ravel()
    resid_sl_v = Rs[:, C.VIEW_IDX].ravel()
    oks = np.isfinite(resid_sl_v) & np.isfinite(field_sl)
    sl_static_rms = float(np.sqrt(np.nanmean(field_sl[oks] ** 2))) if oks.any() else np.nan

    return dict(
        n_frames=len(frames), grid=f"{nx}x{ny}",
        view_mean={str(v): float(view_mean[v]) for v in range(37)},
        view_robust_std={str(v): float(view_std[v]) for v in range(37)},
        split_half_stability=split_half,
        var_split=var_split, sl_static_field_rms=sl_static_rms,
        depth_ols_framelevel=depth_ols, pose_ols_framelevel=pose_ols,
        sensitivity_mm_per_px_median=sens_med,
        sensitivity_mm_per_px_iqr=[float(np.nanpercentile(sens, 25)),
                                   float(np.nanpercentile(sens, 75))],
        implied_z_noise_mm_median=float(np.nanmedian(z_noise)),
        observed_prefield_mae_mm_frameequal=obs_mae,
        a_prefield_pnp_folds=[meta["fits"][f"pnp|{k}"]["a"] for k in range(5)],
        zbar_range_mm=[float(fd.zbar.min()), float(fd.zbar.max())] if len(fd) else None,
        tilt_range_deg=[float(fd.tilt.min()), float(fd.tilt.max())] if len(fd) else None,
        frame_level=fr_rows,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default='runs\\calibration\\20261007_residual_structure_4family')
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    results = {}
    for ds in FAMILY_LIST:
        print(f"=== {ds} ===", flush=True)
        frames, meta = load_family_frames(ds)
        disp_txt = (f"{meta['disp_check']:.1e}" if meta['disp_check'] is not None else "n/a")
        print(f"frames {len(frames)}, sanity {meta['sanity']:.3f} "
              f"(expect ~{meta['cfg']['expected_mae']}), disp {disp_txt}, "
              f"match {meta['match_max']:.3f}px", flush=True)
        res = analyze_family(ds, frames, meta)
        res["reference_sanity"] = meta["sanity"]
        res["disparity_check"] = meta["disp_check"]
        results[ds] = res
        sh = res["split_half_stability"]
        vs = res["var_split"]
        print(f"  split-half stability r: median {sh['median']:.3f} "
              f"[{sh['q05']:.3f},{sh['q95']:.3f}]; static RMS {vs['static_field_rms']:.4f}px "
              f"vs within std {vs['within_cell_robust_std']:.4f}px; "
              f"sens {res['sensitivity_mm_per_px_median']:.1f} mm/px; "
              f"implied z-noise {res['implied_z_noise_mm_median']:.2f}mm vs "
              f"observed MAE {res['observed_prefield_mae_mm_frameequal']:.2f}mm",
              flush=True)

    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)

    # cross-family figure
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ds in FAMILY_LIST:
        res = results[ds]
        vm = [res["view_mean"][str(v)] for v in range(37)]
        vsd = [res["view_robust_std"][str(v)] for v in range(37)]
        axes[0, 0].plot(vm, label=ds, lw=1)
        axes[0, 1].plot(vsd, label=ds, lw=1)
    axes[0, 0].set_title("per-view mean residual (px)")
    axes[0, 1].set_title("per-view robust std (px)")
    axes[0, 0].legend(fontsize=8)
    sh = [results[ds]["split_half_stability"] for ds in FAMILY_LIST]
    x = np.arange(len(FAMILY_LIST))
    axes[0, 2].bar(x, [s["median"] for s in sh],
                   yerr=[[s["median"] - s["q05"] for s in sh],
                         [s["q95"] - s["median"] for s in sh]])
    axes[0, 2].set_xticks(x, FAMILY_LIST, rotation=20)
    axes[0, 2].set_title("split-half field stability (Pearson r)")
    w = 0.35
    axes[1, 0].bar(x - w / 2, [results[ds]["var_split"]["static_field_rms"] for ds in FAMILY_LIST], w, label="static field RMS")
    axes[1, 0].bar(x + w / 2, [results[ds]["var_split"]["within_cell_robust_std"] for ds in FAMILY_LIST], w, label="within-cell std")
    axes[1, 0].set_xticks(x, FAMILY_LIST, rotation=20)
    axes[1, 0].set_title("residual split (px)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].bar(x, [results[ds]["sensitivity_mm_per_px_median"] for ds in FAMILY_LIST])
    axes[1, 1].set_xticks(x, FAMILY_LIST, rotation=20)
    axes[1, 1].set_title("|dZ/dD| = Z^2/|A| median (mm/px)")
    axes[1, 2].bar(x - w / 2, [results[ds]["implied_z_noise_mm_median"] for ds in FAMILY_LIST], w, label="implied z noise")
    axes[1, 2].bar(x + w / 2, [results[ds]["observed_prefield_mae_mm_frameequal"] for ds in FAMILY_LIST], w, label="observed MAE")
    axes[1, 2].set_xticks(x, FAMILY_LIST, rotation=20)
    axes[1, 2].set_title("noise amplification vs observed (mm)")
    axes[1, 2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "four_family_panels.png", dpi=130)
    print("wrote", outdir)


if __name__ == "__main__":
    main()
