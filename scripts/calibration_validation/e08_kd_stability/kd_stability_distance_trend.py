# -*- coding: utf-8 -*-
"""Package C (R4): center-view K/D stability and the held-out Z residual slope.

Question: can plausible intrinsics variation explain the observed PnP-minus-SL Z
residual slope (1222: about -10.4 mm/m)? Three evidence lines per dataset:
  1. whole-frame bootstrap and depth/tilt/FOV-grouped recalibration of K/D
     (same calibrate protocol as the extrinsic experiments, radial2);
  2. controlled perturbations of fx/fy, cx, k1 under the same interleaved-5-fold
     pixel-T protocol -> slope response per unit perturbation;
  3. depth-third-calibrated K evaluated two ways: (a) descriptive diagnostic with
     K fit on all-frame depth thirds (leaks test-fold frames into calibration);
     (b) strict version with depth thirds formed inside each fold's training
     frames only -> how much the held-out slope moves with calibration depth range.
No K is selected by SL test depth; all variants are reported. Reads only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import calibrate, dump, evaluate, fit_extrinsic, orientations, pnp, self_check
from scripts.calibration_validation.common.compare_extrinsic_objectives import load_inputs

N_BOOT = 100
FX_EPS = (-0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.01)
CX_EPS = (-5.0, -2.0, 0.0, 2.0, 5.0)
K1_SCALE = (0.75, 1.0, 1.25)
SEED = 20260930


def params_of(K, D):
    return dict(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                k1=float(D[0]), k2=float(D[1]))


def pstats(vals):
    v = np.asarray(vals, float)
    return dict(n=int(len(v)), mean=float(v.mean()), std=float(v.std()),
                p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()),
                rel_std_pct=float(100 * v.std() / abs(v.mean())))


def fold_protocol_slope(frames, board, size, K_fix, D_fix, splits):
    """Run the interleaved pixel-T protocol with a fixed K/D; returns per-fold rows."""
    rows = []
    for split in splits:
        train = [frames[i] for i in split["train"]]
        test = [frames[i] for i in split["test"]]
        Rp, tp, _ = fit_extrinsic(train, board, K_fix, D_fix)
        paired = {f["key"]: orientations(f, Rp, tp, K_fix, D_fix) for f in frames}
        for f in test:
            o = paired[f["key"]]
            frozen = dict(f, perms=[(o["label"], o["perm"])])
            row, _ = evaluate(frozen, board, K_fix, D_fix, Rp, tp, "pixel", split["fold"])
            row["grouping_SL_cache_Z_mm"] = f["group_depth"]
            rows.append(row)
    return rows


def slope_of(rows):
    z = np.array([r["grouping_SL_cache_Z_mm"] for r in rows])
    b = np.array([r["mean_z_difference_mm"] for r in rows])
    return float(1000 * np.polyfit(z, b, 1)[0])


def mae_of(rows):
    return float(np.mean([r["z_mae_mm"] for r in rows]))


def analyze(ds, args, rng):
    obs = Path(args.observations)
    sl_dir = Path(args.sl_root) / ds / "sl_native"
    d, board, frames = load_inputs(obs, sl_dir, ds)
    size = tuple(reversed(d["camera"]["imageSizeHW"]))
    n = len(frames)
    out = dict(dataset=ds, frames=n, image_size=list(size))

    # reference calibration on all frames
    K_all, D_all, rms_all = calibrate(frames, board, size, "radial2")
    out["reference_all_frames"] = dict(rms_px=rms_all, **params_of(K_all, D_all))

    # 1a. frame bootstrap
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        sub = [frames[i] for i in idx]
        try:
            K, D, rms = calibrate(sub, board, size, "radial2")
        except Exception:
            continue
        boot.append(dict(rms_px=rms, **params_of(K, D)))
    out["bootstrap"] = {k: pstats([b[k] for b in boot]) for k in ("fx", "fy", "cx", "cy", "k1", "k2")}
    out["bootstrap"]["rms_px"] = pstats([b["rms_px"] for b in boot])
    out["bootstrap_n"] = len(boot)

    # 1b. grouped recalibration: depth / tilt / image-x / image-y thirds
    tilts = []
    for f in frames:
        pose = pnp(board, f["xy"], K_all, D_all)
        tilts.append(float(np.degrees(np.arccos(np.clip(abs(pose["R"][2, 2]), 0, 1)))))
    groups_def = {
        "depth": [f["group_depth"] for f in frames],
        "tilt": tilts,
        "image_x": [f["group_x"] for f in frames],
        "image_y": [f["group_y"] for f in frames],
    }
    grouped = {}
    for gname, vals in groups_def.items():
        order = np.argsort(vals, kind="stable")
        thirds = np.array_split(order, 3)
        grows = []
        for gi, sel in enumerate(thirds):
            sub = [frames[i] for i in sel]
            rest = [frames[i] for i in range(n) if i not in set(sel.tolist())]
            K, D, rms = calibrate(sub, board, size, "radial2")
            # extrapolation reprojection on the complement frames
            errs = []
            for f in rest:
                pose = pnp(board, f["xy"], K, D)
                errs.append(pose["rms"])
            grows.append(dict(group=gi, frames=len(sub), own_rms_px=rms,
                              extrapolated_pnp_rms_px=float(np.mean(errs)), **params_of(K, D)))
        grouped[gname] = grows
    out["grouped_recalibration"] = grouped

    # 1c. distortion model comparison on all frames
    dist_models = {}
    for mode in ("pinhole", "radial2"):
        K, D, rms = calibrate(frames, board, size, mode)
        dist_models[mode] = dict(rms_px=rms, **params_of(K, D))
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_USE_LU  # radial3: k3 free
    objs = [np.ascontiguousarray(board[np.isfinite(f["xy"]).all(1)], dtype=np.float32) for f in frames]
    imgs = [np.ascontiguousarray(f["xy"][np.isfinite(f["xy"]).all(1)], dtype=np.float32) for f in frames]
    rms3, K3, D3, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags,
                                             criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))
    D3 = D3.reshape(-1)
    dist_models["radial3"] = dict(rms_px=float(rms3), fx=float(K3[0, 0]), fy=float(K3[1, 1]),
                                  cx=float(K3[0, 2]), cy=float(K3[1, 2]),
                                  k1=float(D3[0]), k2=float(D3[1]), k3=float(D3[4]) if len(D3) > 4 else None)
    out["distortion_models"] = dist_models

    # splits for the fold protocol (interleaved5)
    idx = np.arange(n)
    nfold = min(5, n)
    splits = [dict(fold=fold, test=idx[idx % nfold == fold], train=np.setdiff1d(idx, idx[idx % nfold == fold]))
              for fold in range(nfold)]

    # 2. controlled perturbations, per-fold trained K then perturbed
    pert_rows = {"fx_scale": [], "cx_shift": [], "k1_scale": []}
    for split in splits:
        train = [frames[i] for i in split["train"]]
        Kf, Df, _ = calibrate(train, board, size, "radial2")
        for eps in FX_EPS:
            Kp = Kf.copy()
            Kp[0, 0] *= 1 + eps
            Kp[1, 1] *= 1 + eps
            rows = fold_protocol_slope(frames, board, size, Kp, Df, [split])
            for r in rows:
                r["eps"] = eps
            pert_rows["fx_scale"].extend(rows)
        for dx in CX_EPS:
            Kp = Kf.copy()
            Kp[0, 2] += dx
            rows = fold_protocol_slope(frames, board, size, Kp, Df, [split])
            for r in rows:
                r["eps"] = dx
            pert_rows["cx_shift"].extend(rows)
        for sc in K1_SCALE:
            Dp = Df.copy()
            Dp[0] *= sc
            rows = fold_protocol_slope(frames, board, size, Kf, Dp, [split])
            for r in rows:
                r["eps"] = sc
            pert_rows["k1_scale"].extend(rows)
    pert_summary = {}
    for key, rows in pert_rows.items():
        by_eps = {}
        for r in rows:
            by_eps.setdefault(r["eps"], []).append(r)
        pert_summary[key] = [
            dict(eps=e,
                 slope_pooled=slope_of(rr),
                 slope_fold_mean=float(np.mean([slope_of([x for x in rr if x["fold"] == f]) for f in {x["fold"] for x in rr}])),
                 z_mae_mean=mae_of(rr))
            for e, rr in sorted(by_eps.items())]
    out["perturbation"] = pert_summary
    fx_curve = [(p["eps"], p["slope_pooled"]) for p in pert_summary["fx_scale"]]
    sens = float(np.polyfit([e for e, _ in fx_curve], [s for _, s in fx_curve], 1)[0])
    base_slope = float(next(p["slope_pooled"] for p in pert_summary["fx_scale"] if p["eps"] == 0.0))
    out["fx_sensitivity_mm_per_m_per_1pct"] = sens * 0.01
    out["baseline_slope_mm_per_m"] = base_slope
    out["equivalent_fx_shift_pct_for_baseline"] = -100 * base_slope / sens if sens else None

    # 3a. descriptive: depth-third K fit on ALL frames, evaluated with T refit per fold.
    # The depth thirds include test-fold frames -> calibration leaks into evaluation;
    # kept only as a descriptive diagnostic, superseded by 3b for conclusions.
    depth_k = []
    for grow in grouped["depth"]:
        Kd = np.array([[grow["fx"], 0, grow["cx"]], [0, grow["fy"], grow["cy"]], [0, 0, 1.0]])
        Dd = np.array([grow["k1"], grow["k2"], 0, 0, 0.0])
        rows = fold_protocol_slope(frames, board, size, Kd, Dd, splits)
        depth_k.append(dict(group=grow["group"], frames=grow["frames"], fx=grow["fx"],
                            slope_mm_per_m=slope_of(rows), z_mae_mm=mae_of(rows)))
    out["depth_grouped_K_evaluation"] = depth_k

    # 3b. strict: depth thirds formed inside each fold's TRAIN frames only;
    # K calibrated on a train-only third, T refit on the fold's full train set,
    # slope measured on held-out test frames. No test frame touches K or T.
    strict_rows = []
    for split in splits:
        train_frames = [frames[i] for i in split["train"]]
        depths = np.array([f["group_depth"] for f in train_frames])
        order = np.argsort(depths, kind="stable")
        for gi, sel in enumerate(np.array_split(order, 3)):
            sub = [train_frames[i] for i in sel]
            Kd, Dd, rms_d = calibrate(sub, board, size, "radial2")
            rows = fold_protocol_slope(frames, board, size, Kd, Dd, [split])
            strict_rows.append(dict(fold=int(split["fold"]), train_depth_group=int(gi),
                                    train_frames=len(sub), own_rms_px=rms_d, fx=float(Kd[0, 0]),
                                    slope_mm_per_m=slope_of(rows), z_mae_mm=mae_of(rows)))
    strict_summary = []
    for gi in range(3):
        rr = [r for r in strict_rows if r["train_depth_group"] == gi]
        sl = [r["slope_mm_per_m"] for r in rr]
        strict_summary.append(dict(train_depth_group=gi,
                                   slope_fold_values=[round(v, 3) for v in sl],
                                   slope_fold_mean=float(np.mean(sl)),
                                   slope_fold_std=float(np.std(sl)),
                                   slope_fold_min=float(np.min(sl)), slope_fold_max=float(np.max(sl)),
                                   z_mae_mean=float(np.mean([r["z_mae_mm"] for r in rr])),
                                   fx_mean=float(np.mean([r["fx"] for r in rr]))))
    out["depth_grouped_K_strict_folds"] = dict(per_fold=strict_rows, summary=strict_summary)

    # figures
    outdir = Path(args.out) / ds
    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    fx0 = out["reference_all_frames"]["fx"]
    rel = [100 * (b["fx"] - fx0) / fx0 for b in boot]
    axes[0].hist(rel, bins=24)
    need = out["equivalent_fx_shift_pct_for_baseline"]
    if need is not None:
        axes[0].axvline(need, color="r", lw=1.5, label=f"needed {need:+.2f}%")
        axes[0].legend()
    axes[0].set_title(f"{ds} bootstrap fx dev from all-frame K (%)")
    xs = [p["eps"] * 100 for p in pert_summary["fx_scale"]]
    ys = [p["slope_pooled"] for p in pert_summary["fx_scale"]]
    axes[1].plot(xs, ys, marker="o")
    axes[1].axhline(0, color="gray", lw=0.7)
    axes[1].set_title("Z-slope vs fx perturbation (mm/m per %fx)")
    axes[1].set_xlabel("fx,fy perturbation %")
    labels = [f"g{g['group']}" for g in depth_k]
    xpos = np.arange(len(depth_k))
    axes[2].bar(xpos - 0.2, [g["slope_mm_per_m"] for g in depth_k], width=0.4,
                label="descriptive (all-frame K)")
    axes[2].bar(xpos + 0.2, [g["slope_fold_mean"] for g in strict_summary], width=0.4,
                yerr=[g["slope_fold_std"] for g in strict_summary], capsize=3,
                label="strict folds (train-only K)")
    axes[2].set_xticks(xpos, labels)
    axes[2].axhline(base_slope, color="r", lw=1, ls="--", label=f"baseline {base_slope:.1f}")
    axes[2].legend(fontsize=7)
    axes[2].set_title("slope with depth-third K (mm/m)")
    fig.tight_layout()
    fig.savefig(outdir / "kd_stability.png", dpi=120)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observations", default='runs/calibration/20260930_all_sl/camera_observations.json')
    ap.add_argument("--sl-root", default='runs/calibration/20260930_all_sl')
    ap.add_argument("--datasets", nargs="+", default=["20251222", "20260526_2", "20260319", "20250901"])
    ap.add_argument("--out", default='runs/calibration/20260930_kd_stability')
    args = ap.parse_args()
    assert self_check()
    rng = np.random.default_rng(SEED)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    results = {}
    for ds in args.datasets:
        print(f"== {ds} ==", flush=True)
        r = analyze(ds, args, rng)
        results[ds] = r
        b = r["bootstrap"]["fx"]
        print(f" bootstrap fx std {b['std']:.2f} ({b['rel_std_pct']:.3f}%) | baseline slope {r['baseline_slope_mm_per_m']:.2f} mm/m | "
              f"sensitivity {r['fx_sensitivity_mm_per_m_per_1pct']:.2f} mm/m per 1%fx | needed {r['equivalent_fx_shift_pct_for_baseline']:+.2f}%", flush=True)
    dump(Path(args.out) / "summary.json",
         dict(method="radial2 calibrate (same flags as extrinsic experiments); frame bootstrap B=100 seed=20260930; "
                     "depth/tilt/FOV third grouped recalibration; interleaved5 pixel-T fold protocol for perturbation and depth-K evaluation; "
                     "depth_grouped_K_evaluation is a descriptive diagnostic (K fit on all-frame depth thirds, leaks test-fold frames); "
                     "depth_grouped_K_strict_folds forms depth thirds inside each fold's train frames only (no test frame in K or T); "
                     "slope = linear fit of held-out frame mean Z residual vs SL cache Z",
              boundaries="Slope equivalence between fx error, board pitch error and SL Z-scale error is exact to first order: "
                         "this experiment bounds the K contribution only and cannot assign the residual to any single physical cause. "
                         "No K is selected by SL test metrics; all variants reported.",
              results=results))
    print("wrote", Path(args.out) / "summary.json")


if __name__ == "__main__":
    main()
