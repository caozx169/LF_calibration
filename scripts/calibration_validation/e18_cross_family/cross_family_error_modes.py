# -*- coding: utf-8 -*-
"""Cross-family error-mode table (E18, work-2 of offline_cross_family_handoff.md).

Extends the E14/E16 phenomenon analysis from 1222 to every LF+SL paired batch in
tmp/calibration/20260930_all_sl/*/extrinsic_verified. NO new fitting: reads the
existing per_frame.json (pixel objective, interleaved5, train_radial2 primary;
storedKD_diagnostic as a separate column) and models.json (K for the principal
point used to reference the FOV radius).

Per batch:
- n frames, depth span, tilt range, mean K (fx, principal point)
- frame-equal Z MAE / RMSE, signed whole-board offset mu (mean/median)
- distance trend: slope of mu vs mean SL depth (mm/m and equivalent %/m), r
- squared decomposition of per-corner divergence MSE into algebraic terms
  (common mean^2 / inter-frame variance / intra-frame variance) -- these are
  ALGEBRAIC shares of the total MSE, not independent physical contributions
  (E14 wording, 2026-10-05 revision)
- lateral x/y MAE, PnP and SL->LF reprojection medians
- OLS mu ~ zbar + tilt + cx + cy + rfov (only when n>=12 and depth span>=300mm)
- storedKD diagnostic slope for comparison

Nominal-scale-conflict batches (20241025/20241126/20250414) and the legacy_tmp
parameter branch are computed but flagged, never ranked with ordinary batches.
1% relative depth-scale error <=> 10 mm/m slope is the universal equivalence
band reference (independent of family).

Output: tmp/calibration/20261005_cross_family_modes/{per_batch_modes.csv,
summary.json, modes_panels.png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20260930_all_sl')
OUT = Path('D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20261005_cross_family_modes')

# strata from the qualification inventory (docs/calibration/experiments/
# 20260930_qualification_inventory/qualification_inventory.json), hardcoded to
# keep this script independent of doc-format changes; source: 2026-09-30.
STRATUM = {
    "20251031": "conditional", "20251222": "comparable", "20260319": "comparable",
    "20260524": "comparable", "20260526": "comparable", "20260526_2": "comparable",
    "20260604": "conditional", "20250802": "comparable", "20250813": "comparable",
    "20250901": "conditional", "20250903": "comparable", "20250820": "conditional",
    "20241013": "conditional", "20241025": "excluded_nominal_conflict",
    "20241111": "conditional", "20241125": "comparable",
    "20241126": "excluded_nominal_conflict", "20241202": "comparable",
    "20241224": "conditional", "20250317": "comparable",
    "20250414": "excluded_nominal_conflict", "20250515_1": "comparable",
    "20250515_2": "comparable", "20251223": "comparable", "20260318": "comparable",
    "20260418": "comparable", "20250514": "comparable",
    "legacy_tmp": "excluded_param_branch",
}
# family registration from families.md (2026-09-30); "待核" = not individually
# confirmed there, grouped by K/format evidence only.
FAMILY = {
    "20251222": "65MP 9x9 105mm 无镜(主线)", "20251223": "65MP 9x9 105mm线(相邻日,待核)",
    "20251031": "65MP 9x9 105mm+反射镜", "20260319": "小面阵(0319/0524支线)",
    "20260524": "小面阵(0319/0524支线)", "20260318": "2026小面阵线(待核)",
    "20260418": "2026小面阵线(待核)", "20260526": "65MP 9x9 25mm镜头",
    "20260526_2": "65MP 9x9 50mm镜头", "20260604": "65MP 9x9 50mm镜头(焦点未知)",
    "20250901": "13x13户外线(与0820同观测族)", "20250820": "2025扫描/十字板支线",
    "20250903": "2025 9月H/D线(待核)", "20250802": "2025八月线(40mm pose板)",
    "20250813": "2025八月线(待核)", "20241013": "2024早期(15mm名义)",
    "20241025": "2024早期(名义冲突)", "20241111": "2024早期(10mm名义)",
    "20241125": "2024早期(40mm名义)", "20241126": "2024早期(名义冲突)",
    "20241202": "2024早期(待核)", "20241224": "2024早期(待核)",
    "20250317": "2025像差/PSF支线", "20250414": "2025早期(名义冲突)",
    "20250514": "2025五月(待核)", "20250515_1": "2025五月(待核)",
    "20250515_2": "2025五月(待核)", "legacy_tmp": "1111参数分支(40mm旧名义)",
}


def ols_multi(y, X, names):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = len(y) - X1.shape[1]
    if dof <= 2:
        return None
    s2 = resid @ resid / dof
    try:
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X1.T @ X1)))
    except np.linalg.LinAlgError:
        return None
    terms = {}
    for i, nm in enumerate(["const"] + names):
        terms[nm] = dict(coef=float(beta[i]), t=float(beta[i] / se[i]))
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(r2=float(r2), terms=terms)


def batch_stats(ds_dir: Path):
    pf = json.loads((ds_dir / "extrinsic_verified" / "per_frame.json").read_text(encoding="utf-8"))
    rows = [r for r in pf if r["mode"] == "pixel" and r["scheme"] == "interleaved5"
            and r["kd_mode"] == "train_radial2"]
    diag = [r for r in pf if r["mode"] == "pixel" and r["scheme"] == "interleaved5"
            and r["kd_mode"] == "storedKD_diagnostic"]
    if not rows:
        return None
    models = json.loads((ds_dir / "extrinsic_verified" / "models.json").read_text(encoding="utf-8"))
    ent = [e for e in models if e["kd_mode"] == "train_radial2" and e["scheme"] == "interleaved5"]
    Ks = np.array([e["K"] for e in ent], float)
    fx, fy = float(Ks[:, 0, 0].mean()), float(Ks[:, 1, 1].mean())
    ppx, ppy = float(Ks[:, 0, 2].mean()), float(Ks[:, 1, 2].mean())

    mu = np.array([r["mean_z_difference_mm"] for r in rows])
    zbar = np.array([r["mean_sl_z_mm"] for r in rows])
    rmse = np.array([r["z_rmse_mm"] for r in rows])
    tilt = np.array([r["board_tilt_from_optical_axis_deg"] for r in rows])
    cx = np.array([r["center_image_xy_matlab"][0] for r in rows]) - ppx
    cy = np.array([r["center_image_xy_matlab"][1] for r in rows]) - ppy
    rfov = np.hypot(cx, cy)
    fmean = 0.5 * (fx + fy)

    out = dict(
        n_frames=len(rows),
        depth_min_mm=float(zbar.min()), depth_max_mm=float(zbar.max()),
        depth_span_mm=float(zbar.max() - zbar.min()),
        tilt_max_deg=float(tilt.max()),
        fx=fx, fy=fy, pp=[ppx, ppy],
        z_mae_frame_equal_mm=float(np.mean([r["z_mae_mm"] for r in rows])),
        z_rmse_frame_equal_mm=float(np.mean(rmse)),
        mu_mean_mm=float(mu.mean()), mu_median_mm=float(np.median(mu)),
        x_mae_mm=float(np.mean([r["x_mae_mm"] for r in rows])),
        y_mae_mm=float(np.mean([r["y_mae_mm"] for r in rows])),
        pnp_reproj_px=float(np.median([r["pnp_reprojection_rms_px"] for r in rows])),
        sl_lf_reproj_px=float(np.median([r["sl_to_lf_reprojection_rms_px"] for r in rows])),
        offaxis_median_mrad=float(1000 * np.median(np.arctan(rfov / fmean))),
    )
    # distance trend on signed whole-board offset
    if len(rows) >= 8 and out["depth_span_mm"] >= 200:
        sl = np.polyfit(zbar, mu, 1)
        out["slope_mm_per_m"] = float(sl[0] * 1000)
        out["slope_pct_per_m"] = float(sl[0] * 1000 / zbar.mean() / 10)
        out["slope_r"] = float(np.corrcoef(zbar, mu)[0, 1])
    else:
        out["slope_mm_per_m"] = None
    # squared decomposition (algebraic shares of total MSE)
    total = float(np.mean(rmse ** 2))
    common = float(mu.mean() ** 2)
    inter = float(np.var(mu))
    intra = float(np.mean(rmse ** 2 - mu ** 2))
    out["mse_total_mm2"] = total
    out["share_common_mean"] = common / total if total > 0 else None
    out["share_interframe_var"] = inter / total if total > 0 else None
    out["share_intraframe_var"] = intra / total if total > 0 else None
    out["rms_intra_mm"] = float(np.sqrt(max(intra, 0.0)))
    # OLS with controls
    if len(rows) >= 12 and out["depth_span_mm"] >= 300:
        m = ols_multi(mu, np.c_[zbar, tilt, cx, cy, rfov],
                      ["zbar", "tilt", "cx", "cy", "rfov"])
        if m:
            out["ols_r2"] = m["r2"]
            out["ols_zbar_coef_mm_per_m"] = m["terms"]["zbar"]["coef"] * 1000
            out["ols_zbar_t"] = m["terms"]["zbar"]["t"]
            out["ols_max_other_abs_t"] = float(max(
                abs(m["terms"][k]["t"]) for k in ("tilt", "cx", "cy", "rfov")))
    # storedKD diagnostic slope
    if diag:
        zd = np.array([r["mean_sl_z_mm"] for r in diag])
        mud = np.array([r["mean_z_difference_mm"] for r in diag])
        if len(diag) >= 8 and zd.max() - zd.min() >= 200:
            out["storedKD_slope_mm_per_m"] = float(np.polyfit(zd, mud, 1)[0] * 1000)
        out["storedKD_z_mae_mm"] = float(np.mean([r["z_mae_mm"] for r in diag]))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds_dir in sorted(ROOT.iterdir()):
        if not (ds_dir / "extrinsic_verified" / "per_frame.json").exists():
            continue
        ds = ds_dir.name
        st = batch_stats(ds_dir)
        if st is None:
            continue
        st["dataset"] = ds
        st["stratum"] = STRATUM.get(ds, "unknown")
        st["family"] = FAMILY.get(ds, "未登记")
        rows.append(st)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_batch_modes.csv", index=False)

    summary = dict(
        method=("Per-batch error-mode table from existing extrinsic_verified per_frame.json "
                "(pixel objective, interleaved5, train_radial2 primary; storedKD separate). "
                "Squared decomposition terms are algebraic shares of total per-corner MSE, "
                "NOT independent physical contributions. 1% relative depth-scale error "
                "<=> 10 mm/m slope is the universal equivalence reference."),
        batches=int(len(df)),
        strata_counts={k: int((df.stratum == k).sum()) for k in sorted(df.stratum.unique())},
    )
    with open(OUT / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    main_df = df[~df.stratum.str.startswith("excluded")]
    ax = axes[0]
    for s, mk in (("comparable", "o"), ("conditional", "s")):
        sub = main_df[main_df.stratum == s]
        ax.scatter(sub.depth_span_mm, sub.slope_mm_per_m, marker=mk, label=s)
    for _, r in main_df.iterrows():
        ax.annotate(r.dataset[2:], (r.depth_span_mm, r.slope_mm_per_m), fontsize=6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("depth span (mm)")
    ax.set_ylabel("slope of mu vs z (mm/m)")
    ax.legend(fontsize=8)
    ax.set_title("distance trend vs coverage")
    ax = axes[1]
    ax.scatter(main_df.z_mae_frame_equal_mm, main_df.rms_intra_mm)
    for _, r in main_df.iterrows():
        ax.annotate(r.dataset[2:], (r.z_mae_frame_equal_mm, r.rms_intra_mm), fontsize=6)
    ax.set_xlabel("frame-equal Z MAE (mm)")
    ax.set_ylabel("intra-frame RMS (mm)")
    ax.set_title("total vs intra-frame component")
    ax = axes[2]
    x = np.arange(len(df))
    ax.bar(x, df.share_common_mean, label="common mean^2")
    ax.bar(x, df.share_interframe_var, bottom=df.share_common_mean, label="inter-frame var")
    ax.bar(x, df.share_intraframe_var,
           bottom=df.share_common_mean + df.share_interframe_var, label="intra-frame var")
    ax.set_xticks(x, [d[2:] for d in df.dataset], rotation=90, fontsize=6)
    ax.set_ylabel("algebraic share of MSE")
    ax.legend(fontsize=7)
    ax.set_title("decomposition (algebraic terms)")
    fig.tight_layout()
    fig.savefig(OUT / "modes_panels.png", dpi=130)
    plt.close(fig)

    cols = ["dataset", "family", "stratum", "n_frames", "depth_span_mm",
            "z_mae_frame_equal_mm", "mu_median_mm", "slope_mm_per_m", "slope_r",
            "rms_intra_mm", "share_common_mean", "share_interframe_var",
            "share_intraframe_var", "ols_zbar_coef_mm_per_m", "ols_max_other_abs_t",
            "storedKD_slope_mm_per_m"]
    print(df[cols].to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
