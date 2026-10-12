# -*- coding: utf-8 -*- noqa
"""E21: work-4 launch -- front-end / corner / photometric line, comparing the
weak-correction family 20260524 against the strong-correction family 20260526_2.

Four sections, reported separately (geometry, photometrics, coverage; never
training-RMS alone):

1. White/MLA front-end geometry + exposure response + bad pixels, from each
   family's raw_calib_assets (slope/bias/fits maps, MLA ideal vs local centers,
   bad-pixel masks). Cross-checked against the 2026-09 audit evidence JSON.
2. Center-view identity and center K/D, from center_calib_assets/iniCamPose.mat
   (focal, principal-point offset from image center, reprojection error).
3. Internal photometric refinement + field diagnostics: aggregates the
   EXISTING production summaries (photometric_field_refine_summary.json,
   diagnostics_compact/field_diagnostics_summary.json) and the fixed-field
   held-out candidate summaries (tmp/photometric_candidates_fixed_field_heldout).
4. Horizontal/vertical EPI consistency on checkerboard stacks (same input, same
   corners): method A = per-view detection slope fit (dx/du on the center row,
   dy/dv on the center column), method B = EPI/NCC tracking from the center
   view; per-view detection failure rate, A-vs-B agreement, |slope_h| vs
   |slope_v| anisotropy, and angular-edge vs near-center behavior. Reuses
   archive/field_disparity_analysis/epi_slope_vs_perview.py (GEO-006).

Reads source assets only; writes only to --out. No MATLAB, no model inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "archive" / "field_disparity_analysis"))
import epi_slope_vs_perview as EPI  # noqa: E402

FAMILIES = {
    "20260524": dict(img_w=608, img_h=400, flip="none",
                     stacks=r"D:\BBNC\Dataset\20260524\checker_remap"),
    "20260526_2": dict(img_w=1024, img_h=768, flip="flip_h+flip_w",
                       stacks=r"D:\BBNC\Dataset\20260526_2\checker_remap"),
}
N_EPI_STACKS = 3
AUDIT_JSON = r"docs\calibration_audit_20260925\family_evidence\mla_white_checks.json"
HELDOUT = r"tmp\photometric_candidates_fixed_field_heldout\{ds}_summary.json"
MODELS = r"tmp\calibration\20260930_all_sl\{ds}\extrinsic_verified\models.json"


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(p05=None, median=None, p95=None)
    return dict(zip(["p05", "median", "p95"],
                    map(float, np.percentile(x, [5, 50, 95]))))


def white_mla(ds):
    root = Path(rf"D:\BBNC\Dataset\{ds}\raw_calib_assets")
    slope = tifffile.imread(root / "slope_map.tif").astype(float)
    bias = tifffile.imread(root / "bias_map.tif").astype(float)
    fits = tifffile.imread(root / "fits_map.tif").astype(float)
    ideal = np.load(root / "mla_centers_ideal.npy")
    local = np.load(root / "mla_centers_local.npy")
    delta = np.linalg.norm(local - ideal, axis=-1)
    bad_sensor = tifffile.imread(root / "sensor_bad_mask.tif")
    bad_cmos = tifffile.imread(root / "cmos_bad_pixel_map.tif")
    h, w = slope.shape[:2]
    # center vs edge response: center box middle 25%, edge = 4 corner boxes 10%
    cy0, cy1, cx0, cx1 = int(.375 * h), int(.625 * h), int(.375 * w), int(.625 * w)
    edge_boxes = dict(TL=(slice(0, int(.1 * h)), slice(0, int(.1 * w))),
                      TR=(slice(0, int(.1 * h)), slice(int(.9 * w), w)),
                      BL=(slice(int(.9 * h), h), slice(0, int(.1 * w))),
                      BR=(slice(int(.9 * h), h), slice(int(.9 * w), w)))
    regions = {"C": float(np.nanmedian(slope[cy0:cy1, cx0:cx1]))}
    regions.update({k: float(np.nanmedian(slope[sy, sx])) for k, (sy, sx) in edge_boxes.items()})
    edge_mean = float(np.mean([regions[k] for k in ("TL", "TR", "BL", "BR")]))
    # MLA residual asymmetry: center-third vs outer grid rows/cols
    gh, gw = ideal.shape[:2]
    inner = delta[gh // 3: 2 * gh // 3, gw // 3: 2 * gw // 3]
    return dict(
        raw_shape=[int(h), int(w)], grid_shape=[int(gh), int(gw)],
        mla_center_residual_px=q(delta.ravel()),
        mla_residual_inner_px=q(inner.ravel()),
        mla_residual_outer_px=q(np.concatenate([delta[: gh // 3].ravel(), delta[2 * gh // 3:].ravel(),
                                                delta[:, : gw // 3].ravel(), delta[:, 2 * gw // 3:].ravel()])),
        slope_median_center=regions["C"], slope_median_edges=edge_mean,
        slope_edge_over_center=edge_mean / regions["C"] if regions["C"] else None,
        slope_regions=regions,
        bias_median=float(np.nanmedian(bias)), fits_median=float(np.nanmedian(fits)),
        fits_p05=float(np.nanpercentile(fits, 5)),
        sensor_bad_count=int(np.count_nonzero(bad_sensor)), cmos_bad_count=int(np.count_nonzero(bad_cmos)),
    )


def center_kd(ds):
    m = sio.loadmat(rf"D:\BBNC\Dataset\{ds}\center_calib_assets\iniCamPose.mat",
                    squeeze_me=False)
    K = np.asarray(m["K"], float)
    re = np.asarray(m["reproj_error"], float).ravel()
    cfg = FAMILIES[ds]
    return dict(K=[[float(x) for x in row] for row in K],
                focal_px=[float(K[0, 0]), float(K[1, 1])],
                principal_point=[float(K[0, 2]), float(K[1, 2])],
                pp_offset_from_image_center_px=[float(K[0, 2] - cfg["img_w"] / 2),
                                                float(K[1, 2] - cfg["img_h"] / 2)],
                reproj_error_px=dict(n=int(len(re)), median=float(np.median(re)),
                                     p95=float(np.percentile(re, 95)), max=float(re.max())))


def photometric(ds):
    out = {}
    pr = json.loads(Path(rf"D:\BBNC\Dataset\{ds}\field_calib_assets\photometric_field_refine_summary.json")
                    .read_text(encoding="utf-8"))
    out["photometric_refine"] = dict(
        fit=pr["fit"], fit_by_source=pr.get("fit_by_source"),
        selected_views=pr.get("selected_views"), cell_grid=pr.get("cell_grid"))
    fd = json.loads(Path(rf"D:\BBNC\Dataset\{ds}\field_calib_assets\diagnostics_compact\field_diagnostics_summary.json")
                    .read_text(encoding="utf-8"))
    out["field_diagnostics"] = {k: fd[k] for k in
                                ("raw_residual_rms_mean", "residual_rms_mean",
                                 "raw_residual_p95_mean", "residual_p95_mean")}
    hp = Path(HELDOUT.format(ds=ds))
    if hp.exists():
        h = json.loads(hp.read_text(encoding="utf-8"))
        out["fixed_field_heldout"] = dict(fit=h.get("fit"), fit_by_source=h.get("fit_by_source"),
                                          image_heldout=h.get("image_heldout"))
    return out


def roster_first_keys(ds, n):
    models = json.loads(Path(MODELS.format(ds=ds)).read_text(encoding="utf-8"))
    ent = [e for e in models if e["kd_mode"] == "train_radial2" and e["scheme"] == "interleaved5"]
    keys = sorted({k for e in ent for k in e["test_keys"]})
    return [k.split("/")[-1] for k in keys[:n]]


def epi_section(ds):
    cfg = FAMILIES[ds]
    stems = roster_first_keys(ds, N_EPI_STACKS)
    per_stack = []
    for stem in stems:
        stack_path = Path(cfg["stacks"]) / f"{stem}.tif"
        stack = tifffile.imread(stack_path)
        center_corners, sa_h, sa_v, pattern, all_corners = EPI.method_a_perview(stack, (11, 8))
        sb_h, sb_v = EPI.method_b_epi(stack, center_corners)
        n_views = stack.shape[0]
        detected = sorted(all_corners.keys())
        fail_views = [v for v in range(n_views) if v not in all_corners]
        center_a = EPI.NNUM // 2
        def rad(vidx):
            return max(abs(vidx % 9 - center_a), abs(vidx // 9 - center_a))
        fail_by_radius = {}
        for v in range(n_views):
            r = rad(v)
            fail_by_radius.setdefault(r, [0, 0])
            fail_by_radius[r][1] += 1
            fail_by_radius[r][0] += 0 if v in all_corners else 1
        # A vs B agreement per direction
        ab_h = sa_h - sb_h
        ab_v = sa_v - sb_v
        # anisotropy: |slope_h| vs |slope_v| (physical disparity magnitude)
        mag_h, mag_v = np.abs(sa_h), np.abs(sa_v)
        ok = np.isfinite(mag_h) & np.isfinite(mag_v)
        per_stack.append(dict(
            stack=stem, pattern=pattern, n_views=int(n_views),
            detected_views=len(detected), failed_views=fail_views,
            detection_fail_by_angular_radius={str(k): v for k, v in sorted(fail_by_radius.items())},
            slope_h_A=q(sa_h), slope_v_A=q(sa_v),
            slope_h_B=q(sb_h), slope_v_B=q(sb_v),
            a_minus_b_h=q(ab_h), a_minus_b_v=q(ab_v),
            anisotropy_absv_minus_absh=q(mag_v[ok] - mag_h[ok]),
            anisotropy_ratio_median=float(np.median(mag_v[ok] / mag_h[ok])) if ok.any() else None,
        ))
        print(f"  [{ds}] {stem}: detected {len(detected)}/{n_views} views, "
              f"|h| vs |v| median ratio "
              f"{per_stack[-1]['anisotropy_ratio_median']}", flush=True)
    return per_stack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"tmp\calibration\20261007_frontend_line")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    audit = {r["dataset"]: r for r in json.loads(Path(AUDIT_JSON).read_text(encoding="utf-8"))}
    summary = {}
    for ds in FAMILIES:
        print(f"=== {ds} ===", flush=True)
        wm = white_mla(ds)
        ck = center_kd(ds)
        ph = photometric(ds)
        ep = epi_section(ds)
        # cross-check vs the 2026-09 audit numbers
        a = audit.get(ds, {}).get("local_minus_ideal_raw_pixel_norm", {})
        wm["audit_crosscheck_mla_residual_median"] = a.get("median")
        wm["audit_median_matches"] = bool(
            a and abs(a["median"] - wm["mla_center_residual_px"]["median"]) < 1e-6)
        summary[ds] = dict(white_mla=wm, center_kd=ck, photometric=ph, epi=ep)
        print(f"  [{ds}] mla residual median {wm['mla_center_residual_px']['median']:.3f}px "
              f"(audit {a.get('median')}); slope edge/center "
              f"{wm['slope_edge_over_center']:.3f}; bad px sensor {wm['sensor_bad_count']} "
              f"cmos {wm['cmos_bad_count']}", flush=True)
        print(f"  [{ds}] center K f=({ck['focal_px'][0]:.1f},{ck['focal_px'][1]:.1f}) "
              f"pp offset ({ck['pp_offset_from_image_center_px'][0]:+.1f},"
              f"{ck['pp_offset_from_image_center_px'][1]:+.1f})px "
              f"reproj med {ck['reproj_error_px']['median']:.3f}px", flush=True)

    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)

    # EPI comparison figure: slope histograms per family per method/direction
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, ds in enumerate(FAMILIES):
        for st in summary[ds]["epi"]:
            pass
    # simpler: per-family per-direction medians bar chart
    labels, valsA, valsB = [], [], []
    for ds in FAMILIES:
        for direction in ("h", "v"):
            ma = [np.abs(s[f"slope_{direction}_A"]["median"]) for s in summary[ds]["epi"]]
            mb = [np.abs(s[f"slope_{direction}_B"]["median"]) for s in summary[ds]["epi"]]
            labels.append(f"{ds[-7:]} {direction}")
            valsA.append(float(np.nanmedian(ma)))
            valsB.append(float(np.nanmedian(mb)))
    x = np.arange(len(labels))
    axes[0, 0].bar(x - 0.2, valsA, 0.4, label="A per-view detection")
    axes[0, 0].bar(x + 0.2, valsB, 0.4, label="B EPI/NCC")
    axes[0, 0].set_xticks(x, labels, rotation=20)
    axes[0, 0].set_title("|slope| median (px/view-step)")
    axes[0, 0].legend()
    det = []
    for ds in FAMILIES:
        for s in summary[ds]["epi"]:
            det.append((f"{ds[-7:]} {s['stack']}", s["detected_views"], s["n_views"]))
    axes[0, 1].bar(range(len(det)), [d[1] / d[2] for d in det])
    axes[0, 1].set_xticks(range(len(det)), [d[0] for d in det], rotation=20)
    axes[0, 1].set_title("per-view detection coverage (81 views)")
    aniso = []
    for ds in FAMILIES:
        for s in summary[ds]["epi"]:
            aniso.append((f"{ds[-7:]} {s['stack']}", s["anisotropy_ratio_median"]))
    axes[1, 0].bar(range(len(aniso)), [a[1] for a in aniso])
    axes[1, 0].axhline(1.0, color="k", lw=0.5)
    axes[1, 0].set_xticks(range(len(aniso)), [a[0] for a in aniso], rotation=20)
    axes[1, 0].set_title("anisotropy |slope_v|/|slope_h| median")
    amb_h, amb_v, lab2 = [], [], []
    for ds in FAMILIES:
        for s in summary[ds]["epi"]:
            lab2.append(f"{ds[-7:]} {s['stack']}")
            amb_h.append(s["a_minus_b_h"]["median"])
            amb_v.append(s["a_minus_b_v"]["median"])
    axes[1, 1].bar(np.arange(len(lab2)) - 0.2, amb_h, 0.4, label="A-B horizontal")
    axes[1, 1].bar(np.arange(len(lab2)) + 0.2, amb_v, 0.4, label="A-B vertical")
    axes[1, 1].set_xticks(range(len(lab2)), lab2, rotation=20)
    axes[1, 1].set_title("method agreement median (px/step)")
    axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(outdir / "epi_panels.png", dpi=130)
    print("wrote", outdir)


if __name__ == "__main__":
    main()
