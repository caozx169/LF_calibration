"""Texture-only LK observer on raw characterboards, without an SL search guide.

Parameters come from texture_sl_experiment's folds. Features and optical flow
are measured once on original images; all methods use exactly the same rows.
Positive original projected SL pixels define reference support, not LK targets.
"""
from __future__ import annotations

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import tifffile
from scipy.stats import wilcoxon
from scripts.calibration_validation.common.texture_sl_corner_bridge import sample_field

ROOT = RUNS_ROOT / 'calibration/20261009_texture_sl_e37'


def track_frame(frame):
    stack = tifffile.imread(resolve_runtime_path(frame["views_path"]))
    if stack.max() > 2:
        raise ValueError("Expected stored normalized float characterboard images")
    images = np.clip(np.rint(stack * 255), 0, 255).astype(np.uint8)
    center = images[frame["center_page_zero"]]
    z = tifffile.imread(frame["depth_raw_path"])
    fill = tifffile.imread(frame["depth_fill_path"])
    positive = np.isfinite(z) & (z > 0)
    fill = np.where(np.isfinite(fill) & (fill > 0), fill, np.nanmedian(fill[fill > 0]))
    gy, gx = np.gradient(fill)
    mask = positive & (np.hypot(gx, gy) < 20) & (center > 8) & (center < 247)
    mask[:32] = mask[-32:] = False
    mask[:, :32] = mask[:, -32:] = False
    points = cv2.goodFeaturesToTrack(center, maxCorners=1800, qualityLevel=.006,
                                     minDistance=12, mask=mask.astype(np.uint8) * 255,
                                     blockSize=5)
    if points is None:
        raise ValueError(f"No raw-support image features: {frame['key']}")
    xy = points[:, 0].copy()
    xi, yi = np.rint(xy).astype(int).T
    if not np.all(positive[yi, xi]):
        raise AssertionError("LK reference points must be original positive raw-Z pixels")
    uv = np.asarray(frame["uv_offsets_vu"], float)
    pages = np.flatnonzero(np.sum(uv**2, 1) > 0)
    sides, valid, fb_errors = [], [], []
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, .001))
    h, w = center.shape
    for page in pages:
        target, status, _ = cv2.calcOpticalFlowPyrLK(center, images[page], points, None, **options)
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(images[page], center, target, None, **options)
        error = np.linalg.norm(back[:, 0] - xy, axis=1)
        q = target[:, 0]
        ok = status[:, 0].astype(bool) & back_status[:, 0].astype(bool) & (error <= .35)
        ok &= np.isfinite(q).all(1) & (q[:, 0] > 16) & (q[:, 0] < w - 17) & (q[:, 1] > 16) & (q[:, 1] < h - 17)
        sides.append(q)
        valid.append(ok)
        fb_errors.append(error)
    return dict(center_xy=xy, side_xy=np.asarray(sides), valid=np.asarray(valid),
                depth_mm=z[yi, xi], uv_vu=uv[pages], image_shape_hw=np.array(center.shape),
                fb_error_px=np.asarray(fb_errors))


def evaluate(packet, fields, a, c):
    uvxy = packet["uv_vu"][:, ::-1]
    obs = packet["side_xy"] - packet["center_xy"][None]
    valid = packet["valid"]
    nviews = valid.sum(0)
    xviews = valid[np.abs(uvxy[:, 0]) > 0].sum(0)
    yviews = valid[np.abs(uvxy[:, 1]) > 0].sum(0)
    eligible = (nviews >= max(4, int(.75 * len(valid)))) & (xviews >= 2) & (yviews >= 2)
    predictions, residuals = {}, {}
    for name, field in fields.items():
        corrected = obs - sample_field(field, packet["side_xy"], packet["image_shape_hw"])
        d = np.sum(corrected * uvxy[:, None], -1) / np.sum(uvxy**2, -1)[:, None]
        d[~valid] = np.nan
        count = np.sum(np.isfinite(d), axis=0)
        average = np.divide(np.nansum(d, axis=0), count,
                            out=np.full(d.shape[1], np.nan), where=count > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = a / (average - c)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        predictions[name] = depth
        ideal = (a / packet["depth_mm"] + c)[None, :, None] * uvxy[:, None]
        residuals[name] = corrected - ideal
    common = eligible.copy()
    for predicted in predictions.values():
        common &= np.isfinite(predicted)
    rows = []
    for name, pred in predictions.items():
        state = eligible & np.isfinite(pred)
        err = pred - packet["depth_mm"]
        vector = residuals[name][valid & common[None]]
        unit = uvxy / np.linalg.norm(uvxy, axis=1)[:, None]
        along = np.sum(residuals[name] * unit[:, None], -1)[valid & common[None]]
        transverse_unit = np.stack([-unit[:, 1], unit[:, 0]], -1)
        transverse = np.sum(residuals[name] * transverse_unit[:, None], -1)[valid & common[None]]
        rows.append(dict(method=name, detected_points=len(eligible), eligible_points=int(eligible.sum()),
                         valid_inverse=int(state.sum()), common_points=int(common.sum()),
                         invalid_inverse=int((eligible & ~np.isfinite(pred)).sum()),
                         depth_mae_mm=float(np.mean(abs(err[common]))) if common.any() else None,
                         depth_bias_mm=float(np.mean(err[common])) if common.any() else None,
                         component_rms_px=float(np.sqrt(np.mean(vector**2))) if len(vector) else None,
                         along_rms_px=float(np.sqrt(np.mean(along**2))) if len(along) else None,
                         transverse_rms_px=float(np.sqrt(np.mean(transverse**2))) if len(transverse) else None,
                         reference_median_mm=float(np.median(packet["depth_mm"][common])) if common.any() else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs/manifest.json")
    parser.add_argument("--comparison", default="comparison_raw")
    args = parser.parse_args()
    cv2.setNumThreads(8)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = args.root / "tracker"
    output.mkdir(exist_ok=True)
    rows = []
    for dataset in sorted({f["dataset"] for f in manifest["frames"]}):
        frames = [f for f in manifest["frames"] if f["dataset"] == dataset]
        frames.sort(key=lambda f: int(f["key"].rsplit("/", 1)[-1]))
        for i, frame in enumerate(frames):
            fold = i % 5
            fit_path = args.root / args.comparison / dataset / f"fold{fold}/fits.npz"
            if not fit_path.exists():
                continue
            cache = output / dataset / (frame["key"].rsplit("/", 1)[-1] + ".npz")
            cache.parent.mkdir(exist_ok=True)
            if cache.exists():
                packet = dict(np.load(cache))
            else:
                packet = track_frame(frame)
                np.savez_compressed(cache, **packet)
            fit = dict(np.load(fit_path))
            fields = {k: value for k, value in fit.items() if value.ndim == 4}
            values = evaluate(packet, fields, float(fit["a"]), float(fit["c"]))
            rows.extend([dict(dataset=dataset, key=frame["key"], fold=fold, **r) for r in values])
            print(f"tracked {dataset} {frame['key']} common={values[0]['common_points']}/{values[0]['detected_points']}", flush=True)
    path = output / (args.comparison + "_per_frame.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for dataset in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset and r["depth_mae_mm"] is not None]
        baseline = {r["key"]: r["depth_mae_mm"] for r in group if r["method"] == "raw"}
        for method in fields:
            selected = [r for r in group if r["method"] == method]
            values = np.array([r["depth_mae_mm"] for r in selected])
            differences = values - np.array([baseline[r["key"]] for r in selected])
            summary.append(dict(dataset=dataset, method=method, n=len(selected),
                                mean_depth_mae_mm=float(values.mean()), wins_vs_raw=int(np.sum(differences < 0)),
                                mean_minus_raw_mm=float(differences.mean()),
                                paired_p=1. if np.all(differences == 0) else float(wilcoxon(differences).pvalue),
                                common_points=sum(r["common_points"] for r in selected),
                                eligible_points=sum(r["eligible_points"] for r in selected),
                                detected_points=sum(r["detected_points"] for r in selected),
                                component_rms_px=float(np.mean([r["component_rms_px"] for r in selected])),
                                along_rms_px=float(np.mean([r["along_rms_px"] for r in selected])),
                                transverse_rms_px=float(np.mean([r["transverse_rms_px"] for r in selected]))))
    (output / (args.comparison + "_summary.json")).write_text(json.dumps({"results": summary,
       "protocol": "Raw center image goodFeatures+forward/backward LK; no SL disparity/target initialization; raw SL pixels only; fixed common track and inverse mask across methods; old geometry frozen."}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
