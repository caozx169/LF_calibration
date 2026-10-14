"""E36: existing LF/ToF pairs, declared units, coverage and page consistency.

The supplied depth is already registered to a declared saved LF page; original
ToF rays, K and registration T are unavailable. No absolute-accuracy claim.
"""

from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import tifffile

from scripts.calibration_validation.common.lf_only_angular_checks import normalize_tracking_images, track


ROOT = Path(__file__).resolve().parents[3]
OUT = RUNS_ROOT / 'calibration/20261009_historical_tof_checks'
DATA = Path("D:/BBNC/Dataset")
PAGES = [0, 9, 18, 27, 28, 36, 45, 54, 63]


def quantiles(values):
    return np.percentile(values, [5, 50, 95]).tolist() if len(values) else [None] * 3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, examples = [], []
    for name in ["LF_ToF_paired_data_01", "LF_ToF_paired_data_02"]:
        source = DATA / name
        lf = {p.stem: p for p in (source / "LF").glob("*.tif")}
        tof = {p.stem: p for p in (source / "ToF").glob("*.mat")}
        for key in sorted(set(lf) | set(tof), key=int):
            row = {"dataset": name, "key": key, "lf_path": str(lf.get(key, "")),
                   "tof_path": str(tof.get(key, ""))}
            if key not in lf or key not in tof:
                rows.append(dict(row, status="missing_named_pair"))
                continue
            z = np.asarray(sio.loadmat(tof[key])["depth"])
            valid = np.isfinite(z) & (z > 0)
            with tifffile.TiffFile(lf[key]) as handle:
                image = handle.pages[28].asarray()
                count = len(handle.pages)
                stack = np.stack([handle.pages[page].asarray() for page in PAGES])
            row.update(status="measured", pages=count, lf_dtype=str(image.dtype),
                       height=image.shape[0], width=image.shape[1],
                       shape_matches=bool(image.shape == z.shape),
                       depth_dtype=str(z.dtype), depth_nonfinite=int((~np.isfinite(z)).sum()),
                       depth_negative=int((np.isfinite(z) & (z < 0)).sum()),
                       depth_zero=int((z == 0).sum()), depth_valid_fraction=float(valid.mean()),
                       depth_p05_mm=quantiles(z[valid])[0],
                       depth_median_mm=quantiles(z[valid])[1],
                       depth_p95_mm=quantiles(z[valid])[2],
                       lf_min=int(image.min()), lf_max=int(image.max()))
            raw, normalized, scale, _ = normalize_tracking_images(stack, 4)
            seeds = cv2.goodFeaturesToTrack(raw[4], maxCorners=300, qualityLevel=.01,
                                           minDistance=8, blockSize=7)
            points = seeds.reshape(-1, 2) if seeds is not None else np.empty((0, 2), np.float32)
            row["tracking_seed_count"] = len(points)
            if len(points):
                _, raw_fb, raw_ok, _ = track(raw, points, 4, scale)
                _, norm_fb, norm_ok, _ = track(normalized, points, 4, scale)
                raw_all, norm_all = raw_ok.all(0), norm_ok.all(0)
                common = raw_all & norm_all
                noncenter = np.arange(len(PAGES)) != 4
                row.update(raw_all_selected_pages=int(raw_all.sum()),
                           normalized_all_selected_pages=int(norm_all.sum()),
                           both_processing_all_pages=int(common.sum()),
                           raw_fb_common_median_px=(float(np.median(raw_fb[noncenter][:, common]))
                                                    if common.any() else None),
                           normalized_fb_common_median_px=(float(np.median(norm_fb[noncenter][:, common]))
                                                           if common.any() else None))
            rows.append(row)
            if key == "1":
                examples.append((name, image, z, valid))
        print(name, len(lf), len(tof), flush=True)
    with (OUT / "per_frame.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary_rows = []
    for name in sorted({r["dataset"] for r in rows}):
        selected = [r for r in rows if r["dataset"] == name]
        valid_rows = [r for r in selected if r["status"] == "measured"]
        summary_rows.append({"dataset": name, "named_pairs": len(selected),
                             "measured": len(valid_rows),
                             "valid_depth_fraction_p05_median_p95": quantiles(
                                 [r["depth_valid_fraction"] for r in valid_rows]),
                             "frame_depth_median_p05_median_p95_mm": quantiles(
                                 [r["depth_median_mm"] for r in valid_rows]),
                             "all_shapes_match": all(r["shape_matches"] for r in valid_rows),
                             "pages": sorted({r["pages"] for r in valid_rows}),
                             "all_center_values_fit_uint8": all(r["lf_max"] <= 255 for r in valid_rows),
                             "raw_common_pages_track_count_p05_median_p95": quantiles(
                                 [r.get("raw_all_selected_pages", 0) for r in valid_rows]),
                             "normalized_common_pages_track_count_p05_median_p95": quantiles(
                                 [r.get("normalized_all_selected_pages", 0) for r in valid_rows])})
    summary = {"protocol": "Named existing files only; metadata declares page29 one-based, mm, zero invalid; not independently verified pixel registration or ToF axial metric truth.",
               "datasets": summary_rows, "rows": len(rows),
               "tracking_pages_zero_based": PAGES,
               "tracking_reference_page_zero_based": 28,
               "tracking_protocol": "Same GFTT seeds, raw-shared scale versus page-wise affine normalization; fixed 1 native px forward/backward threshold. No angular coordinates or disparity inferred.",
               "no_fit_no_model_no_production_change": True,
               "limits": ["The depth MATs are already LF-page-registered outputs, not original ToF sensor XYZ.",
                          "No K/T, time synchronization or angular grid generation was recovered.",
                          "Declared center page29 is a saved-view identity, not an independently established optical axis.",
                          "Different days and scenes are not merged into a precision grade."]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (name, image, z, valid) in zip(axes, examples):
        ax[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        ax[0].set_title(f"{name[-2:]}: declared LF page29")
        bounds = np.percentile(z[valid], [1, 99])
        im = ax[1].imshow(np.where(valid, z, np.nan), cmap="viridis",
                          vmin=bounds[0], vmax=bounds[1])
        ax[1].set_title("Supplied registered ToF depth")
        fig.colorbar(im, ax=ax[1], label="mm (source declaration)", shrink=.8)
        ax[2].imshow(valid, vmin=0, vmax=1, cmap="gray")
        ax[2].set_title(f"Valid depth: {valid.mean():.1%}")
        for a in ax:
            a.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / "tof_declared_pairs.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
