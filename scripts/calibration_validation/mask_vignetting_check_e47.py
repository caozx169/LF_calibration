"""E47: are the extra 0526 "bad pixels" vignetted / unlit pixels rather than defects?

Read-only check on existing raw_calib_assets.  For each batch, locates the
sensor_bad_mask pixels relative to (a) normalised sensor radius, (b) the local
White response level (16x16-block median of slope_map, relative to the central
block median), and (c) the distance to the nearest ideal MLA centre.  The same
statistics for all pixels give the reference distribution.  Writes a summary
JSON to the output directory; does not modify any asset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree


DATASET = Path("D:/BBNC/Dataset")
BATCHES = ["20251222", "20260526", "20260526_2"]
BLOCK = 16


def block_median(image, block):
    h, w = (image.shape[0] // block) * block, (image.shape[1] // block) * block
    tiles = image[:h, :w].reshape(h // block, block, w // block, block)
    return np.median(tiles.transpose(0, 2, 1, 3).reshape(h // block, w // block, -1), axis=2)


def analyse(batch, rng):
    root = DATASET / batch / "raw_calib_assets"
    mask = tifffile.imread(root / "sensor_bad_mask.tif") > 0
    slope = tifffile.imread(root / "slope_map.tif").astype(np.float32)
    centers = np.load(root / "mla_centers_ideal.npy").reshape(-1, 2)  # (y, x)
    centers = centers[np.all(np.isfinite(centers), axis=1)]
    h, w = mask.shape

    blocks = block_median(np.where(np.isfinite(slope), slope, 0.0), BLOCK)
    bh, bw = blocks.shape
    central = np.median(blocks[bh // 2 - 8:bh // 2 + 8, bw // 2 - 8:bw // 2 + 8])
    relative = blocks / central

    flagged = np.argwhere(mask)
    sample = np.argwhere(np.ones_like(mask[::16, ::16])) * 16  # reference: every 16th pixel

    def describe(points):
        y, x = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
        radius = np.hypot((y - h / 2) / (h / 2), (x - w / 2) / (w / 2)) / np.sqrt(2)
        rel = relative[np.minimum(points[:, 0] // BLOCK, bh - 1), np.minimum(points[:, 1] // BLOCK, bw - 1)]
        dist, _ = cKDTree(centers).query(points.astype(np.float64))
        return {
            "n": int(len(points)),
            "radius_norm_median": float(np.median(radius)),
            "fraction_radius_gt_0p8": float(np.mean(radius > 0.8)),
            "local_response_rel_median": float(np.median(rel)),
            "fraction_local_response_lt_0p25": float(np.mean(rel < 0.25)),
            "center_distance_px_median": float(np.median(dist)),
            "fraction_center_distance_gt_4px": float(np.mean(dist > 4.0)),
        }

    out = {"batch": batch, "sensor_bad_count": int(mask.sum()), "ppm": float(mask.mean() * 1e6),
           "pixel_pitch_note": "raw sensor coordinates; centres from mla_centers_ideal.npy (y, x)",
           "flagged": describe(flagged), "all_pixels_reference": describe(sample)}
    if len(flagged):
        values = slope[mask]
        out["flagged_slope"] = {"nonfinite": int((~np.isfinite(values)).sum()),
                                "le_zero": int((np.isfinite(values) & (values <= 0)).sum()),
                                "positive": int((np.isfinite(values) & (values > 0)).sum())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261012)
    results = [analyse(batch, rng) for batch in BATCHES]
    summary = {"experiment": "E47", "block_px": BLOCK, "results": results,
               "boundary": "Location statistics only; does not decide which pixels are physically defective."}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        f, a = r["flagged"], r["all_pixels_reference"]
        print(r["batch"], r["sensor_bad_count"], f"ppm={r['ppm']:.1f}",
              f"r>0.8 {f['fraction_radius_gt_0p8']:.3f} (all {a['fraction_radius_gt_0p8']:.3f})",
              f"resp<0.25 {f['fraction_local_response_lt_0p25']:.3f} (all {a['fraction_local_response_lt_0p25']:.3f})",
              f"dist>4px {f['fraction_center_distance_gt_4px']:.3f} (all {a['fraction_center_distance_gt_4px']:.3f})",
              r.get("flagged_slope"))


if __name__ == "__main__":
    main()
