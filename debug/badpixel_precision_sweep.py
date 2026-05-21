from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import PatchStackBadPixelConfig, sample_mla_patches, tile_patches
from project_contracts import load_config, raw_asset_paths


ITER_PATH = Path(__file__).resolve().parent / "badpixel_precision_iter.py"
ITER_SPEC = importlib.util.spec_from_file_location("badpixel_precision_iter", ITER_PATH)
if ITER_SPEC is None or ITER_SPEC.loader is None:
    raise ImportError(f"Unable to load {ITER_PATH}")
precision_iter = importlib.util.module_from_spec(ITER_SPEC)
sys.modules[ITER_SPEC.name] = precision_iter
ITER_SPEC.loader.exec_module(precision_iter)

PrecisionConfig = precision_iter.PrecisionConfig
detect_roi_candidates = precision_iter.detect_roi_candidates
line_structure_mask = precision_iter.line_structure_mask
load_rois_from_csv = precision_iter.load_rois_from_csv
untile_mask = precision_iter.untile_mask
robust_local_residual = precision_iter.robust_local_residual
connected_mild_candidates = precision_iter.connected_mild_candidates
line_supported_candidates = precision_iter.line_supported_candidates
detect_strong_whole_mla = precision_iter.detect_strong_whole_mla


def precompute_roi_maps(patches: np.ndarray, rois: list[object], cfg: object) -> list[dict[str, object]]:
    """Precompute residual/z maps once per ROI for fast threshold sweeps."""
    maps = []
    for roi in rois:
        roi_patches = patches[roi.row0 : roi.row1, roi.col0 : roi.col1]
        residual, _sigma, z_score = robust_local_residual(roi_patches, cfg)
        maps.append({"roi": roi, "patches": roi_patches, "residual": residual, "z_score": z_score})
    return maps


def detect_from_precomputed(
    patches: np.ndarray,
    roi_maps: list[dict[str, object]],
    cfg: object,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    """Apply one threshold set to precomputed ROI residual maps."""
    partial = np.zeros(patches.shape, dtype=bool)
    strong_whole = np.zeros(patches.shape[:2], dtype=bool)
    strict_count = 0
    line_mild_count = 0
    z_values = []
    for item in roi_maps:
        roi = item["roi"]
        residual = item["residual"]
        z_score = item["z_score"]
        roi_patches = item["patches"]
        strict = (np.abs(residual) >= cfg.partial_abs) & (np.abs(z_score) >= cfg.partial_z)
        mild = (np.abs(residual) >= cfg.mild_abs) & (np.abs(z_score) >= cfg.mild_z)
        connected = connected_mild_candidates(mild, cfg.connected_min_pixels)
        line_mild = line_supported_candidates(connected, cfg.line_neighbor_min)
        roi_partial = strict | line_mild
        roi_whole, _peak_z = detect_strong_whole_mla(roi_patches, roi_partial, cfg)
        partial[roi.row0 : roi.row1, roi.col0 : roi.col1] |= roi_partial
        strong_whole[roi.row0 : roi.row1, roi.col0 : roi.col1] |= roi_whole
        strict_count += int(strict.sum())
        line_mild_count += int(line_mild.sum())
        if np.any(roi_partial):
            z_values.append(np.abs(z_score[roi_partial]))
    metrics = {
        "strict_count": strict_count,
        "connected_mild_count": line_mild_count,
        "median_abs_z_partial": float(np.median(np.concatenate(z_values))) if z_values else 0.0,
    }
    return partial, strong_whole, metrics


def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    args.outdir.mkdir(parents=True, exist_ok=True)
    slope = tif.imread(assets["slope_map"]).astype(np.float32)
    centers = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    patches = sample_mla_patches(slope, centers, PatchStackBadPixelConfig(show_progress=True))
    patch_side = patches.shape[2]
    current = tif.imread(args.current_mask).astype(bool)
    current_local = untile_mask(current, patch_side)
    rois = load_rois_from_csv(args.roi_csv, patch_side, patches.shape[:2], args.roi_pad_mlas)
    precompute_cfg = PrecisionConfig(enable_partial_count_whole=False)
    roi_maps = precompute_roi_maps(patches, rois, precompute_cfg)

    rows = []
    for partial_z in args.partial_z_values:
        for partial_abs in args.partial_abs_values:
            for mild_z in args.mild_z_values:
                cfg = PrecisionConfig(
                    partial_z=partial_z,
                    partial_abs=partial_abs,
                    mild_z=mild_z,
                    mild_abs=args.mild_abs,
                    line_neighbor_min=args.line_neighbor_min,
                    enable_partial_count_whole=False,
                )
                partial, strong_whole, metrics = detect_from_precomputed(patches, roi_maps, cfg)
                line_partial = line_structure_mask(partial)
                line_added = tile_patches(line_partial).astype(bool) & ~current
                partial_mosaic = tile_patches(partial).astype(bool)
                blob_added = (partial_mosaic & ~tile_patches(line_partial).astype(bool)) & ~current
                strong_whole_local = np.repeat(strong_whole[:, :, None, None], patch_side, axis=2)
                strong_whole_local = np.repeat(strong_whole_local, patch_side, axis=3)
                proposed_local = partial | strong_whole_local
                current_support = partial.sum(axis=(2, 3))
                current_whole_like = current_local.sum(axis=(2, 3)) >= (patch_side * patch_side)
                weak_whole_kill = current_whole_like & (current_support < cfg.false_positive_min_support) & ~strong_whole
                refined_local = (current_local | proposed_local) & ~np.repeat(weak_whole_kill[:, :, None, None], patch_side, axis=2).repeat(patch_side, axis=3)
                refined = tile_patches(refined_local).astype(bool)
                rows.append(
                    {
                        "partial_z": partial_z,
                        "partial_abs": partial_abs,
                        "mild_z": mild_z,
                        "mild_abs": args.mild_abs,
                        "line_neighbor_min": args.line_neighbor_min,
                        "partial_count": int(partial.sum()),
                        "line_added_count": int(line_added.sum()),
                        "blob_added_count": int(blob_added.sum()),
                        "strong_whole_mla_count": int(strong_whole.sum()),
                        "added_count": int((refined & ~current).sum()),
                        "removed_count": int((current & ~refined).sum()),
                        "refined_count": int(refined.sum()),
                        "strict_count": int(metrics["strict_count"]),
                        "line_mild_count": int(metrics["connected_mild_count"]),
                    }
                )

    csv_path = args.outdir / "sweep_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best = sorted(rows, key=lambda row: (row["blob_added_count"], -row["line_added_count"]))[:5]
    lines = [
        "# Bad-Pixel Precision Sweep",
        "",
        f"roi_csv: `{args.roi_csv}`",
        f"summary_csv: `{csv_path}`",
        "",
        "## Lowest blob-added parameter sets",
        "",
        "| partial_z | partial_abs | mild_z | line added | blob added | added | removed |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in best:
        lines.append(
            f"| {row['partial_z']} | {row['partial_abs']} | {row['mild_z']} | "
            f"{row['line_added_count']} | {row['blob_added_count']} | {row['added_count']} | {row['removed_count']} |"
        )
    (args.outdir / "sweep_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep ROI bad-pixel precision thresholds.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_20251222.py"))
    parser.add_argument("--current-mask", type=Path, default=Path("debug/v1031/full img mask.tif"))
    parser.add_argument("--roi-csv", type=Path, default=Path("debug/v1031/local_badpixel_review/ranked_windows.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("debug/badpixel_precision_sweep"))
    parser.add_argument("--roi-pad-mlas", type=int, default=24)
    parser.add_argument("--partial-z-values", type=float, nargs="+", default=[6.0, 7.0, 8.0])
    parser.add_argument("--partial-abs-values", type=float, nargs="+", default=[2.2, 2.8, 3.4])
    parser.add_argument("--mild-z-values", type=float, nargs="+", default=[4.5, 5.5])
    parser.add_argument("--mild-abs", type=float, default=1.7)
    parser.add_argument("--line-neighbor-min", type=int, default=3)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
