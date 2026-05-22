"""Review bad-pixel ROIs: select 10 representative local-domain windows and export
slope + mask overlay crops for human inspection.

Usage:
    python debug/review_bad_pixel_rois.py
    python debug/review_bad_pixel_rois.py --config configs/dataset_20260319.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import (
    PatchStackBadPixelConfig,
    sample_mla_patches,
    tile_patches,
)
from project_contracts import load_config, raw_asset_paths


# ---------------------------------------------------------------------------
# ROI selection
# ---------------------------------------------------------------------------

def build_density_map(mask: np.ndarray, window: int) -> np.ndarray:
    """Compute local bad-pixel density using an integral image."""
    integral = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    padded = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    padded[1:, 1:] = integral
    half = window // 2
    y0 = np.clip(np.arange(mask.shape[0]) - half, 0, mask.shape[0])
    y1 = np.clip(np.arange(mask.shape[0]) - half + window, 0, mask.shape[0])
    x0 = np.clip(np.arange(mask.shape[1]) - half, 0, mask.shape[1])
    x1 = np.clip(np.arange(mask.shape[1]) - half + window, 0, mask.shape[1])
    # Use broadcasting to compute density at every pixel
    density = (
        padded[y1[:, None], x1[None, :]]
        - padded[y0[:, None], x1[None, :]]
        - padded[y1[:, None], x0[None, :]]
        + padded[y0[:, None], x0[None, :]]
    ).astype(np.float32)
    area = (y1 - y0)[:, None].astype(np.float32) * (x1 - x0)[None, :].astype(np.float32)
    return density / np.maximum(area, 1.0)


def select_rois(
    mask: np.ndarray,
    *,
    roi_size: int = 288,
    n_rois: int = 10,
    min_distance: int = 200,
) -> list[dict]:
    """Select representative ROIs from a local-domain bad-pixel mask.

    Strategy: pick ROIs that cover diverse categories:
      - Top 4: densest bad-pixel regions (likely real defects)
      - 2: moderate density (boundary / sparse defects)
      - 2: near image edges / corners (vignetting, boundary effects)
      - 2: lowest density among non-zero regions (potential false negatives)
    """
    h, w = mask.shape
    bool_mask = mask.astype(bool)
    density = build_density_map(bool_mask, window=roi_size)

    def _extract_candidates(
        score_map: np.ndarray,
        n: int,
        existing: list[dict],
        descending: bool = True,
        label: str = "",
    ) -> list[dict]:
        """Greedy NMS selection by score."""
        results = []
        score_work = score_map.copy()
        for _ in range(n * 10):  # generous search budget
            if len(results) >= n:
                break
            if descending:
                idx = np.argmax(score_work)
            else:
                # mask out zeros for ascending search
                valid = score_work > 0
                if not valid.any():
                    break
                tmp = np.where(valid, score_work, np.inf)
                idx = np.argmin(tmp)
            cy, cx = np.unravel_index(idx, score_work.shape)
            y0 = max(int(cy) - roi_size // 2, 0)
            x0 = max(int(cx) - roi_size // 2, 0)
            y0 = min(y0, h - roi_size)
            x0 = min(x0, w - roi_size)
            y1, x1 = y0 + roi_size, x0 + roi_size

            # Check distance to all existing ROIs
            too_close = False
            for prev in existing + results:
                if abs((y0 + y1) / 2 - (prev["y0"] + prev["y1"]) / 2) < min_distance and \
                   abs((x0 + x1) / 2 - (prev["x0"] + prev["x1"]) / 2) < min_distance:
                    too_close = True
                    break
            # Suppress this location regardless
            score_work[
                max(cy - min_distance, 0) : min(cy + min_distance, h),
                max(cx - min_distance, 0) : min(cx + min_distance, w),
            ] = 0
            if too_close:
                continue

            bad_count = int(bool_mask[y0:y1, x0:x1].sum())
            results.append({
                "y0": y0, "x0": x0, "y1": y1, "x1": x1,
                "bad_count": bad_count,
                "bad_fraction": bad_count / (roi_size * roi_size),
                "category": label,
            })
        return results

    selected: list[dict] = []

    # Category 1: densest regions (4 ROIs)
    dense = _extract_candidates(density, 4, selected, descending=True, label="dense")
    selected.extend(dense)

    # Category 2: moderate density (2 ROIs) - mask out very dense and zero
    moderate_density = density.copy()
    p75 = np.percentile(density[density > 0], 75) if (density > 0).any() else 0.01
    p25 = np.percentile(density[density > 0], 25) if (density > 0).any() else 0.001
    moderate_density[density > p75] = 0
    moderate_density[density < p25] = 0
    moderate = _extract_candidates(moderate_density, 2, selected, descending=True, label="moderate")
    selected.extend(moderate)

    # Category 3: edge / corner regions (2 ROIs)
    edge_weight = np.zeros_like(density)
    margin = roi_size
    edge_weight[:margin, :] = 1.0
    edge_weight[-margin:, :] = 1.0
    edge_weight[:, :margin] = 1.0
    edge_weight[:, -margin:] = 1.0
    # Boost corners
    edge_weight[:margin, :margin] = 2.0
    edge_weight[:margin, -margin:] = 2.0
    edge_weight[-margin:, :margin] = 2.0
    edge_weight[-margin:, -margin:] = 2.0
    edge_score = density * edge_weight + edge_weight * 1e-4  # slight bias to pick edges even if clean
    edge = _extract_candidates(edge_score, 2, selected, descending=True, label="edge")
    selected.extend(edge)

    # Category 4: sparse / clean regions (potential false negatives) (2 ROIs)
    # Pick from regions with some slope variance but low mask density
    sparse = _extract_candidates(density, 2, selected, descending=False, label="sparse_clean")
    selected.extend(sparse)

    # Assign ranks
    for i, roi in enumerate(selected):
        roi["rank"] = i + 1
        roi["name"] = f"roi{i + 1:02d}_{roi['category']}"

    return selected[:n_rois]


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def normalize_to_u8(image: np.ndarray) -> np.ndarray:
    """Robust percentile normalization."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1.0, 99.0])
    scaled = np.clip((image - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (scaled * 255.0 + 0.5).astype(np.uint8)


def make_slope_overlay(slope_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """BGR overlay: bad pixels in red, clean in grayscale."""
    rgb = cv2.cvtColor(slope_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * red
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_slope_heatmap(slope_u8: np.ndarray) -> np.ndarray:
    """Apply a colormap to the slope image for clearer contrast."""
    return cv2.applyColorMap(slope_u8, cv2.COLORMAP_INFERNO)


def write_roi_crops(
    outdir: Path,
    rois: list[dict],
    slope_local: np.ndarray,
    mask: np.ndarray,
    cmos_bad_local: np.ndarray | None,
) -> None:
    """Write per-ROI crop images and a CSV index."""
    outdir.mkdir(parents=True, exist_ok=True)
    slope_u8 = normalize_to_u8(slope_local)
    bool_mask = mask.astype(bool)

    csv_path = outdir / "roi_index.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "rank", "name", "category", "y0", "x0", "y1", "x1",
            "bad_count", "bad_fraction",
            "slope_png", "mask_png", "overlay_png", "heatmap_png",
        ])
        for roi in rois:
            y0, x0, y1, x1 = roi["y0"], roi["x0"], roi["y1"], roi["x1"]
            crop_slope = slope_u8[y0:y1, x0:x1]
            crop_mask = bool_mask[y0:y1, x0:x1]
            crop_slope_raw = slope_local[y0:y1, x0:x1]

            # Raw slope (grayscale)
            slope_path = outdir / f"{roi['name']}_slope.png"
            cv2.imwrite(str(slope_path), crop_slope)

            # Mask only
            mask_path = outdir / f"{roi['name']}_mask.png"
            cv2.imwrite(str(mask_path), crop_mask.astype(np.uint8) * 255)

            # Overlay (slope + mask in red)
            overlay_path = outdir / f"{roi['name']}_overlay.png"
            cv2.imwrite(str(overlay_path), make_slope_overlay(crop_slope, crop_mask))

            # Heatmap (slope colormap)
            heatmap_path = outdir / f"{roi['name']}_heatmap.png"
            cv2.imwrite(str(heatmap_path), make_slope_heatmap(crop_slope))

            # If CMOS bad pixel map available, also overlay it
            if cmos_bad_local is not None:
                crop_cmos = cmos_bad_local[y0:y1, x0:x1].astype(bool)
                cmos_overlay_path = outdir / f"{roi['name']}_cmos_overlay.png"
                cmos_rgb = cv2.cvtColor(crop_slope, cv2.COLOR_GRAY2BGR).astype(np.float32)
                # CMOS bad in cyan, MLA-only bad in red, both in magenta
                mla_only = crop_mask & ~crop_cmos
                cmos_only = crop_cmos & ~crop_mask
                both = crop_mask & crop_cmos
                cmos_rgb[mla_only] = 0.45 * cmos_rgb[mla_only] + 0.55 * np.array([0, 0, 255], dtype=np.float32)
                cmos_rgb[cmos_only] = 0.45 * cmos_rgb[cmos_only] + 0.55 * np.array([255, 255, 0], dtype=np.float32)
                cmos_rgb[both] = 0.45 * cmos_rgb[both] + 0.55 * np.array([255, 0, 255], dtype=np.float32)
                cv2.imwrite(str(cmos_overlay_path), np.clip(cmos_rgb, 0, 255).astype(np.uint8))

            # Write slope statistics for this ROI
            stats_path = outdir / f"{roi['name']}_stats.txt"
            finite_slope = crop_slope_raw[np.isfinite(crop_slope_raw)]
            lines = [
                f"ROI: {roi['name']}",
                f"category: {roi['category']}",
                f"position: y=[{y0},{y1}), x=[{x0},{x1})",
                f"bad_count: {roi['bad_count']}",
                f"bad_fraction: {roi['bad_fraction']:.6f}",
                f"slope_min: {float(finite_slope.min()):.3f}" if finite_slope.size > 0 else "slope_min: NaN",
                f"slope_max: {float(finite_slope.max()):.3f}" if finite_slope.size > 0 else "slope_max: NaN",
                f"slope_mean: {float(finite_slope.mean()):.3f}" if finite_slope.size > 0 else "slope_mean: NaN",
                f"slope_std: {float(finite_slope.std()):.3f}" if finite_slope.size > 0 else "slope_std: NaN",
                f"slope_p01: {float(np.percentile(finite_slope, 1)):.3f}" if finite_slope.size > 0 else "slope_p01: NaN",
                f"slope_p99: {float(np.percentile(finite_slope, 99)):.3f}" if finite_slope.size > 0 else "slope_p99: NaN",
            ]
            # Stats of masked vs unmasked pixels
            masked_slope = crop_slope_raw[crop_mask & np.isfinite(crop_slope_raw)]
            clean_slope = crop_slope_raw[~crop_mask & np.isfinite(crop_slope_raw)]
            if masked_slope.size > 0:
                lines.append(f"masked_slope_mean: {float(masked_slope.mean()):.3f}")
                lines.append(f"masked_slope_std: {float(masked_slope.std()):.3f}")
            if clean_slope.size > 0:
                lines.append(f"clean_slope_mean: {float(clean_slope.mean()):.3f}")
                lines.append(f"clean_slope_std: {float(clean_slope.std()):.3f}")
            stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            writer.writerow([
                roi["rank"], roi["name"], roi["category"],
                y0, x0, y1, x1,
                roi["bad_count"], f"{roi['bad_fraction']:.6f}",
                slope_path.name, mask_path.name, overlay_path.name, heatmap_path.name,
            ])


def write_summary_md(outdir: Path, rois: list[dict], config_name: str) -> None:
    """Write a markdown review index."""
    lines = [
        "# Bad-Pixel ROI Review",
        "",
        f"Config: `{config_name}`",
        f"Output: `{outdir}`",
        "",
        "## ROI Summary",
        "",
        "| # | Name | Category | Position | Bad Count | Bad % |",
        "|--:|------|----------|----------|----------:|------:|",
    ]
    for roi in rois:
        lines.append(
            f"| {roi['rank']} | {roi['name']} | {roi['category']} "
            f"| y=[{roi['y0']},{roi['y1']}), x=[{roi['x0']},{roi['x1']}) "
            f"| {roi['bad_count']} | {roi['bad_fraction'] * 100:.3f}% |"
        )
    lines.extend([
        "",
        "## Per-ROI Details",
        "",
        "Each ROI has 4 views:",
        "- `_slope.png`: grayscale slope map (percentile-normalized)",
        "- `_heatmap.png`: slope colormap (INFERNO) for contrast",
        "- `_mask.png`: binary bad pixel mask (white = bad)",
        "- `_overlay.png`: slope + mask overlay (red = bad)",
        "- `_cmos_overlay.png` (if available): red=MLA-only bad, cyan=CMOS-only bad, magenta=both",
        "",
    ])
    for roi in rois:
        lines.extend([
            f"### {roi['rank']}. {roi['name']} ({roi['category']})",
            "",
            f"Position: y=[{roi['y0']},{roi['y1']}), x=[{roi['x0']},{roi['x1']}), "
            f"bad_count={roi['bad_count']}, bad_fraction={roi['bad_fraction'] * 100:.3f}%",
            "",
            f"![overlay]({roi['name']}_overlay.png)",
            "",
            f"![heatmap]({roi['name']}_heatmap.png)",
            "",
        ])
    (outdir / "review_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading slope map: {assets['slope_map']}")
    slope_map = tif.imread(assets["slope_map"]).astype(np.float32)
    print(f"  shape: {slope_map.shape}")

    print(f"Loading mask: {assets['full_img_mask']}")
    full_img_mask = tif.imread(assets["full_img_mask"])
    print(f"  shape: {full_img_mask.shape}, bad_count: {int((full_img_mask > 0).sum())}")

    print(f"Loading centers: {assets['mla_centers_ideal']}")
    centers = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    n_rows, n_cols = centers.shape[:2]
    patch_side = 2 * args.patch_radius + 1
    print(f"  MLA grid: {n_rows}x{n_cols}, patch_side: {patch_side}")

    # Determine if mask is in local domain or raw domain
    expected_local_shape = (n_rows * patch_side, n_cols * patch_side)
    if full_img_mask.shape == expected_local_shape:
        print("  Mask is in local domain (patch-stack mosaic)")
        mask_is_local = True
    elif full_img_mask.shape == slope_map.shape:
        print("  Mask is in raw/sensor domain")
        mask_is_local = False
    else:
        raise ValueError(
            f"Mask shape {full_img_mask.shape} doesn't match "
            f"local {expected_local_shape} or raw {slope_map.shape}"
        )

    # Sample MLA patches to get local-domain slope
    print("Sampling MLA patches...")
    patch_cfg = PatchStackBadPixelConfig(patch_radius=args.patch_radius, show_progress=True)
    patches = sample_mla_patches(slope_map, centers, patch_cfg)
    slope_local = tile_patches(patches)
    print(f"  Local slope mosaic: {slope_local.shape}")

    # Get local-domain mask
    if mask_is_local:
        mask_local = full_img_mask
    else:
        # Re-sample the mask into local domain the same way
        mask_patches = sample_mla_patches(
            full_img_mask.astype(np.float32), centers, patch_cfg
        )
        mask_local = tile_patches(mask_patches)
        # Threshold: if any contribution > 0.5, it's bad
        mask_local = (mask_local > 0.5).astype(np.uint8)

    # Ensure shapes match
    assert slope_local.shape == mask_local.shape, \
        f"Shape mismatch: slope_local={slope_local.shape}, mask_local={mask_local.shape}"

    # Also load CMOS bad pixel map for comparison if available
    cmos_bad_local = None
    cmos_path = assets["asset_dir"] / "sensor_bad_mask.tif"
    if cmos_path.exists():
        print(f"Loading sensor bad mask: {cmos_path}")
        sensor_bad = tif.imread(cmos_path).astype(np.float32)
        cmos_patches = sample_mla_patches(sensor_bad, centers, patch_cfg)
        cmos_bad_local = tile_patches(cmos_patches) > 0.5

    # Select ROIs
    print(f"Selecting {args.n_rois} representative ROIs...")
    rois = select_rois(
        mask_local,
        roi_size=args.roi_size,
        n_rois=args.n_rois,
        min_distance=args.min_distance,
    )
    print(f"  Selected {len(rois)} ROIs:")
    for roi in rois:
        print(f"    {roi['name']}: y=[{roi['y0']},{roi['y1']}), "
              f"x=[{roi['x0']},{roi['x1']}), bad={roi['bad_count']}, "
              f"frac={roi['bad_fraction'] * 100:.3f}%")

    # Write crops
    print(f"Writing ROI crops to {outdir}...")
    write_roi_crops(outdir, rois, slope_local, mask_local, cmos_bad_local)
    write_summary_md(outdir, rois, str(args.config))
    print("Done.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select representative bad-pixel ROIs and export slope + mask crops."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/dataset_20251222.py"),
        help="Config file path.",
    )
    parser.add_argument(
        "--outdir", type=Path, default=None,
        help="Output directory. Defaults to debug/bad_pixel_roi_review/<dataset_name>.",
    )
    parser.add_argument("--roi-size", type=int, default=288, help="ROI side length in local-domain pixels.")
    parser.add_argument("--n-rois", type=int, default=10, help="Number of ROIs to select.")
    parser.add_argument("--min-distance", type=int, default=200, help="Minimum center distance between ROIs.")
    parser.add_argument("--patch-radius", type=int, default=4, help="MLA patch radius.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.outdir is None:
        config = load_config(str(args.config))
        args.outdir = Path("debug") / "bad_pixel_roi_review" / config["dataset_name"]
    run(args)


if __name__ == "__main__":
    main()
