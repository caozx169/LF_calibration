from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.bad_pixel_patch_stack import sample_mla_patches, tile_patches
from algorithms.raw_calib.bad_pixel_patch_stack import PatchStackBadPixelConfig
from project_contracts import load_config, raw_asset_paths


@dataclass(frozen=True)
class PrecisionConfig:
    """Config for debug-only precision iteration."""

    median_size: int = 31
    mad_size: int = 31
    partial_z: float = 6.0
    partial_abs: float = 2.2
    partial_mad_floor: float = 0.18
    mild_z: float = 4.5
    mild_abs: float = 1.7
    connected_min_pixels: int = 3
    line_neighbor_min: int = 3
    whole_z: float = 7.0
    whole_ratio_low: float = 0.72
    whole_ratio_high: float = 1.55
    whole_min_bad_offsets: int = 9
    enable_partial_count_whole: bool = False
    false_positive_min_support: int = 2
    review_window: int = 288
    review_stride: int = 144
    review_top_k: int = 10
    review_min_distance: int = 288


@dataclass(frozen=True)
class RankedWindow:
    """Ranked review window in local-domain mosaic coordinates."""

    rank: int
    y0: int
    x0: int
    y1: int
    x1: int
    count: int
    fraction: float


@dataclass(frozen=True)
class LocalRoi:
    """One ROI represented in MLA-grid coordinates."""

    name: str
    row0: int
    col0: int
    row1: int
    col1: int


def untile_mask(mask: np.ndarray, patch_side: int) -> np.ndarray:
    """Convert a local-domain mosaic mask into ``(rows, cols, side, side)``."""
    if mask.shape[0] % patch_side != 0 or mask.shape[1] % patch_side != 0:
        raise ValueError(f"Mask shape {mask.shape} is not divisible by patch side {patch_side}")
    n_rows = mask.shape[0] // patch_side
    n_cols = mask.shape[1] // patch_side
    return mask.reshape(n_rows, patch_side, n_cols, patch_side).transpose(0, 2, 1, 3)


def mosaic_roi_to_local_roi(
    name: str,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    patch_side: int,
    local_shape: tuple[int, int],
    pad_mlas: int,
) -> LocalRoi:
    """Convert a local mosaic ROI to an expanded MLA-grid ROI."""
    row0 = max(y0 // patch_side - pad_mlas, 0)
    col0 = max(x0 // patch_side - pad_mlas, 0)
    row1 = min((y1 + patch_side - 1) // patch_side + pad_mlas, local_shape[0])
    col1 = min((x1 + patch_side - 1) // patch_side + pad_mlas, local_shape[1])
    return LocalRoi(name=name, row0=row0, col0=col0, row1=row1, col1=col1)


def load_rois_from_csv(csv_path: Path, patch_side: int, local_shape: tuple[int, int], pad_mlas: int) -> list[LocalRoi]:
    """Load ranked local mosaic windows as expanded MLA-grid ROIs."""
    rois: list[LocalRoi] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rank = int(row.get("rank", len(rois) + 1))
            rois.append(
                mosaic_roi_to_local_roi(
                    name=f"rank{rank:02d}",
                    y0=int(row["y0"]),
                    x0=int(row["x0"]),
                    y1=int(row["y1"]),
                    x1=int(row["x1"]),
                    patch_side=patch_side,
                    local_shape=local_shape,
                    pad_mlas=pad_mlas,
                )
            )
    return rois


def robust_local_residual(patches: np.ndarray, cfg: PrecisionConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local-median residual and robust z score per angular offset."""
    local_median = np.empty_like(patches, dtype=np.float32)
    local_sigma = np.empty_like(patches, dtype=np.float32)
    residual = np.empty_like(patches, dtype=np.float32)
    for dy in range(patches.shape[2]):
        for dx in range(patches.shape[3]):
            plane = patches[:, :, dy, dx].astype(np.float32)
            median = ndimage.median_filter(plane, size=cfg.median_size, mode="reflect")
            res = plane - median
            mad = ndimage.median_filter(np.abs(res), size=cfg.mad_size, mode="reflect")
            sigma = np.maximum(1.4826 * mad, cfg.partial_mad_floor)
            local_median[:, :, dy, dx] = median
            residual[:, :, dy, dx] = res
            local_sigma[:, :, dy, dx] = sigma
    z_score = residual / local_sigma
    return residual, local_sigma, z_score


def connected_mild_candidates(mild_bad: np.ndarray, min_pixels: int) -> np.ndarray:
    """Keep mild detections only when adjacent local offsets support them."""
    if min_pixels <= 1:
        return mild_bad
    kernel = np.ones((1, 1, 3, 3), dtype=np.uint8)
    support = ndimage.convolve(mild_bad.astype(np.uint8), kernel, mode="constant", cval=0)
    return mild_bad & (support >= min_pixels)


def line_supported_candidates(mild_bad: np.ndarray, min_support: int) -> np.ndarray:
    """Keep mild candidates when they form horizontal, vertical, or diagonal chains."""
    if min_support <= 1:
        return mild_bad
    arr = mild_bad.astype(np.uint8)
    kernels = [
        np.array([[1, 1, 1]], dtype=np.uint8).reshape(1, 1, 1, 3),
        np.array([[1], [1], [1]], dtype=np.uint8).reshape(1, 1, 3, 1),
        np.eye(3, dtype=np.uint8).reshape(1, 1, 3, 3),
        np.fliplr(np.eye(3, dtype=np.uint8)).reshape(1, 1, 3, 3),
    ]
    support = np.zeros_like(arr, dtype=np.uint8)
    for kernel in kernels:
        support = np.maximum(support, ndimage.convolve(arr, kernel, mode="constant", cval=0))
    return mild_bad & (support >= min_support)


def detect_local_median_candidates(patches: np.ndarray, cfg: PrecisionConfig) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Detect partial local bad pixels with strict and connected mild residual rules."""
    residual, sigma, z_score = robust_local_residual(patches, cfg)
    strict = (np.abs(residual) >= cfg.partial_abs) & (np.abs(z_score) >= cfg.partial_z)
    mild = (np.abs(residual) >= cfg.mild_abs) & (np.abs(z_score) >= cfg.mild_z)
    connected_mild = connected_mild_candidates(mild, cfg.connected_min_pixels)
    line_mild = line_supported_candidates(connected_mild, cfg.line_neighbor_min)
    partial = strict | line_mild
    return partial, {
        "residual": residual,
        "sigma": sigma,
        "z_score": z_score,
        "strict": strict,
        "mild": mild,
        "connected_mild": connected_mild,
        "line_mild": line_mild,
    }


def line_structure_mask(mask: np.ndarray) -> np.ndarray:
    """Return pixels supported by line-like 3-pixel structures in local offsets."""
    arr = mask.astype(np.uint8)
    kernels = [
        np.array([[1, 1, 1]], dtype=np.uint8).reshape(1, 1, 1, 3),
        np.array([[1], [1], [1]], dtype=np.uint8).reshape(1, 1, 3, 1),
        np.eye(3, dtype=np.uint8).reshape(1, 1, 3, 3),
        np.fliplr(np.eye(3, dtype=np.uint8)).reshape(1, 1, 3, 3),
    ]
    support = np.zeros_like(arr, dtype=np.uint8)
    for kernel in kernels:
        support = np.maximum(support, ndimage.convolve(arr, kernel, mode="constant", cval=0))
    return mask & (support >= 3)


def detect_strong_whole_mla(patches: np.ndarray, partial: np.ndarray, cfg: PrecisionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Detect strong whole-MLA outliers without making borderline MLAs all bad."""
    cleaned = patches.copy()
    cleaned[partial] = np.nan
    peak = np.nanmax(cleaned, axis=(2, 3))
    peak = np.nan_to_num(peak, nan=float(np.nanmedian(peak)))
    local_peak = ndimage.median_filter(peak, size=cfg.median_size, mode="reflect")
    peak_residual = peak - local_peak
    peak_mad = ndimage.median_filter(np.abs(peak_residual), size=cfg.mad_size, mode="reflect")
    peak_sigma = np.maximum(1.4826 * peak_mad, cfg.partial_mad_floor)
    peak_z = peak_residual / peak_sigma
    ratio = peak / np.maximum(local_peak, 1e-6)
    partial_count = partial.sum(axis=(2, 3))
    peak_whole = ((peak_z <= -cfg.whole_z) & (ratio <= cfg.whole_ratio_low)) | (
        (peak_z >= cfg.whole_z) & (ratio >= cfg.whole_ratio_high)
    )
    count_whole = partial_count >= cfg.whole_min_bad_offsets
    whole = peak_whole | (count_whole if cfg.enable_partial_count_whole else False)
    return whole, peak_z


def detect_roi_candidates(
    patches: np.ndarray,
    rois: list[LocalRoi],
    cfg: PrecisionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int | float]]:
    """Run local-median candidate detection only inside selected ROIs."""
    partial = np.zeros(patches.shape, dtype=bool)
    strong_whole = np.zeros(patches.shape[:2], dtype=bool)
    peak_z = np.zeros(patches.shape[:2], dtype=np.float32)
    strict_count = 0
    connected_mild_count = 0
    partial_z_values: list[np.ndarray] = []

    for roi in rois:
        roi_patches = patches[roi.row0 : roi.row1, roi.col0 : roi.col1]
        roi_partial, maps = detect_local_median_candidates(roi_patches, cfg)
        roi_whole, roi_peak_z = detect_strong_whole_mla(roi_patches, roi_partial, cfg)
        partial[roi.row0 : roi.row1, roi.col0 : roi.col1] |= roi_partial
        strong_whole[roi.row0 : roi.row1, roi.col0 : roi.col1] |= roi_whole
        peak_z[roi.row0 : roi.row1, roi.col0 : roi.col1] = roi_peak_z.astype(np.float32)
        strict_count += int(maps["strict"].sum())
        connected_mild_count += int(maps["line_mild"].sum())
        if np.any(roi_partial):
            partial_z_values.append(np.abs(maps["z_score"][roi_partial]))

    median_abs_z = float(np.median(np.concatenate(partial_z_values))) if partial_z_values else 0.0
    metrics: dict[str, int | float] = {
        "roi_count": int(len(rois)),
        "strict_count": strict_count,
        "connected_mild_count": connected_mild_count,
        "median_abs_z_partial": median_abs_z,
    }
    return partial, strong_whole, peak_z, metrics


def normalize_to_u8(image: np.ndarray) -> np.ndarray:
    """Normalize a local-domain image to uint8 for review overlays."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1.0, 99.0])
    scaled = np.clip((image - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (scaled * 255.0 + 0.5).astype(np.uint8)


def rank_windows(mask: np.ndarray, cfg: PrecisionConfig) -> list[RankedWindow]:
    """Rank dense windows for one diff mask."""
    summed = mask.astype(np.uint8).cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
    candidates: list[RankedWindow] = []
    height, width = mask.shape
    for y0 in range(0, max(height - cfg.review_window + 1, 1), cfg.review_stride):
        y1 = min(y0 + cfg.review_window, height)
        for x0 in range(0, max(width - cfg.review_window + 1, 1), cfg.review_stride):
            x1 = min(x0 + cfg.review_window, width)
            total = int(summed[y1 - 1, x1 - 1])
            if y0 > 0:
                total -= int(summed[y0 - 1, x1 - 1])
            if x0 > 0:
                total -= int(summed[y1 - 1, x0 - 1])
            if y0 > 0 and x0 > 0:
                total += int(summed[y0 - 1, x0 - 1])
            area = max((y1 - y0) * (x1 - x0), 1)
            candidates.append(RankedWindow(0, y0, x0, y1, x1, total, float(total / area)))

    selected: list[RankedWindow] = []
    for candidate in sorted(candidates, key=lambda item: (item.count, item.fraction), reverse=True):
        if candidate.count == 0:
            break
        cy = 0.5 * (candidate.y0 + candidate.y1)
        cx = 0.5 * (candidate.x0 + candidate.x1)
        too_close = False
        for prev in selected:
            py = 0.5 * (prev.y0 + prev.y1)
            px = 0.5 * (prev.x0 + prev.x1)
            if abs(cy - py) < cfg.review_min_distance and abs(cx - px) < cfg.review_min_distance:
                too_close = True
                break
        if too_close:
            continue
        selected.append(
            RankedWindow(
                rank=len(selected) + 1,
                y0=candidate.y0,
                x0=candidate.x0,
                y1=candidate.y1,
                x1=candidate.x1,
                count=candidate.count,
                fraction=candidate.fraction,
            )
        )
        if len(selected) >= cfg.review_top_k:
            break
    return selected


def make_diff_overlay(gray_u8: np.ndarray, current: np.ndarray, refined: np.ndarray) -> np.ndarray:
    """Create BGR overlay: red=current kept, green=added, blue=removed."""
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    kept = current & refined
    added = refined & ~current
    removed = current & ~refined
    rgb[kept] = 0.50 * rgb[kept] + 0.50 * np.array([0.0, 0.0, 255.0], dtype=np.float32)
    rgb[added] = 0.35 * rgb[added] + 0.65 * np.array([0.0, 255.0, 0.0], dtype=np.float32)
    rgb[removed] = 0.35 * rgb[removed] + 0.65 * np.array([255.0, 0.0, 0.0], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def write_review_set(
    outdir: Path,
    name: str,
    gray_u8: np.ndarray,
    current: np.ndarray,
    refined: np.ndarray,
    rank_mask: np.ndarray,
    cfg: PrecisionConfig,
) -> list[RankedWindow]:
    """Write ranked review crops for one diff category."""
    review_dir = outdir / name
    review_dir.mkdir(parents=True, exist_ok=True)
    windows = rank_windows(rank_mask, cfg)
    with (review_dir / "ranked_windows.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["rank", "y0", "x0", "y1", "x1", "count", "fraction", "overlay_png"])
        for window in windows:
            crop_gray = gray_u8[window.y0 : window.y1, window.x0 : window.x1]
            crop_current = current[window.y0 : window.y1, window.x0 : window.x1]
            crop_refined = refined[window.y0 : window.y1, window.x0 : window.x1]
            overlay = make_diff_overlay(crop_gray, crop_current, crop_refined)
            overlay_path = review_dir / f"rank{window.rank:02d}_y{window.y0}_x{window.x0}_overlay.png"
            cv2.imwrite(str(overlay_path), overlay)
            writer.writerow(
                [
                    window.rank,
                    window.y0,
                    window.x0,
                    window.y1,
                    window.x1,
                    window.count,
                    f"{window.fraction:.8f}",
                    overlay_path.as_posix(),
                ]
            )
    return windows


def write_summary(
    outdir: Path,
    cfg: PrecisionConfig,
    counts: dict[str, int | float],
    review_windows: dict[str, list[RankedWindow]],
) -> None:
    """Write compact markdown summary for the iteration."""
    lines = [
        "# Bad-Pixel Precision Iteration",
        "",
        "Overlay colors: red=current kept, green=added candidate, blue=removed candidate.",
        "",
        "## Config",
    ]
    for key, value in cfg.__dict__.items():
        lines.append(f"{key}: `{value}`")
    lines.extend(["", "## Counts"])
    for key, value in counts.items():
        lines.append(f"{key}: `{value}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "conservative_refined_mask keeps the current mask and adds only line-structured partial candidates.",
            "refined_mask additionally includes strong whole-MLA candidates and removes weak current whole-MLA kills; review before using it.",
            "line_added_candidates are the primary missing-defect candidates.",
            "blob_added_candidates are ambiguous candidates and should not be accepted without image review.",
            "removed_candidates are possible false-positive current whole-MLA kills.",
        ]
    )
    lines.extend(["", "## Review Sets"])
    for name, windows in review_windows.items():
        lines.extend(["", f"### {name}", "", "| rank | y0 | x0 | count | fraction |", "| ---: | ---: | ---: | ---: | ---: |"])
        for window in windows:
            lines.append(f"| {window.rank} | {window.y0} | {window.x0} | {window.count} | {window.fraction:.6f} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = PrecisionConfig(
        median_size=args.median_size,
        mad_size=args.mad_size,
        partial_z=args.partial_z,
        partial_abs=args.partial_abs,
        mild_z=args.mild_z,
        mild_abs=args.mild_abs,
        connected_min_pixels=args.connected_min_pixels,
        line_neighbor_min=args.line_neighbor_min,
        whole_z=args.whole_z,
        enable_partial_count_whole=args.enable_partial_count_whole,
    )
    patch_cfg = PatchStackBadPixelConfig(show_progress=True)

    slope = tif.imread(assets["slope_map"]).astype(np.float32)
    centers = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    patches = sample_mla_patches(slope, centers, patch_cfg)
    patch_side = patches.shape[2]
    current = tif.imread(args.current_mask).astype(bool)
    current_local = untile_mask(current, patch_side)
    if current_local.shape != patches.shape:
        raise ValueError(f"Current mask local shape {current_local.shape} != patches shape {patches.shape}")

    roi_metrics: dict[str, int | float] = {}
    if args.roi_csv is not None:
        rois = load_rois_from_csv(args.roi_csv, patch_side, patches.shape[:2], args.roi_pad_mlas)
        partial, strong_whole, peak_z, roi_metrics = detect_roi_candidates(patches, rois, cfg)
    else:
        partial, maps = detect_local_median_candidates(patches, cfg)
        strong_whole, peak_z = detect_strong_whole_mla(patches, partial, cfg)
        roi_metrics = {
            "roi_count": 0,
            "strict_count": int(maps["strict"].sum()),
            "connected_mild_count": int(maps["line_mild"].sum()),
            "median_abs_z_partial": float(np.median(np.abs(maps["z_score"][partial]))) if np.any(partial) else 0.0,
        }
    strong_whole_local = np.repeat(strong_whole[:, :, None, None], patch_side, axis=2)
    strong_whole_local = np.repeat(strong_whole_local, patch_side, axis=3)
    proposed_local = partial | strong_whole_local
    line_partial = line_structure_mask(partial)
    conservative_local = current_local | line_partial

    current_support = partial.sum(axis=(2, 3))
    current_whole_like = current_local.sum(axis=(2, 3)) >= (patch_side * patch_side)
    weak_whole_kill = current_whole_like & (current_support < cfg.false_positive_min_support) & ~strong_whole
    refined_local = (current_local | partial | strong_whole_local) & ~np.repeat(weak_whole_kill[:, :, None, None], patch_side, axis=2).repeat(patch_side, axis=3)

    base = tile_patches(patches)
    gray_u8 = normalize_to_u8(base)
    proposed = tile_patches(proposed_local).astype(bool)
    refined = tile_patches(refined_local).astype(bool)
    conservative = tile_patches(conservative_local).astype(bool)
    line_added = tile_patches(line_partial).astype(bool) & ~current
    blob_added = (tile_patches(partial).astype(bool) & ~tile_patches(line_partial).astype(bool)) & ~current
    added = refined & ~current
    removed = current & ~refined
    current_only = current & ~proposed
    proposed_only = proposed & ~current

    tif.imwrite(outdir / "proposed_mask.tif", proposed.astype(np.uint8))
    tif.imwrite(outdir / "refined_mask.tif", refined.astype(np.uint8))
    tif.imwrite(outdir / "conservative_refined_mask.tif", conservative.astype(np.uint8))
    tif.imwrite(outdir / "added_candidate_mask.tif", added.astype(np.uint8))
    tif.imwrite(outdir / "line_added_candidate_mask.tif", line_added.astype(np.uint8))
    tif.imwrite(outdir / "blob_added_candidate_mask.tif", blob_added.astype(np.uint8))
    tif.imwrite(outdir / "removed_candidate_mask.tif", removed.astype(np.uint8))
    np.save(outdir / "partial_candidate_local.npy", partial.astype(bool))
    np.save(outdir / "strong_whole_mla_grid.npy", strong_whole.astype(bool))
    np.save(outdir / "weak_whole_kill_grid.npy", weak_whole_kill.astype(bool))
    np.save(outdir / "peak_z_grid.npy", peak_z.astype(np.float32))

    review_windows = {
        "added_candidates": write_review_set(outdir, "added_candidates", gray_u8, current, refined, added, cfg),
        "line_added_candidates": write_review_set(outdir, "line_added_candidates", gray_u8, current, current | line_added, line_added, cfg),
        "blob_added_candidates": write_review_set(outdir, "blob_added_candidates", gray_u8, current, current | blob_added, blob_added, cfg),
        "removed_candidates": write_review_set(outdir, "removed_candidates", gray_u8, current, refined, removed, cfg),
        "current_only_vs_local_median": write_review_set(outdir, "current_only_vs_local_median", gray_u8, current, proposed, current_only, cfg),
        "proposed_only_vs_current": write_review_set(outdir, "proposed_only_vs_current", gray_u8, current, proposed, proposed_only, cfg),
    }
    counts: dict[str, int | float] = {
        "current_count": int(current.sum()),
        "proposed_count": int(proposed.sum()),
        "refined_count": int(refined.sum()),
        "conservative_refined_count": int(conservative.sum()),
        "partial_candidate_count": int(partial.sum()),
        "line_added_count": int(line_added.sum()),
        "blob_added_count": int(blob_added.sum()),
        "strong_whole_mla_count": int(strong_whole.sum()),
        "weak_whole_kill_mla_count": int(weak_whole_kill.sum()),
        "added_count": int(added.sum()),
        "removed_count": int(removed.sum()),
        "current_only_vs_proposed_count": int(current_only.sum()),
        "proposed_only_vs_current_count": int(proposed_only.sum()),
        "strict_count": int(roi_metrics["strict_count"]),
        "connected_mild_count": int(roi_metrics["connected_mild_count"]),
        "median_abs_z_partial": float(roi_metrics["median_abs_z_partial"]),
        "roi_count": int(roi_metrics["roi_count"]),
    }
    write_summary(outdir, cfg, counts, review_windows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug bad-pixel false-positive and false-negative precision iteration.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_20251222.py"))
    parser.add_argument("--current-mask", type=Path, default=Path("debug/v1031/full img mask.tif"))
    parser.add_argument("--outdir", type=Path, default=Path("debug/badpixel_precision_iter"))
    parser.add_argument("--median-size", type=int, default=31)
    parser.add_argument("--mad-size", type=int, default=31)
    parser.add_argument("--partial-z", type=float, default=6.0)
    parser.add_argument("--partial-abs", type=float, default=2.2)
    parser.add_argument("--mild-z", type=float, default=4.5)
    parser.add_argument("--mild-abs", type=float, default=1.7)
    parser.add_argument("--connected-min-pixels", type=int, default=3)
    parser.add_argument("--line-neighbor-min", type=int, default=3)
    parser.add_argument("--whole-z", type=float, default=7.0)
    parser.add_argument("--enable-partial-count-whole", action="store_true")
    parser.add_argument("--roi-csv", type=Path)
    parser.add_argument("--roi-pad-mlas", type=int, default=24)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
