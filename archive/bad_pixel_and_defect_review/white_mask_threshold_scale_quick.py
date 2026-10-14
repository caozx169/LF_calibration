from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.raw_calib import ext_bad_pixels
from configs.contracts import load_config


BASE = Path(r"D:\BBNC\Dataset\white_compare")
SRC_1203 = BASE / "20251203_sum"
SRC_1222 = BASE / "20251222_white"
OUT_ROOT = BASE / "mask_threshold_scale"
REPORT = OUT_ROOT / "mask_threshold_scale_quick.md"


def load_bad_pixel_options() -> dict[str, Any]:
    """Load current production bad-pixel options without touching configs."""
    config = load_config(ROOT / "configs" / "dataset_20251222.py")
    return dict(config["raw_calib_options"]["ext_bad_pixels"])


def positive_median(slope: np.ndarray) -> float:
    """Return median positive finite slope."""
    positive = slope[np.isfinite(slope) & (slope > 0)]
    return float(np.median(positive))


def fit_scale_only(x: np.ndarray, y: np.ndarray, *, max_samples: int = 2_000_000) -> float:
    """Fit y ~= s*x on common positive finite slope pairs."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x_valid = x[mask]
    y_valid = y[mask]
    x_lo, x_hi = np.percentile(x_valid, [1.0, 99.95])
    y_lo, y_hi = np.percentile(y_valid, [1.0, 99.95])
    keep = (x_valid >= x_lo) & (x_valid <= x_hi) & (y_valid >= y_lo) & (y_valid <= y_hi)
    x_fit = x_valid[keep].astype(np.float64)
    y_fit = y_valid[keep].astype(np.float64)
    if x_fit.size > max_samples:
        rng = np.random.default_rng(20260513)
        idx = rng.choice(x_fit.size, size=max_samples, replace=False)
        x_fit = x_fit[idx]
        y_fit = y_fit[idx]
    return float(np.dot(x_fit, y_fit) / np.dot(x_fit, x_fit))


def scaled_options(base_options: dict[str, Any], multiplier: float) -> dict[str, Any]:
    """Scale patch-stack absolute thresholds while keeping ratio thresholds fixed."""
    options = dict(base_options)
    for key, default in [
        ("abs_residual_threshold", 3.0),
        ("mad_floor", 0.1),
        ("irls_delta", 2.0),
    ]:
        options[key] = float(options.get(key, default)) * multiplier
    return options


def write_variant(name: str, options: dict[str, Any], *, force: bool) -> Path:
    """Copy original 1222 assets and rerun ext_bad_pixels with scaled thresholds."""
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename in ["slope_map.tif", "bias_map.tif", "fits_map.tif", "mla_centers_ideal.npy"]:
        src = SRC_1222 / filename
        dst = out_dir / filename
        if force or not dst.exists():
            shutil.copy2(src, dst)
    if force or not (out_dir / "full_img_mask.tif").exists():
        ext_bad_pixels.run(
            out_dir,
            out_dir,
            out_dir / "mla_centers_ideal.npy",
            **options,
        )
    return out_dir


def mask_stats(path: Path) -> dict[str, Any]:
    """Load and summarize one full_img_mask."""
    mask = tifffile.imread(path / "full_img_mask.tif").astype(bool)
    return {
        "mask": mask,
        "count": int(mask.sum()),
        "fraction": float(mask.mean()),
        "shape": tuple(mask.shape),
    }


def compare_masks(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    """Compare masks on their common crop."""
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    aa = a[:h, :w].astype(bool)
    bb = b[:h, :w].astype(bool)
    inter = aa & bb
    union = aa | bb
    xor = aa ^ bb
    return {
        "intersection": int(inter.sum()),
        "union": int(union.sum()),
        "xor": int(xor.sum()),
        "jaccard": float(inter.sum() / union.sum()) if union.sum() else float("nan"),
    }


def fmt(value: float) -> str:
    """Format floats for markdown."""
    return f"{value:.6g}" if np.isfinite(value) else "nan"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    slope_1203 = tifffile.imread(SRC_1203 / "slope_map.tif").astype(np.float32)
    slope_1222 = tifffile.imread(SRC_1222 / "slope_map.tif").astype(np.float32)

    scale_s = fit_scale_only(slope_1222, slope_1203)
    fit_multiplier = 1.0 / scale_s
    median_multiplier = positive_median(slope_1222) / positive_median(slope_1203)

    base_options = load_bad_pixel_options()
    variants = {
        "1222_threshold_scale_fit": scaled_options(base_options, fit_multiplier),
        "1222_threshold_median_ratio": scaled_options(base_options, median_multiplier),
    }

    variant_dirs = {
        name: write_variant(name, options, force=args.force)
        for name, options in variants.items()
    }

    stats = {
        "1203_original": mask_stats(SRC_1203),
        "1222_original": mask_stats(SRC_1222),
    }
    for name, path in variant_dirs.items():
        stats[name] = mask_stats(path)

    pairs = {}
    for name in ["1222_original", *variant_dirs.keys()]:
        pairs[f"{name}_vs_1203"] = compare_masks(stats[name]["mask"], stats["1203_original"]["mask"])
        pairs[f"{name}_vs_1222_original"] = compare_masks(stats[name]["mask"], stats["1222_original"]["mask"])

    lines = [
        "# Full Image Mask Threshold-Scale Quick Check",
        "",
        "This experiment keeps the original 20251222 slope map and only scales patch-stack absolute thresholds before rerunning `ext_bad_pixels` in isolated folders.",
        "",
        "## Threshold Scaling",
        "",
        f"- scale-only fit: `slope_1203 ~= {fmt(scale_s)} * slope_1222`",
        f"- equivalent threshold multiplier from scale fit: `{fmt(fit_multiplier)}`",
        f"- median-slope threshold multiplier: `{fmt(median_multiplier)}`",
        "- scaled absolute options: `abs_residual_threshold`, `mad_floor`, `irls_delta`",
        "- unchanged ratio options: `peak_dark_ratio`, `peak_bright_ratio`",
        "",
        "| variant | abs_residual_threshold | mad_floor | irls_delta |",
        "|---|---:|---:|---:|",
    ]
    for name, options in variants.items():
        lines.append(
            f"| {name} | {fmt(options['abs_residual_threshold'])} | "
            f"{fmt(options['mad_floor'])} | {fmt(options['irls_delta'])} |"
        )

    lines.extend(
        [
            "",
            "## Mask Counts",
            "",
            "| mask | count | fraction | shape |",
            "|---|---:|---:|---|",
        ]
    )
    for name, item in stats.items():
        lines.append(f"| {name} | {item['count']} | {fmt(item['fraction'])} | {item['shape']} |")

    lines.extend(
        [
            "",
            "## Pairwise Similarity",
            "",
            "| pair | intersection | union | xor | Jaccard |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, item in pairs.items():
        lines.append(
            f"| {name} | {item['intersection']} | {item['union']} | {item['xor']} | {fmt(item['jaccard'])} |"
        )

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {REPORT}")


if __name__ == "__main__":
    main()
