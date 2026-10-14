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
OUT_ROOT = BASE / "mask_linear_fit"
REPORT = OUT_ROOT / "mask_linear_fit_quick.md"


def load_raw_options() -> dict[str, Any]:
    """Load current production bad-pixel options without touching configs."""
    config = load_config(ROOT / "configs" / "dataset_20251222.py")
    return config["raw_calib_options"]["ext_bad_pixels"]


def sample_fit_data(x: np.ndarray, y: np.ndarray, *, max_samples: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Build a bounded sample of common positive finite slope pairs."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x_valid = x[mask]
    y_valid = y[mask]

    x_lo, x_hi = np.percentile(x_valid, [1.0, 99.95])
    y_lo, y_hi = np.percentile(y_valid, [1.0, 99.95])
    keep = (x_valid >= x_lo) & (x_valid <= x_hi) & (y_valid >= y_lo) & (y_valid <= y_hi)
    x_fit = x_valid[keep]
    y_fit = y_valid[keep]

    if x_fit.size > max_samples:
        rng = np.random.default_rng(20260513)
        idx = rng.choice(x_fit.size, size=max_samples, replace=False)
        x_fit = x_fit[idx]
        y_fit = y_fit[idx]
    return x_fit.astype(np.float64), y_fit.astype(np.float64)


def fit_models(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit y ~= a*x+b and y ~= s*x."""
    design = np.column_stack([x, np.ones_like(x)])
    a, b = np.linalg.lstsq(design, y, rcond=None)[0]
    s = float(np.dot(x, y) / np.dot(x, x))
    corr = float(np.corrcoef(x, y)[0, 1])
    pred_affine = a * x + b
    pred_scale = s * x
    return {
        "affine_a": float(a),
        "affine_b": float(b),
        "scale_s": s,
        "corr": corr,
        "affine_rmse": float(np.sqrt(np.mean((pred_affine - y) ** 2))),
        "scale_rmse": float(np.sqrt(np.mean((pred_scale - y) ** 2))),
        "affine_median_abs": float(np.median(np.abs(pred_affine - y))),
        "scale_median_abs": float(np.median(np.abs(pred_scale - y))),
    }


def write_variant(
    name: str,
    mapped_slope: np.ndarray,
    *,
    force: bool,
    bad_pixel_options: dict[str, Any],
) -> Path:
    """Write one mapped-slope variant and rerun ext_bad_pixels."""
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    slope_path = out_dir / "slope_map.tif"
    if force or not slope_path.exists():
        tifffile.imwrite(slope_path, mapped_slope.astype(np.float32))
    for filename in ["bias_map.tif", "fits_map.tif", "mla_centers_ideal.npy"]:
        src = SRC_1222 / filename
        dst = out_dir / filename
        if force or not dst.exists():
            shutil.copy2(src, dst)
    if force or not (out_dir / "full_img_mask.tif").exists():
        ext_bad_pixels.run(
            out_dir,
            out_dir,
            out_dir / "mla_centers_ideal.npy",
            **bad_pixel_options,
        )
    return out_dir


def mask_stats(path: Path) -> dict[str, Any]:
    """Load a full_img_mask and summarize count/fraction."""
    mask = tifffile.imread(path / "full_img_mask.tif").astype(bool)
    return {"mask": mask, "count": int(mask.sum()), "fraction": float(mask.mean()), "shape": tuple(mask.shape)}


def compare_masks(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    """Compare two masks on their shared crop."""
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
    """Format numeric report values."""
    return f"{value:.6g}" if np.isfinite(value) else "nan"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    slope_1203 = tifffile.imread(SRC_1203 / "slope_map.tif").astype(np.float32)
    slope_1222 = tifffile.imread(SRC_1222 / "slope_map.tif").astype(np.float32)

    x_fit, y_fit = sample_fit_data(slope_1222, slope_1203)
    models = fit_models(x_fit, y_fit)
    print(models)

    affine = models["affine_a"] * slope_1222 + models["affine_b"]
    scale = models["scale_s"] * slope_1222
    affine[~np.isfinite(slope_1222)] = 0
    scale[~np.isfinite(slope_1222)] = 0

    bad_pixel_options = load_raw_options()
    affine_dir = write_variant(
        "20251222_to_20251203_affine",
        affine,
        force=args.force,
        bad_pixel_options=bad_pixel_options,
    )
    scale_dir = write_variant(
        "20251222_to_20251203_scale_only",
        scale,
        force=args.force,
        bad_pixel_options=bad_pixel_options,
    )

    stats = {
        "1203_original": mask_stats(SRC_1203),
        "1222_original": mask_stats(SRC_1222),
        "1222_to_1203_affine": mask_stats(affine_dir),
        "1222_to_1203_scale_only": mask_stats(scale_dir),
    }
    pairs = {
        "1222_original_vs_1203": compare_masks(stats["1222_original"]["mask"], stats["1203_original"]["mask"]),
        "affine_vs_1203": compare_masks(stats["1222_to_1203_affine"]["mask"], stats["1203_original"]["mask"]),
        "scale_only_vs_1203": compare_masks(stats["1222_to_1203_scale_only"]["mask"], stats["1203_original"]["mask"]),
        "affine_vs_1222_original": compare_masks(stats["1222_to_1203_affine"]["mask"], stats["1222_original"]["mask"]),
        "scale_only_vs_1222_original": compare_masks(stats["1222_to_1203_scale_only"]["mask"], stats["1222_original"]["mask"]),
    }

    lines = [
        "# Full Image Mask Linear-Fit Quick Check",
        "",
        "This is an isolated debug experiment. It maps the 20251222 slope map onto the 20251203 slope scale, then reruns only `ext_bad_pixels` with the same production options.",
        "",
        "## Slope Fit",
        "",
        f"- samples used: `{x_fit.size}`",
        f"- affine model: `slope_1203 ~= {fmt(models['affine_a'])} * slope_1222 + {fmt(models['affine_b'])}`",
        f"- scale-only model: `slope_1203 ~= {fmt(models['scale_s'])} * slope_1222`",
        f"- correlation: `{fmt(models['corr'])}`",
        f"- affine RMSE / median abs: `{fmt(models['affine_rmse'])}` / `{fmt(models['affine_median_abs'])}`",
        f"- scale-only RMSE / median abs: `{fmt(models['scale_rmse'])}` / `{fmt(models['scale_median_abs'])}`",
        "",
        "## Mask Counts",
        "",
        "| mask | count | fraction | shape |",
        "|---|---:|---:|---|",
    ]
    for name, item in stats.items():
        lines.append(f"| {name} | {item['count']} | {fmt(item['fraction'])} | {item['shape']} |")

    lines.extend(
        [
            "",
            "## Pairwise Mask Similarity",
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
