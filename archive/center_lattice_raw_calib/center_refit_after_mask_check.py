from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib import mla_calibration
from configs.contracts import load_config, raw_asset_paths


def repair_by_median(image: np.ndarray, mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Replace masked pixels with median-filtered values."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    median = cv2.medianBlur(image.astype(np.float32), kernel_size)
    repaired = image.astype(np.float32, copy=True)
    repaired[mask.astype(bool)] = median[mask.astype(bool)]
    return repaired


def summarize_center_delta(name: str, before: np.ndarray, after: np.ndarray) -> list[str]:
    """Summarize center deltas for matching center grids."""
    if before.shape != after.shape:
        return [f"{name}_shape_before: {before.shape}", f"{name}_shape_after: {after.shape}", f"{name}_shape_match: False"]
    valid = np.isfinite(before[..., 0]) & np.isfinite(after[..., 0])
    delta = after[valid] - before[valid]
    dist = np.sqrt(np.sum(delta * delta, axis=1))
    lines = [
        f"{name}_shape_before: {before.shape}",
        f"{name}_shape_after: {after.shape}",
        f"{name}_shape_match: True",
        f"{name}_valid_count: {int(valid.sum())}",
        f"{name}_dy_p50_p95_p99_max: {np.percentile(np.abs(delta[:, 0]), [50, 95, 99, 100]).tolist()}",
        f"{name}_dx_p50_p95_p99_max: {np.percentile(np.abs(delta[:, 1]), [50, 95, 99, 100]).tolist()}",
        f"{name}_dist_p50_p95_p99_max: {np.percentile(dist, [50, 95, 99, 100]).tolist()}",
        f"{name}_dist_mean: {float(np.mean(dist))}",
        f"{name}_dist_over_0p05: {int(np.sum(dist > 0.05))}",
        f"{name}_dist_over_0p10: {int(np.sum(dist > 0.10))}",
        f"{name}_dist_over_0p25: {int(np.sum(dist > 0.25))}",
        f"{name}_dist_over_0p50: {int(np.sum(dist > 0.50))}",
    ]
    return lines


def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    slope = tif.imread(assets["slope_map"]).astype(np.float32)
    mask_path = args.mask if args.mask is not None else assets["asset_dir"] / "sensor_bad_mask.tif"
    mask = tif.imread(mask_path).astype(np.float32) > 0
    if mask.shape != slope.shape:
        raise ValueError(
            f"Mask shape {mask.shape} does not match slope_map shape {slope.shape}. "
            "Use a raw/sensor-domain mask such as sensor_bad_mask.tif for this check."
        )
    repaired = repair_by_median(slope, mask, args.median_kernel)
    repaired_path = outdir / "slope_map_mask_repaired.tif"
    tif.imwrite(repaired_path, repaired.astype(np.float32))

    mla_calibration.run(
        repaired_path,
        outdir,
        **config["raw_calib_options"]["mla_calibration"],
    )

    old_local = np.load(assets["asset_dir"] / "mla_centers_local.npy")
    old_ideal = np.load(assets["mla_centers_ideal"])
    new_local = np.load(outdir / "mla_centers_local.npy")
    new_ideal = np.load(outdir / "mla_centers_ideal.npy")

    lines = [
        "# Center refit after mask repair check",
        "",
        f"config: {args.config}",
        f"slope_map: {assets['slope_map']}",
        f"mask: {mask_path}",
        f"mask_pixels: {int(mask.sum())}",
        f"mask_fraction: {float(mask.mean())}",
        f"median_kernel: {args.median_kernel}",
        f"repaired_slope: {repaired_path}",
        "",
        "## Local Centers",
        *summarize_center_delta("local", old_local, new_local),
        "",
        "## Ideal Centers",
        *summarize_center_delta("ideal", old_ideal, new_ideal),
    ]
    (outdir / "center_refit_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug center refit after bad-pixel mask repair.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_20251222.py"))
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("debug/center_refit_after_mask_20251222"))
    parser.add_argument("--median-kernel", type=int, default=5)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
