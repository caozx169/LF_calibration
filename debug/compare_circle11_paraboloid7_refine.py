from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.mla_calibration import (  # noqa: E402
    calc_circ_mask,
    calc_parabolic_template,
    detect_peaks_nms,
    fit_circle_algebraic,
)


def fit_paraboloid7_vectorized(
    image: np.ndarray,
    center_y: np.ndarray,
    center_x: np.ndarray,
    *,
    contrast_threshold: float,
    rel_rmse_threshold: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = 3
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    design = np.column_stack([x**2, y**2, x * y, x, y, np.ones_like(x)])
    design_pinv = np.linalg.pinv(design)
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]

    count = len(center_y)
    fit_y = np.full(count, np.nan, dtype=np.float32)
    fit_x = np.full(count, np.nan, dtype=np.float32)
    success = np.zeros(count, dtype=bool)

    for start in tqdm(range(0, count, chunk_size), desc="paraboloid7", ncols=80):
        end = min(start + chunk_size, count)
        cy = center_y[start:end]
        cx = center_x[start:end]
        y_idx = cy[:, None, None] + dy[None, :, :]
        x_idx = cx[:, None, None] + dx[None, :, :]
        patches = image[y_idx, x_idx]
        z_all = patches.reshape(len(cy), -1)

        coeffs = z_all @ design_pinv.T
        a = coeffs[:, 0]
        b = coeffs[:, 1]
        c = coeffs[:, 2]
        d = coeffs[:, 3]
        e = coeffs[:, 4]
        denom = 4 * a * b - c**2

        patch_range = z_all.max(axis=1) - z_all.min(axis=1)
        hessian_ok = (a < 0) & (b < 0) & (denom > 0)
        contrast_ok = patch_range >= contrast_threshold
        valid = hessian_ok & contrast_ok

        xp = np.zeros(len(cy), dtype=np.float32)
        yp = np.zeros(len(cy), dtype=np.float32)
        xp[valid] = (c[valid] * e[valid] - 2 * b[valid] * d[valid]) / denom[valid]
        yp[valid] = (c[valid] * d[valid] - 2 * a[valid] * e[valid]) / denom[valid]

        boundary_ok = (np.abs(xp) <= radius + 1.5) & (np.abs(yp) <= radius + 1.5)
        z_fit = coeffs @ design.T
        rmse = np.sqrt(np.mean((z_all - z_fit) ** 2, axis=1))
        rel_rmse = rmse / np.maximum(patch_range, 1e-6)
        residual_ok = rel_rmse <= rel_rmse_threshold

        ok = valid & boundary_ok & residual_ok
        fit_y[start:end] = cy + yp
        fit_x[start:end] = cx + xp
        success[start:end] = ok

    fit_y[~success] = np.nan
    fit_x[~success] = np.nan
    return fit_y, fit_x, success


def fit_circle11(
    image: np.ndarray,
    center_y: np.ndarray,
    center_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = 5
    fit_y = np.full(len(center_y), np.nan, dtype=np.float32)
    fit_x = np.full(len(center_x), np.nan, dtype=np.float32)
    success = np.zeros(len(center_y), dtype=bool)

    for idx in tqdm(range(len(center_y)), desc="circle11", ncols=80):
        cy = int(center_y[idx])
        cx = int(center_x[idx])
        patch = image[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1]
        local_x, local_y, _radius, ok = fit_circle_algebraic(patch)
        if ok:
            fit_y[idx] = cy - radius + local_y
            fit_x[idx] = cx - radius + local_x
            success[idx] = True

    return fit_y, fit_x, success


def print_stats(label: str, values: np.ndarray) -> None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        print(f"{label}: no finite values")
        return
    percentiles = np.percentile(finite, [1, 5, 50, 95, 99, 99.9, 100])
    print(
        f"{label}: mean={np.mean(finite):.6f}, std={np.std(finite):.6f}, "
        f"p01={percentiles[0]:.6f}, p05={percentiles[1]:.6f}, "
        f"p50={percentiles[2]:.6f}, p95={percentiles[3]:.6f}, "
        f"p99={percentiles[4]:.6f}, p999={percentiles[5]:.6f}, max={percentiles[6]:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--slope-map",
        default=r"D:\BBNC\Dataset\20251222\raw_calib_assets\slope_map.tif",
        help="Path to slope_map.tif.",
    )
    parser.add_argument("--template", choices=["circle", "paraboloid"], default="circle")
    parser.add_argument("--template-size", type=int, default=9)
    parser.add_argument("--corr-threshold", type=float, default=0.5)
    parser.add_argument("--nms-size", type=int, default=9)
    parser.add_argument("--max-points", type=int, default=0, help="Optional deterministic subsample size; 0 means all.")
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--paraboloid-contrast-threshold", type=float, default=2.0)
    parser.add_argument("--paraboloid-rel-rmse-threshold", type=float, default=0.15)
    args = parser.parse_args()

    slope_map_path = Path(args.slope_map)
    image = tiff.imread(slope_map_path).astype(np.float32)
    radius = args.template_size / 2 - 0.5
    if args.template == "circle":
        template = calc_circ_mask(args.template_size, radius)
    else:
        template = calc_parabolic_template(args.template_size, radius)

    print(f"Loading slope map: {slope_map_path}")
    print(f"Coarse template: {args.template}, corr_threshold={args.corr_threshold}, nms_size={args.nms_size}")
    corr = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    peak_y, peak_x = detect_peaks_nms(corr, args.corr_threshold, args.nms_size)
    offset = args.template_size // 2
    center_y = peak_y + offset
    center_x = peak_x + offset

    boundary_radius = 5
    valid_boundary = (
        (center_y - boundary_radius >= 0)
        & (center_y + boundary_radius < image.shape[0])
        & (center_x - boundary_radius >= 0)
        & (center_x + boundary_radius < image.shape[1])
    )
    center_y = center_y[valid_boundary].astype(np.int32)
    center_x = center_x[valid_boundary].astype(np.int32)
    print(f"Coarse peaks after 11x11 boundary filter: {len(center_y)}")

    if args.max_points > 0 and len(center_y) > args.max_points:
        pick = np.linspace(0, len(center_y) - 1, args.max_points, dtype=np.int64)
        center_y = center_y[pick]
        center_x = center_x[pick]
        print(f"Using deterministic subsample: {len(center_y)} points")

    circle_y, circle_x, circle_ok = fit_circle11(image, center_y, center_x)
    parab_y, parab_x, parab_ok = fit_paraboloid7_vectorized(
        image,
        center_y,
        center_x,
        contrast_threshold=args.paraboloid_contrast_threshold,
        rel_rmse_threshold=args.paraboloid_rel_rmse_threshold,
        chunk_size=args.chunk_size,
    )

    both_ok = circle_ok & parab_ok
    print("\nSuccess counts")
    print(f"  coarse points: {len(center_y)}")
    print(f"  circle11 ok: {int(circle_ok.sum())} ({circle_ok.mean() * 100:.4f}%)")
    print(f"  paraboloid7 ok: {int(parab_ok.sum())} ({parab_ok.mean() * 100:.4f}%)")
    print(f"  both ok: {int(both_ok.sum())} ({both_ok.mean() * 100:.4f}%)")

    dy = parab_y[both_ok] - circle_y[both_ok]
    dx = parab_x[both_ok] - circle_x[both_ok]
    dist = np.sqrt(dy**2 + dx**2)
    print("\nParaboloid7 - Circle11 refinement delta on identical coarse points")
    print_stats("  dy_px", dy)
    print_stats("  dx_px", dx)
    print_stats("  distance_px", dist)
    for threshold in [0.25, 0.5, 1.0, 2.0, 3.0]:
        print(f"  |delta| <= {threshold:.2f}px: {np.mean(dist <= threshold) * 100:.4f}%")

    coarse_to_circle = np.sqrt((circle_y[circle_ok] - center_y[circle_ok]) ** 2 + (circle_x[circle_ok] - center_x[circle_ok]) ** 2)
    coarse_to_parab = np.sqrt((parab_y[parab_ok] - center_y[parab_ok]) ** 2 + (parab_x[parab_ok] - center_x[parab_ok]) ** 2)
    print("\nRefinement displacement from coarse template peak")
    print_stats("  circle11_from_coarse_px", coarse_to_circle)
    print_stats("  paraboloid7_from_coarse_px", coarse_to_parab)

    image_center = np.array([(image.shape[0] - 1) / 2.0, (image.shape[1] - 1) / 2.0], dtype=np.float32)
    coarse_radius = np.sqrt((center_y[both_ok] - image_center[0]) ** 2 + (center_x[both_ok] - image_center[1]) ** 2)
    if coarse_radius.size:
        edges = np.quantile(coarse_radius, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        print("\nDelta by image-radius quintile")
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (coarse_radius >= lo) & (coarse_radius <= hi)
            if not np.any(mask):
                continue
            print(
                f"  r=[{lo:.1f},{hi:.1f}] n={int(mask.sum())}: "
                f"mean_dy={np.mean(dy[mask]):+.6f}, mean_dx={np.mean(dx[mask]):+.6f}, "
                f"rms_dist={np.sqrt(np.mean(dist[mask] ** 2)):.6f}, p95_dist={np.percentile(dist[mask], 95):.6f}"
            )


if __name__ == "__main__":
    main()
