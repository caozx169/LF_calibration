from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.raw_calib.mla_calibration import (  # noqa: E402
    LATTICE_TOL_RATIO,
    ROW_COL_GAP_MIN,
    calc_circ_mask,
    detect_peaks_nms,
    fit_circle_algebraic,
    fit_global_lattice,
)


def fit_paraboloid7(
    image: np.ndarray,
    center_y: np.ndarray,
    center_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = 3
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    design = np.column_stack([x**2, y**2, x * y, x, y, np.ones_like(x)])
    pinv = np.linalg.pinv(design)
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]

    fit_y = np.full(len(center_y), np.nan, dtype=np.float32)
    fit_x = np.full(len(center_x), np.nan, dtype=np.float32)
    ok_all = np.zeros(len(center_y), dtype=bool)

    chunk_size = 50000
    for start in range(0, len(center_y), chunk_size):
        end = min(start + chunk_size, len(center_y))
        cy = center_y[start:end]
        cx = center_x[start:end]
        patches = image[cy[:, None, None] + dy[None], cx[:, None, None] + dx[None]]
        z = patches.reshape(len(cy), -1)
        coeff = z @ pinv.T
        a, b, c, d, e = coeff[:, 0], coeff[:, 1], coeff[:, 2], coeff[:, 3], coeff[:, 4]
        denom = 4 * a * b - c**2
        patch_range = z.max(axis=1) - z.min(axis=1)
        valid = (a < 0) & (b < 0) & (denom > 0) & (patch_range >= 2.0)

        xp = np.zeros(len(cy), dtype=np.float32)
        yp = np.zeros(len(cy), dtype=np.float32)
        xp[valid] = (c[valid] * e[valid] - 2 * b[valid] * d[valid]) / denom[valid]
        yp[valid] = (c[valid] * d[valid] - 2 * a[valid] * e[valid]) / denom[valid]

        z_fit = coeff @ design.T
        rel_rmse = np.sqrt(np.mean((z - z_fit) ** 2, axis=1)) / np.maximum(patch_range, 1e-6)
        ok = valid & (np.abs(xp) <= radius + 1.5) & (np.abs(yp) <= radius + 1.5) & (rel_rmse <= 0.15)
        fit_y[start:end] = cy + yp
        fit_x[start:end] = cx + xp
        ok_all[start:end] = ok

    fit_y[~ok_all] = np.nan
    fit_x[~ok_all] = np.nan
    return fit_y, fit_x, ok_all


def fit_circle11(
    image: np.ndarray,
    center_y: np.ndarray,
    center_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = 5
    fit_y = np.full(len(center_y), np.nan, dtype=np.float32)
    fit_x = np.full(len(center_x), np.nan, dtype=np.float32)
    ok_all = np.zeros(len(center_y), dtype=bool)
    for idx, (cy, cx) in enumerate(zip(center_y, center_x)):
        patch = image[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1]
        local_x, local_y, _r, ok = fit_circle_algebraic(patch)
        if ok:
            fit_y[idx] = cy - radius + local_y
            fit_x[idx] = cx - radius + local_x
            ok_all[idx] = True
    return fit_y, fit_x, ok_all


def cluster_centers(points_yx: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    pts = points_yx.astype(np.float32)
    y_sorted = np.sort(pts[:, 0])
    y_diffs = np.diff(y_sorted)
    row_diffs = y_diffs[y_diffs > ROW_COL_GAP_MIN]
    row_pitch = float(np.median(row_diffs)) if len(row_diffs) > 0 else 10.0

    x_sorted = np.sort(pts[:, 1])
    x_diffs = np.diff(x_sorted)
    col_diffs = x_diffs[x_diffs > ROW_COL_GAP_MIN]
    col_pitch = float(np.median(col_diffs)) if len(col_diffs) > 0 else 10.0

    pts_y_sorted = pts[np.argsort(pts[:, 0])]
    rows = []
    current_row = [pts_y_sorted[0]]
    current_y_mean = float(pts_y_sorted[0, 0])
    row_tol = row_pitch * LATTICE_TOL_RATIO
    for pt in pts_y_sorted[1:]:
        if abs(float(pt[0]) - current_y_mean) <= row_tol:
            current_row.append(pt)
            current_y_mean = float(np.mean([p[0] for p in current_row]))
        else:
            rows.append(np.array(current_row))
            current_row = [pt]
            current_y_mean = float(pt[0])
    if current_row:
        rows.append(np.array(current_row))

    cols_x = []
    current_col_x = [float(x_sorted[0])]
    col_tol = col_pitch * LATTICE_TOL_RATIO
    for x_val in x_sorted[1:]:
        if abs(float(x_val) - float(np.mean(current_col_x))) <= col_tol:
            current_col_x.append(float(x_val))
        else:
            cols_x.append(float(np.mean(current_col_x)))
            current_col_x = [float(x_val)]
    if current_col_x:
        cols_x.append(float(np.mean(current_col_x)))
    cols_x_arr = np.asarray(cols_x, dtype=np.float32)

    centers = np.full((len(rows), len(cols_x_arr), 2), np.nan, dtype=np.float32)
    collisions = 0
    for i, row in enumerate(rows):
        for y, x in row:
            col_idx = int(np.argmin(np.abs(cols_x_arr - x)))
            if np.isfinite(centers[i, col_idx, 0]):
                collisions += 1
            centers[i, col_idx] = [y, x]

    row_counts = np.asarray([len(row) for row in rows])
    finite = np.isfinite(centers[:, :, 0])
    metrics = {
        "row_pitch": row_pitch,
        "col_pitch": col_pitch,
        "row_tol": float(row_tol),
        "col_tol": float(col_tol),
        "rows": float(len(rows)),
        "cols": float(len(cols_x_arr)),
        "occupancy": float(finite.mean()),
        "collisions": float(collisions),
        "row_count_min": float(row_counts.min()),
        "row_count_p01": float(np.percentile(row_counts, 1)),
        "row_count_p50": float(np.percentile(row_counts, 50)),
        "row_count_p99": float(np.percentile(row_counts, 99)),
        "row_count_max": float(row_counts.max()),
    }
    return centers, metrics


def residual_stats(centers: np.ndarray) -> dict[str, float]:
    ideal, params = fit_global_lattice(centers, lattice_model="affine")
    valid = np.isfinite(centers[:, :, 0])
    diff_y = centers[:, :, 0][valid] - ideal[:, :, 0][valid]
    diff_x = centers[:, :, 1][valid] - ideal[:, :, 1][valid]
    dist = np.sqrt(diff_y**2 + diff_x**2)
    return {
        "rms": float(np.sqrt(np.mean(dist**2))),
        "mean": float(np.mean(dist)),
        "p50": float(np.percentile(dist, 50)),
        "p95": float(np.percentile(dist, 95)),
        "p99": float(np.percentile(dist, 99)),
        "max": float(np.max(dist)),
        "x_beta_0": float(params["x_beta"][0]),
        "x_beta_col": float(params["x_beta"][1]),
        "x_beta_row": float(params["x_beta"][2]),
        "y_beta_0": float(params["y_beta"][0]),
        "y_beta_col": float(params["y_beta"][1]),
        "y_beta_row": float(params["y_beta"][2]),
    }


def print_dict(title: str, values: dict[str, float]) -> None:
    print(f"\n{title}")
    for key, value in values.items():
        print(f"  {key}: {value:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slope-map", default=r"D:\BBNC\Dataset\20251222\raw_calib_assets\slope_map.tif")
    parser.add_argument("--max-points", type=int, default=120000)
    args = parser.parse_args()

    slope_path = Path(args.slope_map)
    image = tiff.imread(slope_path).astype(np.float32)
    template_size = 9
    template = calc_circ_mask(template_size, template_size / 2 - 0.5)
    corr = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    peak_y, peak_x = detect_peaks_nms(corr, 0.5, template_size)
    offset = template_size // 2
    cy = peak_y + offset
    cx = peak_x + offset
    valid = (cy - 5 >= 0) & (cy + 5 < image.shape[0]) & (cx - 5 >= 0) & (cx + 5 < image.shape[1])
    cy = cy[valid].astype(np.int32)
    cx = cx[valid].astype(np.int32)
    print(f"Coarse peaks: {len(cy)}", flush=True)
    if args.max_points > 0 and len(cy) > args.max_points:
        pick = np.linspace(0, len(cy) - 1, args.max_points, dtype=np.int64)
        cy = cy[pick]
        cx = cx[pick]
        print(f"Using deterministic subsample: {len(cy)}", flush=True)

    circle_y, circle_x, circle_ok = fit_circle11(image, cy, cx)
    parab_y, parab_x, parab_ok = fit_paraboloid7(image, cy, cx)
    print(f"circle ok: {int(circle_ok.sum())}, paraboloid ok: {int(parab_ok.sum())}", flush=True)

    circle_pts = np.column_stack([circle_y[circle_ok], circle_x[circle_ok]])
    parab_pts = np.column_stack([parab_y[parab_ok], parab_x[parab_ok]])

    circle_centers, circle_cluster = cluster_centers(circle_pts)
    parab_centers, parab_cluster = cluster_centers(parab_pts)
    print_dict("Circle11 old row/col clustering", circle_cluster)
    print_dict("Paraboloid7 old row/col clustering", parab_cluster)
    print_dict("Circle11 affine residual after clustering", residual_stats(circle_centers))
    print_dict("Paraboloid7 affine residual after clustering", residual_stats(parab_centers))

    both = circle_ok & parab_ok
    delta_y = parab_y[both] - circle_y[both]
    delta_x = parab_x[both] - circle_x[both]
    delta = np.sqrt(delta_y**2 + delta_x**2)
    coarse_r = np.sqrt((cy[both] - (image.shape[0] - 1) / 2.0) ** 2 + (cx[both] - (image.shape[1] - 1) / 2.0) ** 2)
    edges = np.quantile(coarse_r, [0, 0.2, 0.4, 0.6, 0.8, 1])
    print("\nDelta field by image radius")
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (coarse_r >= lo) & (coarse_r <= hi)
        print(
            f"  r=[{lo:.1f},{hi:.1f}] n={int(mask.sum())}: "
            f"mean_dy={np.mean(delta_y[mask]):+.6f}, mean_dx={np.mean(delta_x[mask]):+.6f}, "
            f"std_dy={np.std(delta_y[mask]):.6f}, std_dx={np.std(delta_x[mask]):.6f}, "
            f"rms_delta={np.sqrt(np.mean(delta[mask] ** 2)):.6f}, p95_delta={np.percentile(delta[mask], 95):.6f}"
        )


if __name__ == "__main__":
    main()
