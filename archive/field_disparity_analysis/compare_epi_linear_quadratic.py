from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif

DEBUG_DIR = Path(__file__).resolve().parent
if str(DEBUG_DIR) not in sys.path:
    sys.path.insert(0, str(DEBUG_DIR))

from disparity_depth_sampling_comparison import (  # noqa: E402
    compute_norm_disparity,
    compute_uv_offsets,
    detect_corners,
    fit_and_evaluate,
    reciprocal_model,
    sample_depth_bilinear,
    selected_view_indices,
    to_uint8_image,
)
from epi_plane_denoise_disparity_depth import align_to_center, stack_paths  # noqa: E402


@dataclass
class Result:
    stack: str
    raw_depth: np.ndarray
    raw_disp: np.ndarray
    linear_disp: np.ndarray
    quadratic_disp: np.ndarray
    linear_rms: np.ndarray
    quadratic_rms: np.ndarray
    linear_inliers: np.ndarray
    quadratic_inliers: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare raw per-view disparity, linear EPI plane, and quadratic angular EPI surface."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap"),
    )
    parser.add_argument("--num-stacks", type=int, default=8)
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument("--view-scope", choices=["center5x5", "all"], default="center5x5")
    parser.add_argument("--linear-min-points", type=int, default=8)
    parser.add_argument("--quadratic-min-points", type=int, default=12)
    parser.add_argument("--sigma-clip", type=float, default=3.5)
    parser.add_argument("--min-clip-px", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=Path(r"debug\epi_linear_quadratic_comparison"))
    return parser


def angular_design(uv_offsets: np.ndarray, degree: int) -> np.ndarray:
    du = uv_offsets[:, 1].astype(np.float64)
    dv = uv_offsets[:, 0].astype(np.float64)
    if degree == 1:
        return np.column_stack([np.ones_like(du), du, dv])
    if degree == 2:
        return np.column_stack([np.ones_like(du), du, dv, du * du, du * dv, dv * dv])
    raise ValueError(f"Unsupported angular degree: {degree}")


def fit_track_surface_robust(
    uv_offsets: np.ndarray,
    points: np.ndarray,
    degree: int,
    min_points: int,
    sigma_clip: float,
    min_clip_px: float,
    max_iter: int = 4,
) -> tuple[np.ndarray | None, np.ndarray, float]:
    valid = np.all(np.isfinite(points), axis=1)
    n_params = 3 if degree == 1 else 6
    min_required = max(min_points, n_params + 2)
    if int(np.sum(valid)) < min_required:
        return None, valid, float("nan")

    keep = valid.copy()
    coef: np.ndarray | None = None
    residual_norm = np.full((len(points),), np.nan, dtype=np.float64)
    for _ in range(max_iter):
        idx = np.where(keep)[0]
        if len(idx) < min_required:
            break
        design = angular_design(uv_offsets[idx], degree)
        coef, *_ = np.linalg.lstsq(design, points[idx].astype(np.float64), rcond=None)
        pred = design @ coef
        residual_norm[:] = np.nan
        residual_norm[idx] = np.sqrt(np.sum((points[idx].astype(np.float64) - pred) ** 2, axis=1))

        finite = residual_norm[idx][np.isfinite(residual_norm[idx])]
        if finite.size == 0:
            break
        med = float(np.median(finite))
        mad = float(np.median(np.abs(finite - med)))
        scale = 1.4826 * mad if mad > 0 else float(np.std(finite))
        threshold = max(min_clip_px, med + sigma_clip * max(scale, 1e-6))
        next_keep = valid & (residual_norm <= threshold)
        if np.array_equal(next_keep, keep):
            keep = next_keep
            break
        if int(np.sum(next_keep)) < min_required:
            break
        keep = next_keep

    if coef is None or int(np.sum(keep)) < min_required:
        return None, keep, float("nan")
    idx = np.where(keep)[0]
    design = angular_design(uv_offsets[idx], degree)
    coef, *_ = np.linalg.lstsq(design, points[idx].astype(np.float64), rcond=None)
    pred = design @ coef
    residual = points[idx].astype(np.float64) - pred
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return coef, keep, rms


def displacement_from_coef(coef: np.ndarray, uv: np.ndarray, degree: int) -> tuple[float, float]:
    row = angular_design(uv.reshape(1, 2), degree)[0]
    pred = row @ coef
    center_row = angular_design(np.zeros((1, 2), dtype=np.float64), degree)[0]
    center_pred = center_row @ coef
    disp = pred - center_pred
    return float(disp[0]), float(disp[1])


def model_disparity_for_pairs(
    tracks: np.ndarray,
    uv_offsets: np.ndarray,
    point_ids: np.ndarray,
    view_ids: np.ndarray,
    degree: int,
    min_points: int,
    sigma_clip: float,
    min_clip_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fitted = np.full((len(point_ids),), np.nan, dtype=np.float32)
    inliers = np.zeros((tracks.shape[0],), dtype=np.int32)
    rms_values = np.full((tracks.shape[0],), np.nan, dtype=np.float32)
    coef_by_corner: dict[int, np.ndarray] = {}

    for corner_id in range(tracks.shape[0]):
        coef, keep, rms = fit_track_surface_robust(
            uv_offsets,
            tracks[corner_id],
            degree=degree,
            min_points=min_points,
            sigma_clip=sigma_clip,
            min_clip_px=min_clip_px,
        )
        if coef is None:
            continue
        coef_by_corner[corner_id] = coef
        inliers[corner_id] = int(np.sum(keep))
        rms_values[corner_id] = rms

    for out_idx, (corner_id, local_idx) in enumerate(zip(point_ids, view_ids)):
        coef = coef_by_corner.get(int(corner_id))
        if coef is None:
            continue
        uv = uv_offsets[int(local_idx)].astype(np.float64)
        uv_norm = float(np.linalg.norm(uv))
        if uv_norm <= 0:
            continue
        dx, dy = displacement_from_coef(coef, uv, degree)
        fitted[out_idx] = float((dx * uv[1] + dy * uv[0]) / (uv_norm * uv_norm))
    return fitted, inliers, rms_values


def build_tracks(
    stack: np.ndarray,
    view_indices: np.ndarray,
    center_local_idx: int,
    pattern_size: tuple[int, int] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int] | None, int]:
    detected: dict[int, np.ndarray] = {}
    detected_pattern = pattern_size
    for local_idx, view_idx in enumerate(view_indices):
        corners, pat = detect_corners(to_uint8_image(stack[int(view_idx)]), detected_pattern)
        if corners is None:
            continue
        detected[local_idx] = corners
        if detected_pattern is None:
            detected_pattern = pat
    center = detected.get(center_local_idx)
    if center is None:
        return None, None, detected_pattern, len(detected)
    tracks = np.full((len(center), len(view_indices), 2), np.nan, dtype=np.float32)
    tracks[:, center_local_idx] = center
    for local_idx, corners in detected.items():
        if local_idx == center_local_idx:
            continue
        tracks[:, local_idx] = align_to_center(corners, center)
    return center, tracks, detected_pattern, len(detected)


def process_stack(
    stack_path: Path,
    depth_path: Path,
    view_indices: np.ndarray,
    uv_offsets: np.ndarray,
    center_local_idx: int,
    pattern_size: tuple[int, int] | None,
    args: argparse.Namespace,
) -> tuple[Result | None, tuple[int, int] | None]:
    stack = tif.imread(stack_path)
    depth_map = tif.imread(depth_path).astype(np.float32)
    center, tracks, pattern_size, n_detected = build_tracks(stack, view_indices, center_local_idx, pattern_size)
    if center is None or tracks is None:
        print(f"  {stack_path.name}: skipped, center view missing")
        return None, pattern_size

    raw_disp, point_ids, view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
    center_depth = sample_depth_bilinear(depth_map, center)
    depth = center_depth[point_ids]
    valid = np.isfinite(depth) & np.isfinite(raw_disp) & (depth > 0)
    depth = depth[valid]
    raw_disp = raw_disp[valid]
    point_ids = point_ids[valid]
    view_ids = view_ids[valid]

    linear_disp, linear_inliers, linear_rms = model_disparity_for_pairs(
        tracks,
        uv_offsets,
        point_ids,
        view_ids,
        degree=1,
        min_points=args.linear_min_points,
        sigma_clip=args.sigma_clip,
        min_clip_px=args.min_clip_px,
    )
    quadratic_disp, quadratic_inliers, quadratic_rms = model_disparity_for_pairs(
        tracks,
        uv_offsets,
        point_ids,
        view_ids,
        degree=2,
        min_points=args.quadratic_min_points,
        sigma_clip=args.sigma_clip,
        min_clip_px=args.min_clip_px,
    )
    print(
        f"  {stack_path.name}: views={n_detected}/{len(view_indices)}, corners={len(center)}, "
        f"pairs={len(raw_disp)}, linear_pairs={int(np.sum(np.isfinite(linear_disp)))}, "
        f"quadratic_pairs={int(np.sum(np.isfinite(quadratic_disp)))}"
    )
    return (
        Result(
            stack=stack_path.stem,
            raw_depth=depth,
            raw_disp=raw_disp,
            linear_disp=linear_disp,
            quadratic_disp=quadratic_disp,
            linear_rms=linear_rms[np.isfinite(linear_rms)],
            quadratic_rms=quadratic_rms[np.isfinite(quadratic_rms)],
            linear_inliers=linear_inliers[linear_inliers > 0],
            quadratic_inliers=quadratic_inliers[quadratic_inliers > 0],
        ),
        pattern_size,
    )


def valid_pair(depth: np.ndarray, disp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(depth) & np.isfinite(disp) & (depth > 0)
    return depth[mask], disp[mask]


def print_fit(label: str, depth: np.ndarray, disp: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    a, c, rmse, zs, pred = fit_and_evaluate(depth, disp)
    print(f"{label:<20} n={len(depth):5d}, a={a: .6f}, c={c: .6f}, RMSE={rmse:.6f}px")
    return a, c, rmse, zs, pred


def save_plot(
    output_path: Path,
    panels: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float, np.ndarray, np.ndarray], str]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5.6), dpi=140, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, depth, disp, fit, color) in zip(axes, panels):
        a, c, rmse, zs, pred = fit
        ax.scatter(depth, disp, s=3, alpha=0.14, color=color)
        ax.plot(zs, pred, color="black", linewidth=2)
        ax.set_title(f"{title}\nRMSE={rmse:.5f}px")
        ax.set_xlabel("Projected depth z / mm")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Normalized disparity")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def describe_quality(name: str, inliers: np.ndarray, rms_values: np.ndarray) -> None:
    print(f"\n{name} track fit quality:")
    print(
        f"  fitted corners={len(inliers)}, inlier views mean={float(np.mean(inliers)):.2f}, "
        f"min={int(np.min(inliers))}, p05={float(np.percentile(inliers, 5)):.1f}, "
        f"p50={float(np.percentile(inliers, 50)):.1f}"
    )
    print(
        f"  residual norm RMS per corner median={float(np.median(rms_values)):.4f}px, "
        f"p95={float(np.percentile(rms_values, 95)):.4f}px, max={float(np.max(rms_values)):.4f}px"
    )


def main() -> None:
    args = build_parser().parse_args()
    view_indices = selected_view_indices(args.nnum, args.view_scope)
    uv_offsets, center_local_idx = compute_uv_offsets(view_indices, args.nnum)
    print(
        f"View scope: {args.view_scope}, selected_views={len(view_indices)}, "
        f"center_view={int(view_indices[center_local_idx])}"
    )

    results: list[Result] = []
    pattern_size: tuple[int, int] | None = None
    for stack_path, depth_path in stack_paths(args.dataset_dir, args.num_stacks):
        result, pattern_size = process_stack(
            stack_path,
            depth_path,
            view_indices,
            uv_offsets,
            center_local_idx,
            pattern_size,
            args,
        )
        if result is not None:
            results.append(result)
    if not results:
        raise RuntimeError("No valid stacks processed.")

    raw_depth = np.concatenate([r.raw_depth for r in results])
    raw_disp = np.concatenate([r.raw_disp for r in results])
    lin_depth, lin_disp = valid_pair(raw_depth, np.concatenate([r.linear_disp for r in results]))
    quad_depth, quad_disp = valid_pair(raw_depth, np.concatenate([r.quadratic_disp for r in results]))

    linear_inliers = np.concatenate([r.linear_inliers for r in results if r.linear_inliers.size])
    quadratic_inliers = np.concatenate([r.quadratic_inliers for r in results if r.quadratic_inliers.size])
    linear_rms = np.concatenate([r.linear_rms for r in results if r.linear_rms.size])
    quadratic_rms = np.concatenate([r.quadratic_rms for r in results if r.quadratic_rms.size])

    describe_quality("Linear EPI plane", linear_inliers, linear_rms)
    describe_quality("Quadratic EPI surface", quadratic_inliers, quadratic_rms)

    print("\n=== Disparity-Depth Fit ===")
    raw_fit = print_fit("Raw per-view", raw_depth, raw_disp)
    lin_fit = print_fit("Linear EPI", lin_depth, lin_disp)
    quad_fit = print_fit("Quadratic EPI", quad_depth, quad_disp)
    print(f"Linear vs raw RMSE change: {(raw_fit[2] - lin_fit[2]) / raw_fit[2] * 100.0:+.3f}%")
    print(f"Quadratic vs raw RMSE change: {(raw_fit[2] - quad_fit[2]) / raw_fit[2] * 100.0:+.3f}%")
    print(f"Quadratic vs linear RMSE change: {(lin_fit[2] - quad_fit[2]) / lin_fit[2] * 100.0:+.3f}%")

    for label, depth, disp, fit in [
        ("raw", raw_depth, raw_disp, raw_fit),
        ("linear", lin_depth, lin_disp, lin_fit),
        ("quadratic", quad_depth, quad_disp, quad_fit),
    ]:
        pred = reciprocal_model(depth.astype(np.float64), fit[0], fit[1])
        residual = disp.astype(np.float64) - pred
        print(f"{label:<10} residual p95_abs={float(np.percentile(np.abs(residual), 95)):.6f}px")

    save_plot(
        args.output_dir / "raw_linear_quadratic_disparity_depth.png",
        [
            ("Raw per-view", raw_depth, raw_disp, raw_fit, "darkorange"),
            ("Linear EPI plane", lin_depth, lin_disp, lin_fit, "teal"),
            ("Quadratic EPI surface", quad_depth, quad_disp, quad_fit, "purple"),
        ],
    )
    print(f"\nSaved plot: {args.output_dir / 'raw_linear_quadratic_disparity_depth.png'}")


if __name__ == "__main__":
    main()
