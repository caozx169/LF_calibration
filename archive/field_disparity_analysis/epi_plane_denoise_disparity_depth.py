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


@dataclass
class StackResult:
    stack: str
    raw_depth: np.ndarray
    raw_disp: np.ndarray
    epi_depth: np.ndarray
    epi_disp: np.ndarray
    fitted_corners: int
    total_corners: int
    inlier_counts: np.ndarray
    plane_rms: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Test whether EPI-style cross-view plane consistency can denoise checkerboard "
            "corner disparity before fitting the disparity-depth relationship."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap"),
        help="Directory containing remapped checkerboard stacks and *_z_proj.tif depth maps.",
    )
    parser.add_argument("--num-stacks", type=int, default=8)
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument(
        "--view-scope",
        choices=["center5x5", "all"],
        default="center5x5",
        help="Angular views used for the diagnostic. Use center5x5 to match the current 1222 field-calib scope.",
    )
    parser.add_argument("--min-plane-points", type=int, default=8)
    parser.add_argument("--sigma-clip", type=float, default=3.5)
    parser.add_argument(
        "--min-clip-px",
        type=float,
        default=0.15,
        help="Lower bound for robust plane residual clipping in image pixels.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"debug\epi_plane_denoise_disparity_depth"),
    )
    return parser


def stack_paths(dataset_dir: Path, num_stacks: int) -> list[tuple[Path, Path]]:
    all_stacks = sorted(
        f for f in dataset_dir.glob("*.tif") if not any(x in f.name for x in ["_x", "_y", "_z", "_proj"])
    )
    if not all_stacks:
        raise FileNotFoundError(f"No checkerboard stack tif files found in {dataset_dir}")
    indices = np.linspace(0, len(all_stacks) - 1, min(num_stacks, len(all_stacks)), dtype=int)
    pairs: list[tuple[Path, Path]] = []
    for idx in indices:
        stack = all_stacks[int(idx)]
        depth = dataset_dir / f"{stack.stem}_z_proj.tif"
        if depth.exists():
            pairs.append((stack, depth))
    if not pairs:
        raise FileNotFoundError(f"No matching *_z_proj.tif files found in {dataset_dir}")
    return pairs


def align_to_center(corners: np.ndarray, center: np.ndarray) -> np.ndarray:
    if corners.shape != center.shape:
        return np.full_like(center, np.nan, dtype=np.float32)
    normal = float(np.max(np.abs(corners - center)))
    flipped = float(np.max(np.abs(corners[::-1] - center)))
    return corners[::-1].astype(np.float32) if flipped < normal else corners.astype(np.float32)


def fit_track_plane_robust(
    uv_offsets: np.ndarray,
    points: np.ndarray,
    min_points: int,
    sigma_clip: float,
    min_clip_px: float,
    max_iter: int = 4,
) -> tuple[np.ndarray | None, np.ndarray, float]:
    """Fit x(du,dv), y(du,dv) jointly with residual-norm clipping."""
    valid = np.all(np.isfinite(points), axis=1)
    if int(np.sum(valid)) < min_points:
        return None, valid, float("nan")

    keep = valid.copy()
    coef: np.ndarray | None = None
    residual_norm = np.full((len(points),), np.nan, dtype=np.float64)
    for _ in range(max_iter):
        idx = np.where(keep)[0]
        if len(idx) < min_points:
            break
        design = np.column_stack(
            [
                np.ones(len(idx), dtype=np.float64),
                uv_offsets[idx, 1].astype(np.float64),  # du
                uv_offsets[idx, 0].astype(np.float64),  # dv
            ]
        )
        coef, *_ = np.linalg.lstsq(design, points[idx].astype(np.float64), rcond=None)
        pred = design @ coef
        residual_norm[:] = np.nan
        residual_norm[idx] = np.sqrt(np.sum((points[idx].astype(np.float64) - pred) ** 2, axis=1))

        finite_res = residual_norm[idx][np.isfinite(residual_norm[idx])]
        if finite_res.size == 0:
            break
        med = float(np.median(finite_res))
        mad = float(np.median(np.abs(finite_res - med)))
        scale = 1.4826 * mad if mad > 0 else float(np.std(finite_res))
        threshold = max(min_clip_px, med + sigma_clip * max(scale, 1e-6))
        next_keep = valid & (residual_norm <= threshold)
        if np.array_equal(next_keep, keep):
            keep = next_keep
            break
        if int(np.sum(next_keep)) < min_points:
            break
        keep = next_keep

    if coef is None or int(np.sum(keep)) < min_points:
        return None, keep, float("nan")

    idx = np.where(keep)[0]
    design = np.column_stack(
        [
            np.ones(len(idx), dtype=np.float64),
            uv_offsets[idx, 1].astype(np.float64),
            uv_offsets[idx, 0].astype(np.float64),
        ]
    )
    coef, *_ = np.linalg.lstsq(design, points[idx].astype(np.float64), rcond=None)
    pred = design @ coef
    rms = float(np.sqrt(np.mean(np.sum((points[idx].astype(np.float64) - pred) ** 2, axis=1))))
    return coef, keep, rms


def epi_plane_disparity_for_raw_pairs(
    tracks: np.ndarray,
    uv_offsets: np.ndarray,
    point_ids: np.ndarray,
    view_ids: np.ndarray,
    min_points: int,
    sigma_clip: float,
    min_clip_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fitted = np.full((len(point_ids),), np.nan, dtype=np.float32)
    inlier_counts = np.zeros((tracks.shape[0],), dtype=np.int32)
    plane_rms = np.full((tracks.shape[0],), np.nan, dtype=np.float32)
    coef_by_corner: dict[int, np.ndarray] = {}

    for corner_id in range(tracks.shape[0]):
        coef, keep, rms = fit_track_plane_robust(
            uv_offsets,
            tracks[corner_id],
            min_points=min_points,
            sigma_clip=sigma_clip,
            min_clip_px=min_clip_px,
        )
        if coef is None:
            continue
        coef_by_corner[corner_id] = coef
        inlier_counts[corner_id] = int(np.sum(keep))
        plane_rms[corner_id] = rms

    for out_idx, (corner_id, local_idx) in enumerate(zip(point_ids, view_ids)):
        coef = coef_by_corner.get(int(corner_id))
        if coef is None:
            continue
        uv = uv_offsets[int(local_idx)].astype(np.float64)
        uv_norm = float(np.linalg.norm(uv))
        if uv_norm <= 0:
            continue
        du = float(uv[1])
        dv = float(uv[0])
        disp_x = coef[1, 0] * du + coef[2, 0] * dv
        disp_y = coef[1, 1] * du + coef[2, 1] * dv
        uv_dir = uv / uv_norm
        fitted[out_idx] = float((disp_x * uv_dir[1] + disp_y * uv_dir[0]) / uv_norm)

    return fitted, inlier_counts, plane_rms


def process_stack(
    stack_path: Path,
    depth_path: Path,
    view_indices: np.ndarray,
    uv_offsets: np.ndarray,
    center_local_idx: int,
    pattern_size: tuple[int, int] | None,
    args: argparse.Namespace,
) -> tuple[StackResult | None, tuple[int, int] | None]:
    stack = tif.imread(stack_path)
    depth_map = tif.imread(depth_path).astype(np.float32)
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
        print(f"  {stack_path.name}: skipped, center view checkerboard not detected")
        return None, detected_pattern

    tracks = np.full((len(center), len(view_indices), 2), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = center
    for local_idx, corners in detected.items():
        if local_idx == center_local_idx:
            continue
        tracks[:, local_idx, :] = align_to_center(corners, center)

    raw_disp, point_ids, view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
    center_depth = sample_depth_bilinear(depth_map, center)
    raw_depth = center_depth[point_ids]
    raw_valid = np.isfinite(raw_depth) & np.isfinite(raw_disp) & (raw_depth > 0)

    raw_depth = raw_depth[raw_valid]
    raw_disp = raw_disp[raw_valid]
    point_ids = point_ids[raw_valid]
    view_ids = view_ids[raw_valid]

    epi_disp, inlier_counts, plane_rms = epi_plane_disparity_for_raw_pairs(
        tracks,
        uv_offsets,
        point_ids,
        view_ids,
        min_points=args.min_plane_points,
        sigma_clip=args.sigma_clip,
        min_clip_px=args.min_clip_px,
    )
    epi_valid = np.isfinite(epi_disp) & np.isfinite(raw_depth) & (raw_depth > 0)

    print(
        f"  {stack_path.name}: views={len(detected)}/{len(view_indices)}, corners={len(center)}, "
        f"raw_pairs={len(raw_disp)}, epi_pairs={int(np.sum(epi_valid))}, "
        f"fitted_corners={int(np.sum(inlier_counts > 0))}/{len(center)}"
    )

    return (
        StackResult(
            stack=stack_path.stem,
            raw_depth=raw_depth,
            raw_disp=raw_disp,
            epi_depth=raw_depth[epi_valid],
            epi_disp=epi_disp[epi_valid],
            fitted_corners=int(np.sum(inlier_counts > 0)),
            total_corners=len(center),
            inlier_counts=inlier_counts[inlier_counts > 0],
            plane_rms=plane_rms[np.isfinite(plane_rms)],
        ),
        detected_pattern,
    )


def print_fit(label: str, depths: np.ndarray, disparities: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    a, c, rmse, zs, pred = fit_and_evaluate(depths, disparities)
    print(f"{label:<18} n={len(depths):5d}, a={a: .6f}, c={c: .6f}, RMSE={rmse:.6f} px")
    return a, c, rmse, zs, pred


def save_plot(
    output_path: Path,
    raw_depth: np.ndarray,
    raw_disp: np.ndarray,
    raw_fit: tuple[float, float, float, np.ndarray, np.ndarray],
    epi_depth: np.ndarray,
    epi_disp: np.ndarray,
    epi_fit: tuple[float, float, float, np.ndarray, np.ndarray],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=140, sharey=True)
    panels = [
        ("Per-view independent corners", raw_depth, raw_disp, raw_fit, "darkorange"),
        ("EPI plane-denoised tracks", epi_depth, epi_disp, epi_fit, "teal"),
    ]
    for ax, (title, depth, disp, fit, color) in zip(axes, panels):
        a, c, rmse, zs, pred = fit
        ax.scatter(depth, disp, s=3, alpha=0.14, color=color)
        ax.plot(zs, pred, color="black", linewidth=2.0, label=f"d={a:.1f}/z+{c:.3f}")
        ax.set_title(f"{title}\nRMSE={rmse:.5f} px")
        ax.set_xlabel("Projected depth z / mm")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Normalized disparity")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    view_indices = selected_view_indices(args.nnum, args.view_scope)
    uv_offsets, center_local_idx = compute_uv_offsets(view_indices, args.nnum)
    print(
        f"View scope: {args.view_scope}, selected_views={len(view_indices)}, "
        f"center_view={int(view_indices[center_local_idx])}"
    )

    pattern_size: tuple[int, int] | None = None
    results: list[StackResult] = []
    print(f"Processing stacks from {args.dataset_dir}")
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
        raise RuntimeError("No valid stacks were processed.")

    raw_depth = np.concatenate([r.raw_depth for r in results])
    raw_disp = np.concatenate([r.raw_disp for r in results])
    epi_depth = np.concatenate([r.epi_depth for r in results])
    epi_disp = np.concatenate([r.epi_disp for r in results])
    all_inliers = np.concatenate([r.inlier_counts for r in results if r.inlier_counts.size])
    all_plane_rms = np.concatenate([r.plane_rms for r in results if r.plane_rms.size])

    print("\n=== EPI Plane Track Quality ===")
    print(f"Fitted corners: {sum(r.fitted_corners for r in results)} / {sum(r.total_corners for r in results)}")
    if all_inliers.size:
        print(
            "Inlier views per fitted corner: "
            f"mean={float(np.mean(all_inliers)):.2f}, min={int(np.min(all_inliers))}, "
            f"p05={float(np.percentile(all_inliers, 5)):.1f}, p50={float(np.percentile(all_inliers, 50)):.1f}"
        )
    if all_plane_rms.size:
        print(
            "Plane residual norm RMS per corner: "
            f"median={float(np.median(all_plane_rms)):.4f}px, "
            f"p95={float(np.percentile(all_plane_rms, 95)):.4f}px, "
            f"max={float(np.max(all_plane_rms)):.4f}px"
        )

    print("\n=== Disparity-Depth Fit ===")
    raw_fit = print_fit("Raw per-view", raw_depth, raw_disp)
    epi_fit = print_fit("EPI plane", epi_depth, epi_disp)
    if raw_fit[2] > 0:
        print(f"EPI RMSE change: {(raw_fit[2] - epi_fit[2]) / raw_fit[2] * 100.0:+.3f}%")

    plot_path = args.output_dir / "epi_plane_vs_raw_disparity_depth.png"
    save_plot(plot_path, raw_depth, raw_disp, raw_fit, epi_depth, epi_disp, epi_fit)
    print(f"\nSaved plot: {plot_path}")

    # Same fitted global model, compare raw-vs-EPI residual on the same depth support.
    raw_pred = reciprocal_model(raw_depth.astype(np.float64), raw_fit[0], raw_fit[1])
    epi_pred = reciprocal_model(epi_depth.astype(np.float64), epi_fit[0], epi_fit[1])
    print(
        "Residual p95 abs: "
        f"raw={float(np.percentile(np.abs(raw_disp.astype(np.float64) - raw_pred), 95)):.6f}px, "
        f"epi={float(np.percentile(np.abs(epi_disp.astype(np.float64) - epi_pred), 95)):.6f}px"
    )


if __name__ == "__main__":
    main()
