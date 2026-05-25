from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif

DEBUG_DIR = Path(__file__).resolve().parent
if str(DEBUG_DIR) not in sys.path:
    sys.path.insert(0, str(DEBUG_DIR))

from disparity_depth_sampling_comparison import compute_uv_offsets, selected_view_indices  # noqa: E402
from epi_plane_denoise_disparity_depth import fit_track_plane_robust  # noqa: E402
from plot_epi_disparity_surface import fit_tracks  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect signed residuals after per-corner EPI plane fitting.")
    parser.add_argument(
        "--stack",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap\00002.tif"),
    )
    parser.add_argument("--nnum", type=int, default=9)
    parser.add_argument("--view-scope", choices=["center5x5", "all"], default="center5x5")
    parser.add_argument("--min-plane-points", type=int, default=8)
    parser.add_argument("--sigma-clip", type=float, default=3.5)
    parser.add_argument("--min-clip-px", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=Path(r"debug\epi_plane_residual_sign"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stack = tif.imread(args.stack)
    view_indices = selected_view_indices(args.nnum, args.view_scope)
    uv_offsets, center_local_idx = compute_uv_offsets(view_indices, args.nnum)
    center, pattern_size, tracks = fit_tracks(stack, view_indices, center_local_idx)

    rows: list[tuple[int, int, float, float, float, float, float, float]] = []
    for corner_id in range(tracks.shape[0]):
        coef, keep, _rms = fit_track_plane_robust(
            uv_offsets,
            tracks[corner_id],
            min_points=args.min_plane_points,
            sigma_clip=args.sigma_clip,
            min_clip_px=args.min_clip_px,
        )
        if coef is None:
            continue
        valid = keep & np.all(np.isfinite(tracks[corner_id]), axis=1)
        if not np.any(valid):
            continue
        design = np.column_stack(
            [
                np.ones(int(np.sum(valid)), dtype=np.float64),
                uv_offsets[valid, 1].astype(np.float64),
                uv_offsets[valid, 0].astype(np.float64),
            ]
        )
        pred = design @ coef
        residual = tracks[corner_id, valid].astype(np.float64) - pred
        valid_locals = np.where(valid)[0]
        for local_idx, res in zip(valid_locals, residual):
            uv = uv_offsets[int(local_idx)].astype(np.float64)
            uv_norm = float(np.linalg.norm(uv))
            if uv_norm <= 0:
                continue
            du = float(uv[1])
            dv = float(uv[0])
            signed_axis_px = float((res[0] * du + res[1] * dv) / uv_norm)
            signed_norm_disp = signed_axis_px / uv_norm
            rows.append(
                (
                    corner_id,
                    int(local_idx),
                    float(res[0]),
                    float(res[1]),
                    signed_axis_px,
                    signed_norm_disp,
                    float(np.linalg.norm(res)),
                    uv_norm,
                )
            )

    if not rows:
        raise RuntimeError("No EPI residual rows collected.")

    arr = np.asarray(rows, dtype=np.float64)
    corner_ids = arr[:, 0].astype(np.int32)
    local_ids = arr[:, 1].astype(np.int32)
    rx = arr[:, 2]
    ry = arr[:, 3]
    signed_axis = arr[:, 4]
    signed_norm = arr[:, 5]
    norm = arr[:, 6]

    print(f"Stack: {args.stack}")
    print(f"Pattern size: {pattern_size}, center corners: {len(center)}, residual rows: {len(rows)}")
    for label, values in [
        ("residual x", rx),
        ("residual y", ry),
        ("signed axis residual", signed_axis),
        ("signed normalized-disparity residual", signed_norm),
        ("residual norm", norm),
    ]:
        print(
            f"{label:<36} mean={float(np.mean(values)):+.6f}, std={float(np.std(values)):.6f}, "
            f"p05={float(np.percentile(values, 5)):+.6f}, p50={float(np.percentile(values, 50)):+.6f}, "
            f"p95={float(np.percentile(values, 95)):+.6f}"
        )

    pos = int(np.sum(signed_norm > 0))
    neg = int(np.sum(signed_norm < 0))
    near_zero = int(np.sum(np.abs(signed_norm) <= 0.03))
    print(f"\nSigned normalized residual counts: pos={pos}, neg={neg}, |r|<=0.03={near_zero}")

    print("\nBy view local signed normalized residual:")
    view_means = []
    for local_idx in np.unique(local_ids):
        mask = local_ids == local_idx
        uv = uv_offsets[int(local_idx)]
        mean = float(np.mean(signed_norm[mask]))
        std = float(np.std(signed_norm[mask]))
        p95 = float(np.percentile(np.abs(signed_norm[mask]), 95))
        view_means.append((int(local_idx), mean))
        print(
            f"  local={int(local_idx):02d}, raw={int(view_indices[int(local_idx)])}, "
            f"uv=({uv[0]:+.0f},{uv[1]:+.0f}), n={int(np.sum(mask))}, "
            f"mean={mean:+.6f}, std={std:.6f}, p95_abs={p95:.6f}"
        )

    print("\nBy corner signed normalized residual mean:")
    corner_mean = np.full((len(center),), np.nan, dtype=np.float64)
    corner_std = np.full((len(center),), np.nan, dtype=np.float64)
    for corner_id in np.unique(corner_ids):
        mask = corner_ids == corner_id
        corner_mean[int(corner_id)] = float(np.mean(signed_norm[mask]))
        corner_std[int(corner_id)] = float(np.std(signed_norm[mask]))
    finite_corner = np.isfinite(corner_mean)
    print(
        f"  corner mean distribution: mean={float(np.nanmean(corner_mean)):+.6f}, "
        f"std={float(np.nanstd(corner_mean)):.6f}, "
        f"p05={float(np.nanpercentile(corner_mean, 5)):+.6f}, "
        f"p95={float(np.nanpercentile(corner_mean, 95)):+.6f}"
    )
    print(
        f"  corner within-view std distribution: median={float(np.nanmedian(corner_std)):.6f}, "
        f"p95={float(np.nanpercentile(corner_std, 95)):.6f}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    axes[0].hist(signed_norm, bins=60, color="slateblue", alpha=0.8)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set_title("Signed normalized residual histogram")
    axes[0].set_xlabel("residual / px")
    axes[0].grid(True, alpha=0.25)

    grid = np.full((5, 5), np.nan, dtype=np.float64) if args.view_scope == "center5x5" else None
    if grid is not None:
        for local_idx, mean in view_means:
            row = local_idx // 5
            col = local_idx % 5
            grid[row, col] = mean
        im = axes[1].imshow(grid, cmap="coolwarm")
        axes[1].set_title("Mean signed residual by view")
        axes[1].set_xlabel("local u")
        axes[1].set_ylabel("local v")
        fig.colorbar(im, ax=axes[1], label="px")
    else:
        axes[1].axis("off")

    sc = axes[2].scatter(center[finite_corner, 0], center[finite_corner, 1], c=corner_std[finite_corner], s=55)
    axes[2].invert_yaxis()
    axes[2].set_title("Within-corner residual std on field")
    axes[2].set_xlabel("x / px")
    axes[2].set_ylabel("y / px")
    fig.colorbar(sc, ax=axes[2], label="px")

    fig.tight_layout()
    path = args.output_dir / f"{args.stack.stem}_signed_residuals.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved plot: {path}")


if __name__ == "__main__":
    main()
