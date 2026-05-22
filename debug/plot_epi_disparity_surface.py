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

from disparity_depth_sampling_comparison import (  # noqa: E402
    compute_uv_offsets,
    detect_corners,
    selected_view_indices,
    to_uint8_image,
)
from epi_plane_denoise_disparity_depth import (  # noqa: E402
    align_to_center,
    fit_track_plane_robust,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit EPI planes over the center 5x5 views and plot the resulting "
            "per-corner scalar disparity as a surface over center-view field position."
        )
    )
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"debug\epi_disparity_surface"),
    )
    return parser


def fit_tracks(
    stack: np.ndarray,
    view_indices: np.ndarray,
    center_local_idx: int,
) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    pattern_size: tuple[int, int] | None = None
    detected: dict[int, np.ndarray] = {}
    for local_idx, view_idx in enumerate(view_indices):
        corners, pat = detect_corners(to_uint8_image(stack[int(view_idx)]), pattern_size)
        if corners is None:
            continue
        detected[local_idx] = corners
        if pattern_size is None:
            pattern_size = pat

    if pattern_size is None:
        raise RuntimeError("No checkerboard was detected in selected views.")
    center = detected.get(center_local_idx)
    if center is None:
        raise RuntimeError("Center view checkerboard was not detected.")

    tracks = np.full((len(center), len(view_indices), 2), np.nan, dtype=np.float32)
    tracks[:, center_local_idx, :] = center
    for local_idx, corners in detected.items():
        if local_idx == center_local_idx:
            continue
        tracks[:, local_idx, :] = align_to_center(corners, center)
    return center, pattern_size, tracks


def projected_scalar_from_plane(coef: np.ndarray, uv_offsets: np.ndarray) -> tuple[float, float, float, float]:
    """Return average projected scalar disparity and slope-matrix diagnostics.

    coef maps [1, du, dv] -> [x, y].
    For each angular offset, normalized disparity is the displacement projected
    onto that angular direction, divided by angular radius.
    """
    vals: list[float] = []
    for uv in uv_offsets.astype(np.float64):
        uv_norm = float(np.linalg.norm(uv))
        if uv_norm <= 0:
            continue
        du = float(uv[1])
        dv = float(uv[0])
        disp_x = coef[1, 0] * du + coef[2, 0] * dv
        disp_y = coef[1, 1] * du + coef[2, 1] * dv
        vals.append(float((disp_x * du + disp_y * dv) / (uv_norm * uv_norm)))
    scalar = float(np.mean(vals)) if vals else float("nan")
    x_du = float(coef[1, 0])
    x_dv = float(coef[2, 0])
    y_du = float(coef[1, 1])
    y_dv = float(coef[2, 1])
    return scalar, x_du - y_dv, x_dv, y_du


def polynomial_design(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    xn = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
    yn = (y - np.mean(y)) / max(float(np.std(y)), 1e-6)
    cols = [np.ones_like(xn)]
    for total_degree in range(1, degree + 1):
        for x_power in range(total_degree + 1):
            y_power = total_degree - x_power
            cols.append((xn ** x_power) * (yn ** y_power))
    return np.column_stack(cols)


def fit_poly_surface(x: np.ndarray, y: np.ndarray, z: np.ndarray, degree: int) -> tuple[np.ndarray, float, float]:
    design = polynomial_design(x, y, degree)
    coef, *_ = np.linalg.lstsq(design.astype(np.float64), z.astype(np.float64), rcond=None)
    pred = design @ coef
    resid = z - pred
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((z - float(np.mean(z))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rms = float(np.sqrt(np.mean(resid * resid)))
    return pred, rms, r2


def neighbor_stats(values: np.ndarray, pattern_size: tuple[int, int]) -> tuple[float, float, float, float]:
    cols, rows = pattern_size
    grid = values.reshape(rows, cols)
    hdiff = np.diff(grid, axis=1).ravel()
    vdiff = np.diff(grid, axis=0).ravel()
    diffs = np.concatenate([hdiff, vdiff])
    return (
        float(np.median(np.abs(diffs))),
        float(np.percentile(np.abs(diffs), 95)),
        float(np.std(hdiff)),
        float(np.std(vdiff)),
    )


def save_plot(
    output_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    disparity: np.ndarray,
    pred: np.ndarray,
    pattern_size: tuple[int, int],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residual = disparity - pred

    fig = plt.figure(figsize=(15, 10), dpi=140)
    ax1 = fig.add_subplot(2, 2, 1)
    sc = ax1.scatter(x, y, c=disparity, s=70, cmap="viridis")
    ax1.set_title("EPI-combined scalar disparity on center view")
    ax1.set_xlabel("x / px")
    ax1.set_ylabel("y / px")
    ax1.invert_yaxis()
    fig.colorbar(sc, ax=ax1, label="normalized disparity / px")

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    ax2.plot_trisurf(x, y, disparity, cmap="viridis", linewidth=0.2, antialiased=True, alpha=0.92)
    ax2.set_title("Triangulated disparity surface")
    ax2.set_xlabel("x / px")
    ax2.set_ylabel("y / px")
    ax2.set_zlabel("disp")

    ax3 = fig.add_subplot(2, 2, 3)
    sc = ax3.scatter(x, y, c=residual, s=70, cmap="coolwarm")
    ax3.set_title("Residual after degree-2 spatial surface")
    ax3.set_xlabel("x / px")
    ax3.set_ylabel("y / px")
    ax3.invert_yaxis()
    fig.colorbar(sc, ax=ax3, label="residual / px")

    ax4 = fig.add_subplot(2, 2, 4)
    cols, rows = pattern_size
    im = ax4.imshow(disparity.reshape(rows, cols), cmap="viridis", aspect="auto")
    ax4.set_title("Checkerboard-order disparity grid")
    ax4.set_xlabel("checkerboard col")
    ax4.set_ylabel("checkerboard row")
    fig.colorbar(im, ax=ax4, label="normalized disparity / px")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    stack = tif.imread(args.stack)
    if stack.ndim != 3 or stack.shape[0] != args.nnum * args.nnum:
        raise RuntimeError(f"Expected ({args.nnum * args.nnum}, H, W) stack, got {stack.shape}")

    view_indices = selected_view_indices(args.nnum, args.view_scope)
    uv_offsets, center_local_idx = compute_uv_offsets(view_indices, args.nnum)
    center, pattern_size, tracks = fit_tracks(stack, view_indices, center_local_idx)

    disparity = np.full((len(center),), np.nan, dtype=np.float64)
    plane_rms = np.full((len(center),), np.nan, dtype=np.float64)
    inliers = np.zeros((len(center),), dtype=np.int32)
    diag_delta = np.full((len(center),), np.nan, dtype=np.float64)
    xdv = np.full((len(center),), np.nan, dtype=np.float64)
    ydu = np.full((len(center),), np.nan, dtype=np.float64)

    for idx in range(len(center)):
        coef, keep, rms = fit_track_plane_robust(
            uv_offsets,
            tracks[idx],
            min_points=args.min_plane_points,
            sigma_clip=args.sigma_clip,
            min_clip_px=args.min_clip_px,
        )
        if coef is None:
            continue
        disparity[idx], diag_delta[idx], xdv[idx], ydu[idx] = projected_scalar_from_plane(coef, uv_offsets)
        plane_rms[idx] = rms
        inliers[idx] = int(np.sum(keep))

    valid = np.isfinite(disparity)
    if not np.all(valid):
        print(f"Warning: valid EPI disparity corners {int(np.sum(valid))}/{len(valid)}")
    x = center[valid, 0].astype(np.float64)
    y = center[valid, 1].astype(np.float64)
    d = disparity[valid]

    print(f"Stack: {args.stack}")
    print(f"Pattern size: {pattern_size}, valid corners: {len(d)}/{len(center)}")
    print(
        f"EPI plane residual per corner: median={float(np.nanmedian(plane_rms)):.4f}px, "
        f"p95={float(np.nanpercentile(plane_rms, 95)):.4f}px"
    )
    print(
        f"Inlier views: mean={float(np.mean(inliers[inliers > 0])):.2f}, "
        f"min={int(np.min(inliers[inliers > 0]))}, p50={float(np.percentile(inliers[inliers > 0], 50)):.1f}"
    )
    print(
        f"Scalar disparity: mean={float(np.mean(d)):.6f}, std={float(np.std(d)):.6f}, "
        f"range={float(np.min(d)):.6f}..{float(np.max(d)):.6f}"
    )
    print(
        "Slope matrix diagnostics: "
        f"std(x_du-y_dv)={float(np.nanstd(diag_delta)):.6f}, "
        f"std(x_dv)={float(np.nanstd(xdv)):.6f}, std(y_du)={float(np.nanstd(ydu)):.6f}"
    )

    for degree in [1, 2, 3]:
        pred, rms, r2 = fit_poly_surface(x, y, d, degree)
        print(f"Spatial surface degree {degree}: residual RMS={rms:.6f}px, R2={r2:.4f}")

    pred2, _rms2, _r22 = fit_poly_surface(x, y, d, 2)
    if np.all(valid):
        med_abs, p95_abs, hstd, vstd = neighbor_stats(d, pattern_size)
        r_med_abs, r_p95_abs, r_hstd, r_vstd = neighbor_stats(d - pred2, pattern_size)
        print(
            "Neighbor smoothness raw: "
            f"median_abs={med_abs:.6f}px, p95_abs={p95_abs:.6f}px, "
            f"h_std={hstd:.6f}px, v_std={vstd:.6f}px"
        )
        print(
            "Neighbor smoothness after degree-2 surface: "
            f"median_abs={r_med_abs:.6f}px, p95_abs={r_p95_abs:.6f}px, "
            f"h_std={r_hstd:.6f}px, v_std={r_vstd:.6f}px"
        )

    output_path = args.output_dir / f"{args.stack.stem}_epi_disparity_surface.png"
    save_plot(output_path, x, y, d, pred2, pattern_size)
    print(f"Saved plot: {output_path}")


if __name__ == "__main__":
    main()
