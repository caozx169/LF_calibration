from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project_contracts import load_config, raw_asset_paths


@dataclass(frozen=True)
class FitResult:
    """Affine center-grid fit with an explicit inlier mask."""

    ideal: np.ndarray
    inliers: np.ndarray
    x_beta: np.ndarray
    y_beta: np.ndarray


def fit_affine(centers: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit an affine ideal lattice to valid local centers."""
    row_idx, col_idx = np.where(valid)
    design = np.vstack([np.ones_like(row_idx), col_idx, row_idx]).T.astype(np.float64)
    y_values = centers[row_idx, col_idx, 0].astype(np.float64)
    x_values = centers[row_idx, col_idx, 1].astype(np.float64)
    y_beta = np.linalg.lstsq(design, y_values, rcond=None)[0]
    x_beta = np.linalg.lstsq(design, x_values, rcond=None)[0]

    rows = np.arange(centers.shape[0], dtype=np.float64)[:, None]
    cols = np.arange(centers.shape[1], dtype=np.float64)[None, :]
    ideal = np.empty_like(centers, dtype=np.float32)
    ideal[:, :, 0] = y_beta[0] + y_beta[1] * cols + y_beta[2] * rows
    ideal[:, :, 1] = x_beta[0] + x_beta[1] * cols + x_beta[2] * rows
    return ideal, y_beta, x_beta


def residual_distance(centers: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    """Compute Euclidean local-center residuals for finite centers."""
    residual = centers - ideal
    return np.sqrt(np.sum(residual * residual, axis=2))


def robust_affine_fit(centers: np.ndarray, sigma_clip: float, iterations: int) -> FitResult:
    """Fit an affine lattice with iterative robust residual clipping."""
    finite = np.isfinite(centers[:, :, 0]) & np.isfinite(centers[:, :, 1])
    inliers = finite.copy()
    ideal = np.zeros_like(centers, dtype=np.float32)
    y_beta = np.zeros(3, dtype=np.float64)
    x_beta = np.zeros(3, dtype=np.float64)

    for _ in range(iterations):
        ideal, y_beta, x_beta = fit_affine(centers, inliers)
        dist = residual_distance(centers, ideal)
        valid_dist = dist[inliers]
        median = float(np.median(valid_dist))
        mad = float(np.median(np.abs(valid_dist - median)))
        sigma = max(1.4826 * mad, 1e-6)
        next_inliers = finite & (dist <= median + sigma_clip * sigma)
        if np.array_equal(next_inliers, inliers):
            break
        inliers = next_inliers

    ideal, y_beta, x_beta = fit_affine(centers, inliers)
    return FitResult(ideal=ideal, inliers=inliers, x_beta=x_beta, y_beta=y_beta)


def summarize(name: str, centers: np.ndarray, ideal: np.ndarray, mask: np.ndarray) -> list[str]:
    """Return residual summary lines for one ideal lattice."""
    dist = residual_distance(centers, ideal)
    values = dist[mask]
    return [
        f"{name}_count: {int(values.size)}",
        f"{name}_p50_p95_p99_max: {np.percentile(values, [50, 95, 99, 100]).tolist()}",
        f"{name}_mean: {float(np.mean(values))}",
        f"{name}_rms: {float(np.sqrt(np.mean(values * values)))}",
        f"{name}_over_0p05: {int(np.sum(values > 0.05))}",
        f"{name}_over_0p10: {int(np.sum(values > 0.10))}",
        f"{name}_over_0p25: {int(np.sum(values > 0.25))}",
        f"{name}_over_0p50: {int(np.sum(values > 0.50))}",
    ]


def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    local = np.load(assets["asset_dir"] / "mla_centers_local.npy").astype(np.float32)
    baseline_ideal = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    finite = np.isfinite(local[:, :, 0]) & np.isfinite(local[:, :, 1])
    robust = robust_affine_fit(local, args.sigma_clip, args.iterations)
    np.save(outdir / "mla_centers_ideal_robust.npy", robust.ideal.astype(np.float32))
    np.save(outdir / "robust_inlier_mask.npy", robust.inliers.astype(bool))

    lines = [
        "# Robust center ideal check",
        "",
        f"config: {args.config}",
        f"local_centers: {assets['asset_dir'] / 'mla_centers_local.npy'}",
        f"baseline_ideal: {assets['mla_centers_ideal']}",
        f"sigma_clip: {args.sigma_clip}",
        f"iterations: {args.iterations}",
        f"finite_centers: {int(finite.sum())}",
        f"robust_inliers: {int(robust.inliers.sum())}",
        f"robust_outliers: {int(finite.sum() - robust.inliers.sum())}",
        f"robust_ideal: {outdir / 'mla_centers_ideal_robust.npy'}",
        "",
        "## Residuals on all finite local centers",
        *summarize("baseline_all", local, baseline_ideal, finite),
        *summarize("robust_all", local, robust.ideal, finite),
        "",
        "## Residuals on robust inliers only",
        *summarize("baseline_inliers", local, baseline_ideal, robust.inliers),
        *summarize("robust_inliers", local, robust.ideal, robust.inliers),
    ]
    (outdir / "center_ideal_robust_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug robust fitting for MLA ideal center grid.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_20251222.py"))
    parser.add_argument("--outdir", type=Path, default=Path("debug/center_ideal_robust_20251222"))
    parser.add_argument("--sigma-clip", type=float, default=4.0)
    parser.add_argument("--iterations", type=int, default=6)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
