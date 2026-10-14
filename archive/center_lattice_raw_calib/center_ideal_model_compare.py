from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.contracts import load_config, raw_asset_paths


@dataclass(frozen=True)
class ModelFit:
    """One smooth center-grid model fit."""

    name: str
    ideal: np.ndarray
    y_coef: np.ndarray
    x_coef: np.ndarray


def normalized_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return row/column coordinates normalized to approximately [-1, 1]."""
    rows = np.linspace(-1.0, 1.0, shape[0], dtype=np.float64)[:, None]
    cols = np.linspace(-1.0, 1.0, shape[1], dtype=np.float64)[None, :]
    return rows, cols


def polynomial_terms(rows: np.ndarray, cols: np.ndarray, degree: int) -> tuple[np.ndarray, list[str]]:
    """Build total-degree 2D polynomial terms on a normalized row/column grid."""
    terms = []
    names = []
    for total_degree in range(degree + 1):
        for row_power in range(total_degree + 1):
            col_power = total_degree - row_power
            terms.append((rows**row_power) * (cols**col_power))
            names.append(f"r{row_power}_c{col_power}")
    return np.stack(terms, axis=-1), names


def fit_polynomial(centers: np.ndarray, degree: int, valid: np.ndarray) -> ModelFit:
    """Fit a smooth polynomial ideal grid to finite local centers."""
    rows, cols = normalized_grid(centers.shape[:2])
    terms, _names = polynomial_terms(rows, cols, degree)
    row_idx, col_idx = np.where(valid)
    design = terms[row_idx, col_idx, :].astype(np.float64)
    y_values = centers[row_idx, col_idx, 0].astype(np.float64)
    x_values = centers[row_idx, col_idx, 1].astype(np.float64)
    y_coef = np.linalg.lstsq(design, y_values, rcond=None)[0]
    x_coef = np.linalg.lstsq(design, x_values, rcond=None)[0]
    ideal = np.empty_like(centers, dtype=np.float32)
    ideal[:, :, 0] = np.tensordot(terms, y_coef, axes=([-1], [0])).astype(np.float32)
    ideal[:, :, 1] = np.tensordot(terms, x_coef, axes=([-1], [0])).astype(np.float32)
    return ModelFit(name=f"poly{degree}", ideal=ideal, y_coef=y_coef, x_coef=x_coef)


def residual_distance(centers: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    """Compute Euclidean residual distance from local centers to an ideal grid."""
    residual = centers - ideal
    return np.sqrt(np.sum(residual * residual, axis=2))


def residual_stats(values: np.ndarray) -> dict[str, float | int | list[float]]:
    """Summarize residual distances for model comparison."""
    return {
        "count": int(values.size),
        "p50_p95_p99_max": np.percentile(values, [50, 95, 99, 100]).tolist(),
        "mean": float(np.mean(values)),
        "rms": float(np.sqrt(np.mean(values * values))),
        "over_0p05": int(np.sum(values > 0.05)),
        "over_0p10": int(np.sum(values > 0.10)),
        "over_0p25": int(np.sum(values > 0.25)),
        "over_0p50": int(np.sum(values > 0.50)),
    }


def format_stats(name: str, stats: dict[str, float | int | list[float]]) -> list[str]:
    """Render residual stats as stable text lines."""
    return [f"{name}_{key}: {value}" for key, value in stats.items()]


def choose_best(fits: list[ModelFit], centers: np.ndarray, valid: np.ndarray) -> tuple[ModelFit, dict[str, dict[str, float | int | list[float]]]]:
    """Choose the lowest-RMS smooth model and return all model stats."""
    all_stats: dict[str, dict[str, float | int | list[float]]] = {}
    best = fits[0]
    best_rms = np.inf
    for fit in fits:
        values = residual_distance(centers, fit.ideal)[valid]
        stats = residual_stats(values)
        all_stats[fit.name] = stats
        rms = float(stats["rms"])
        if rms < best_rms:
            best_rms = rms
            best = fit
    return best, all_stats


def run(args: argparse.Namespace) -> None:
    config = load_config(str(args.config))
    assets = raw_asset_paths(config)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    local = np.load(assets["asset_dir"] / "mla_centers_local.npy").astype(np.float32)
    baseline = np.load(assets["mla_centers_ideal"]).astype(np.float32)
    valid = np.isfinite(local[:, :, 0]) & np.isfinite(local[:, :, 1])
    fits = [ModelFit(name="baseline_affine", ideal=baseline, y_coef=np.empty(0), x_coef=np.empty(0))]
    fits.extend(fit_polynomial(local, degree, valid) for degree in args.degrees)
    best, stats = choose_best(fits, local, valid)

    np.save(outdir / "mla_centers_ideal_best.npy", best.ideal.astype(np.float32))
    lines = [
        "# Center ideal model comparison",
        "",
        f"config: {args.config}",
        f"local_centers: {assets['asset_dir'] / 'mla_centers_local.npy'}",
        f"baseline_ideal: {assets['mla_centers_ideal']}",
        f"finite_centers: {int(valid.sum())}",
        f"degrees: {args.degrees}",
        f"best_model: {best.name}",
        f"best_ideal: {outdir / 'mla_centers_ideal_best.npy'}",
        "",
        "## Residuals to local centers",
    ]
    for name, model_stats in stats.items():
        lines.append("")
        lines.append(f"### {name}")
        lines.extend(format_stats(name, model_stats))
    baseline_rms = float(stats["baseline_affine"]["rms"])
    best_rms = float(stats[best.name]["rms"])
    lines.extend(
        [
            "",
            "## Improvement",
            f"baseline_rms: {baseline_rms}",
            f"best_rms: {best_rms}",
            f"rms_ratio_best_over_baseline: {best_rms / baseline_rms}",
        ]
    )
    (outdir / "center_ideal_model_compare_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare smooth models for MLA center ideal extraction.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_20251222.py"))
    parser.add_argument("--outdir", type=Path, default=Path("debug/center_ideal_model_compare_20251222"))
    parser.add_argument("--degrees", type=int, nargs="+", default=[2, 3, 4])
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
