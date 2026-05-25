from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEBUG_DIR = Path(__file__).resolve().parent
if str(DEBUG_DIR) not in sys.path:
    sys.path.insert(0, str(DEBUG_DIR))

from diagnose_disparity_depth_residual_sources import collect_records, rms  # noqa: E402
from disparity_depth_sampling_comparison import fit_and_evaluate, reciprocal_model  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether near-depth vertical disparity scatter is explained by field-position residuals."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap"),
    )
    parser.add_argument("--num-stacks", type=int, default=8)
    parser.add_argument("--stack", default="00002")
    parser.add_argument("--output-dir", type=Path, default=Path(r"debug\field_disparity_residual_probe"))
    return parser


def polynomial_design(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    xn = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
    yn = (y - np.mean(y)) / max(float(np.std(y)), 1e-6)
    cols = [np.ones_like(xn)]
    for total_degree in range(1, degree + 1):
        for x_power in range(total_degree + 1):
            y_power = total_degree - x_power
            cols.append((xn ** x_power) * (yn ** y_power))
    return np.column_stack(cols)


def fit_predict(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design.astype(np.float64), values.astype(np.float64), rcond=None)
    return (design.astype(np.float64) @ coef).astype(np.float64)


def corrected_rms_by_group(values: np.ndarray, labels: np.ndarray) -> float:
    corrected = values.copy().astype(np.float64)
    for label in np.unique(labels):
        mask = labels == label
        corrected[mask] -= float(np.mean(corrected[mask]))
    return rms(corrected)


def save_plots(
    output_dir: Path,
    stack_name: str,
    center_x: np.ndarray,
    center_y: np.ndarray,
    depth: np.ndarray,
    disp: np.ndarray,
    residual: np.ndarray,
    corner_mean: np.ndarray,
    corner_x: np.ndarray,
    corner_y: np.ndarray,
    spatial_pred: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10), dpi=140)
    ax = axes[0, 0]
    sc = ax.scatter(center_x, center_y, c=residual, s=10, cmap="coolwarm")
    ax.set_title(f"{stack_name}: residual per view-corner pair")
    ax.set_xlabel("center-view x / px")
    ax.set_ylabel("center-view y / px")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, label="residual / px")

    ax = axes[0, 1]
    sc = ax.scatter(corner_x, corner_y, c=corner_mean, s=45, cmap="coolwarm")
    ax.set_title("Mean residual per checkerboard corner")
    ax.set_xlabel("center-view x / px")
    ax.set_ylabel("center-view y / px")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, label="mean residual / px")

    ax = axes[1, 0]
    ax.scatter(depth, disp, s=8, alpha=0.35)
    ax.set_title("Raw vertical cluster")
    ax.set_xlabel("projected depth z / mm")
    ax.set_ylabel("normalized disparity")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    ax.scatter(spatial_pred, residual, s=8, alpha=0.35)
    lim = [
        min(float(np.min(spatial_pred)), float(np.min(residual))),
        max(float(np.max(spatial_pred)), float(np.max(residual))),
    ]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_title("Spatial polynomial prediction vs residual")
    ax.set_xlabel("predicted residual / px")
    ax.set_ylabel("measured residual / px")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    path = output_dir / f"{stack_name}_field_residual_probe.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main() -> None:
    args = build_parser().parse_args()
    view_indices, uv_offsets, records = collect_records(args.dataset_dir, num_stacks=args.num_stacks)
    if not records:
        raise RuntimeError("No records collected.")

    all_depth = np.concatenate([r.depth for r in records])
    all_disp = np.concatenate([r.disp for r in records])
    a, c, global_rmse, _zs, _pred = fit_and_evaluate(all_depth, all_disp)
    print(f"Global fit over {len(records)} stacks: a={a:.6f}, c={c:.6f}, RMSE={global_rmse:.6f}px")

    matches = [r for r in records if r.stack == args.stack]
    if not matches:
        raise RuntimeError(f"Stack {args.stack!r} not found in collected records.")
    rec = matches[0]

    pred = reciprocal_model(rec.depth.astype(np.float64), a, c)
    residual = rec.disp.astype(np.float64) - pred
    print(f"\nStack {rec.stack}:")
    print(
        f"  z range={float(np.min(rec.depth)):.3f}..{float(np.max(rec.depth)):.3f}mm, "
        f"z std={float(np.std(rec.depth)):.6f}mm"
    )
    print(
        f"  disp range={float(np.min(rec.disp)):.6f}..{float(np.max(rec.disp)):.6f}px, "
        f"disp std={float(np.std(rec.disp)):.6f}px"
    )
    print(
        f"  residual RMS={rms(residual):.6f}px, std={float(np.std(residual)):.6f}px, "
        f"p95_abs={float(np.percentile(np.abs(residual), 95)):.6f}px"
    )

    point_ids = rec.point_id.astype(np.int32)
    unique_points = np.unique(point_ids)
    corner_mean = np.zeros((len(unique_points),), dtype=np.float64)
    corner_x = np.zeros_like(corner_mean)
    corner_y = np.zeros_like(corner_mean)
    corner_label = np.empty((len(point_ids),), dtype=np.int32)
    for out_idx, point_id in enumerate(unique_points):
        mask = point_ids == point_id
        corner_mean[out_idx] = float(np.mean(residual[mask]))
        corner_x[out_idx] = float(np.mean(rec.center_x[mask]))
        corner_y[out_idx] = float(np.mean(rec.center_y[mask]))
        corner_label[mask] = out_idx

    print("\nGroup correction test:")
    print(f"  subtract per-view constant RMS:   {corrected_rms_by_group(residual, rec.view_local):.6f}px")
    print(f"  subtract per-corner mean RMS:     {corrected_rms_by_group(residual, corner_label):.6f}px")

    for degree in [1, 2, 3]:
        design = polynomial_design(rec.center_x.astype(np.float64), rec.center_y.astype(np.float64), degree)
        spatial_pred = fit_predict(design, residual)
        corrected = residual - spatial_pred
        ss_res = float(np.sum(corrected * corrected))
        ss_tot = float(np.sum((residual - float(np.mean(residual))) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(f"  spatial poly degree {degree}: RMS={rms(corrected):.6f}px, R2={r2:.4f}")

    design = polynomial_design(rec.center_x.astype(np.float64), rec.center_y.astype(np.float64), 3)
    spatial_pred = fit_predict(design, residual)
    save_plots(
        args.output_dir,
        rec.stack,
        rec.center_x.astype(np.float64),
        rec.center_y.astype(np.float64),
        rec.depth.astype(np.float64),
        rec.disp.astype(np.float64),
        residual,
        corner_mean,
        corner_x,
        corner_y,
        spatial_pred,
    )

    print("\nPer-view residual means:")
    for local_idx in np.unique(rec.view_local):
        mask = rec.view_local == local_idx
        uv = uv_offsets[int(local_idx)]
        print(
            f"  local={int(local_idx):02d}, raw={int(view_indices[int(local_idx)])}, "
            f"uv=({uv[0]:+.0f},{uv[1]:+.0f}), mean={float(np.mean(residual[mask])):+.6f}, "
            f"std={float(np.std(residual[mask])):.6f}"
        )


if __name__ == "__main__":
    main()
