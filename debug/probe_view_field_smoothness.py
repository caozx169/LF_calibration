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
        description=(
            "Probe whether disparity/residual is smooth across field for each view "
            "and smooth across views for each field point."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\BBNC\Dataset\20251222\checkboard_remap"),
    )
    parser.add_argument("--num-stacks", type=int, default=8)
    parser.add_argument("--stack", default="00002")
    parser.add_argument("--pattern-cols", type=int, default=11)
    parser.add_argument("--pattern-rows", type=int, default=8)
    parser.add_argument("--value", choices=["disp", "residual"], default="residual")
    parser.add_argument("--output-dir", type=Path, default=Path(r"debug\view_field_smoothness"))
    return parser


def polynomial_design(a: np.ndarray, b: np.ndarray, degree: int) -> np.ndarray:
    an = (a - np.mean(a)) / max(float(np.std(a)), 1e-6)
    bn = (b - np.mean(b)) / max(float(np.std(b)), 1e-6)
    cols = [np.ones_like(an)]
    for total_degree in range(1, degree + 1):
        for a_power in range(total_degree + 1):
            b_power = total_degree - a_power
            cols.append((an ** a_power) * (bn ** b_power))
    return np.column_stack(cols)


def fit_surface(a: np.ndarray, b: np.ndarray, value: np.ndarray, degree: int) -> tuple[np.ndarray, float, float]:
    design = polynomial_design(a.astype(np.float64), b.astype(np.float64), degree)
    coef, *_ = np.linalg.lstsq(design, value.astype(np.float64), rcond=None)
    pred = design @ coef
    residual = value - pred
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((value - float(np.mean(value))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return pred, rms(residual), r2


def neighbor_abs_diffs_grid(grid: np.ndarray) -> np.ndarray:
    diffs: list[np.ndarray] = []
    h_valid = np.isfinite(grid[:, 1:]) & np.isfinite(grid[:, :-1])
    if np.any(h_valid):
        diffs.append((grid[:, 1:] - grid[:, :-1])[h_valid])
    v_valid = np.isfinite(grid[1:, :]) & np.isfinite(grid[:-1, :])
    if np.any(v_valid):
        diffs.append((grid[1:, :] - grid[:-1, :])[v_valid])
    if not diffs:
        return np.zeros((0,), dtype=np.float64)
    return np.abs(np.concatenate(diffs).astype(np.float64))


def summarize(values: np.ndarray) -> str:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "n=0"
    return (
        f"n={finite.size}, median={float(np.median(finite)):.6f}, "
        f"p95={float(np.percentile(finite, 95)):.6f}, "
        f"min={float(np.min(finite)):.6f}, max={float(np.max(finite)):.6f}"
    )


def save_summary_plot(
    output_path: Path,
    view_grid_shape: tuple[int, int],
    view_local: np.ndarray,
    field_r2: np.ndarray,
    field_rms: np.ndarray,
    field_neighbor_p95: np.ndarray,
    corner_x: np.ndarray,
    corner_y: np.ndarray,
    angular_r2: np.ndarray,
    angular_rms: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = view_grid_shape
    r2_grid = np.full((rows, cols), np.nan, dtype=np.float64)
    rms_grid = np.full((rows, cols), np.nan, dtype=np.float64)
    neigh_grid = np.full((rows, cols), np.nan, dtype=np.float64)
    for local, r2, rr, nn in zip(view_local, field_r2, field_rms, field_neighbor_p95):
        r = int(local) // cols
        c = int(local) % cols
        r2_grid[r, c] = r2
        rms_grid[r, c] = rr
        neigh_grid[r, c] = nn

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=140)
    im = axes[0, 0].imshow(r2_grid, vmin=0, vmax=1, cmap="viridis")
    axes[0, 0].set_title("Field smoothness per view: degree-2 R2")
    fig.colorbar(im, ax=axes[0, 0])

    im = axes[0, 1].imshow(rms_grid, cmap="magma")
    axes[0, 1].set_title("Field surface residual RMS / px")
    fig.colorbar(im, ax=axes[0, 1])

    im = axes[0, 2].imshow(neigh_grid, cmap="magma")
    axes[0, 2].set_title("Field neighbor abs diff p95 / px")
    fig.colorbar(im, ax=axes[0, 2])

    sc = axes[1, 0].scatter(corner_x, corner_y, c=angular_r2, s=60, vmin=0, vmax=1, cmap="viridis")
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Angular smoothness per field: degree-2 R2")
    axes[1, 0].set_xlabel("field x / px")
    axes[1, 0].set_ylabel("field y / px")
    fig.colorbar(sc, ax=axes[1, 0])

    sc = axes[1, 1].scatter(corner_x, corner_y, c=angular_rms, s=60, cmap="magma")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Angular surface residual RMS / px")
    axes[1, 1].set_xlabel("field x / px")
    axes[1, 1].set_ylabel("field y / px")
    fig.colorbar(sc, ax=axes[1, 1])

    axes[1, 2].hist(angular_rms[np.isfinite(angular_rms)], bins=30, color="slateblue", alpha=0.8)
    axes[1, 2].set_title("Angular RMS distribution")
    axes[1, 2].set_xlabel("RMS / px")
    axes[1, 2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    view_indices, uv_offsets, records = collect_records(args.dataset_dir, num_stacks=args.num_stacks)
    if not records:
        raise RuntimeError("No records collected.")

    all_depth = np.concatenate([r.depth for r in records])
    all_disp = np.concatenate([r.disp for r in records])
    a, c, rmse, _zs, _pred = fit_and_evaluate(all_depth, all_disp)
    print(f"Global fit: a={a:.6f}, c={c:.6f}, RMSE={rmse:.6f}px")

    matches = [r for r in records if r.stack == args.stack]
    if not matches:
        raise RuntimeError(f"Stack {args.stack!r} not found.")
    rec = matches[0]
    value = rec.disp.astype(np.float64)
    if args.value == "residual":
        value = value - reciprocal_model(rec.depth.astype(np.float64), a, c)

    n_corners = args.pattern_cols * args.pattern_rows
    if np.max(rec.point_id) >= n_corners:
        raise RuntimeError(
            f"Pattern size {args.pattern_cols}x{args.pattern_rows} is too small for point id {np.max(rec.point_id)}"
        )

    print(f"\nStack {rec.stack}, value={args.value}, rows={len(value)}")
    print(f"Value mean={float(np.mean(value)):+.6f}, std={float(np.std(value)):.6f}, range={float(np.min(value)):+.6f}..{float(np.max(value)):+.6f}")

    # 1. Fixed view, surface over field.
    field_rows: list[tuple[int, float, float, float, float]] = []
    for local_idx in np.unique(rec.view_local):
        mask = rec.view_local == local_idx
        if int(np.sum(mask)) < 10:
            continue
        _pred1, rms1, r21 = fit_surface(rec.center_x[mask], rec.center_y[mask], value[mask], 1)
        _pred2, rms2, r22 = fit_surface(rec.center_x[mask], rec.center_y[mask], value[mask], 2)
        grid = np.full((args.pattern_rows, args.pattern_cols), np.nan, dtype=np.float64)
        for pid, val in zip(rec.point_id[mask].astype(np.int32), value[mask]):
            grid[int(pid) // args.pattern_cols, int(pid) % args.pattern_cols] = val
        diffs = neighbor_abs_diffs_grid(grid)
        field_rows.append(
            (
                int(local_idx),
                rms1,
                r21,
                rms2,
                r22,
                float(np.percentile(diffs, 95)) if diffs.size else float("nan"),
            )
        )

    field_arr = np.asarray(field_rows, dtype=np.float64)
    print("\nFixed view -> field surface smoothness")
    print(f"  degree-1 RMS: {summarize(field_arr[:, 1])}")
    print(f"  degree-1 R2:  {summarize(field_arr[:, 2])}")
    print(f"  degree-2 RMS: {summarize(field_arr[:, 3])}")
    print(f"  degree-2 R2:  {summarize(field_arr[:, 4])}")
    print(f"  field neighbor p95 abs diff: {summarize(field_arr[:, 5])}")
    print("  worst degree-2 field views:")
    worst = np.argsort(field_arr[:, 3])[-5:][::-1]
    for idx in worst:
        local = int(field_arr[idx, 0])
        uv = uv_offsets[local]
        print(
            f"    local={local:02d}, raw={int(view_indices[local])}, uv=({uv[0]:+.0f},{uv[1]:+.0f}), "
            f"deg2_rms={field_arr[idx, 3]:.6f}, R2={field_arr[idx, 4]:.4f}, neigh_p95={field_arr[idx, 5]:.6f}"
        )

    # 2. Fixed field/corner, surface over views.
    angular_rows: list[tuple[int, float, float, float, float, float]] = []
    corner_x = np.full((n_corners,), np.nan, dtype=np.float64)
    corner_y = np.full((n_corners,), np.nan, dtype=np.float64)
    for point_id in np.unique(rec.point_id.astype(np.int32)):
        mask = rec.point_id == point_id
        if int(np.sum(mask)) < 8:
            continue
        local = rec.view_local[mask].astype(np.int32)
        du = uv_offsets[local, 1].astype(np.float64)
        dv = uv_offsets[local, 0].astype(np.float64)
        vals = value[mask]
        _pred0, rms0, r20 = fit_surface(np.zeros_like(du), np.zeros_like(dv), vals, 0)
        _pred1, rms1, r21 = fit_surface(du, dv, vals, 1)
        _pred2, rms2, r22 = fit_surface(du, dv, vals, 2)
        grid = np.full((5, 5), np.nan, dtype=np.float64)
        for loc, val in zip(local, vals):
            grid[int(loc) // 5, int(loc) % 5] = val
        diffs = neighbor_abs_diffs_grid(grid)
        angular_rows.append(
            (
                int(point_id),
                rms0,
                rms1,
                r21,
                rms2,
                r22,
                float(np.percentile(diffs, 95)) if diffs.size else float("nan"),
            )
        )
        corner_x[int(point_id)] = float(np.mean(rec.center_x[mask]))
        corner_y[int(point_id)] = float(np.mean(rec.center_y[mask]))

    angular_arr = np.asarray(angular_rows, dtype=np.float64)
    print("\nFixed field/corner -> angular view surface smoothness")
    print(f"  degree-0 RMS: {summarize(angular_arr[:, 1])}")
    print(f"  degree-1 RMS: {summarize(angular_arr[:, 2])}")
    print(f"  degree-1 R2:  {summarize(angular_arr[:, 3])}")
    print(f"  degree-2 RMS: {summarize(angular_arr[:, 4])}")
    print(f"  degree-2 R2:  {summarize(angular_arr[:, 5])}")
    print(f"  angular neighbor p95 abs diff: {summarize(angular_arr[:, 6])}")
    print("  worst degree-2 angular corners:")
    worst = np.argsort(angular_arr[:, 4])[-8:][::-1]
    for idx in worst:
        pid = int(angular_arr[idx, 0])
        print(
            f"    point={pid:02d}, x={corner_x[pid]:.1f}, y={corner_y[pid]:.1f}, "
            f"deg2_rms={angular_arr[idx, 4]:.6f}, R2={angular_arr[idx, 5]:.4f}, neigh_p95={angular_arr[idx, 6]:.6f}"
        )

    output_path = args.output_dir / f"{rec.stack}_{args.value}_view_field_smoothness.png"
    save_summary_plot(
        output_path,
        (5, 5),
        field_arr[:, 0].astype(np.int32),
        field_arr[:, 4],
        field_arr[:, 3],
        field_arr[:, 5],
        corner_x[np.isfinite(corner_x)],
        corner_y[np.isfinite(corner_y)],
        angular_arr[:, 5],
        angular_arr[:, 4],
    )
    print(f"\nSaved plot: {output_path}")


if __name__ == "__main__":
    main()
