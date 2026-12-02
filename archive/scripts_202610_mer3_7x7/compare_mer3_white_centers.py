"""Compare a fresh MER3 white RAW with the verified historical center grids.

Reuses the original Fourier and native-centroid observers. Integer cell identity
is anchored at the sensor center; absolute motion by whole lenslet periods is
unobservable from a uniform periodic white image alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from inspect_mer3_foam_groups import measure_zone
from scripts.tools.validate_mer3_centers_geometry import (
    balance_parities, centroid_control, displacement_stats, estimate_grid,
)


def read_raw(path):
    if path.suffix.lower() == ".raw":
        if path.stat().st_size != 4504 ** 2:
            raise ValueError(f"Incomplete native RAW: {path}")
        raw = np.fromfile(path, np.uint8).reshape(4504, 4504)
    else:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (4504, 4504) or raw.dtype != np.uint8:
        raise ValueError(f"Expected 4504x4504 uint8 native Bayer: {path}")
    return raw


def grid_affine(grid):
    yy, xx = np.indices(grid.shape[:2])
    sel = (slice(None, None, 16), slice(None, None, 16))
    design = np.c_[np.ones(xx[sel].size), xx[sel].ravel(), yy[sel].ravel()]
    coefficient = np.linalg.lstsq(design, grid[sel][..., ::-1].reshape(-1, 2), rcond=None)[0]
    return coefficient[1:].T


def compare_grid(current, reference):
    if reference.shape != current.shape or not np.isfinite(reference).all():
        raise ValueError("Historical grid shape/finite check failed")
    delta = (current.astype(np.float64) - reference)[..., ::-1]
    basis, ref_basis = grid_affine(current), grid_affine(reference)
    relative = basis @ np.linalg.inv(ref_basis)
    mid = tuple(np.array(current.shape[:2]) // 2)
    rows = []
    for fy in (.15, .5, .85):
        for fx in (.15, .5, .85):
            r, c = round(fy * (current.shape[0] - 1)), round(fx * (current.shape[1] - 1))
            rows.append({"field_fraction_yx": [fy, fx], "delta_xy_sensor_px": delta[r, c].tolist()})
    return {
        "difference": displacement_stats(delta),
        "center_delta_xy_sensor_px": delta[mid].tolist(),
        "nine_field_differences": rows,
        "reference_pitch_column_row_sensor_px": np.linalg.norm(ref_basis, axis=0).tolist(),
        "pitch_delta_column_row_sensor_px": (np.linalg.norm(basis, axis=0) - np.linalg.norm(ref_basis, axis=0)).tolist(),
        "relative_affine_xy": relative.tolist(),
        "relative_rotation_deg": float(np.degrees(np.arctan2(relative[1, 0] - relative[0, 1],
                                                            relative[0, 0] + relative[1, 1]))),
        "after_removing_uniform_translation": displacement_stats(delta - delta[mid]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    cv2.setNumThreads(4)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.repo
    old_dir = root / "runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis"
    baseline_paths = {
        "white_20261010": old_dir / "mla_centers_white_candidate_yx.npy",
        "slope_20261010": root / "runs/mer3_7x7_20261012_center_validation/centers_multiexposure_slope_yx.npy",
        "pupil_20261012_06": root / "runs/mer3_7x7_20261012_center_validation/centers_aperture_06_yx.npy",
        "foam_20261015_batch1": root / "runs/mer3_20261015_2/foam_analysis/centers_batch1_foam_yx.npy",
        "foam_20261015_batch2": root / "runs/mer3_20261015_2/foam_analysis/centers_batch2_foam_yx.npy",
    }
    grids = {name: np.load(path) for name, path in baseline_paths.items()}
    old = grids["white_20261010"]
    meta = json.loads((old_dir / "white_lattice_candidate.json").read_text(encoding="utf-8"))
    indices = np.rint(old[..., ::-1] @ np.array(meta["reciprocal_vectors_cycles_per_pixel_xy"]).T
                     + meta["phase_offset_cycles"])
    raw = read_raw(args.raw)
    balanced, cfa = balance_parities(raw)
    current, fit, residual, tiles = estimate_grid(balanced, old, indices)
    np.save(args.output / "centers_current_yx.npy", current)
    # The historical identity rectangle may reach the sensor border after a
    # phase shift. Keep it for comparisons; export a separate safe candidate.
    cropped = current[2:-2, 2:-2]
    nearest = np.rint(cropped).astype(int)
    if nearest.min() < 3 or nearest.max() > 4500:
        raise ValueError("Historical two-lenslet crop does not support native +/-3 samples")
    np.save(args.output / "centers_current_margin3_yx.npy", cropped)
    np.savez_compressed(args.output / "phase_tiles_current.npz", residual_xy=residual, tile_xy=tiles)
    comparisons = {name: compare_grid(current, grid) for name, grid in grids.items()}
    for name, value in comparisons.items():
        print(json.dumps({"reference": name, "center_delta_xy": value["center_delta_xy_sensor_px"],
                          "difference": value["difference"]}), flush=True)

    # Independent CFA channels retain phase/scale measurements, with failures visible.
    cfa_controls = []
    for parity in ((0, 0), (0, 1), (1, 0), (1, 1)):
        g, report, _, _ = estimate_grid(balanced, old, indices, parity)
        report.update(parity_yx=list(parity), difference_from_pooled=displacement_stats((g-current)[..., ::-1]))
        cfa_controls.append(report)
    primary_name = "foam_20261015_batch2"
    centroid = centroid_control(raw, current, grids[primary_name])

    # Reload the nearest historical foam inputs and verify that the same observer
    # reproduces their saved grid before using it as the main comparator.
    foam_files = sorted((root / "runs/mer3_20261015_2/source_raw").glob("Pic_202610152330*.raw"))
    if len(foam_files) != 6:
        raise ValueError("Expected the six historical foam frames")
    historical_mean = np.mean(np.stack([read_raw(path) for path in foam_files]), axis=0, dtype=np.float32)
    historical_balanced, _ = balance_parities(historical_mean)
    reproduced, _, _, _ = estimate_grid(historical_balanced, old, indices)
    reproduction = displacement_stats((reproduced-grids[primary_name])[..., ::-1])
    if reproduction["norm_p50_p95_p99_max_sensor_px"][3] > .02:
        raise ValueError("Historical observer does not reproduce saved baseline within 0.02 px")

    zone = measure_zone(raw, current, .5, .5)
    report = {
        "status": "WHITE_IMAGE_CENTER_COMPARISON_NOT_MECHANICAL_DISPLACEMENT_METROLOGY",
        "current_raw": str(args.raw.resolve()),
        "current_sha256": hashlib.sha256(args.raw.read_bytes()).hexdigest(),
        "coordinate_convention": "native sensor, zero based, saved grid [row,col,(y,x)]; deltas current minus reference in (x,y)",
        "current_grid": fit, "current_cfa_means": cfa.tolist(),
        "decoding_candidate": {
            "status": "UNVALIDATED_CANDIDATE_NO_CURRENT_CHESSBOARD",
            "path": str((args.output / "centers_current_margin3_yx.npy").resolve()),
            "shape_rows_cols_yx": list(cropped.shape),
            "crop_from_comparison_grid": "[2:-2,2:-2]",
            "rounded_native_sample_plus_minus_3_in_bounds": True,
            "full_comparison_grid_min_yx": current.min(axis=(0, 1)).tolist(),
            "full_comparison_grid_max_yx": current.max(axis=(0, 1)).tolist(),
        },
        "references": {name: str(path.resolve()) for name, path in baseline_paths.items()},
        "comparisons": comparisons, "separate_cfa_controls": cfa_controls,
        "native_centroid_control_against_latest_foam": centroid,
        "historical_foam_source_files": [str(path.resolve()) for path in foam_files],
        "historical_foam_grid_reproduction": reproduction,
        "current_central_response": zone,
        "limitations": [
            "Nearest integer cell identity is fixed at the sensor center. Uniform white images cannot recover whole-period physical translation; deltas are phase differences under this correspondence.",
            "412806 grid positions are affine predictions from 81 spatial Fourier windows, not 412806 independent detections. Nine regions also have 400 native bright-core centroid checks each.",
            "Current aperture/focus are not recorded; aperture response phase, pupil-image centers and mechanical lenslet centers can differ. This comparison cannot isolate mechanical motion from optical-setting changes.",
            "Current input is one saved RAW. No matched current dark, multiframe current center repeatability or new chessboard geometry validation is available.",
            "Display scaling is independent between historical and current frames; absolute DN brightness is not compared across exposure/gain states.",
        ],
    }
    (args.output / "center_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    primary = grids[primary_name]
    delta = (current-primary)[..., ::-1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    sel = (slice(8, -8, 24), slice(8, -8, 24))
    xy = primary[sel][..., ::-1]
    d = delta[sel]
    q = axes[0, 0].quiver(xy[..., 0], xy[..., 1], d[..., 0]*55, d[..., 1]*55,
                          np.linalg.norm(d, axis=-1), angles="xy", scale_units="xy", scale=1, cmap="viridis")
    axes[0, 0].set(xlim=(0, 4504), ylim=(4504, 0), aspect="equal", xlabel="sensor x", ylabel="sensor y",
                   title="新白场 − 10月15日泡沫中心\n箭头放大55倍，颜色为实际 sensor px")
    fig.colorbar(q, ax=axes[0, 0], fraction=.045)
    for k, row in enumerate(comparisons[primary_name]["nine_field_differences"]):
        dx, dy = row["delta_xy_sensor_px"]
        axes[0, 1].text(k % 3, k // 3, f"Δx {dx:+.2f}\nΔy {dy:+.2f}", ha="center", va="center", fontsize=13)
    axes[0, 1].set(xlim=(-.5, 2.5), ylim=(2.5, -.5), aspect="equal", xticks=[0, 1, 2], yticks=[0, 1, 2],
                   title="九区相位中心差 / sensor px", xlabel="左 / 中 / 右", ylabel="上 / 中 / 下")
    r, c = tuple(np.array(old.shape[:2]) // 2)
    cy, cx = np.rint(current[r, c]).astype(int)
    y0, x0 = cy-21, cx-21
    patch = raw[y0:y0+42, x0:x0+42]
    axes[1, 0].imshow(patch, cmap="gray", vmin=0, vmax=np.percentile(patch, 99.5), interpolation="nearest",
                      extent=(x0-.5, x0+41.5, y0+41.5, y0-.5))
    for grid, color, marker, label in ((primary, "#ef4444", "+", "10月15日中心"),
                                       (current, "#22d3ee", "x", "本次中心")):
        points = grid[r-3:r+4, c-3:c+4].reshape(-1, 2)
        axes[1, 0].scatter(points[:, 1], points[:, 0], color=color, marker=marker, s=35, linewidths=1, label=label)
    axes[1, 0].set(xlim=(x0-.5, x0+41.5), ylim=(y0+41.5, y0-.5), title="本次42×42原生Bayer像素与两套中心")
    axes[1, 0].legend(fontsize=8)
    for j, image in enumerate((historical_mean, raw)):
        patch = image[y0:y0+42, x0:x0+42]
        patch = np.clip(patch / np.percentile(patch, 99.5), 0, 1)
        if j == 0:
            contact = patch
        else:
            contact = np.concatenate((contact, np.zeros((42, 3)), patch), axis=1)
    axes[1, 1].imshow(contact, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 1].set(title="同一sensor区域：10月15日 / 本次\n各自显示归一化，无去马赛克、平场或锐化", xticks=[], yticks=[])
    fig.suptitle("MER3 白场中心位置对比：2026-11-10\n整数周期不可辨；本图比较图像相位中心", fontsize=15)
    fig.savefig(args.output / "center_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10, 10), constrained_layout=True)
    for ax, row in zip(axes.ravel(), centroid):
        fy, fx = row["field_fraction_yx"]
        r, c = round(fy*(old.shape[0]-1)), round(fx*(old.shape[1]-1))
        cy, cx = np.rint(current[r, c]).astype(int)
        y0, x0 = cy-14, cx-14
        patch = raw[y0:y0+28, x0:x0+28]
        ax.imshow(patch, cmap="gray", vmin=0, vmax=np.percentile(patch, 99.5), interpolation="nearest",
                  extent=(x0-.5, x0+27.5, y0+27.5, y0-.5))
        for grid, color, marker in ((primary, "#ef4444", "+"), (current, "#22d3ee", "x")):
            points = grid[r-2:r+3, c-2:c+3].reshape(-1, 2)
            ax.scatter(points[:, 1], points[:, 0], color=color, marker=marker, s=32, linewidths=1)
        ax.set(xlim=(x0-.5, x0+27.5), ylim=(y0+27.5, y0-.5), title=f"y={fy:.2f}, x={fx:.2f}")
        ax.tick_params(labelsize=7)
    fig.suptitle("原生Bayer九区核对：红+ 10月15日，青× 本次\n每区另以400颗亮核重心复核，原像素未插值", fontsize=14)
    fig.savefig(args.output / "native_nine_field_overlay.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"output": str(args.output.resolve()), "cfa_p95_vs_pooled": [
        row["difference_from_pooled"]["norm_p50_p95_p99_max_sensor_px"][1] for row in cfa_controls],
        "historical_reproduction_max_px": reproduction["norm_p50_p95_p99_max_sensor_px"][3],
        "centroid_p95_by_region": [row["centroid_minus_candidate"]["norm_p50_p95_p99_max_sensor_px"][1]
                                    for row in centroid]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
