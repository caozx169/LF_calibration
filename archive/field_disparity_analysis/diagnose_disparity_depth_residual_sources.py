from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEBUG_DIR = Path(__file__).resolve().parent
if str(DEBUG_DIR) not in sys.path:
    sys.path.insert(0, str(DEBUG_DIR))

from disparity_depth_sampling_comparison import (  # noqa: E402
    compute_norm_disparity,
    compute_uv_offsets,
    detect_corners,
    fit_and_evaluate,
    sample_depth_bilinear,
    selected_view_indices,
    to_uint8_image,
)


@dataclass
class Record:
    stack: str
    point_id: np.ndarray
    view_local: np.ndarray
    view_radius: np.ndarray
    center_x: np.ndarray
    center_y: np.ndarray
    depth: np.ndarray
    disp: np.ndarray


def stack_paths(dataset_dir: Path, num_stacks: int) -> list[tuple[Path, Path]]:
    all_stacks = sorted(
        f for f in dataset_dir.glob("*.tif") if not any(x in f.name for x in ["_x", "_y", "_z", "_proj"])
    )
    indices = np.linspace(0, len(all_stacks) - 1, min(num_stacks, len(all_stacks)), dtype=int)
    pairs = []
    for idx in indices:
        stack = all_stacks[idx]
        depth = dataset_dir / f"{stack.stem}_z_proj.tif"
        if depth.exists():
            pairs.append((stack, depth))
    return pairs


def collect_records(dataset_dir: Path, num_stacks: int = 8, nnum: int = 9) -> tuple[np.ndarray, np.ndarray, list[Record]]:
    view_indices = selected_view_indices(nnum, "center5x5")
    uv_offsets, center_local_idx = compute_uv_offsets(view_indices, nnum)
    uv_radius = np.linalg.norm(uv_offsets, axis=1).astype(np.float32)
    pattern_size = None
    records: list[Record] = []

    for stack_path, depth_path in stack_paths(dataset_dir, num_stacks):
        stack = tif.imread(stack_path)
        depth_map = tif.imread(depth_path).astype(np.float32)
        detected: dict[int, np.ndarray] = {}
        for local_idx, view_idx in enumerate(view_indices):
            corners, pat = detect_corners(to_uint8_image(stack[int(view_idx)]), pattern_size)
            if corners is not None:
                detected[local_idx] = corners
                if pattern_size is None:
                    pattern_size = pat

        center = detected.get(center_local_idx)
        if center is None:
            continue

        tracks = np.full((len(center), len(view_indices), 2), np.nan, dtype=np.float32)
        tracks[:, center_local_idx] = center
        for local_idx, corners in detected.items():
            if local_idx == center_local_idx:
                continue
            if len(corners) != len(center):
                continue
            dist_normal = np.max(np.abs(corners - center))
            dist_flipped = np.max(np.abs(corners[::-1] - center))
            if dist_flipped < dist_normal:
                corners = corners[::-1]
            tracks[:, local_idx] = corners

        disp, point_ids, view_ids = compute_norm_disparity(tracks, center_local_idx, uv_offsets)
        depth = sample_depth_bilinear(depth_map, center)
        z = depth[point_ids]
        valid = np.isfinite(z) & np.isfinite(disp) & (z > 0)
        point_ids = point_ids[valid]
        view_ids = view_ids[valid]
        records.append(
            Record(
                stack=stack_path.stem,
                point_id=point_ids,
                view_local=view_ids,
                view_radius=uv_radius[view_ids],
                center_x=center[point_ids, 0],
                center_y=center[point_ids, 1],
                depth=z[valid],
                disp=disp[valid],
            )
        )

    return view_indices, uv_offsets, records


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values))) if values.size else float("nan")


def summarize_group(name: str, labels: np.ndarray, residuals: np.ndarray) -> None:
    print(f"\n{name}")
    for label in np.unique(labels):
        mask = labels == label
        r = residuals[mask]
        print(
            f"  {label}: n={int(mask.sum())}, rms={rms(r):.6f}, "
            f"mean={float(np.mean(r)):+.6f}, p95_abs={float(np.percentile(np.abs(r), 95)):.6f}"
        )


def main() -> None:
    dataset_dir = Path(r"D:\BBNC\Dataset\20251222\checkboard_remap")
    view_indices, uv_offsets, records = collect_records(dataset_dir)
    if not records:
        raise RuntimeError("No valid records collected.")

    depth = np.concatenate([r.depth for r in records])
    disp = np.concatenate([r.disp for r in records])
    stack = np.concatenate([np.full(len(r.disp), r.stack) for r in records])
    point_id = np.concatenate([r.point_id for r in records])
    view_local = np.concatenate([r.view_local for r in records])
    view_radius = np.concatenate([r.view_radius for r in records])
    center_x = np.concatenate([r.center_x for r in records])
    center_y = np.concatenate([r.center_y for r in records])

    a, c, rmse, _zs, _pred = fit_and_evaluate(depth, disp)
    pred = a / depth.astype(np.float64) + c
    residual = disp.astype(np.float64) - pred
    print(f"Global raw fit: n={len(residual)}, a={a:.6f}, c={c:.6f}, rms={rms(residual):.6f}")

    summarize_group("Residual by stack", stack, residual)
    summarize_group("Residual by view radius", view_radius, residual)

    # Constant per-view bias is the part production fieldoffset is designed to remove.
    view_corrected = residual.copy()
    print("\nPer-view residual bias")
    for local_idx in np.unique(view_local):
        mask = view_local == local_idx
        bias = float(np.mean(residual[mask]))
        view_corrected[mask] -= bias
        uv = uv_offsets[int(local_idx)]
        print(
            f"  local={int(local_idx):02d}, raw_view={int(view_indices[int(local_idx)])}, "
            f"uv=({uv[0]:+.0f},{uv[1]:+.0f}), n={int(mask.sum())}, "
            f"bias={bias:+.6f}, rms_before={rms(residual[mask]):.6f}, rms_after={rms(view_corrected[mask]):.6f}"
        )
    print(f"\nRMS after subtracting per-view constant bias: {rms(view_corrected):.6f}")

    # Constant per-stack bias checks whether a depth/pose-level mismatch dominates.
    stack_corrected = residual.copy()
    for label in np.unique(stack):
        mask = stack == label
        stack_corrected[mask] -= float(np.mean(residual[mask]))
    print(f"RMS after subtracting per-stack constant bias: {rms(stack_corrected):.6f}")

    # Per-corner bias checks checkerboard corner ordering/localization repeatability.
    corner_key = np.char.add(stack.astype(str), np.char.add("#", point_id.astype(str)))
    corner_corrected = residual.copy()
    for label in np.unique(corner_key):
        mask = corner_key == label
        corner_corrected[mask] -= float(np.mean(residual[mask]))
    print(f"RMS after subtracting per-stack-corner constant bias: {rms(corner_corrected):.6f}")

    # Spatial bins in center view.
    x_bins = np.digitize(center_x, np.quantile(center_x, [0.25, 0.5, 0.75]))
    y_bins = np.digitize(center_y, np.quantile(center_y, [0.25, 0.5, 0.75]))
    spatial_label = y_bins * 4 + x_bins
    summarize_group("Residual by center-view spatial quartile bin", spatial_label, residual)


if __name__ == "__main__":
    main()
