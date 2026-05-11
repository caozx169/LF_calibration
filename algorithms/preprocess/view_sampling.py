from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_centers(centers: str | Path | np.ndarray) -> np.ndarray:
    """Load an MLA center grid from a path or return the provided array."""
    if isinstance(centers, (str, Path)):
        return np.load(centers)
    return centers


def estimate_lattice_unit_vectors(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate unit column and row directions from an MLA center grid.

    Args:
        centers: MLA center grid with shape ``(rows, cols, 2)`` and coordinate
            order ``(y, x)``.

    Returns:
        A pair ``(col_unit, row_unit)`` in ``(x, y)`` order.
    """
    valid_mask = np.isfinite(centers[:, :, 0]) & np.isfinite(centers[:, :, 1])
    row_idx, col_idx = np.where(valid_mask)
    if len(row_idx) < 3:
        raise ValueError("At least three finite MLA centers are required.")

    design = np.column_stack(
        [
            np.ones_like(row_idx, dtype=np.float64),
            col_idx.astype(np.float64),
            row_idx.astype(np.float64),
        ]
    )
    x_values = centers[valid_mask, 1].astype(np.float64)
    y_values = centers[valid_mask, 0].astype(np.float64)
    x_beta = np.linalg.lstsq(design, x_values, rcond=None)[0]
    y_beta = np.linalg.lstsq(design, y_values, rcond=None)[0]

    col_vec = np.asarray([x_beta[1], y_beta[1]], dtype=np.float64)
    row_vec = np.asarray([x_beta[2], y_beta[2]], dtype=np.float64)
    col_norm = float(np.linalg.norm(col_vec))
    row_norm = float(np.linalg.norm(row_vec))
    if col_norm <= 0 or row_norm <= 0:
        raise ValueError("Degenerate MLA lattice basis.")
    return (col_vec / col_norm).astype(np.float32), (row_vec / row_norm).astype(np.float32)


def build_lattice_sampling_maps(
    centers: str | Path | np.ndarray,
    dvs: np.ndarray,
    dus: np.ndarray,
    flip_h: bool = False,
    flip_w: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build raw-image sampling maps for lattice-direction sub-aperture views.

    Args:
        centers: MLA center grid with shape ``(rows, cols, 2)`` in ``(y, x)`` order.
        dvs: Angular vertical offsets in MLA-pixel units.
        dus: Angular horizontal offsets in MLA-pixel units.
        flip_h: Apply the final light-field ``H`` + vertical-angular flip.
        flip_w: Apply the final light-field ``W`` + horizontal-angular flip.

    Returns:
        ``(maps_x, maps_y)`` arrays with shape ``(views, rows, cols)`` for
        ``cv2.remap`` or normalization into a GPU sampling grid.
    """
    centers_arr = load_centers(centers).astype(np.float32)
    dvs_arr = np.asarray(dvs, dtype=np.float32)
    dus_arr = np.asarray(dus, dtype=np.float32)
    if dvs_arr.shape != dus_arr.shape:
        raise ValueError(f"dvs and dus must have matching shapes, got {dvs_arr.shape} and {dus_arr.shape}")

    center_y = centers_arr[:, :, 0]
    center_x = centers_arr[:, :, 1]
    col_unit, row_unit = estimate_lattice_unit_vectors(centers_arr)

    maps_x = np.empty((len(dvs_arr), centers_arr.shape[0], centers_arr.shape[1]), dtype=np.float32)
    maps_y = np.empty_like(maps_x)
    for idx, (dv, du) in enumerate(zip(dvs_arr, dus_arr)):
        du_eff = -du if flip_w else du
        dv_eff = -dv if flip_h else dv
        sample_x = center_x + du_eff * col_unit[0] + dv_eff * row_unit[0]
        sample_y = center_y + du_eff * col_unit[1] + dv_eff * row_unit[1]
        if flip_h:
            sample_x = np.flip(sample_x, axis=0)
            sample_y = np.flip(sample_y, axis=0)
        if flip_w:
            sample_x = np.flip(sample_x, axis=1)
            sample_y = np.flip(sample_y, axis=1)
        maps_x[idx] = sample_x
        maps_y[idx] = sample_y
    return maps_x, maps_y


def extract_selected_subapertures(
    raw: np.ndarray,
    centers: str | Path | np.ndarray,
    dvs: np.ndarray,
    dus: np.ndarray,
    flip_h: bool = False,
    flip_w: bool = False,
) -> np.ndarray:
    """Extract selected sub-aperture views using lattice-direction offsets."""
    maps_x, maps_y = build_lattice_sampling_maps(centers, dvs, dus, flip_h=flip_h, flip_w=flip_w)
    raw_float = raw.astype(np.float32, copy=False)
    views = np.empty_like(maps_x, dtype=np.float32)
    for idx in range(maps_x.shape[0]):
        views[idx] = cv2.remap(
            raw_float,
            maps_x[idx],
            maps_y[idx],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return views


def build_normalized_torch_grid(
    centers: str | Path | np.ndarray,
    dvs: np.ndarray,
    dus: np.ndarray,
    raw_height: int,
    raw_width: int,
    flip_h: bool = False,
    flip_w: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CPU sampling maps and a normalized grid for ``torch.grid_sample``."""
    maps_x, maps_y = build_lattice_sampling_maps(centers, dvs, dus, flip_h=flip_h, flip_w=flip_w)
    grid_x = (2.0 * maps_x / (raw_width - 1) - 1.0).astype(np.float32)
    grid_y = (2.0 * maps_y / (raw_height - 1) - 1.0).astype(np.float32)
    grid = np.stack([grid_x, grid_y], axis=-1)
    return maps_x, maps_y, grid
