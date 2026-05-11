from __future__ import annotations

import numpy as np

from algorithms.preprocess.view_sampling import build_lattice_sampling_maps


def make_tilted_centers() -> np.ndarray:
    centers = np.zeros((2, 3, 2), dtype=np.float32)
    for row in range(2):
        for col in range(3):
            centers[row, col, 1] = 10.0 + 3.0 * col + 1.0 * row
            centers[row, col, 0] = 20.0 + 0.6 * col + 4.0 * row
    return centers


def test_lattice_offsets_follow_center_grid_basis() -> None:
    centers = make_tilted_centers()

    maps_x, maps_y = build_lattice_sampling_maps(
        centers,
        dvs=np.array([0.0, 1.0], dtype=np.float32),
        dus=np.array([1.0, 0.0], dtype=np.float32),
        flip_h=False,
        flip_w=False,
    )

    col_vec = np.array([3.0, 0.6], dtype=np.float32)
    col_unit = col_vec / np.linalg.norm(col_vec)
    row_vec = np.array([1.0, 4.0], dtype=np.float32)
    row_unit = row_vec / np.linalg.norm(row_vec)

    np.testing.assert_allclose(maps_x[0], centers[:, :, 1] + col_unit[0], atol=1e-6)
    np.testing.assert_allclose(maps_y[0], centers[:, :, 0] + col_unit[1], atol=1e-6)
    np.testing.assert_allclose(maps_x[1], centers[:, :, 1] + row_unit[0], atol=1e-6)
    np.testing.assert_allclose(maps_y[1], centers[:, :, 0] + row_unit[1], atol=1e-6)


def test_flip_applies_to_both_sampling_coordinate_maps() -> None:
    centers = make_tilted_centers()

    base_x, base_y = build_lattice_sampling_maps(
        centers,
        dvs=np.array([1.0], dtype=np.float32),
        dus=np.array([1.0], dtype=np.float32),
        flip_h=False,
        flip_w=False,
    )
    flipped_x, flipped_y = build_lattice_sampling_maps(
        centers,
        dvs=np.array([1.0], dtype=np.float32),
        dus=np.array([1.0], dtype=np.float32),
        flip_h=True,
        flip_w=True,
    )

    inverse_x, inverse_y = build_lattice_sampling_maps(
        centers,
        dvs=np.array([-1.0], dtype=np.float32),
        dus=np.array([-1.0], dtype=np.float32),
        flip_h=False,
        flip_w=False,
    )

    np.testing.assert_allclose(flipped_x[0], np.flip(inverse_x[0], axis=(0, 1)), atol=1e-6)
    np.testing.assert_allclose(flipped_y[0], np.flip(inverse_y[0], axis=(0, 1)), atol=1e-6)
    assert not np.allclose(flipped_x[0], np.flip(base_x[0], axis=(0, 1)))
    assert not np.allclose(flipped_y[0], np.flip(base_y[0], axis=(0, 1)))
