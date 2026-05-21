from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "debug" / "mask_decomposition_experiment" / "run_mask_decomposition_debug.py"
SPEC = importlib.util.spec_from_file_location("mask_decomposition_debug", MODULE_PATH)
assert SPEC is not None
mask_debug = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = mask_debug
SPEC.loader.exec_module(mask_debug)


def test_mla_partial_and_whole_defects_both_land_on_raw_pixels() -> None:
    maps_x = np.array(
        [
            [[1.2, 5.2], [1.2, 5.2]],
            [[2.2, 6.2], [2.2, 6.2]],
        ],
        dtype=np.float32,
    )
    maps_y = np.array(
        [
            [[1.2, 1.2], [5.2, 5.2]],
            [[1.2, 1.2], [5.2, 5.2]],
        ],
        dtype=np.float32,
    )

    partial_view_bad = np.zeros_like(maps_x, dtype=bool)
    partial_view_bad[0, 1, 0] = True
    whole_mla_bad_grid = np.zeros((2, 2), dtype=bool)
    whole_mla_bad_grid[0, 1] = True

    partial_raw = mask_debug.rasterize_mla_view_mask_to_raw((8, 8), maps_x, maps_y, partial_view_bad)
    centers = np.array(
        [
            [[1.2, 1.2], [1.2, 5.2]],
            [[5.2, 1.2], [5.2, 5.2]],
        ],
        dtype=np.float32,
    )
    whole_raw = mask_debug.stamp_mla_grid_to_raw(centers, whole_mla_bad_grid, (8, 8), radius=1)

    assert partial_raw[5, 1]
    assert partial_raw[5, 2]
    assert not partial_raw[5, 6]

    assert whole_raw[1, 5]
    assert whole_raw[1, 6]
    assert whole_raw[2, 6]
    assert not whole_raw[5, 6]


def test_final_overlay_draws_sensor_above_mla() -> None:
    sensor_bad = np.zeros((3, 3), dtype=bool)
    sensor_bad[1, 1] = True
    mla_partial = np.zeros((3, 3), dtype=bool)
    mla_partial[0, 0] = True
    mla_whole = np.zeros((3, 3), dtype=bool)
    mla_whole[1, 1] = True

    masks = mask_debug.compose_final_bad_pixel_masks(sensor_bad, mla_partial, mla_whole)
    overlay = mask_debug.make_mask_overlay_rgb(np.full((3, 3), 100, dtype=np.uint8), masks)

    assert masks["mla_bad_raw"][0, 0]
    assert masks["mla_bad_raw"][1, 1]
    assert masks["final_bad_raw"][1, 1]
    assert overlay[1, 1].tolist() == [255, 0, 255]


def test_partial_mla_defect_flags_moderate_scratch_pixels() -> None:
    cfg = mask_debug.MaskDecompositionConfig()
    slope_view = np.full((9, 9), 20.0, dtype=np.float32)
    fits_view = np.ones((9, 9), dtype=np.float32)
    bias_view = np.zeros((9, 9), dtype=np.float32)
    slope_view[4, 2:7] = 15.6
    slope_view[2, 5] = 25.2

    partial = mask_debug.detect_mla_partial_bad_view(slope_view, fits_view, bias_view, cfg, angular_radius=0.0)

    assert partial[4, 2:7].all()
    assert partial[2, 5]
    assert not partial[0, 0]


def test_partial_mla_defect_is_conservative_near_aperture_edge() -> None:
    cfg = mask_debug.MaskDecompositionConfig()
    slope_view = np.full((9, 9), 20.0, dtype=np.float32)
    fits_view = np.ones((9, 9), dtype=np.float32)
    bias_view = np.zeros((9, 9), dtype=np.float32)
    slope_view[4, 4] = 16.0
    slope_view[5, 5] = 8.0

    edge_partial = mask_debug.detect_mla_partial_bad_view(slope_view, fits_view, bias_view, cfg, angular_radius=4.0)
    core_partial = mask_debug.detect_mla_partial_bad_view(slope_view, fits_view, bias_view, cfg, angular_radius=0.0)

    assert core_partial[4, 4]
    assert not edge_partial[4, 4]
    assert edge_partial[5, 5]


def test_whole_mla_rejects_bright_and_dark_outliers() -> None:
    cfg = mask_debug.MaskDecompositionConfig()
    peak = np.full((5, 5), 100.0, dtype=np.float32)
    peak_med = np.full((5, 5), 100.0, dtype=np.float32)
    center_view = np.full((5, 5), 100.0, dtype=np.float32)
    center_med = np.full((5, 5), 100.0, dtype=np.float32)
    good_count = np.full((5, 5), 81, dtype=np.uint8)
    peak[2, 1] = 70.0
    peak[2, 3] = 135.0
    center_view[1, 2] = 140.0

    whole = mask_debug.detect_mla_whole_bad_grid(peak, peak_med, center_view, center_med, good_count, cfg)

    assert whole[2, 1]
    assert whole[2, 3]
    assert whole[1, 2]
    assert not whole[0, 0]
