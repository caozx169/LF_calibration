from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from algorithms.raw_calib import ext_bad_pixels


def test_run_promotes_invalid_slope_and_low_fit_to_full_mask(tmp_path: Path) -> None:
    """Bad-pixel extraction must write a local-domain patch-stack mask."""
    slope = np.full((80, 80), 10.0, dtype=np.float32)
    bias = np.zeros_like(slope)
    fits = np.ones_like(slope)
    error = np.zeros_like(slope)
    slope[5, 6] = 0.0
    fits[7, 8] = 0.1

    centers = np.zeros((9, 9, 2), dtype=np.float32)
    for row in range(9):
        for col in range(9):
            centers[row, col] = (4.0 + 8.0 * row, 4.0 + 8.0 * col)
    tifffile.imwrite(tmp_path / "slope_map.tif", slope)
    tifffile.imwrite(tmp_path / "bias_map.tif", bias)
    tifffile.imwrite(tmp_path / "fits_map.tif", fits)
    tifffile.imwrite(tmp_path / "error_map.tif", error)
    np.save(tmp_path / "mla_centers_ideal.npy", centers)

    outputs = ext_bad_pixels.run(
        tmp_path,
        tmp_path,
        tmp_path / "mla_centers_ideal.npy",
        unstable_fit_threshold=0.95,
        context_size=7,
        output_size=3,
        template_radius_count=3,
        template_shift_count=3,
        template_theta_count=3,
        show_progress=False,
    )

    full_mask = tifffile.imread(outputs["full_img_mask"]) > 0
    sensor_mask = tifffile.imread(outputs["sensor_bad_mask"]) > 0
    cmos_map = tifffile.imread(outputs["cmos_bad_pixel_map"])
    check_stack = tifffile.imread(outputs["patch_stack_check"])

    assert full_mask.shape == (81, 81)
    assert check_stack.shape == (2, 81, 81)
    assert sensor_mask[5, 6]
    assert sensor_mask[7, 8]
    assert cmos_map[5, 6] == 1
    assert cmos_map[7, 8] == 3
