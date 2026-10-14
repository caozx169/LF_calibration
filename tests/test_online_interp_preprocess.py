from __future__ import annotations

import numpy as np
from scipy.io import savemat
import tifffile as tiff
import torch

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from pipelines.run_apply_fieldoffset import apply_field_offsets, restore_dtype
from pipelines.run_extract_prefield import format_view_output
from scripts.tools.online_interp_preprocess import FieldOffsetState, OnlineInterpConfig, OnlineInterpPreprocessor


def make_centers(rows: int = 5, cols: int = 6) -> np.ndarray:
    centers = np.zeros((rows, cols, 2), dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            centers[row, col, 0] = 5.0 + 0.25 * col + 3.0 * row
            centers[row, col, 1] = 4.0 + 3.0 * col + 0.2 * row
    return centers


def test_field_offset_state_loads_minimal_runtime_mat(tmp_path) -> None:
    mat_path = tmp_path / "field_minimal.mat"
    savemat(
        mat_path,
        {
            "fieldoffset": np.zeros((1, 1, 1, 2), dtype=np.float32),
            "viewidxs": np.array([[5]], dtype=np.int32),
            "uv_index_base": np.array([[1]], dtype=np.int32),
            "uv_order": np.array(["vu"], dtype=object),
            "offset_component_order": np.array(["xy"], dtype=object),
            "block_axis_order": np.array(["xy"], dtype=object),
        },
    )

    state = FieldOffsetState.from_mat(mat_path, nnum=3)

    assert state.viewidxs.tolist() == [4]
    assert state.fieldoffset.shape == (1, 1, 1, 2)
    assert state.uv_order == "vu"


def test_online_preprocessor_matches_current_offline_interp_path(tmp_path) -> None:
    nnum = 3
    viewidxs = list(range(nnum * nnum))
    centers = make_centers()
    raw = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    slope_map = np.ones_like(raw, dtype=np.float32)
    full_img_mask = np.zeros((centers.shape[0] * nnum, centers.shape[1] * nnum), dtype=np.uint8)
    fieldoffset = np.zeros((1, 1, len(viewidxs), 2), dtype=np.float32)
    fieldoffset[:, :, :, 0] = 0.20
    fieldoffset[:, :, :, 1] = -0.15

    slope_path = tmp_path / "slope_map.tif"
    mask_path = tmp_path / "full_img_mask.tif"
    centers_path = tmp_path / "mla_centers_ideal.npy"
    tiff.imwrite(slope_path, slope_map)
    tiff.imwrite(mask_path, full_img_mask)
    np.save(centers_path, centers)

    existing_prefield = NoScanPreprocessorV2(
        slope_map_path=slope_path,
        error_map_path=mask_path,
        centers_npy_path=centers_path,
        Nnum=nnum,
        viewidxs=viewidxs,
        white_viewidxs=viewidxs,
        crop_h=centers.shape[0],
        crop_w=centers.shape[1],
        flip_h=True,
        flip_w=False,
        apply_white_balance=True,
        apply_bad_pixel_mask=True,
        output_scale=64.0,
        output_dtype="float32",
        enable_highlight_processing=False,
        nan_fill_iterations=3,
    ).process(raw)
    prefield_disk = format_view_output(existing_prefield, "uint8")
    field_data = {
        "uv_order": "vu",
        "offset_component_order": "xy",
        "block_axis_order": "xy",
        "fieldoffset": fieldoffset,
        "viewidxs": np.asarray(viewidxs, dtype=np.int64),
    }
    expected = restore_dtype(
        apply_field_offsets(prefield_disk, field_data, viewidxs, torch.device("cpu")),
        prefield_disk.dtype,
    )

    online = OnlineInterpPreprocessor(
        slope_map=slope_map,
        full_img_mask=full_img_mask,
        centers=centers,
        field=FieldOffsetState(fieldoffset=fieldoffset, viewidxs=np.asarray(viewidxs, dtype=np.int64)),
        config=OnlineInterpConfig(
            nnum=nnum,
            view_spec=viewidxs,
            white_view_spec=viewidxs,
            crop_h=centers.shape[0],
            crop_w=centers.shape[1],
            flip_h=True,
            flip_w=False,
            output_scale=64.0,
            output_dtype="uint8",
            apply_white_balance=True,
            apply_bad_pixel_mask=True,
            nan_fill_iterations=3,
        ),
    )

    actual = online.process_raw(raw)

    np.testing.assert_array_equal(actual, expected)
