from __future__ import annotations

import numpy as np
import torch

from algorithms.preprocess.no_scan_preprocess import _format_output
from pipelines.run_apply_fieldoffset import apply_field_offsets
from configs.contracts import normalize_config, resolve_viewidxs


def test_resolve_viewidxs_supports_all_center_and_explicit_specs() -> None:
    assert resolve_viewidxs("all", 9) == list(range(81))
    center5x5 = [
        20, 21, 22, 23, 24,
        29, 30, 31, 32, 33,
        38, 39, 40, 41, 42,
        47, 48, 49, 50, 51,
        56, 57, 58, 59, 60,
    ]
    assert resolve_viewidxs("center5x5", 9) == center5x5
    assert resolve_viewidxs([40, 0, 80], 9) == [40, 0, 80]

    circle35 = resolve_viewidxs("circle3.5", 9)
    assert len(circle35) == len(center5x5) + 12
    assert set(center5x5).issubset(circle35)
    assert circle35 == [
        12, 13, 14,
        20, 21, 22, 23, 24,
        28, 29, 30, 31, 32, 33, 34,
        37, 38, 39, 40, 41, 42, 43,
        46, 47, 48, 49, 50, 51, 52,
        56, 57, 58, 59, 60,
        66, 67, 68,
    ]


def test_default_view_specs_split_output_white_and_field_ranges(tmp_path) -> None:
    config = normalize_config({
        "dataset_name": "unit",
        "paths": {
            "output_root": tmp_path,
            "raw_calib": {},
            "checkerboard_sets": [{"name": "checkerboard", "input_root": tmp_path}],
            "real_sets": [{"name": "real", "input_root": tmp_path}],
        },
    })

    assert resolve_viewidxs(config["preprocess"]["view_spec"], 9) == list(range(81))
    assert resolve_viewidxs(config["checkerboard"]["view_spec"], 9) == list(range(81))
    assert resolve_viewidxs(config["preprocess"]["white_view_spec"], 9) == resolve_viewidxs("circle3.5", 9)
    assert resolve_viewidxs(config["checkerboard"]["field_view_spec"], 9) == resolve_viewidxs("circle3.5", 9)
    assert config["preprocess"]["enable_highlight_processing"] is True


def test_highlight_processing_can_be_disabled(tmp_path) -> None:
    config = normalize_config({
        "dataset_name": "unit",
        "paths": {
            "output_root": tmp_path,
            "raw_calib": {},
        },
        "preprocess": {
            "enable_highlight_processing": False,
        },
    })

    assert config["preprocess"]["enable_highlight_processing"] is False


def test_format_output_supports_float32_and_uint8() -> None:
    values = np.array([-1.0, 0.0, 175.0, 350.0, 700.0], dtype=np.float32)

    out_float = _format_output(values, output_scale=350.0, output_dtype="float32")
    np.testing.assert_allclose(out_float, np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float32))
    assert out_float.dtype == np.float32

    out_u8 = _format_output(values, output_scale=350.0, output_dtype="uint8")
    np.testing.assert_array_equal(out_u8, np.array([0, 0, 128, 255, 255], dtype=np.uint8))
    assert out_u8.dtype == np.uint8


def test_apply_field_offsets_keeps_uncalibrated_views_unchanged() -> None:
    viewimg = np.zeros((81, 4, 4), dtype=np.float32)
    viewimg[40] = 0.25
    viewimg[41] = 0.75
    field_data = {
        "uv_order": "vu",
        "offset_component_order": "xy",
        "block_axis_order": "xy",
        "fieldoffset": np.zeros((1, 1, 1, 2), dtype=np.float32),
        "viewidxs": np.array([40], dtype=np.int64),
    }

    out = apply_field_offsets(viewimg, field_data, stack_viewidxs=list(range(81)), device=torch.device("cpu"))

    np.testing.assert_allclose(out[40], viewimg[40])
    np.testing.assert_allclose(out[41], viewimg[41])
