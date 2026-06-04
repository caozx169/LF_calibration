from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from pipelines.evaluate_fieldoffset_quality import build_corrected_stack, resolve_requested_sets, write_corrected_stack
from project_contracts import depth_cache_dir, depth_cache_sets, load_field_calibration, normalize_config, projection_sets, projection_source


ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path):
    return normalize_config(
        {
            "dataset_name": "unit",
            "paths": {
                "output_root": tmp_path,
                "field_calib": {"asset_dir": tmp_path},
                "raw_calib": {},
            },
        }
    )


def _field_payload() -> dict:
    return {
        "a": np.ones((1, 1), dtype=np.float32),
        "b": np.zeros((1, 1), dtype=np.float32),
        "c": np.zeros((1, 1), dtype=np.float32),
        "fieldoffset": np.zeros((1, 1, 1, 2), dtype=np.float32),
        "uvs": np.array([[5, 5]], dtype=np.int32),
        "viewidxs": np.array([[41]], dtype=np.int32),
        "uv_offsets": np.array([[0, 0]], dtype=np.int32),
        "uv_index_base": np.array([[1]], dtype=np.int32),
        "uv_order": np.array(["vu"], dtype=object),
        "offset_component_order": np.array(["xy"], dtype=object),
        "block_axis_order": np.array(["xy"], dtype=object),
        "block_size": np.array([[4, 4]], dtype=np.int32),
        "image_size": np.array([[4, 4]], dtype=np.int32),
    }


def test_load_field_calibration_requires_canonical_abc(tmp_path) -> None:
    mat_path = tmp_path / "field_calibration.mat"
    savemat(mat_path, _field_payload())

    field = load_field_calibration(_config(tmp_path), mat_path)

    assert set(["a", "b", "c", "fieldoffset"]).issubset(field)
    np.testing.assert_allclose(field["a"], np.ones((1, 1), dtype=np.float32))
    assert field["viewidxs"].tolist() == [40]


def test_load_field_calibration_rejects_legacy_fieldabc(tmp_path) -> None:
    payload = _field_payload()
    payload["fielda"] = payload.pop("a")
    payload["fieldb"] = payload.pop("b")
    payload["fieldc"] = payload.pop("c")
    mat_path = tmp_path / "field_calibration.mat"
    savemat(mat_path, payload)

    with pytest.raises(KeyError, match="missing key 'a'"):
        load_field_calibration(_config(tmp_path), mat_path)


def test_corrected_stack_generation_writes_only_requested_output(tmp_path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "quality" / "corrected_stacks"
    input_dir.mkdir()
    prefield = np.zeros((2, 4, 4), dtype=np.float32)
    prefield[1] = np.arange(16, dtype=np.float32).reshape(4, 4) / 15.0
    field = {
        "fieldoffset": np.zeros((1, 1, 1, 2), dtype=np.float32),
        "viewidxs": np.array([1], dtype=np.int64),
    }

    corrected = build_corrected_stack(prefield, field, [0, 1])
    output_path = output_dir / "00001_interp.tif"
    write_corrected_stack(output_path, corrected, prefield.dtype)

    np.testing.assert_allclose(corrected, prefield)
    assert output_path.exists()
    assert not (input_dir / "00001_interp.tif").exists()


def test_field_calib_and_photometric_do_not_consume_interp_tif() -> None:
    checked_paths = [
        ROOT / "algorithms" / "field_calib_matlab" / "run_field_calibration.m",
        ROOT / "algorithms" / "photometric_field_refine.py",
        ROOT / "pipelines" / "run_extract_prefield.py",
        ROOT / "pipelines" / "run_project_prefield_depths.py",
        ROOT / "pipelines" / "run_photometric_field_refine.py",
    ]
    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        assert 'glob("*_interp.tif")' not in text
        assert "dir(fullfile(rootpath, '*_interp.tif'))" not in text
        assert "allow_interp" not in text
        assert "stack-postfix" not in text


def test_photometric_summary_uses_full_sample_loss_terms() -> None:
    text = (ROOT / "pipelines" / "run_photometric_field_refine.py").read_text(encoding="utf-8")
    assert "initial_loss" in text
    assert "final_loss" in text
    assert "initial_held_out" not in text
    assert "final_held_out" not in text
    assert "held_out_improvement_fraction" not in text


def test_extract_prefield_does_not_project_depths() -> None:
    text = (ROOT / "pipelines" / "run_extract_prefield.py").read_text(encoding="utf-8")
    assert "project_depth_file" not in text
    assert "center_asset_paths" not in text
    assert "process_mpdat" not in text
    assert "_x.tif" not in text
    assert "_y.tif" not in text
    assert "_z.tif" not in text
    assert ".png" not in text


def test_depth_cache_sets_default_to_checkerboard_only(tmp_path) -> None:
    config = normalize_config(
        {
            "dataset_name": "unit",
            "paths": {
                "output_root": tmp_path,
                "field_calib": {"asset_dir": tmp_path},
                "raw_calib": {},
                "checkerboard_sets": [
                    {"name": "cb1", "input_root": tmp_path, "preprocess_dir": tmp_path / "cb1"},
                    {"name": "cb2", "input_root": tmp_path, "preprocess_dir": tmp_path / "cb2"},
                ],
                "real_sets": [
                    {"name": "real1", "input_root": tmp_path, "output_dir": tmp_path / "real1"},
                ],
            },
        }
    )
    assert depth_cache_sets(config) == ["cb1", "cb2"]
    assert "real1" not in depth_cache_sets(config)
    assert depth_cache_dir(config, "cb1") == tmp_path / "depth_cache" / "cb1"


def test_fieldoffset_quality_sets_are_lambertian_only(tmp_path) -> None:
    config = normalize_config(
        {
            "dataset_name": "unit",
            "paths": {
                "output_root": tmp_path,
                "field_calib": {"asset_dir": tmp_path},
                "raw_calib": {},
                "checkerboard_sets": [
                    {"name": "checkerboard", "raw_dir": tmp_path / "checker_raw", "preprocess_dir": tmp_path / "checker_remap"}
                ],
                "real_sets": [
                    {"name": "pointboard", "raw_dir": tmp_path / "point_raw", "output_dir": tmp_path / "point_remap"},
                    {"name": "real1", "raw_dir": tmp_path / "real_raw", "output_dir": tmp_path / "real_remap"},
                ],
            },
        }
    )

    assert config["apply_fieldoffset"]["sets"] == ["pointboard", "real1"]
    assert resolve_requested_sets(config, None) == ["checkerboard", "pointboard"]
    with pytest.raises(ValueError, match="fieldoffset_quality.sets"):
        resolve_requested_sets(config, ["real1"])


def test_depth_cache_script_writes_private_cache_only() -> None:
    text = (ROOT / "pipelines" / "run_extract_depth_cache.py").read_text(encoding="utf-8")
    assert "process_mpdat" in text
    assert "depth_cache_dir" in text
    assert "_x.tif" in text
    assert "_y.tif" in text
    assert "_z.tif" in text


def test_projection_supports_dual_source_and_public_enumeration() -> None:
    project_text = (ROOT / "pipelines" / "run_project_prefield_depths.py").read_text(encoding="utf-8")
    # Reads projection.sets, not depth_cache.sets
    assert "projection_sets" in project_text
    assert "projection_source" in project_text
    # Enumerates from public stacks, not from cache
    assert "list_public_stacks" in project_text
    # Supports both source paths
    assert "_try_cache_source" in project_text
    assert "_try_mpdat_source" in project_text
    # Raises on failures or stale outputs
    assert "RuntimeError" in project_text
    # Cache eligibility guard: only uses cache for sets in depth_cache.sets
    assert "cache_eligible" in project_text
    assert "depth_cache_sets" in project_text
    # Freshness: stale _z_proj is fatal, checks both stack and calib mtime
    assert "stale_existing" in project_text
    assert "freshness_floor" in project_text
    assert "calib_mtime" in project_text
    assert "all_stale" in project_text


def test_projection_config_defaults(tmp_path) -> None:
    config = normalize_config(
        {
            "dataset_name": "unit",
            "paths": {
                "output_root": tmp_path,
                "raw_calib": {},
                "checkerboard_sets": [
                    {"name": "cb1", "input_root": tmp_path, "preprocess_dir": tmp_path / "cb1"},
                ],
                "real_sets": [
                    {"name": "real1", "input_root": tmp_path, "output_dir": tmp_path / "real1"},
                ],
            },
        }
    )
    assert projection_sets(config) == ["cb1", "real1"]
    assert projection_source(config) == "auto"
