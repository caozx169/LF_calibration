from __future__ import annotations

import copy
import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parent

RAW_ASSET_NAMES = {
    "slope_map": "slope_map.tif",
    "bias_map": "bias_map.tif",
    "fits_map": "fits_map.tif",
    "full_img_mask": "full_img_mask.tif",
    "mla_centers_ideal": "mla_centers_ideal.npy",
}

CENTER_ASSET_NAMES = {
    "calibration_mat": "iniCamPose.mat",
    "stage_config_mat": "center_stage_config.mat",
}

FIELD_ASSET_NAMES = {
    "calibration_mat": "field_calibration.mat",
    "stage_config_mat": "field_stage_config.mat",
}

FIELD_REQUIRED_KEYS = (
    "fielda",
    "fieldb",
    "fieldc",
    "fieldoffset",
    "uvs",
    "uv_offsets",
    "uv_index_base",
    "uv_order",
    "offset_component_order",
    "block_axis_order",
    "block_size",
    "image_size",
)


def _to_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    return Path(value)


def _scalar_from_mat(value: Any) -> int:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            raise ValueError("MAT value is empty.")
        return int(np.asarray(value).reshape(-1)[0])
    return int(value)


def _string_from_mat(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"U", "S"}:
            return "".join(np.asarray(value).reshape(-1).tolist()).strip()
        flattened = np.asarray(value).reshape(-1)
        return "".join(str(item) for item in flattened).strip()
    return str(value).strip()


def load_config(config_spec: str) -> dict[str, Any]:
    spec_path = Path(config_spec)
    if spec_path.exists():
        module_path = spec_path.resolve()
        module_name = f"codex_config_{module_path.stem}"
        module_spec = importlib.util.spec_from_file_location(module_name, module_path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"Unable to load config module from {module_path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module_name = config_spec if config_spec.startswith("configs.") else f"configs.{config_spec}"
        module = importlib.import_module(module_name)

    config = getattr(module, "CONFIG", None)
    if not isinstance(config, dict):
        raise ValueError(f"{config_spec} must export a dict named CONFIG")
    return normalize_config(copy.deepcopy(config))


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    dataset_name = config.get("dataset_name")
    if not dataset_name:
        raise ValueError("CONFIG must define dataset_name")

    paths = config.setdefault("paths", {})
    output_root = _to_path(paths.get("output_root") or config.get("output_root"))
    if output_root is None:
        raise ValueError("CONFIG must define paths.output_root")
    paths["output_root"] = output_root

    raw_cfg = paths.setdefault("raw_calib", {})
    raw_cfg["data_dir"] = _to_path(raw_cfg.get("data_dir"))
    raw_cfg["sum_dir"] = _to_path(raw_cfg.get("sum_dir"))
    raw_cfg["asset_dir"] = _to_path(raw_cfg.get("asset_dir")) or output_root / "raw_calib_assets"

    raw_calib_options = config.setdefault("raw_calib_options", {})
    ext_slope = raw_calib_options.setdefault("ext_slope", {})
    ext_slope.setdefault("exposure_time", None)
    ext_slope.setdefault("sat_threshold", 250.0)
    ext_slope.setdefault("low_threshold", 10.0)

    mla_calibration = raw_calib_options.setdefault("mla_calibration", {})
    mla_calibration.setdefault("template_size", 9)
    mla_calibration.setdefault("radius", None)
    mla_calibration.setdefault("refine_size", 11)
    mla_calibration.setdefault("corr_threshold", 0.5)
    mla_calibration.setdefault("nms_size", None)
    mla_calibration.setdefault("row_col_gap_min", 5.0)
    mla_calibration.setdefault("lattice_tol_ratio", 0.4)
    mla_calibration.setdefault("lattice_model", "affine")

    ext_bad_pixels = raw_calib_options.setdefault("ext_bad_pixels", {})
    ext_bad_pixels.setdefault("pitch", 9.0)
    ext_bad_pixels.setdefault("circ_radius", 3.5)
    ext_bad_pixels.setdefault("core_hole_radius", 2.0)
    ext_bad_pixels.setdefault("peak_median_filter_size", 15)
    ext_bad_pixels.setdefault("area_median_filter_size", 15)
    ext_bad_pixels.setdefault("peak_ratio_threshold", 0.65)
    ext_bad_pixels.setdefault("area_deviation_threshold", 8.0)
    ext_bad_pixels.setdefault("area_min", 15.0)
    ext_bad_pixels.setdefault("area_max", 65.0)
    ext_bad_pixels.setdefault("core_min_ratio", 0.75)
    ext_bad_pixels.setdefault("dead_slope_min", 0.0)
    ext_bad_pixels.setdefault("dead_slope_max", 2.0)
    ext_bad_pixels.setdefault("hot_slope_threshold", 40.0)
    ext_bad_pixels.setdefault("hot_bias_threshold", 50.0)
    ext_bad_pixels.setdefault("unstable_fit_threshold", 0.95)
    ext_bad_pixels.setdefault("median_blur_size", 5)

    center_cfg = paths.setdefault("center_calib", {})
    center_cfg["asset_dir"] = _to_path(center_cfg.get("asset_dir")) or output_root / "center_calib_assets"

    field_cfg = paths.setdefault("field_calib", {})
    field_cfg["asset_dir"] = _to_path(field_cfg.get("asset_dir")) or output_root / "field_calib_assets"

    checkerboard_sets = paths.setdefault("checkerboard_sets", [])
    for entry in checkerboard_sets:
        entry["input_root"] = _to_path(entry.get("input_root"))
        if not entry.get("name"):
            raise ValueError("Every checkerboard set must define a name")
        entry["preprocess_dir"] = _to_path(entry.get("preprocess_dir")) or (
            output_root / "checkerboard_preprocessed" / entry["name"]
        )

    real_sets = paths.setdefault("real_sets", [])
    for entry in real_sets:
        entry["input_root"] = _to_path(entry.get("input_root"))
        if not entry.get("name"):
            raise ValueError("Every real data set must define a name")
        entry["output_dir"] = _to_path(entry.get("output_dir")) or (output_root / "real_extract" / entry["name"])

    preprocess = config.setdefault("preprocess", {})
    preprocess.setdefault("Nnum", 9)
    preprocess.setdefault("crop_h", 768)
    preprocess.setdefault("crop_w", 1024)
    preprocess.setdefault("flip_h", False)
    preprocess.setdefault("flip_w", False)
    preprocess.setdefault("input_postfix", ".bmp")
    preprocess.setdefault("overexposed_grid_size", 5)

    checkerboard = config.setdefault("checkerboard", {})
    checkerboard.setdefault("square_size", 20)
    checkerboard.setdefault("grid_size", preprocess["Nnum"])
    checkerboard.setdefault("view_grid_size", 5)
    checkerboard.setdefault("center_uv", [5, 5])
    checkerboard.setdefault("center_focal_m", 105e-3)
    checkerboard.setdefault("pixel_size_m", 3.2e-6)
    checkerboard.setdefault("center_calib_source", checkerboard_sets[0]["name"] if checkerboard_sets else None)
    checkerboard.setdefault("field_calib_sources", [entry["name"] for entry in checkerboard_sets])

    extract_options = config.setdefault("extract_options", {})
    extract_options.setdefault("enable_white_balance", True)
    extract_options.setdefault("enable_bad_pixel_mask", True)
    extract_options.setdefault("enable_field_offset", True)
    extract_options.setdefault("export_projected_depth", True)

    matlab = config.setdefault("matlab", {})
    matlab.setdefault("show_figures", False)
    matlab.setdefault("save_figures", True)

    return config


def raw_asset_paths(config: dict[str, Any]) -> dict[str, Path]:
    asset_dir = config["paths"]["raw_calib"]["asset_dir"]
    return {"asset_dir": asset_dir, **{key: asset_dir / name for key, name in RAW_ASSET_NAMES.items()}}


def center_asset_paths(config: dict[str, Any]) -> dict[str, Path]:
    asset_dir = config["paths"]["center_calib"]["asset_dir"]
    return {"asset_dir": asset_dir, **{key: asset_dir / name for key, name in CENTER_ASSET_NAMES.items()}}


def field_asset_paths(config: dict[str, Any]) -> dict[str, Path]:
    asset_dir = config["paths"]["field_calib"]["asset_dir"]
    return {"asset_dir": asset_dir, **{key: asset_dir / name for key, name in FIELD_ASSET_NAMES.items()}}


def checkerboard_set(config: dict[str, Any], name: str) -> dict[str, Any]:
    for entry in config["paths"]["checkerboard_sets"]:
        if entry["name"] == name:
            return entry
    raise KeyError(f"Unknown checkerboard set: {name}")


def real_set(config: dict[str, Any], name: str) -> dict[str, Any]:
    for entry in config["paths"]["real_sets"]:
        if entry["name"] == name:
            return entry
    raise KeyError(f"Unknown real data set: {name}")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_files(paths: list[Path], label: str) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{label} missing required files: {missing}")


def validate_raw_calib_assets(config: dict[str, Any]) -> dict[str, Path]:
    assets = raw_asset_paths(config)
    require_files(
        [
            assets["slope_map"],
            assets["bias_map"],
            assets["fits_map"],
            assets["full_img_mask"],
            assets["mla_centers_ideal"],
        ],
        "raw_calib_assets",
    )
    return assets


def validate_center_calib_assets(config: dict[str, Any]) -> dict[str, Path]:
    assets = center_asset_paths(config)
    require_files([assets["calibration_mat"]], "center_calib_assets")
    mat = loadmat(assets["calibration_mat"], variable_names=['T', 'K', 'P'])
    for key in ("T", "K", "P"):
        if key not in mat:
            raise KeyError(f"center_calib_assets missing key '{key}' in {assets['calibration_mat']}")
    return assets


def validate_field_calib_assets(config: dict[str, Any]) -> dict[str, Path]:
    assets = field_asset_paths(config)
    require_files([assets["calibration_mat"]], "field_calib_assets")
    mat = loadmat(assets["calibration_mat"])
    for key in FIELD_REQUIRED_KEYS:
        if key not in mat:
            raise KeyError(f"field_calib_assets missing key '{key}' in {assets['calibration_mat']}")
    return assets


def matlab_quote(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def load_field_calibration(config: dict[str, Any]) -> dict[str, Any]:
    assets = validate_field_calib_assets(config)
    mat = loadmat(assets["calibration_mat"])
    uv_index_base = _scalar_from_mat(mat["uv_index_base"])
    uvs = np.asarray(mat["uvs"]).astype(np.int64)
    if uv_index_base == 1:
        uvs = uvs - 1
    elif uv_index_base != 0:
        raise ValueError(f"Unsupported uv_index_base: {uv_index_base}")
    return {
        "fielda": np.asarray(mat["fielda"]),
        "fieldb": np.asarray(mat["fieldb"]),
        "fieldc": np.asarray(mat["fieldc"]),
        "fieldoffset": np.asarray(mat["fieldoffset"]),
        "uvs": uvs,
        "uv_offsets": np.asarray(mat["uv_offsets"]),
        "uv_index_base": uv_index_base,
        "uv_order": _string_from_mat(mat["uv_order"]),
        "offset_component_order": _string_from_mat(mat["offset_component_order"]),
        "block_axis_order": _string_from_mat(mat["block_axis_order"]),
        "block_size": np.asarray(mat["block_size"]).reshape(-1),
        "image_size": np.asarray(mat["image_size"]).reshape(-1),
    }

