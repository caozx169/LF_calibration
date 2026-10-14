from __future__ import annotations

import copy
import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "runs"
SCRATCH_ROOT = ROOT / "scratch"


def resolve_runtime_path(value):
    """Map old local tmp paths at IO time; recorded values stay unchanged."""
    path = Path(value)
    if path.is_absolute():
        try:
            relative = path.relative_to(ROOT)
        except ValueError:
            return path
    else:
        relative = path
    parts = relative.parts
    if len(parts) >= 2 and parts[0] == "tmp":
        root = RUNS_ROOT if parts[1] == "calibration" or parts[1].startswith("mer3_7x7_") else SCRATCH_ROOT
        return root.joinpath(*parts[1:])
    return path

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
    "a",
    "b",
    "c",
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

# Per-sample sidecar outputs that share the public stack directory but are not
# themselves public prefield ``.tif`` stacks. Single source of truth for the
# "list public stacks, excluding sidecars" filter used across pipelines.
SIDECAR_SUFFIXES = ("_interp.tif", "_z_proj.tif", "_x.tif", "_y.tif", "_z.tif")


def build_center_grid_viewidxs(nnum: int, grid_size: int) -> list[int]:
    """Return row-major view indices for a centered square angular grid."""
    if grid_size <= 0 or grid_size > nnum:
        raise ValueError(f"grid_size out of range: {grid_size}")
    start = (nnum - grid_size) // 2
    end = start + grid_size
    return [v * nnum + u for v in range(start, end) for u in range(start, end)]


def build_center_circle_viewidxs(nnum: int, radius: float) -> list[int]:
    """Return row-major view indices inside a centered angular circle."""
    if radius < 0:
        raise ValueError(f"radius must be non-negative: {radius}")
    center = nnum // 2
    radius_sq = float(radius) * float(radius)
    return [
        v * nnum + u
        for v in range(nnum)
        for u in range(nnum)
        if (v - center) ** 2 + (u - center) ** 2 <= radius_sq
    ]


def resolve_viewidxs(spec: Any, nnum: int) -> list[int]:
    """Resolve a view selection spec into row-major 0-based view indices.

    Args:
        spec: ``"all"``, ``"center{K}x{K}"``, ``"circle{R}"``, an integer
            grid size, or an explicit list/array of 0-based view indices.
        nnum: Angular grid width and height.

    Returns:
        Ordered list of 0-based view indices.
    """
    if spec is None:
        spec = "all"
    if isinstance(spec, str):
        normalized = spec.strip().lower()
        if normalized == "all":
            return list(range(nnum * nnum))
        if normalized.startswith("center"):
            parts = normalized[len("center"):].split("x")
            if len(parts) != 2 or parts[0] != parts[1]:
                raise ValueError(f"Unsupported centered view spec: {spec}")
            grid_size = int(parts[0])
            return build_center_grid_viewidxs(nnum, grid_size)
        if normalized.startswith("circle"):
            radius = float(normalized[len("circle"):])
            return build_center_circle_viewidxs(nnum, radius)
        raise ValueError(f"Unsupported view selection spec: {spec}")
    if isinstance(spec, int):
        return build_center_grid_viewidxs(nnum, spec)

    values = [int(value) for value in np.asarray(spec).reshape(-1).tolist()]
    limit = nnum * nnum
    for value in values:
        if value < 0 or value >= limit:
            raise ValueError(f"viewidx out of range for Nnum={nnum}: {value}")
    return values


def viewidxs_to_uvs(viewidxs: list[int], nnum: int) -> np.ndarray:
    """Convert 0-based row-major view indices into 1-based MATLAB ``[v, u]`` pairs."""
    uvs = []
    for viewidx in viewidxs:
        v, u = divmod(int(viewidx), nnum)
        uvs.append([v + 1, u + 1])
    return np.asarray(uvs, dtype=np.int64)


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
    mla_calibration.setdefault("refine_method", "circle")
    mla_calibration.setdefault("paraboloid_contrast_threshold", 2.0)
    mla_calibration.setdefault("paraboloid_rel_rmse_threshold", 0.15)
    mla_calibration.setdefault("min_success_rate", 0.90)
    mla_calibration.setdefault("min_grid_occupancy", 0.85)

    ext_bad_pixels = raw_calib_options.setdefault("ext_bad_pixels", {})
    ext_bad_pixels.setdefault("dead_slope_min", None)
    ext_bad_pixels.setdefault("dead_slope_max", None)
    ext_bad_pixels.setdefault("enable_abs_dead_slope_mask", False)
    ext_bad_pixels.setdefault("hot_slope_threshold", 40.0)
    ext_bad_pixels.setdefault("hot_bias_threshold", 50.0)
    ext_bad_pixels.setdefault("unstable_fit_threshold", 0.95)
    ext_bad_pixels.setdefault("patch_radius", 4)
    ext_bad_pixels.setdefault("context_size", 51)
    ext_bad_pixels.setdefault("output_size", 25)
    ext_bad_pixels.setdefault("abs_residual_threshold", 3.0)
    ext_bad_pixels.setdefault("robust_z_threshold", 4.0)
    ext_bad_pixels.setdefault("peak_dark_ratio", 0.8)
    ext_bad_pixels.setdefault("peak_bright_ratio", 1.45)
    ext_bad_pixels.setdefault("show_progress", True)

    center_cfg = paths.setdefault("center_calib", {})
    center_cfg["asset_dir"] = _to_path(center_cfg.get("asset_dir")) or output_root / "center_calib_assets"
    top_center = config.setdefault("center_calib", {})
    center_cfg.setdefault("intrinsic_source", top_center.get("intrinsic_source"))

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
    preprocess.setdefault("view_grid_size", 9)
    preprocess.setdefault("view_spec", "all")
    preprocess.setdefault("white_view_spec", "circle3.5")
    preprocess.setdefault("crop_h", 768)
    preprocess.setdefault("crop_w", 1024)
    preprocess.setdefault("flip_h", False)
    preprocess.setdefault("flip_w", False)
    preprocess.setdefault("input_postfix", ".bmp")
    preprocess.setdefault("overexposed_grid_size", 5)
    preprocess.setdefault("white_percentile", 99.95)
    preprocess.setdefault("white_core_radius", 2.0)
    preprocess.setdefault("white_patch_radius", 4)
    preprocess.setdefault("white_relative_floor", 0.8)
    preprocess.setdefault("min_valid_weight", 0.5)
    preprocess.setdefault("output_scale", 350.0)
    preprocess.setdefault("output_dtype", "uint8")
    preprocess.setdefault("enable_highlight_processing", True)
    preprocess.setdefault("highlight_saturation_threshold", 250.0)
    preprocess.setdefault("highlight_min_area", 100)
    preprocess.setdefault("highlight_target_percentile", 90.0)
    preprocess.setdefault("highlight_inner_feather_px", 3.0)
    preprocess.setdefault("highlight_pad", 6)
    preprocess.setdefault("nan_fill_iterations", 20)

    checkerboard = config.setdefault("checkerboard", {})
    checkerboard.setdefault("square_size", 20)
    checkerboard.setdefault("grid_size", preprocess["Nnum"])
    checkerboard.setdefault("view_grid_size", preprocess["Nnum"])
    checkerboard.setdefault("view_spec", "all")
    checkerboard.setdefault("field_view_spec", "circle3.5")
    checkerboard.setdefault("center_uv", [5, 5])
    checkerboard.setdefault("center_focal_m", 105e-3)
    checkerboard.setdefault("pixel_size_m", 3.2e-6)
    checkerboard.setdefault("center_calib_source", checkerboard_sets[0]["name"] if checkerboard_sets else None)
    checkerboard.setdefault("field_calib_sources", [entry["name"] for entry in checkerboard_sets])

    prefield = config.setdefault("prefield", {})
    prefield.setdefault("sets", [entry["name"] for entry in checkerboard_sets])

    photometric_refine = config.setdefault("photometric_refine", {})
    photometric_refine.setdefault("sets", list(checkerboard.get("field_calib_sources", [])))

    apply_fieldoffset = config.setdefault("apply_fieldoffset", {})
    apply_fieldoffset.setdefault("sets", [entry["name"] for entry in real_sets])

    fieldoffset_quality = config.setdefault("fieldoffset_quality", {})
    if "sets" in fieldoffset_quality:
        fieldoffset_quality["sets"] = [str(value) for value in fieldoffset_quality["sets"]]
    else:
        quality_sets = list(checkerboard.get("field_calib_sources", []))
        real_set_names = {entry["name"] for entry in real_sets}
        if "pointboard" in real_set_names:
            quality_sets.append("pointboard")
        fieldoffset_quality["sets"] = quality_sets

    depth_cache = config.setdefault("depth_cache", {})
    depth_cache["root"] = _to_path(depth_cache.get("root")) or output_root / "depth_cache"
    if "sets" in depth_cache:
        depth_cache["sets"] = [str(value) for value in depth_cache["sets"]]
    else:
        # Default: only checkerboard sets need cache (.png for MATLAB center_calib).
        depth_cache["sets"] = [entry["name"] for entry in checkerboard_sets]

    projection = config.setdefault("projection", {})
    if "sets" in projection:
        projection["sets"] = [str(value) for value in projection["sets"]]
    else:
        # Default: all checkerboard + real sets that have _z_proj.tif needs.
        projection["sets"] = (
            [entry["name"] for entry in checkerboard_sets]
            + [entry["name"] for entry in real_sets]
        )
    projection.setdefault("source", "auto")

    extract_options = config.setdefault("extract_options", {})
    extract_options.setdefault("enable_white_balance", True)
    extract_options.setdefault("enable_bad_pixel_mask", True)
    extract_options.setdefault("enable_field_offset", True)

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


def resolve_intrinsic_source(config: dict[str, Any]) -> Path | None:
    """If ``center_calib.intrinsic_source`` is set, return the source K mat path.

    Returns ``None`` when the current dataset should calibrate its own
    intrinsics via the normal MATLAB flow.
    """
    source_spec = config["paths"]["center_calib"].get("intrinsic_source")
    if source_spec is None:
        return None
    source_config = load_config(source_spec)
    source_assets = center_asset_paths(source_config)
    require_files(
        [source_assets["calibration_mat"]],
        f"intrinsic_source ({source_spec})",
    )
    return source_assets["calibration_mat"]


def depth_cache_root(config: dict[str, Any]) -> Path:
    return config["depth_cache"]["root"]


def depth_cache_dir(config: dict[str, Any], set_name: str) -> Path:
    return depth_cache_root(config) / set_name


def depth_cache_sets(config: dict[str, Any]) -> list[str]:
    return list(config["depth_cache"]["sets"])


def projection_sets(config: dict[str, Any]) -> list[str]:
    return list(config["projection"]["sets"])


def projection_source(config: dict[str, Any]) -> str:
    return str(config["projection"]["source"])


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


def resolve_set(config: dict[str, Any], name: str) -> tuple[dict[str, Any], str]:
    """Look up a set by name across checkerboard and real sets.

    Returns:
        ``(dataset_entry, kind)`` where *kind* is ``"checkerboard"`` or
        ``"real"``.
    """
    for entry in config["paths"]["checkerboard_sets"]:
        if entry["name"] == name:
            return entry, "checkerboard"
    for entry in config["paths"]["real_sets"]:
        if entry["name"] == name:
            return entry, "real"
    raise KeyError(f"Unknown checkerboard/real set: {name}")


def resolve_set_public_dir(config: dict[str, Any], name: str) -> Path:
    """Return the public output directory for a named set."""
    dataset, kind = resolve_set(config, name)
    return dataset["preprocess_dir"] if kind == "checkerboard" else dataset["output_dir"]


def resolve_set_view_spec(config: dict[str, Any], name: str) -> Any:
    """Return the view selection spec for a named set.

    Checkerboard sets follow ``checkerboard.view_spec``; real sets follow
    ``preprocess.view_spec``.
    """
    _dataset, kind = resolve_set(config, name)
    if kind == "checkerboard":
        return config["checkerboard"]["view_spec"]
    return config["preprocess"]["view_spec"]


def public_stack_paths(directory: Path) -> list[Path]:
    """Sorted public prefield ``.tif`` stacks in *directory*, excluding sidecars."""
    return [path for path in sorted(directory.glob("*.tif")) if not path.name.endswith(SIDECAR_SUFFIXES)]


def resolve_requested_sets(
    cli_sets: list[str] | None,
    default_sets: list[str],
    label: str,
    config_key: str | None = None,
) -> list[str]:
    """Resolve the set list for a stage from CLI args or the config default.

    Falls back to *default_sets* when ``--sets`` was not passed, and rejects an
    empty result with a stage-specific message. *config_key* names the config
    section in the error (defaults to *label*).
    """
    config_key = config_key or label
    requested = list(cli_sets) if cli_sets is not None else list(default_sets)
    if not requested:
        raise ValueError(f"No {label} sets requested; configure {config_key}.sets or pass --sets.")
    return requested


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


def load_field_calibration(config: dict[str, Any], calibration_mat: Path | None = None) -> dict[str, Any]:
    if calibration_mat is None:
        assets = validate_field_calib_assets(config)
        calibration_mat = assets["calibration_mat"]
    require_files([calibration_mat], "field_calib_assets")
    mat = loadmat(calibration_mat)
    for key in FIELD_REQUIRED_KEYS:
        if key not in mat:
            raise KeyError(f"field_calib_assets missing key '{key}' in {calibration_mat}")
    uv_index_base = _scalar_from_mat(mat["uv_index_base"])
    uvs = np.asarray(mat["uvs"]).astype(np.int64)
    viewidxs = np.asarray(mat["viewidxs"]).reshape(-1).astype(np.int64) if "viewidxs" in mat else None
    if uv_index_base == 1:
        uvs = uvs - 1
        if viewidxs is not None:
            viewidxs = viewidxs - 1
    elif uv_index_base != 0:
        raise ValueError(f"Unsupported uv_index_base: {uv_index_base}")
    if viewidxs is None:
        viewidxs = np.asarray([int(uv[0]) * int(config["preprocess"]["Nnum"]) + int(uv[1]) for uv in uvs], dtype=np.int64)
    return {
        "a": np.asarray(mat["a"]),
        "b": np.asarray(mat["b"]),
        "c": np.asarray(mat["c"]),
        "fieldoffset": np.asarray(mat["fieldoffset"]),
        "uvs": uvs,
        "viewidxs": viewidxs,
        "uv_offsets": np.asarray(mat["uv_offsets"]),
        "uv_index_base": uv_index_base,
        "uv_order": _string_from_mat(mat["uv_order"]),
        "offset_component_order": _string_from_mat(mat["offset_component_order"]),
        "block_axis_order": _string_from_mat(mat["block_axis_order"]),
        "block_size": np.asarray(mat["block_size"]).reshape(-1),
        "image_size": np.asarray(mat["image_size"]).reshape(-1),
        "block_centers_xy": np.asarray(mat["block_centers_xy"]) if "block_centers_xy" in mat else None,
    }

