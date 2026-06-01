from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tifffile as tif
from loguru import logger

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import (
    checkerboard_set,
    ensure_dir,
    load_config,
    raw_asset_paths,
    real_set,
    resolve_viewidxs,
    validate_raw_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract public pre-fieldoffset .tif stacks.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to config prefield.sets.")
    return parser


def resolve_prefield_source(config: dict[str, Any], name: str) -> tuple[dict[str, Any], str, Path, str]:
    try:
        dataset = checkerboard_set(config, name)
        return dataset, "checkerboard", dataset["preprocess_dir"], config["checkerboard"]["view_spec"]
    except KeyError:
        pass
    try:
        dataset = real_set(config, name)
        return dataset, "real", dataset["output_dir"], config["preprocess"]["view_spec"]
    except KeyError as exc:
        raise KeyError(f"Unknown prefield source set: {name}") from exc


def format_view_output(viewimg: np.ndarray, output_dtype: str) -> np.ndarray:
    output_dtype = str(output_dtype).lower()
    if output_dtype == "float32":
        return viewimg.astype("float32")
    if output_dtype == "uint8":
        return (viewimg.clip(0, 1) * 255.0).round().astype("uint8")
    raise ValueError(f"Unsupported output_dtype: {output_dtype}")


def build_preprocessor(
    config: dict[str, Any],
    view_spec: str,
    raw_assets: dict[str, Path],
) -> NoScanPreprocessorV2:
    preprocess_cfg = config["preprocess"]
    extract_cfg = config["extract_options"]
    viewidxs = resolve_viewidxs(view_spec, preprocess_cfg["Nnum"])
    white_viewidxs = resolve_viewidxs(preprocess_cfg["white_view_spec"], preprocess_cfg["Nnum"])
    return NoScanPreprocessorV2(
        slope_map_path=raw_assets["slope_map"],
        error_map_path=raw_assets["full_img_mask"],
        centers_npy_path=raw_assets["mla_centers_ideal"],
        Nnum=preprocess_cfg["Nnum"],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg["crop_h"],
        crop_w=preprocess_cfg["crop_w"],
        flip_h=preprocess_cfg["flip_h"],
        flip_w=preprocess_cfg["flip_w"],
        overexposed_grid_size=preprocess_cfg["overexposed_grid_size"],
        apply_white_balance=extract_cfg["enable_white_balance"],
        apply_bad_pixel_mask=extract_cfg["enable_bad_pixel_mask"],
        white_percentile=preprocess_cfg["white_percentile"],
        white_core_radius=preprocess_cfg["white_core_radius"],
        white_patch_radius=preprocess_cfg["white_patch_radius"],
        white_relative_floor=preprocess_cfg["white_relative_floor"],
        min_valid_weight=preprocess_cfg["min_valid_weight"],
        output_scale=preprocess_cfg["output_scale"],
        output_dtype="float32",
        enable_highlight_processing=preprocess_cfg["enable_highlight_processing"],
        highlight_saturation_threshold=preprocess_cfg["highlight_saturation_threshold"],
        highlight_min_area=preprocess_cfg["highlight_min_area"],
        highlight_target_percentile=preprocess_cfg["highlight_target_percentile"],
        highlight_inner_feather_px=preprocess_cfg["highlight_inner_feather_px"],
        highlight_pad=preprocess_cfg["highlight_pad"],
        nan_fill_iterations=preprocess_cfg["nan_fill_iterations"],
    )


def extract_collection(
    config: dict[str, Any],
    dataset: dict[str, Any],
    kind: str,
    output_dir: Path,
    preprocessor: NoScanPreprocessorV2,
) -> None:
    preprocess_cfg = config["preprocess"]
    ensure_dir(output_dir)
    for folder in sorted(dataset["input_root"].iterdir()):
        if not folder.is_dir():
            continue
        viewimg = preprocessor.process(folder, postfix=preprocess_cfg["input_postfix"])
        tif.imwrite(output_dir / f"{folder.name}.tif", format_view_output(viewimg, preprocess_cfg["output_dtype"]))
        logger.info(f"Extracted prefield {kind} folder: {folder.name}")


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    raw_assets = validate_raw_calib_assets(config)
    requested_sets = args.sets if args.sets is not None else config["prefield"]["sets"]
    if not requested_sets:
        raise ValueError("No prefield sets requested; configure prefield.sets or pass --sets.")

    preprocessors: dict[str, NoScanPreprocessorV2] = {}
    for set_name in requested_sets:
        dataset, kind, output_dir, view_spec = resolve_prefield_source(config, set_name)
        if view_spec not in preprocessors:
            preprocessors[view_spec] = build_preprocessor(config, view_spec, raw_assets)
        extract_collection(config, dataset, kind, output_dir, preprocessors[view_spec])


if __name__ == "__main__":
    main()
