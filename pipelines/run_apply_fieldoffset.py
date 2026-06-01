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
import torch
import torch.nn.functional as F
from loguru import logger

from project_contracts import checkerboard_set, field_asset_paths, load_config, load_field_calibration, real_set, resolve_viewidxs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply a fieldoffset calibration to prefield .tif stacks and write _interp.tif.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to config apply_fieldoffset.sets.")
    parser.add_argument("--field-calibration-mat", type=Path, default=None)
    return parser


def resolve_stack_source(config: dict[str, Any], name: str) -> tuple[dict[str, Any], Path, str]:
    try:
        dataset = checkerboard_set(config, name)
        return dataset, dataset["preprocess_dir"], config["checkerboard"]["view_spec"]
    except KeyError:
        pass
    try:
        dataset = real_set(config, name)
        return dataset, dataset["output_dir"], config["preprocess"]["view_spec"]
    except KeyError as exc:
        raise KeyError(f"Unknown fieldoffset application set: {name}") from exc


def default_field_calibration_mat(config: dict[str, Any]) -> Path:
    assets = field_asset_paths(config)
    photometric = assets["asset_dir"] / "field_calibration_photometric.mat"
    return photometric if photometric.exists() else assets["calibration_mat"]


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    out = stack.astype(np.float32)
    if np.nanmax(out) > 2.0:
        if np.issubdtype(stack.dtype, np.integer):
            out /= float(np.iinfo(stack.dtype).max)
        else:
            out /= 255.0
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def restore_dtype(stack: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        max_value = float(np.iinfo(dtype).max)
        return np.rint(stack.clip(0.0, 1.0) * max_value).astype(dtype)
    return stack.astype(dtype)


def build_field_shifts(field_data: dict[str, Any], height: int, width: int, device: torch.device) -> torch.Tensor:
    shifts = torch.from_numpy(np.asarray(field_data["fieldoffset"])).permute(1, 0, 2, 3).float()
    shifts = F.interpolate(
        shifts.permute(2, 3, 0, 1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(2, 3, 0, 1)
    return shifts.to(device)


def apply_field_offsets(stack: np.ndarray, field_data: dict[str, Any], stack_viewidxs: list[int], device: torch.device) -> np.ndarray:
    if field_data["uv_order"] != "vu":
        raise ValueError(f"Unsupported uv_order: {field_data['uv_order']}")
    if field_data["offset_component_order"] != "xy":
        raise ValueError(f"Unsupported offset_component_order: {field_data['offset_component_order']}")
    if field_data["block_axis_order"] != "xy":
        raise ValueError(f"Unsupported block_axis_order: {field_data['block_axis_order']}")

    img = torch.from_numpy(normalize_stack(stack)).float().to(device)
    _, height, width = img.shape
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    shifts = build_field_shifts(field_data, height, width, device)
    view_index_to_stack = {int(viewidx): stack_idx for stack_idx, viewidx in enumerate(stack_viewidxs)}
    corrected = 0
    for local_view, view_idx in enumerate(np.asarray(field_data["viewidxs"]).reshape(-1)):
        view_idx = int(view_idx)
        if view_idx not in view_index_to_stack:
            continue
        shift_x = shifts[:, :, local_view, 0]
        shift_y = shifts[:, :, local_view, 1]
        wx = (xx - shift_x).clamp(0, width - 1)
        wy = (yy - shift_y).clamp(0, height - 1)
        grid = torch.stack((2.0 * wx / (width - 1) - 1.0, 2.0 * wy / (height - 1) - 1.0), dim=-1).unsqueeze(0)
        stack_idx = view_index_to_stack[view_idx]
        warped = F.grid_sample(img[stack_idx : stack_idx + 1][None], grid, mode="bicubic", padding_mode="border", align_corners=True)
        img[stack_idx : stack_idx + 1] = warped[0, 0].clamp(0, 1)
        corrected += 1
    logger.info(f"Field offset views: corrected={corrected}, uncalibrated_kept={len(stack_viewidxs) - corrected}")
    return img.cpu().numpy().clip(0.0, 1.0)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    field_mat = args.field_calibration_mat or default_field_calibration_mat(config)
    field_data = load_field_calibration(config, field_mat)
    requested_sets = args.sets if args.sets is not None else config["apply_fieldoffset"]["sets"]
    if not requested_sets:
        raise ValueError("No apply_fieldoffset sets requested; configure apply_fieldoffset.sets or pass --sets.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Applying fieldoffset from {field_mat} on device {device}")

    for set_name in requested_sets:
        _dataset, stack_dir, view_spec = resolve_stack_source(config, set_name)
        stack_viewidxs = resolve_viewidxs(view_spec, config["preprocess"]["Nnum"])
        for stack_path in sorted(stack_dir.glob("*.tif")):
            if stack_path.name.endswith(("_interp.tif", "_x.tif", "_y.tif", "_z.tif", "_z_proj.tif")):
                continue
            stack_disk = tif.imread(stack_path)
            corrected = apply_field_offsets(stack_disk, field_data, stack_viewidxs, device)
            out_path = stack_path.with_name(f"{stack_path.stem}_interp.tif")
            tif.imwrite(out_path, restore_dtype(corrected, stack_disk.dtype))
            logger.info(f"Wrote fieldoffset-corrected stack: {out_path}")


if __name__ == "__main__":
    main()
