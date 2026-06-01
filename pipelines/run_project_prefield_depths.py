from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.depth_projection.project_depth import project_depth_file
from project_contracts import (
    checkerboard_set,
    depth_cache_dir,
    depth_cache_sets,
    load_config,
    real_set,
    validate_center_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project private depth cache into public center-view _z_proj.tif sidecars.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to depth_cache.sets.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing _z_proj.tif files.")
    return parser


def resolve_public_dir(config: dict[str, Any], name: str) -> Path:
    try:
        return checkerboard_set(config, name)["preprocess_dir"]
    except KeyError:
        pass
    try:
        return real_set(config, name)["output_dir"]
    except KeyError as exc:
        raise KeyError(f"Unknown prefield source set: {name}") from exc


def project_set_depths(
    cache_dir: Path,
    public_dir: Path,
    center_calibration_mat: Path,
    width: int,
    height: int,
    overwrite: bool,
) -> dict[str, Any]:
    if not cache_dir.exists():
        raise FileNotFoundError(f"Private depth cache directory does not exist: {cache_dir}")
    if not public_dir.exists():
        raise FileNotFoundError(f"Public prefield directory does not exist: {public_dir}")
    projected = 0
    skipped_existing = 0
    missing_sidecars: list[str] = []
    missing_public_stacks: list[str] = []
    for z_path in sorted(cache_dir.glob("*_z.tif")):
        stem = z_path.name[:-6]
        x_path = cache_dir / f"{stem}_x.tif"
        y_path = cache_dir / f"{stem}_y.tif"
        stack_path = public_dir / f"{stem}.tif"
        output_path = public_dir / f"{stem}_z_proj.tif"
        if output_path.exists() and not overwrite:
            skipped_existing += 1
            continue
        if not x_path.exists() or not y_path.exists():
            missing_sidecars.append(str(z_path))
            continue
        if not stack_path.exists():
            missing_public_stacks.append(str(stack_path))
            continue
        project_depth_file(x_path, y_path, z_path, center_calibration_mat, width, height, output_path)
        projected += 1
    if missing_sidecars:
        raise FileNotFoundError(
            "Cannot project prefield depths because some private _z.tif files are missing matching _x.tif/_y.tif sidecars. "
            f"Missing examples: {missing_sidecars[:5]}"
        )
    if missing_public_stacks:
        raise FileNotFoundError(
            "Cannot write public _z_proj.tif for cache entries without matching public .tif stacks. "
            f"Missing examples: {missing_public_stacks[:5]}"
        )
    return {
        "cache_dir": str(cache_dir),
        "public_dir": str(public_dir),
        "cache_z_sidecars": len(list(cache_dir.glob("*_z.tif"))),
        "projected": projected,
        "skipped_existing": skipped_existing,
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    center_assets = validate_center_calib_assets(config)
    requested_sets = args.sets if args.sets is not None else depth_cache_sets(config)
    if not requested_sets:
        raise ValueError("No prefield depth sets requested; configure depth_cache.sets or pass --sets.")

    preprocess_cfg = config["preprocess"]
    summary = {
        "config": args.config,
        "center_calibration_mat": str(center_assets["calibration_mat"]),
        "image_size": {
            "width": int(preprocess_cfg["crop_w"]),
            "height": int(preprocess_cfg["crop_h"]),
        },
        "overwrite": bool(args.overwrite),
        "sets": {},
    }
    for set_name in requested_sets:
        summary["sets"][set_name] = project_set_depths(
            depth_cache_dir(config, set_name),
            resolve_public_dir(config, set_name),
            center_assets["calibration_mat"],
            int(preprocess_cfg["crop_w"]),
            int(preprocess_cfg["crop_h"]),
            bool(args.overwrite),
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
