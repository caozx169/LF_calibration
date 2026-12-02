from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import tifffile as tif
from loguru import logger

from algorithms.preprocess.no_scan_preprocess import process_mpdat
from configs.contracts import (
    depth_cache_dir,
    depth_cache_sets,
    ensure_dir,
    load_config,
    resolve_requested_sets,
    resolve_set,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract private depth cache from MPDAT sidecar files.  "
            "Outputs per sample: .png (grayscale intensity for MATLAB center_calib "
            "corner detection), _x.tif/_y.tif/_z.tif (3D coordinates for depth projection), "
            "_valid.tif (scanner validity map).  "
            "Primarily needed for checkerboard sets whose .png feeds MATLAB center_calib; "
            "real sets can use this cache as an optional acceleration path for projection."
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to depth_cache.sets.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing private depth cache files.")
    return parser


def resolve_source(config: dict[str, Any], name: str) -> dict[str, Any]:
    dataset, _kind = resolve_set(config, name)
    return dataset


def output_paths(cache_dir: Path, stem: str) -> list[Path]:
    return [
        cache_dir / f"{stem}.png",
        cache_dir / f"{stem}_x.tif",
        cache_dir / f"{stem}_y.tif",
        cache_dir / f"{stem}_z.tif",
        cache_dir / f"{stem}_valid.tif",
    ]


def extract_set_cache(config: dict[str, Any], set_name: str, overwrite: bool) -> dict[str, Any]:
    dataset = resolve_source(config, set_name)
    cache_dir = ensure_dir(depth_cache_dir(config, set_name))
    extracted = 0
    skipped_existing = 0
    missing_mpdat: list[str] = []
    for folder in sorted(dataset["input_root"].iterdir()):
        if not folder.is_dir():
            continue
        paths = output_paths(cache_dir, folder.name)
        if all(path.exists() for path in paths) and not overwrite:
            skipped_existing += 1
            continue
        mpdat_files = sorted(path for path in folder.iterdir() if path.suffix.lower() == ".mpdat")
        if not mpdat_files:
            missing_mpdat.append(folder.name)
            logger.warning(f"Depth cache source has no mpdat depth sidecar: {folder}")
            continue
        img, depth, x, y, valid = process_mpdat(mpdat_files[0], return_valid=True)
        cv2.imwrite(str(cache_dir / f"{folder.name}.png"), img)
        tif.imwrite(cache_dir / f"{folder.name}_x.tif", x)
        tif.imwrite(cache_dir / f"{folder.name}_y.tif", y)
        tif.imwrite(cache_dir / f"{folder.name}_z.tif", depth)
        tif.imwrite(cache_dir / f"{folder.name}_valid.tif", valid.astype("uint8"))
        extracted += 1
        logger.info(f"Extracted private depth cache {set_name} folder: {folder.name}")
    return {
        "input_root": str(dataset["input_root"]),
        "cache_dir": str(cache_dir),
        "extracted": extracted,
        "skipped_existing": skipped_existing,
        "missing_mpdat": missing_mpdat,
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    requested_sets = resolve_requested_sets(args.sets, depth_cache_sets(config), "depth cache", "depth_cache")

    summary = {
        "config": args.config,
        "depth_cache_root": str(config["depth_cache"]["root"]),
        "overwrite": bool(args.overwrite),
        "sets": {},
    }
    for set_name in requested_sets:
        summary["sets"][set_name] = extract_set_cache(config, set_name, bool(args.overwrite))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
