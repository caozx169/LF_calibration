from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from algorithms.depth_projection.project_depth import project_depth_file
from algorithms.preprocess.no_scan_preprocess import process_mpdat
from configs.contracts import (
    depth_cache_dir,
    depth_cache_sets,
    load_config,
    projection_sets,
    projection_source,
    public_stack_paths,
    resolve_requested_sets,
    resolve_set,
    resolve_set_public_dir,
    validate_center_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate public _z_proj.tif depth sidecars for prefield .tif stacks.  "
            "Source can be private depth cache (fast, no PyMps) or raw mpdat files."
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--sets", nargs="*", default=None,
        help="Set names to project. Defaults to projection.sets in config.",
    )
    parser.add_argument(
        "--source", choices=["auto", "cache", "mpdat"], default=None,
        help="Depth source override. Defaults to projection.source in config.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing _z_proj.tif files.")
    parser.add_argument(
        "--validity", choices=["mask", "z"], default="z",
        help=(
            "Which scanner points enter the mesh. z (default): every point with z > 0. "
            "mask: only points the scanner marks valid (measurement option; it removes usable surface)."
        ),
    )
    return parser


def list_public_stacks(public_dir: Path) -> list[tuple[str, Path]]:
    """List public prefield .tif stacks (excluding sidecars)."""
    return [(path.stem, path) for path in public_stack_paths(public_dir)]


def _try_cache_source(
    stem: str,
    cache_dir: Path | None,
    center_calibration_mat: Path,
    width: int,
    height: int,
    output_path: Path,
    validity: str = "z",
) -> bool:
    """Project from cache _x/_y/_z.tif files.  Returns True on success."""
    if cache_dir is None or not cache_dir.exists():
        return False
    x_path = cache_dir / f"{stem}_x.tif"
    y_path = cache_dir / f"{stem}_y.tif"
    z_path = cache_dir / f"{stem}_z.tif"
    if not x_path.exists() or not y_path.exists() or not z_path.exists():
        return False
    valid_path = None
    if validity == "mask":
        valid_path = cache_dir / f"{stem}_valid.tif"
        if not valid_path.exists():
            # A cache written before the validity map existed cannot serve mask mode.
            return False
    project_depth_file(x_path, y_path, z_path, center_calibration_mat, width, height, output_path, valid_path=valid_path)
    return True


def _try_mpdat_source(
    stem: str,
    input_root: Path | None,
    center_calibration_mat: Path,
    width: int,
    height: int,
    output_path: Path,
    validity: str = "z",
) -> bool:
    """Project directly from mpdat in input_root/stem/.  Returns True on success."""
    if input_root is None:
        return False
    sample_dir = input_root / stem
    if not sample_dir.is_dir():
        return False
    mpdat_files = sorted(p for p in sample_dir.iterdir() if p.suffix.lower() == ".mpdat")
    if not mpdat_files:
        return False
    import tifffile as tif
    _img, depth, x, y, valid = process_mpdat(mpdat_files[0], return_valid=True)
    # Write to temp xyz then project (reuse existing project_depth_file).
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tif.imwrite(tmp / "x.tif", x)
        tif.imwrite(tmp / "y.tif", y)
        tif.imwrite(tmp / "z.tif", depth)
        valid_path = None
        if validity == "mask":
            valid_path = tmp / "valid.tif"
            tif.imwrite(valid_path, valid.astype("uint8"))
        project_depth_file(
            tmp / "x.tif", tmp / "y.tif", tmp / "z.tif", center_calibration_mat, width, height, output_path,
            valid_path=valid_path,
        )
    return True


def project_set_depths(
    config: dict[str, Any],
    set_name: str,
    center_calibration_mat: Path,
    width: int,
    height: int,
    source_mode: str,
    overwrite: bool,
    validity: str = "z",
) -> dict[str, Any]:
    """Project _z_proj.tif sidecars for one set, enumerated from public stacks."""
    dataset, kind = resolve_set(config, set_name)
    public_dir = resolve_set_public_dir(config, set_name)
    if not public_dir.exists():
        raise FileNotFoundError(f"Public prefield directory does not exist: {public_dir}")

    # Only use cache for sets explicitly listed in depth_cache.sets to avoid
    # consuming stale cache from a previous config that included this set.
    cache_eligible = set_name in depth_cache_sets(config)
    cache_dir: Path | None = depth_cache_dir(config, set_name) if cache_eligible else None
    input_root: Path | None = dataset.get("input_root")

    stacks = list_public_stacks(public_dir)
    projected = 0
    skipped_existing = 0
    stale_existing: list[str] = []
    source_used: dict[str, str] = {}
    failed: list[str] = []

    # Freshness floor: _z_proj must be newer than both the public stack and
    # the center calibration mat (changing extrinsics invalidates all z_proj).
    try:
        calib_mtime = center_calibration_mat.stat().st_mtime
    except OSError:
        calib_mtime = 0.0

    for stem, stack_path in stacks:
        output_path = public_dir / f"{stem}_z_proj.tif"
        if output_path.exists() and not overwrite:
            skipped_existing += 1
            try:
                z_mtime = output_path.stat().st_mtime
                freshness_floor = max(stack_path.stat().st_mtime, calib_mtime)
                if z_mtime < freshness_floor:
                    stale_existing.append(stem)
                    logger.warning(
                        f"Stale _z_proj.tif for {set_name}/{stem}: "
                        f"older than source .tif or iniCamPose.mat (use --overwrite to regenerate)"
                    )
            except OSError:
                pass
            continue

        ok = False
        used = "none"
        if source_mode in ("cache", "auto"):
            ok = _try_cache_source(stem, cache_dir, center_calibration_mat, width, height, output_path, validity)
            if ok:
                used = "cache"

        if not ok and source_mode in ("mpdat", "auto"):
            ok = _try_mpdat_source(stem, input_root, center_calibration_mat, width, height, output_path, validity)
            if ok:
                used = "mpdat"

        if ok:
            projected += 1
            source_used[stem] = used
            logger.info(f"Projected {set_name}/{stem} via {used}")
        else:
            failed.append(stem)
            logger.warning(f"No depth source for {set_name}/{stem}")

    return {
        "set": set_name,
        "kind": kind,
        "public_dir": str(public_dir),
        "source_mode": source_mode,
        "validity": validity,
        "public_stacks": len(stacks),
        "projected": projected,
        "skipped_existing": skipped_existing,
        "stale_existing": stale_existing,
        "failed": failed,
        "source_used_summary": {
            "cache": sum(1 for v in source_used.values() if v == "cache"),
            "mpdat": sum(1 for v in source_used.values() if v == "mpdat"),
        },
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    center_assets = validate_center_calib_assets(config)
    requested_sets = resolve_requested_sets(args.sets, projection_sets(config), "projection")
    source_mode = args.source if args.source is not None else projection_source(config)

    preprocess_cfg = config["preprocess"]
    summary = {
        "config": args.config,
        "center_calibration_mat": str(center_assets["calibration_mat"]),
        "source_mode": source_mode,
        "image_size": {
            "width": int(preprocess_cfg["crop_w"]),
            "height": int(preprocess_cfg["crop_h"]),
        },
        "overwrite": bool(args.overwrite),
        "validity": args.validity,
        "sets": {},
    }
    all_failed: list[str] = []
    all_stale: list[str] = []
    for set_name in requested_sets:
        result = project_set_depths(
            config,
            set_name,
            center_assets["calibration_mat"],
            int(preprocess_cfg["crop_w"]),
            int(preprocess_cfg["crop_h"]),
            source_mode,
            bool(args.overwrite),
            args.validity,
        )
        summary["sets"][set_name] = result
        for stem in result.get("failed", []):
            all_failed.append(f"{set_name}/{stem}")
        for stem in result.get("stale_existing", []):
            all_stale.append(f"{set_name}/{stem}")
    print(json.dumps(summary, indent=2))
    errors: list[str] = []
    if all_failed:
        errors.append(
            f"{len(all_failed)} sample(s) with no available depth source: {all_failed[:10]}"
        )
    if all_stale:
        errors.append(
            f"{len(all_stale)} existing _z_proj.tif file(s) are stale "
            f"(older than source .tif or iniCamPose.mat): {all_stale[:10]}. "
            f"Re-run with --overwrite to regenerate."
        )
    if errors:
        raise RuntimeError("Projection pipeline failed:\n  " + "\n  ".join(errors))


if __name__ == "__main__":
    main()
