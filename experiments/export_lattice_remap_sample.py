from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile as tif

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.preprocess.no_scan_preprocess import build_center_grid_viewidxs
from algorithms.preprocess.view_sampling import extract_selected_subapertures
from project_contracts import load_config, raw_asset_paths, real_set


def find_first_image(input_root: Path, postfix: str) -> Path:
    """Find the first real sample image under a dataset root."""
    for folder in sorted(input_root.iterdir()):
        if not folder.is_dir():
            continue
        image_paths = sorted(
            [path for path in folder.iterdir() if path.suffix.lower() == postfix.lower()],
            key=lambda path: path.stat().st_mtime,
        )
        if image_paths:
            return image_paths[0]
    raise FileNotFoundError(f"No {postfix} sample was found under {input_root}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dataset_20251222")
    parser.add_argument("--real-set", default="real1")
    parser.add_argument("--output-dir", type=Path, default=Path("diagnostics/lattice_remap_20251222"))
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--grid-size", type=int, default=9)
    parser.add_argument("--crop-h", type=int)
    parser.add_argument("--crop-w", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    raw_assets = raw_asset_paths(config)
    preprocess_cfg = config["preprocess"]
    dataset = real_set(config, args.real_set)

    sample_path = args.sample if args.sample is not None else find_first_image(dataset["input_root"], preprocess_cfg["input_postfix"])
    img = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read sample image: {sample_path}")

    centers = raw_assets["mla_centers_ideal"]
    viewidxs = build_center_grid_viewidxs(preprocess_cfg["Nnum"], grid_size=args.grid_size)
    v_indices, u_indices = np.unravel_index(viewidxs, (preprocess_cfg["Nnum"], preprocess_cfg["Nnum"]))
    half_n = preprocess_cfg["Nnum"] // 2
    dvs = (v_indices - half_n).astype("float32")
    dus = (u_indices - half_n).astype("float32")

    stack = extract_selected_subapertures(
        img.astype("float32"),
        centers,
        dvs,
        dus,
        flip_h=preprocess_cfg["flip_h"],
        flip_w=preprocess_cfg["flip_w"],
    )
    crop_h = args.crop_h if args.crop_h is not None else preprocess_cfg["crop_h"]
    crop_w = args.crop_w if args.crop_w is not None else preprocess_cfg["crop_w"]
    stack = stack[:, :crop_h, :crop_w]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{sample_path.parent.name}_lattice_raw_remap.tif"
    tif.imwrite(output_path, stack.astype("float32"), metadata={"axes": "QYX"})

    summary_path = args.output_dir / f"{sample_path.parent.name}_lattice_raw_remap.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"sample={sample_path}",
                f"output={output_path}",
                f"shape={tuple(stack.shape)}",
                f"dtype={stack.dtype}",
                f"grid_size={args.grid_size}",
                f"flip_h={preprocess_cfg['flip_h']}",
                f"flip_w={preprocess_cfg['flip_w']}",
                "remap=lattice-direction offsets, no white balance, no normalization, no field offset",
            ]
        ),
        encoding="utf-8",
    )
    print(output_path)


if __name__ == "__main__":
    main()
