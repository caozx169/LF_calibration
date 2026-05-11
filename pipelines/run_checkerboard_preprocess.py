from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import tifffile as tif
from loguru import logger

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, process_mpdat
from project_contracts import checkerboard_set, ensure_dir, load_config, raw_asset_paths, validate_raw_calib_assets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser


def preprocess_collection(preprocessor: NoScanPreprocessorV2, input_root: Path, output_dir: Path, postfix: str) -> None:
    ensure_dir(output_dir)
    for folder in sorted(input_root.iterdir()):
        if not folder.is_dir():
            continue
        viewimg = preprocessor.process(folder, postfix=postfix)
        mpdat_files = sorted([path for path in folder.iterdir() if path.suffix.lower() == '.mpdat'])
        if not mpdat_files:
            logger.warning(f'Skipping {folder} because no mpdat file was found')
            continue
        img, depth, x, y = process_mpdat(mpdat_files[0])
        tif.imwrite(output_dir / f'{folder.name}.tif', viewimg)
        tif.imwrite(output_dir / f'{folder.name}_x.tif', x)
        tif.imwrite(output_dir / f'{folder.name}_y.tif', y)
        tif.imwrite(output_dir / f'{folder.name}_z.tif', depth)
        cv2.imwrite(str(output_dir / f'{folder.name}.png'), img)
        logger.info(f'Preprocessed checkerboard folder: {folder.name}')


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    validate_raw_calib_assets(config)
    raw_assets = raw_asset_paths(config)
    preprocess_cfg = config['preprocess']
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets['slope_map'],
        error_map_path=raw_assets['full_img_mask'],
        centers_npy_path=raw_assets['mla_centers_ideal'],
        Nnum=preprocess_cfg['Nnum'],
        crop_h=preprocess_cfg['crop_h'],
        crop_w=preprocess_cfg['crop_w'],
        flip_h=preprocess_cfg['flip_h'],
        flip_w=preprocess_cfg['flip_w'],
        overexposed_grid_size=preprocess_cfg['overexposed_grid_size'],
    )
    for entry in config['paths']['checkerboard_sets']:
        dataset = checkerboard_set(config, entry['name'])
        preprocess_collection(preprocessor, dataset['input_root'], dataset['preprocess_dir'], preprocess_cfg['input_postfix'])


if __name__ == '__main__':
    main()

