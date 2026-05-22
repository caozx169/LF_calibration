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
from project_contracts import checkerboard_set, ensure_dir, load_config, raw_asset_paths, resolve_viewidxs, validate_raw_calib_assets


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
    checkerboard_cfg = config['checkerboard']
    viewidxs = resolve_viewidxs(checkerboard_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets['slope_map'],
        error_map_path=raw_assets['full_img_mask'],
        centers_npy_path=raw_assets['mla_centers_ideal'],
        Nnum=preprocess_cfg['Nnum'],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg['crop_h'],
        crop_w=preprocess_cfg['crop_w'],
        flip_h=preprocess_cfg['flip_h'],
        flip_w=preprocess_cfg['flip_w'],
        overexposed_grid_size=preprocess_cfg['overexposed_grid_size'],
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype=preprocess_cfg['output_dtype'],
        enable_highlight_processing=preprocess_cfg['enable_highlight_processing'],
        highlight_saturation_threshold=preprocess_cfg['highlight_saturation_threshold'],
        highlight_min_area=preprocess_cfg['highlight_min_area'],
        highlight_target_percentile=preprocess_cfg['highlight_target_percentile'],
        highlight_inner_feather_px=preprocess_cfg['highlight_inner_feather_px'],
        highlight_pad=preprocess_cfg['highlight_pad'],
        nan_fill_iterations=preprocess_cfg['nan_fill_iterations'],
    )
    for entry in config['paths']['checkerboard_sets']:
        dataset = checkerboard_set(config, entry['name'])
        preprocess_collection(preprocessor, dataset['input_root'], dataset['preprocess_dir'], preprocess_cfg['input_postfix'])


if __name__ == '__main__':
    main()

