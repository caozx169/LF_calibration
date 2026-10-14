from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from algorithms.raw_calib import ext_bad_pixels, ext_slope, mla_calibration
from configs.contracts import ensure_dir, load_config, raw_asset_paths, validate_raw_calib_assets



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser



def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    assets = raw_asset_paths(config)
    ensure_dir(assets['asset_dir'])
    raw_cfg = config['paths']['raw_calib']
    raw_options = config['raw_calib_options']

    logger.info('Raw calibration stage 1/3: estimating slope/bias/fit maps')
    ext_slope.run(
        raw_cfg['sum_dir'],
        assets['asset_dir'],
        exposure_time=raw_options['ext_slope']['exposure_time'],
        sat_threshold=raw_options['ext_slope']['sat_threshold'],
        low_threshold=raw_options['ext_slope']['low_threshold'],
    )
    logger.info('Raw calibration stage 1/3 complete')

    logger.info('Raw calibration stage 2/3: fitting MLA centers and ideal lattice')
    mla_calibration.run(
        assets['slope_map'],
        assets['asset_dir'],
        **raw_options['mla_calibration'],
    )
    logger.info('Raw calibration stage 2/3 complete')

    logger.info('Raw calibration stage 3/3: extracting bad-pixel/full-image mask')
    ext_bad_pixels.run(
        assets['asset_dir'],
        assets['asset_dir'],
        assets['mla_centers_ideal'],
        **raw_options['ext_bad_pixels'],
    )
    logger.info('Raw calibration stage 3/3 complete')
    validate_raw_calib_assets(config)
    logger.info('Raw calibration assets validated')


if __name__ == '__main__':
    main()
