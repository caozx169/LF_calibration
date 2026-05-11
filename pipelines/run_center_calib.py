from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.io import savemat

from project_contracts import ROOT as REPO_ROOT, center_asset_paths, checkerboard_set, ensure_dir, load_config, matlab_quote, validate_center_calib_assets, validate_raw_calib_assets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    validate_raw_calib_assets(config)
    assets = center_asset_paths(config)
    ensure_dir(assets['asset_dir'])
    diagnostics_dir = ensure_dir(assets['asset_dir'] / 'diagnostics')
    checkerboard_cfg = config['checkerboard']
    matlab_cfg = config['matlab']
    source = checkerboard_set(config, checkerboard_cfg['center_calib_source'])
    stage_config = {
        'rootpath': str(source['preprocess_dir']),
        'squareSize': checkerboard_cfg['square_size'],
        'Nnum': config['preprocess']['Nnum'],
        'focal': checkerboard_cfg['center_focal_m'] / checkerboard_cfg['pixel_size_m'] / config['preprocess']['Nnum'],
        'savename': str(assets['calibration_mat']),
        'showFigures': 1 if matlab_cfg['show_figures'] else 0,
        'saveFigures': 1 if matlab_cfg['save_figures'] else 0,
        'diagnosticsDir': str(diagnostics_dir),
    }
    savemat(assets['stage_config_mat'], stage_config)
    matlab_expr = (
        f"addpath('{matlab_quote(REPO_ROOT / 'algorithms' / 'center_calib_matlab')}'); "
        f"run_center_calibration('{matlab_quote(assets['stage_config_mat'])}');"
    )
    subprocess.run(['matlab', '-batch', matlab_expr], check=True)
    validate_center_calib_assets(config)


if __name__ == '__main__':
    main()
