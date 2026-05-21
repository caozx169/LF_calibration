from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.io import savemat

from algorithms.depth_projection.project_depth import project_depth_file
from project_contracts import (
    ROOT as REPO_ROOT,
    checkerboard_set,
    ensure_dir,
    field_asset_paths,
    load_config,
    matlab_quote,
    resolve_viewidxs,
    validate_center_calib_assets,
    validate_field_calib_assets,
    viewidxs_to_uvs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser


def ensure_projected_depths(preprocess_dir: Path, center_calibration_mat: Path, width: int, height: int) -> None:
    for z_path in sorted(preprocess_dir.glob('*_z.tif')):
        stem = z_path.name[:-6]
        proj_path = preprocess_dir / f'{stem}_z_proj.tif'
        if proj_path.exists():
            continue
        project_depth_file(
            preprocess_dir / f'{stem}_x.tif',
            preprocess_dir / f'{stem}_y.tif',
            z_path,
            center_calibration_mat,
            width,
            height,
            proj_path,
        )


def matlab_cellstr_column(values: list[str]) -> np.ndarray:
    """Build a MATLAB-friendly column cell array payload for savemat."""
    payload = np.empty((len(values), 1), dtype=object)
    for index, value in enumerate(values):
        payload[index, 0] = value
    return payload


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    center_assets = validate_center_calib_assets(config)
    field_assets = field_asset_paths(config)
    ensure_dir(field_assets['asset_dir'])
    diagnostics_dir = ensure_dir(field_assets['asset_dir'] / 'diagnostics')

    checkerboard_cfg = config['checkerboard']
    preprocess_cfg = config['preprocess']
    matlab_cfg = config['matlab']
    preprocess_viewidxs = resolve_viewidxs(checkerboard_cfg['view_spec'], preprocess_cfg['Nnum'])
    field_viewidxs = resolve_viewidxs(checkerboard_cfg['field_view_spec'], preprocess_cfg['Nnum'])
    missing = sorted(set(field_viewidxs) - set(preprocess_viewidxs))
    if missing:
        raise ValueError(f'field_view_spec contains views not present in checkerboard view_spec: {missing}')
    source_dirs: list[str] = []
    for name in checkerboard_cfg['field_calib_sources']:
        dataset = checkerboard_set(config, name)
        ensure_projected_depths(
            dataset['preprocess_dir'],
            center_assets['calibration_mat'],
            preprocess_cfg['crop_w'],
            preprocess_cfg['crop_h'],
        )
        source_dirs.append(str(dataset['preprocess_dir']))

    stage_config = {
        'rootpaths': matlab_cellstr_column(source_dirs),
        'savename': str(field_assets['calibration_mat']),
        'squareSize': checkerboard_cfg['square_size'],
        'gridSize': checkerboard_cfg['grid_size'],
        'viewGridSize': checkerboard_cfg['view_grid_size'],
        'centeruv': checkerboard_cfg['center_uv'],
        'preprocessViewidxs': np.asarray(preprocess_viewidxs, dtype=np.int64) + 1,
        'fieldViewidxs': np.asarray(field_viewidxs, dtype=np.int64) + 1,
        'fieldUvs': viewidxs_to_uvs(field_viewidxs, preprocess_cfg['Nnum']),
        'blockSize': checkerboard_cfg.get('block_size', [256, 256]),
        'depthMin': checkerboard_cfg.get('depth_min', 1000),
        'depthMax': checkerboard_cfg.get('depth_max', 2600),
        'showFigures': 1 if matlab_cfg['show_figures'] else 0,
        'saveFigures': 1 if matlab_cfg['save_figures'] else 0,
        'diagnosticsDir': str(diagnostics_dir),
    }
    savemat(field_assets['stage_config_mat'], stage_config)
    matlab_expr = (
        f"addpath('{matlab_quote(REPO_ROOT / 'algorithms' / 'field_calib_matlab')}'); "
        f"run_field_calibration('{matlab_quote(field_assets['stage_config_mat'])}');"
    )
    subprocess.run(['matlab', '-batch', matlab_expr], check=True)
    validate_field_calib_assets(config)


if __name__ == '__main__':
    main()
