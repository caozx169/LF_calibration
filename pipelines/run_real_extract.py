from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tifffile as tif
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.io import loadmat

from algorithms.depth_projection.project_depth import mesh_depth_project, mesh_gen
from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, process_mpdat
from project_contracts import load_config, load_field_calibration, real_set, validate_center_calib_assets, validate_raw_calib_assets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return parser


def build_field_shifts(field_data, height: int, width: int, device):
    shifts = torch.from_numpy(field_data['fieldoffset']).permute(1, 0, 2, 3).float()
    shifts = F.interpolate(
        shifts.permute(2, 3, 0, 1),
        size=(height, width),
        mode='bilinear',
        align_corners=False,
    ).permute(2, 3, 0, 1)
    return shifts.to(device)


def apply_field_offsets(viewimg, field_data, nnum, device):
    if field_data['uv_order'] != 'vu':
        raise ValueError(f"Unsupported uv_order: {field_data['uv_order']}")
    if field_data['offset_component_order'] != 'xy':
        raise ValueError(f"Unsupported offset_component_order: {field_data['offset_component_order']}")
    if field_data['block_axis_order'] != 'xy':
        raise ValueError(f"Unsupported block_axis_order: {field_data['block_axis_order']}")

    img = torch.from_numpy(viewimg).float().to(device)
    _, height, width = img.shape
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    shifts = build_field_shifts(field_data, height, width, device)
    for j, uv in enumerate(field_data['uvs']):
        shift_x = shifts[:, :, j, 0]
        shift_y = shifts[:, :, j, 1]
        wx = (xx - shift_x).clamp(0, width - 1)
        wy = (yy - shift_y).clamp(0, height - 1)
        grid = torch.stack((2.0 * wx / (width - 1) - 1.0, 2.0 * wy / (height - 1) - 1.0), dim=-1).unsqueeze(0)
        view_idx = int(uv[0]) * nnum + int(uv[1])
        warped = F.grid_sample(img[view_idx:view_idx + 1][None], grid, mode='bicubic', padding_mode='border', align_corners=True)
        img[view_idx:view_idx + 1] = warped[0, 0].clamp(0, 1)
    return img.cpu().numpy().clip(0, 1)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    raw_assets = validate_raw_calib_assets(config)
    preprocess_cfg = config['preprocess']
    extract_cfg = config['extract_options']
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
        apply_white_balance=extract_cfg['enable_white_balance'],
        apply_bad_pixel_mask=extract_cfg['enable_bad_pixel_mask'],
    )
    field_data = load_field_calibration(config) if extract_cfg['enable_field_offset'] else None
    center_assets = validate_center_calib_assets(config) if extract_cfg['export_projected_depth'] else None
    center_mat = loadmat(center_assets['calibration_mat'], variable_names=['T', 'K']) if center_assets is not None else None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for entry in config['paths']['real_sets']:
        dataset = real_set(config, entry['name'])
        dataset['output_dir'].mkdir(parents=True, exist_ok=True)
        for folder in sorted(dataset['input_root'].iterdir()):
            if not folder.is_dir():
                continue
            viewimg = preprocessor.process(folder, postfix=preprocess_cfg['input_postfix'])
            if field_data is not None:
                viewimg = apply_field_offsets(viewimg, field_data, preprocess_cfg['Nnum'], device)
            tif.imwrite(dataset['output_dir'] / f'{folder.name}_interp.tif', viewimg)

            if center_mat is not None:
                mpdat_files = sorted([path for path in folder.iterdir() if path.suffix.lower() == '.mpdat'])
                if mpdat_files:
                    _, depth, x, y = process_mpdat(mpdat_files[0])
                    mesh = mesh_gen(x, -y, depth)
                    vertices = mesh['vertices'] / 1e3
                    faces = mesh['faces']
                    depth_proj = mesh_depth_project(
                        vertices,
                        faces,
                        center_mat['K'],
                        center_mat['T'][:3, :3],
                        center_mat['T'][:3, 3:] / 1e3,
                        preprocess_cfg['crop_w'],
                        preprocess_cfg['crop_h'],
                    )
                    tif.imwrite(dataset['output_dir'] / f'{folder.name}_z_proj.tif', 1000 * depth_proj)
            logger.info(f'Processed real folder: {folder.name}')


if __name__ == '__main__':
    main()


