# Asset Contracts

This project uses Python for orchestration and MATLAB for two calibration stages.

## Raw Calibration Assets
- `slope_map.tif`
- `bias_map.tif`
- `fits_map.tif`
- `full_img_mask.tif`
- `mla_centers_ideal.npy`

## Center Calibration Assets
- `iniCamPose.mat`
- required keys: `T`, `K`, `P`

## Field Calibration Assets
- `field_calibration.mat`
- required keys:
  - `fielda`, `fieldb`, `fieldc`
  - `fieldoffset`
  - `uvs`, `uv_offsets`
  - `uv_index_base`
  - `uv_order`
  - `offset_component_order`
  - `block_axis_order`
  - `block_size`
  - `image_size`

## Cross-Language Conventions
- `uvs` are stored in `(v, u)` order.
- `uv_index_base = 1` means MATLAB-style indexing; Python consumers must convert to zero-based before indexing view stacks.
- `fieldoffset(..., 1)` is `dx` and `fieldoffset(..., 2)` is `dy`.
- `block_axis_order = "xy"` means `fieldoffset(blockX, blockY, view, component)`.
