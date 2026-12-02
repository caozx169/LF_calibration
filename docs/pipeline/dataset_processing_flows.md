# Dataset Processing Flows

Last checked: 2026-06-06

This document records how the currently used datasets flow through the
LF calibration project. It is intended as input for future code simplification:
which stages are real production surfaces, which datasets are special cases,
what each stage writes, and who consumes those outputs.

Scope:
- Full or production-like datasets: `20251031`, `20251222`, `20260524`,
  `20260526`, `20260526_2`
- Attached input-only datasets: `20251109`
- White/reference-only dataset: `20251203`
- Probe/partial experiment: `20260604`

Recent rerun note:
- The 2026-06-06 reruns for `20260524`, `20260526`, and `20260526_2`
  overwrote production assets.
- No repo config was temporarily overridden by CLI flags for field/photo
  parameters. `20260526` uses the config-level `checkerboard.block_size =
  [768, 1024]`; `20260524` and `20260526_2` use the normalized default
  `[256, 256]`.
- Some MATLAB invocations were launched directly or with redirected logs to
  avoid Windows stdout/logging hangs, but the stage config and production paths
  remained the config-driven ones.

## Global Pipeline

The stable production dataflow is:

```
raw white exposures
  -> run_raw_calib.py
  -> raw_calib_assets/
       slope_map.tif
       bias_map.tif
       fits_map.tif
       full_img_mask.tif
       mla_centers_ideal.npy
  -> consumed by run_extract_prefield.py

raw checker / real / pointboard folders
  -> run_extract_prefield.py
  -> public pre-fieldoffset stacks:
       {set_output}/{sample}.tif
  -> consumed by:
       run_extract_depth_cache.py
       run_project_prefield_depths.py
       run_field_calib.py
       run_photometric_field_refine.py
       run_apply_fieldoffset.py

raw checker / real / pointboard folders
  -> run_extract_depth_cache.py
  -> private depth cache:
       depth_cache/{set}/{sample}.png
       depth_cache/{set}/{sample}_x.tif
       depth_cache/{set}/{sample}_y.tif
       depth_cache/{set}/{sample}_z.tif
  -> consumed by:
       run_center_calib.py  (checker png)
       run_project_prefield_depths.py  (x/y/z, when source=cache/auto)

checker prefield + depth/cache + raw calibration
  -> run_center_calib.py
  -> center_calib_assets/iniCamPose.mat
       T, K, P
       optional intrinsic_source provenance
  -> consumed by:
       run_project_prefield_depths.py
       run_field_calib.py

public prefield .tif + center calib + depth source
  -> run_project_prefield_depths.py
  -> public depth sidecar:
       {set_output}/{sample}_z_proj.tif
  -> consumed by:
       run_field_calib.py
       run_photometric_field_refine.py
       evaluate_fieldoffset_quality.py

checker public .tif + checker _z_proj.tif
  -> run_field_calib.py / MATLAB run_field_calibration.m
  -> field_calib_assets/
       field_stage_config.mat
       field_calibration.mat
       coef.mat
       diagnostics/
  -> consumed by:
       run_photometric_field_refine.py
       run_apply_fieldoffset.py
       evaluate_fieldoffset_quality.py

prefield .tif + _z_proj.tif + field_calibration.mat
  -> run_photometric_field_refine.py
  -> field_calib_assets/
       field_calibration_photometric.mat
       photometric_field_refine_summary.json
       diagnostics_compact/
  -> consumed by:
       run_apply_fieldoffset.py
       evaluate_fieldoffset_quality.py
       run_field_diagnostics.py  (optional standalone compact figures)

field_calibration.mat (+ optional field_calibration_photometric.mat)
  -> run_field_diagnostics.py
  -> field_calib_assets/diagnostics_compact/

prefield .tif + field_calibration_photometric.mat
  -> run_apply_fieldoffset.py
  -> post-fieldoffset public stack:
       {set_output}/{sample}_interp.tif
  -> consumed by:
       downstream LFdisp / real-data users
       visual QA / sample curation
```

Important asset boundaries:
- `.tif` is the pre-fieldoffset public stack.
- `_z_proj.tif` is a projected depth sidecar in the same pre-fieldoffset image
  coordinate system.
- `_interp.tif` is the post-fieldoffset stack.
- `depth_cache/*_x/_y/_z.tif` is private cache. It should not be treated as
  public dataset output.
- `run_apply_fieldoffset.py` defaults to `field_calibration_photometric.mat`
  when present; otherwise it falls back to `field_calibration.mat`.

## Dataset Overview

```
20251031
  full production config: configs/dataset_20251031.py
  includes 20251109 as real2
  uses 20251222 white and 20251222 K through intrinsic_source

20251109
  no independent config
  consumed as dataset_20251031.real2

20251203
  no production dataset config
  white/slope reference for mirror/flat-field analysis

20251222
  full production config: configs/dataset_20251222.py
  main 105 mm no-mirror reference for 1031 shared-K work

20260524
  full production config: configs/dataset_20260524.py
  small-sensor 50 mm dataset, includes checker2 and pointboard

20260526
  full production config: configs/dataset_20260526.py
  25 mm dataset, one checker source, full-frame field block

20260526_2
  full production config: configs/dataset_20260526_2.py
  50 mm dataset, one checker source, default block grid

20260604
  partial/probe config: configs/dataset_20260604.py
  selected checker + psf samples from tmp/raw_20260604_valid
  no field/photo/interp production asset
```

Current checked counts:

| Dataset | Config role | Checker public/z | Real or pointboard public/z/interp | Field/photo asset |
|---|---|---:|---:|---|
| `20251031` | full, with `20251109` as `real2` | checker `24/24`, checker2 `30/30` | real1 `32/32/32`, real2 `34/34/34` | yes / yes |
| `20251109` | input-only as `20251031.real2` | n/a | output under `20251031/noscan3/real2_remap` `34/34/34` | uses 20251031 assets |
| `20251203` | white/reference-only | n/a | n/a | no |
| `20251222` | full | checker `44/44`, checker2 `26/26` | real1 `107/107/107`, pointboard `37/36/37` | yes / yes |
| `20260524` | full | checker `27/27`, checker2 `22/22` | real1 `32/32/32`, pointboard `11/11/11` | yes / yes |
| `20260526` | full | checker `16/16` | real1 `12/12/12` | yes / yes |
| `20260526_2` | full | checker `32/32` | real1 `30/30/30` | yes / yes |
| `20260604` | partial probe | checker `14/0` | psf `23/23/0` | center only |

Count notation:
- Checker columns: `public .tif / _z_proj.tif`.
- Real/pointboard columns: `public .tif / _z_proj.tif / _interp.tif`.

## 20251031

Config:
- `configs/dataset_20251031.py`
- `dataset_name = "20251031"`
- `output_root = D:\BBNC\Dataset\20251031\noscan3`
- Raw calibration uses `E:\rawdata\20251222` / `E:\rawdata\20251222\white`.
- `center_calib.intrinsic_source = "dataset_20251222"`.
- Preprocess:
  - `Nnum = 9`
  - `view_spec = all`
  - `white_view_spec = circle3.5`
  - `crop = 768 x 1024`
  - `flip_h = True`
  - `flip_w = False`
  - `output_scale = 320`
  - `enable_highlight_processing = False`
- Checker:
  - `square_size = 20`
  - `center_focal_m = 105e-3`
  - `field_view_spec = circle3.5` -> 37 field views
  - `field_calib_sources = checkerboard + checkerboard2`
  - no explicit `block_size`, so default `[256, 256]` -> `4 x 3` block grid

Sets:
- `checkerboard`
  - raw input: `F:\20251031\checkboard`
  - output: `D:\BBNC\Dataset\20251031\noscan3\checkboard_remap`
  - current public/z: `24/24`
- `checkerboard2`
  - raw input: `F:\20251031\checkboard2`
  - output: `D:\BBNC\Dataset\20251031\noscan3\checkboard2_remap`
  - current public/z: `30/30`
- `real1`
  - raw input: `F:\20251031\real`
  - output: `D:\BBNC\Dataset\20251031\noscan3\real_remap`
  - current public/z/interp: `32/32/32`
- `real2`
  - raw input: `F:\20251109\real`
  - output: `D:\BBNC\Dataset\20251031\noscan3\real2_remap`
  - current public/z/interp: `34/34/34`

Flow:

```
20251222 white
  -> raw_calib_assets under 20251031/noscan3
  -> all 20251031/20251109 prefield extraction

F:\20251031\checkboard + F:\20251031\checkboard2
  -> checkboard_remap/*.tif + checkboard2_remap/*.tif
  -> depth cache + projected _z_proj.tif
  -> center calib
       MATLAB first, then transfer K from dataset_20251222
  -> field calib using checkerboard + checkerboard2
  -> field_calibration.mat + coef.mat
  -> photometric refine with checkerboard/checkerboard2/real1/real2
  -> field_calibration_photometric.mat

F:\20251031\real
  -> real_remap/*.tif
  -> real_remap/*_z_proj.tif
  -> consumed by photometric refine sample list for real1
  -> run_apply_fieldoffset.py
  -> real_remap/*_interp.tif

F:\20251109\real
  -> real2_remap/*.tif
  -> real2_remap/*_z_proj.tif
  -> consumed by photometric refine sample list for real2
  -> run_apply_fieldoffset.py
  -> real2_remap/*_interp.tif
```

Special notes:
- `20251031` and `20251109` share the same optical system with a mirror.
- Current production uses `20251222` white and `20251222` K, but uses
  `20251031`'s own checker observations and fieldoffset.
- Fieldoffset should not be replaced by `20251222` fieldoffset.
- Real sample lists:
  - `configs/sample_lists/20251031_real1_lambertian_strict.txt`
  - `configs/sample_lists/20251031_real2_lambertian_strict.txt`

## 20251109

There is no independent `dataset_20251109.py`.

Role:
- Input-only real capture attached to `dataset_20251031` as `real2`.
- It uses the `20251031` raw calibration, center calibration, field
  calibration, photometric calibration, and apply-fieldoffset routing.

Flow:

```
F:\20251109\real
  -> dataset_20251031 real2 prefield extraction
  -> D:\BBNC\Dataset\20251031\noscan3\real2_remap\*.tif
  -> projected depth sidecars:
       D:\BBNC\Dataset\20251031\noscan3\real2_remap\*_z_proj.tif
  -> optional photometric-refine samples through real2 sample list
  -> apply 20251031 field_calibration_photometric.mat
  -> D:\BBNC\Dataset\20251031\noscan3\real2_remap\*_interp.tif
```

For simplification:
- Do not model `20251109` as a separate calibration dataset unless a new config
  is introduced.
- It is a named real-set input under `20251031`.

## 20251203

There is no production `dataset_20251203.py`.

Role:
- White/slope reference for mirror and flat-field analysis.
- Used to compare mirror/no-mirror white behavior against `20251031` and
  `20251222`.
- Not consumed by the current production configs.

Observed paths:
- `E:\rawdata\20251203`
  - exists
  - contains 2 directories, 5 top-level `.tif`, and 2 `.npy`
- `E:\rawdata\20251203\sum`
  - exists
  - contains 20 `.tif`
- `D:\BBNC\Dataset\white_compare\20251203_sum`
  - exists
  - contains derived comparison assets

Flow:

```
E:\rawdata\20251203\sum
  -> archive/white_balance/white_1222_vs_1203_quick.py
  -> D:\BBNC\Dataset\white_compare\20251203_sum
       slope_map-like comparison assets
       centers / masks used by white comparison probes
  -> docs/pipeline/mirror_analysis.md and docs/pipeline/dataset_inventory.md conclusions
```

For simplification:
- Keep this outside the main dataset pipeline unless white-reference analysis
  is explicitly folded into production.
- It is not a source for current `run_center_calib.py`, `run_field_calib.py`,
  or `run_apply_fieldoffset.py`.

## 20251222

Config:
- `configs/dataset_20251222.py`
- `output_root = D:\BBNC\Dataset\20251222`
- Uses own white/raw calibration.
- Preprocess:
  - `Nnum = 9`
  - `view_spec = all`
  - `white_view_spec = circle3.5`
  - `crop = 768 x 1024`
  - `flip_h = True`
  - `flip_w = True`
  - `output_scale = 320`
  - `enable_highlight_processing = False`
- Checker:
  - `square_size = 25`
  - `center_focal_m = 105e-3`
  - `field_calib_sources = checkerboard + checkerboard2`
  - default block size `[256, 256]` -> `4 x 3` block grid

Sets:
- `checkerboard`
  - raw input: `E:\rawdata\20251222\checkboard`
  - output: `D:\BBNC\Dataset\20251222\checkboard_remap`
  - current public/z: `44/44`
- `checkerboard2`
  - raw input: `E:\rawdata\20251222\checkboard2`
  - output: `D:\BBNC\Dataset\20251222\checkboard2_remap`
  - current public/z: `26/26`
- `real1`
  - raw input: `E:\rawdata\20251222\real1`
  - output: `D:\BBNC\Dataset\20251222\real_remap`
  - current public/z/interp: `107/107/107`
- `pointboard`
  - raw input: `E:\rawdata\20251222\pointboard`
  - output: `D:\BBNC\Dataset\20251222\pointboard_remap`
  - current public/z/interp: `37/36/37`

Flow:

```
E:\rawdata\20251222\white
  -> run_raw_calib.py
  -> D:\BBNC\Dataset\20251222\raw_calib_assets

checkboard + checkboard2
  -> run_extract_prefield.py
  -> checkboard_remap/*.tif + checkboard2_remap/*.tif
  -> run_extract_depth_cache.py
  -> depth_cache/checkerboard + depth_cache/checkerboard2
  -> run_center_calib.py
  -> center_calib_assets/iniCamPose.mat
  -> run_project_prefield_depths.py
  -> *_z_proj.tif
  -> run_field_calib.py
  -> field_calibration.mat + coef.mat
  -> run_photometric_field_refine.py
  -> field_calibration_photometric.mat

pointboard
  -> run_extract_prefield.py
  -> pointboard_remap/*.tif
  -> run_project_prefield_depths.py
  -> pointboard_remap/*_z_proj.tif
  -> consumed by photometric refine and quality evaluation
  -> run_apply_fieldoffset.py
  -> pointboard_remap/*_interp.tif

real1
  -> run_extract_prefield.py
  -> real_remap/*.tif
  -> run_project_prefield_depths.py
  -> real_remap/*_z_proj.tif
  -> optional photometric samples through real1 strict list
  -> run_apply_fieldoffset.py
  -> real_remap/*_interp.tif
```

Special notes:
- `pointboard/00033` has a known depth-source gap: raw/pre-fieldoffset and
  `_interp.tif` can exist, but `_z_proj.tif` cannot be regenerated without a
  valid depth source. Treat this as a source-data exception, not a fieldoffset
  or projection-code regression.
- `20251222` is the shared-K source for `20251031`.
- Real sample list:
  - `configs/sample_lists/20251222_real1_lambertian_strict.txt`

## 20260524

Config:
- `configs/dataset_20260524.py`
- `output_root = D:\BBNC\Dataset\20260524`
- Uses own white/raw calibration.
- Small-sensor dataset:
  - `crop = 400 x 608`
  - `flip_h = False`
  - `flip_w = False`
  - normalized `output_scale = 350`
- Checker:
  - `square_size = 20`
  - `center_focal_m = 50e-3`
  - `pixel_size_m = 2.4e-6`
  - `field_calib_sources = checkerboard + checkerboard2`
  - default block size `[256, 256]` -> `3 x 2` block grid

Sets:
- `checkerboard`
  - raw input: `E:\rawdata\20260524\checker`
  - output: `D:\BBNC\Dataset\20260524\checker_remap`
  - current public/z: `27/27`
- `checkerboard2`
  - raw input: `E:\rawdata\20260524\checker2`
  - output: `D:\BBNC\Dataset\20260524\checker2_remap`
  - current public/z: `22/22`
- `real1`
  - raw input: `E:\rawdata\20260524\real`
  - output: `D:\BBNC\Dataset\20260524\real_remap`
  - current public/z/interp: `32/32/32`
- `pointboard`
  - raw input: `E:\rawdata\20260524\pointboard`
  - output: `D:\BBNC\Dataset\20260524\pointboard_remap`
  - current public/z/interp: `11/11/11`

Flow:

```
E:\rawdata\20260524\white\sum
  -> run_raw_calib.py
  -> D:\BBNC\Dataset\20260524\raw_calib_assets

checker + checker2
  -> prefield .tif
  -> depth cache
  -> center calib
  -> projected _z_proj.tif
  -> field calib
       block_size default [256,256]
       output shape 3 x 2 x 37 x 2
  -> photometric refine
       sets: checkerboard, checkerboard2, pointboard
  -> field_calibration_photometric.mat

pointboard
  -> prefield .tif
  -> _z_proj.tif
  -> photometric refine + fieldoffset quality
  -> apply fieldoffset
  -> pointboard_remap/*_interp.tif

real1
  -> prefield .tif
  -> _z_proj.tif
  -> apply fieldoffset
  -> real_remap/*_interp.tif
```

Recent production state:
- `field_calibration.mat` and `coef.mat`: 2026-06-06 00:55:31
- `field_calibration_photometric.mat`: 2026-06-06 00:56:19
- photometric loss: `0.034077681601 -> 0.032771829516`
- The 2026-06-06 apply step needed `real1` prefield `.tif` regenerated because
  the directory previously only had post-fieldoffset/intermediate sidecars.

## 20260526

Config:
- `configs/dataset_20260526.py`
- `output_root = D:\BBNC\Dataset\20260526`
- Uses own white/raw calibration.
- Preprocess:
  - `crop = 768 x 1024`
  - `flip_h = True`
  - `flip_w = True`
  - `output_scale = 320`
- Checker:
  - `square_size = 25`
  - `center_focal_m = 25e-3`
  - `field_calib_sources = checkerboard`
  - `depth_min = 500`
  - `depth_max = 1800`
  - explicit `block_size = [768, 1024]`

Sets:
- `checkerboard`
  - raw input: `E:\rawdata\20260526\checker`
  - output: `D:\BBNC\Dataset\20260526\checker_remap`
  - current public/z: `16/16`
- `real1`
  - raw input: `E:\rawdata\20260526\real`
  - output: `D:\BBNC\Dataset\20260526\real_remap`
  - current public/z/interp: `12/12/12`

Flow:

```
E:\rawdata\20260526\white\sum
  -> run_raw_calib.py
  -> D:\BBNC\Dataset\20260526\raw_calib_assets

checker
  -> prefield .tif
  -> depth cache
  -> center calib
  -> projected _z_proj.tif
  -> field calib
       explicit full-frame block [768,1024]
       output shape 1 x 1 x 37 x 2
  -> photometric refine
       sets: checkerboard
  -> field_calibration_photometric.mat

real1
  -> prefield .tif
  -> projected _z_proj.tif
  -> apply fieldoffset
  -> real_remap/*_interp.tif
```

Recent production state:
- `field_calibration.mat` and `coef.mat`: 2026-06-06 00:17:08
- `field_calibration_photometric.mat`: 2026-06-06 00:19:49
- photometric loss: `0.035400405526 -> 0.035026021302`

Simplification note:
- Keep `block_size = [768,1024]` as a real semantic config, not a one-off run
  parameter. Earlier 4x3 `20260526` assets were an accidental default-grid
  artifact.

## 20260526_2

Config:
- `configs/dataset_20260526_2.py`
- `output_root = D:\BBNC\Dataset\20260526_2`
- Uses own white/raw calibration.
- Preprocess:
  - `crop = 768 x 1024`
  - `flip_h = True`
  - `flip_w = True`
  - `output_scale = 320`
- Checker:
  - `square_size = 25`
  - `center_focal_m = 50e-3`
  - `field_calib_sources = checkerboard`
  - `depth_min = 500`
  - `depth_max = 1800`
  - no explicit `block_size`, so default `[256, 256]` -> `4 x 3` block grid

Sets:
- `checkerboard`
  - raw input: `E:\rawdata\20260526_2\checker`
  - output: `D:\BBNC\Dataset\20260526_2\checker_remap`
  - current public/z: `32/32`
- `real1`
  - raw input: `E:\rawdata\20260526_2\real`
  - output: `D:\BBNC\Dataset\20260526_2\real_remap`
  - current public/z/interp: `30/30/30`
  - raw input has dirs `00001` through `00031`; current remap output omits
    `00023`

Flow:

```
E:\rawdata\20260526_2\white\sum
  -> run_raw_calib.py
  -> D:\BBNC\Dataset\20260526_2\raw_calib_assets

checker
  -> prefield .tif
  -> depth cache
  -> center calib
  -> projected _z_proj.tif
  -> field calib
       default block [256,256]
       output shape 4 x 3 x 37 x 2
  -> photometric refine
       sets: checkerboard
  -> field_calibration_photometric.mat

real1
  -> prefield .tif
  -> projected _z_proj.tif
  -> apply fieldoffset
  -> real_remap/*_interp.tif
```

Recent production state:
- `field_calibration.mat` and `coef.mat`: 2026-06-06 05:23:16
- `field_calibration_photometric.mat`: 2026-06-06 05:28:50
- photometric loss: `0.029042890295 -> 0.028312312439`
- `real_remap` currently contains `00001`-`00022` and `00024`-`00031`.
  The raw folder `00023` exists, but current remap/projection/interp outputs do
  not. Treat it as a current production coverage gap unless rerun/debug shows a
  specific intentional exclusion.

## 20260604

Config:
- `configs/dataset_20260604.py`
- `dataset_name = "20260604"`
- `output_root = D:\BBNC\Dataset\20260604`
- This is a partial/probe setup, not a full production dataset.
- It reuses `20260526_2` raw calibration assets:
  - `raw_calib.data_dir = E:\rawdata\20260526_2`
  - `raw_calib.sum_dir = E:\rawdata\20260526_2\white\sum`
  - `raw_calib.asset_dir = D:\BBNC\Dataset\20260526_2\raw_calib_assets`

Sets:
- Runtime path mapping note: historical `tmp/` paths below map via `configs.contracts.resolve_runtime_path` to local untracked `scratch/` (non-calibration `tmp/...` such as `scratch/raw_20260604_valid`, `scratch/agy_real_visual_qa`) or `runs/` (`tmp/calibration/...`, `tmp/mer3_7x7_...`).
- `checkerboard`
  - input: `D:\BBNC\LF_calibration_v2\tmp\raw_20260604_valid\checker` (mapped to `scratch/raw_20260604_valid/checker`)
  - output: `D:\BBNC\Dataset\20260604\checker_remap`
  - current public/z: `14/0`
- `psf`
  - input: `D:\BBNC\LF_calibration_v2\tmp\raw_20260604_valid\psf` (mapped to `scratch/raw_20260604_valid/psf`)
  - output: `D:\BBNC\Dataset\20260604\psf_remap`
  - current public/z/interp: `23/23/0`

Flow:

```
20260526_2 raw_calib_assets
  -> reused directly by dataset_20260604

tmp/raw_20260604_valid/checker  (local scratch/raw_20260604_valid/checker)
  -> run_extract_prefield.py
  -> D:\BBNC\Dataset\20260604\checker_remap\*.tif
  -> run_extract_depth_cache.py
  -> depth cache for checker
  -> run_center_calib.py
  -> D:\BBNC\Dataset\20260604\center_calib_assets\iniCamPose.mat

tmp/raw_20260604_valid/psf  (local scratch/raw_20260604_valid/psf)
  -> run_extract_prefield.py
  -> D:\BBNC\Dataset\20260604\psf_remap\*.tif
  -> run_extract_depth_cache.py
  -> depth cache for psf
  -> run_project_prefield_depths.py --source cache
  -> D:\BBNC\Dataset\20260604\psf_remap\*_z_proj.tif
```

Current state:
- `center_calib_assets/iniCamPose.mat` exists.
- `field_calib_assets/field_calibration.mat` does not exist.
- `field_calib_assets/field_calibration_photometric.mat` does not exist.
- No `*_interp.tif` was generated for `psf`.

Simplification note:
- `20260604` should not force the main production path to support a complete
  field/photo/apply workflow. It is best treated as a probe that uses the
  shared prefield/depth-cache/projection/center-calib surfaces.

## Cross-Dataset Consumers

Downstream consumers seen in this project:

```
*_interp.tif + *_z_proj.tif + iniCamPose.mat + coef.mat
  -> A1002 / A1003 compare uploads
  -> LFdisp / realdata folders
  -> visual QA manifests under tmp/agy_real_visual_qa (local scratch/agy_real_visual_qa)

field_calibration.mat + field_calibration_photometric.mat
  -> field diagnostics (pipelines/run_field_diagnostics.py)
  -> quality checks
  -> future calibration comparisons

photometric_field_refine_summary.json
  -> run freshness checks
  -> loss and sample-source audit

docs/pipeline/dataset_inventory.md + docs/pipeline/mirror_analysis.md
  -> human-readable hardware/data interpretation
```

## Simplification Boundaries

Likely safe simplification targets:
- Treat `run_checkerboard_preprocess.py` and `run_real_extract.py` as legacy
  wrappers; the real surfaces are `run_extract_prefield.py` and
  `run_apply_fieldoffset.py`.
- Keep one resolver for checkerboard/real set outputs. Current code already
  moves in that direction with `resolve_set()` and `resolve_set_public_dir()`.
- Keep projection enumeration tied to public `.tif` stacks, not private cache
  files.
- Keep photometric refinement as `corner init + photometric residual delta`,
  not a separate independent fieldoffset definition.

Do not simplify away these distinctions without replacing them explicitly:
- `.tif` vs `_interp.tif`
- public `_z_proj.tif` vs private depth cache `_x/_y/_z.tif`
- center calibration K transfer vs fieldoffset reuse
- `20251109` as `20251031.real2`
- `20251203` as white-reference analysis, not a full dataset
- `20260604` as a probe/partial dataset
