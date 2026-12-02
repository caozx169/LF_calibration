# File-bound LF camera observations, 2026-09-30

The authoritative merged input is `camera_observations.json`: 27 dataset entries and 560 primary-set LF observations. Every primary observation has a source file, actual image domain, TIFF page, a unique `slKey`, an explicit finite mask, and board-point order. This export fits no K/D, pose, disparity, or field model and does not modify production calibration MAT files.

## Numerical conventions

- Pixels are MATLAB **1-based [x,y]**. MATLAB detections are unchanged. OpenCV SB detections are converted from zero-based row-major grid order to y-fast MATLAB board order, then shifted by **+1 in both coordinates**.
- `camera.worldPointsXY` preserves the saved `cameraParameters.WorldPoints` order, or uses the explicitly documented current config for 1031/0319. Append Z=0. Grid order is x-major/y-fast; it must not be replaced by row-major meshgrid flattening.
- `detectedKeypoints` is the authoritative per-corner finite mask. Partial detections retain the full known grid with missing points. Detections returning a different unknown subgrid are not silently inserted into the full board.
- Historical K has the same MATLAB pixel convention. When converting to OpenCV zero-based pixels, subtract one from both image points and K principal point. Keeping both in the MATLAB convention also remains internally consistent.
- `nominalSquareSizeMm` is the historical LF/config nominal, **not a physical metrology result**. `hasIndependentNominalSquare` means the nominal did not come from SL fitting; it does not certify that the historical number was correct. In particular 20241025=15 mm and 20241126=40 mm conflict with the independent SL results reported by the main task. Those remain asset diagnostics, not ordinary accuracy scores.
- SL cache XYZ is not exported or altered here. Pair by explicit `slKey`; do not infer it from the camera stage directory.

## Final arrays and provenance

Each dataset's `numericNPZ` points to `camera_observations_final_<dataset>.npz`. Fields include `image_points_matlab_xy_PNx2`, `detected_mask_PN`, `world_points_board_xyz_mm`, `source_files`, `sl_keys`, actual image size, and stored K/D where available. P order equals the current JSON pose order. The referenced `numericMat` files are earlier MATLAB export snapshots; they may omit later SB additions. Use final JSON/NPZ for comparison.

`camera_observations_opencv_recovery.json` records the 106 attempted fixed-grid LF detections and 70 successes. The SB detector uses only LF intensities and saved LF board topology; no SL coordinates, depth, fitting residual, or spacing selects a detection. A later 0514 MATLAB refinement replaced that dataset with 10 exact matches to its saved observations.

0604's 14 directly re-detected files match the 14 saved poses with exactly zero maximum coordinate difference; the filenames are 00001 through 00013, then 00015. 1031 and 0319 have no verified stored cameraParameters K/D; `hasVerifiedStoredIntrinsics=false` prevents treating a borrowed or absent calibration as a stored-K diagnostic.

0319 uses the actual **407x609** TIFF domain, despite the config crop declaring 768x1024. 0524 uses 400x608. Historical odd 5-/13-page chosen-view stacks do not automatically imply a known center page: the exporter uses the corresponding original 81-page raw LF center, page 41. The 9-page legacy selection's center page 5 is grounded in `LF_calibration/main.m` and `script/extractview.m`.

## Data that must remain separate

- Modern `secondaryObservations` retain the second board group's full-grid observations but have no assigned physical spacing. 0319/0524 secondary groups must not inherit the primary's 20 mm nominal; current SL results suggest a different physical board.
- Legacy auxiliary sets remain separate when board scale or camera/rig continuity is unverified, including 0802's different `checkboard_pose*` groups.
- `camera_observations_unbound_early.json` retains original pixels for 40925 root JPGs, its separate `gray` JPGs, and all three pages of 41120 TIFFs. No physical spacing or central-page identity is assigned. 41120 has only one observed SL pairing candidate.
- `camera_observations_unbound_real.json` retains observations from 41013's 41 raw LF real images and 41202's 9 cache-matched LF real images. They are not added to the 560 primary records. At least 41013/real/1 is a **scene mismatch**: LF shows four random-texture panels while same-stem SL shows a pure checkerboard. The same-stem rule is therefore invalid for that set without recovering its actual mapping. 41202/real/01 is the same lion/object scene in both cameras, but its background board is heavily occluded and its independent physical spacing is unresolved.
- `real_pair_domain_preview.png`, `unbound_early_domains.png`, and the 1025/1126 board previews preserve the visual evidence. The 1025/1126 plates show `GP290 12*9`; no explicit 20 mm inscription was recovered.

## Reproduction order

1. MATLAB `export_all_sl_camera_observations` creates the seven modern datasets.
2. MATLAB `export_legacy_sl_camera_observations(outputDir,'recent')`, then the `'historical'` group, adds the five and fifteen historical datasets.
3. Python (conda soap) `recover_lf_observation_fallbacks.py` adds missed fixed-grid observations and writes final NPZs. The source now uses the proven 0.45 MATLAB corner metric for 0820 and 0514.
4. MATLAB `export_unbound_early_observations` and its `'real'` group create separate, unscaled evidence only.

The exporter scripts live in `scripts/calibration_validation/`. The main task owns paired-extrinsic comparison and native-SL checking; none of those scripts or canonical calibration assets were modified by this export work.
