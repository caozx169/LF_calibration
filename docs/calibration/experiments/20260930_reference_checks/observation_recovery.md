# Saved camera observations: export and identity verification

Generated 2026-09-30 by [export_camera_observations.m](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/e02_reference_checks/export_camera_observations.m). This output is a recovery of saved observations, not a new calibration or an accuracy evaluation. Canonical assets were not changed. One authorized image (`20251222/checkboard_remap/00028.tif`, TIFF page 41) was re-detected solely to prove its pose ID.

## Outputs and reader interface

- `camera_observations.json`: six dataset records under `datasets`; select by `dataset`, not list position.
- `camera_observations_<dataset>.mat`: ordinary numeric MATLAB v7 files readable by SciPy; preserves full field arrays without MATLAB camera-object decoding.
- JSON nonfinite numbers are `null`; load numeric point arrays with float conversion, then use the detection mask and `isfinite`.

Each JSON dataset has:

| Field | Meaning |
|---|---|
| `savedK`, `savedSLReferenceToLF` | The currently saved runtime center matrix and structure-light-reference transform |
| `camera.K/radialDistortion/tangentialDistortion` | Intrinsics belonging to the saved MATLAB `camParams` object; do not assume these equal a later transferred runtime K |
| `camera.worldPointsXY/worldUnits` | Exact board coordinates and units used by that object |
| `observationRecovery` | Numerical evidence deciding between `ReprojectedPoints ± ReprojectionErrors` |
| `poses[].poseIndex1Based` | Original camera-object pose ordering, preserved exactly |
| `poses[].sourceFile/sourceMappingStatus` | Confirmed source identity and evidence method; empty means unconfirmed |
| `poses[].imagePointsMatlabXY/detectedKeypoints` | Recovered original 2D array and valid-corner mask |
| `poses[].worldCornerIndices1Based` | Row indices into saved `worldPointsXY`; retain these when filtering |
| `poses[].boardToLFColumnVectorA` | Saved rigid pose; `X_lf = A[:3,:3] @ X_board + A[:3,3]` |
| `poses[].boardPointsInLFmm` | Board points transformed using the saved pose; useful for checking recovery, not independent PnP evidence |
| `poses[].SLRows1Based` | Rows of saved `camCoord/pcCoord` matched uniquely to this recovered pose |
| `field.verifiedFrameMapping` | Only numerically proved complete-board segments and source filenames |
| `field.unresolvedRows1Based` | Inclusive remaining concatenated row range; empty if fully recovered |
| `currentEnumerationOrderCandidate` | Explicitly conditional mapping from today's filename order; not promoted to confirmed identities |

Main numeric MAT arrays:

| Array | Shape / convention |
|---|---|
| `recovered_observed_points_matlab_xy` | `N × 2 × P`, corner, `(x,y)`, pose |
| `detected_keypoints_mask` | `N × P`, logical |
| `world_points_board_xyz_mm` | `N × 3`, saved WorldPoints plus zero Z |
| `board_to_lf_A` | `4 × 4 × P`, column-vector convention verified against MATLAB `transformPointsForward` |
| `sl_image_points_matlab_xy` / `sl_reference_points_mm` | Saved `camCoord` / `pcCoord`, same row pairing |
| `sl_to_pose_index_1based` / `sl_to_board_corner_index_1based` | Exact unique association; zero means unresolved |
| `sl_to_observation_exact_match_multiplicity` | Confirms unique rather than ambiguous coincident matches |
| `field_impts2d_valid_Nx2xV_matlab_xy` | Original concatenated field observations, no guessed frame reshape |
| `field_depths_valid_mm` | Original depth values sampled from projected SL sidecars at field center corners |
| `field_center_points_matlab_xy` | Center view extracted using the stored zero `uv_offsets` row |
| `field_to_pose_index_1based` / `field_to_board_corner_index_1based` | Exact unique associations where available; zero means unresolved |
| `field_files_path/field_valid_files/field_valid_files_path` | Original file lists and validity masks, preserved |
| `field_viewidxs_saved/field_uv_index_base/field_uv_offsets_vu` | Original view IDs, explicit stored base, `(dv,du)` offsets |

## Verified recovery

| Batch | Poses recovered | Confirmed filenames | SL correspondences uniquely matched | Remaining limitation |
|---|---:|---:|---:|---|
| 1031 / noscan3 | 0 | 0 | Not attempted | Current center MAT has no `camParams`; saved SL points and whole field arrays exported |
| 1222 | 44 | 44 | 3608 / 3608 | Pose 26 has 79 valid corners; partial second-board field rows still lack boundaries |
| 0524 | 27 | 27 | 2376 / 2376 | Partial second-board field rows still lack boundaries |
| 0526 | 16 | 16 | 704 / 704 | Only eight poses have saved SL correspondences |
| 0526_2 | 32 | 32 | 1408 / 1408 | Only sixteen poses have saved SL correspondences |
| 0604 | 14 | 0 | 176 / 176 | No field MAT; today's 14 filenames are only ordering candidates, not identity proof |

For all five camera objects, the correct recovery is **`observed = ReprojectedPoints - ReprojectionErrors`**. Every saved SL-side `camCoord` matches that recovered set at exactly 0 px distance and with multiplicity one; the plus candidate gives zero exact matches at tolerance `1e-6` px. Thus the sign is empirically established from the saved data.

For 1222, the first 3784 field rows form 43 complete 88-corner runs, each uniquely matching one recovered pose with zero coordinate difference. All 43 runs cover the entire first source-directory group in the saved field file list; this validates the filename association without dividing the total 5092 rows into guessed 88-point frames. The remaining field rows 3785–5092 belong to 18 accepted second-board files but their individual counts were not saved. They remain unresolved.

The one remaining 1222 pose (26) was checked against `00028.tif` by the original `im2double`, `[0,1]` clip, gamma `1/2.2`, and `detectCheckerboardPoints(..., 'MinCornerMetric', 0.1)` operation. The result is `88 × 2`, boardSize `[9,12]`, 79 valid points. Both finite mask and all finite values match the recovered pose exactly (maximum absolute difference 0 px). It is therefore confirmed rather than assigned by exclusion.

1222 saved SL correspondence rows exist for 41 poses; poses 1 (`00002`), 5 (`00007`), and 26 (`00028`) have no saved SL rows. This does not establish that their raw MPDAT cannot provide new SL observations.

## Safe board/PnP construction

1. Take `world_points_board_xyz_mm` exactly as exported. For 1222 its X values are 0,25,…,250 mm and Y values 0,25,…,175 mm; order varies Y through eight rows first, then advances X. Do not regenerate a row-major 11-by-8 array by assumption.
2. For each pose use `detected_keypoints_mask[:,pose] & isfinite(imagePoints).all(axis=1)`, applying the **same indices** to world and image points.
3. Pose 26 lacks world-corner IDs **65,73,78,79,80,81,86,87,88** (1 based). Filtering these is safe because the camera object retains exact correspondence IDs. This differs from the partial field concatenation, where per-frame boundaries and board origin/index mapping were discarded.
4. For a new independent PnP/SL comparison, refit K/D on only the chosen LF training poses and solve each evaluation pose using its own 2D/world correspondences. The saved pose-transformed points are a recovery sanity check, not a substitute for independent PnP.
5. Original image pixels are in the MATLAB convention. If using zero-based OpenCV coordinates, deliberately convert image x/y and the corresponding K principal point together; never shift one alone. Array indices, TIFF pages and view IDs are separate conventions.
6. All association indices here are **1 based**; subtract one only when indexing Python arrays. A zero association is unresolved, not Python index -1.
7. The saved SL reference is `[SDK X, -SDK Y, 1500-SDK Z]` in mm. A raw SDK cloud needs this transform before applying saved T, or an algebraically composed native-coordinate T.

## Verification performed

- Loaded all six numeric exports using conda `soap` SciPy; asserted dimensions, unique exact SL associations and every verified field-run point identity.
- Checked saved rigid-pose A matrices against MATLAB `transformPointsForward` at <1e-9 mm numerical tolerance.
- Verified the one image re-detection at exactly 0 px and identical missing-corner mask.
- No original field frame counts were invented; current directory order is explicitly marked conditional where observation proof is absent.

Run again with:

```powershell
& 'C:\Program Files\MATLAB\R2024a\bin\matlab.exe' -batch "addpath('D:\BBNC\LF_calibration_v2\scripts\calibration_validation'); export_camera_observations;"
```

This command overwrites only the exports in this staging folder and repeats the single identity check; it does not overwrite the source MATs or fit calibration parameters.
