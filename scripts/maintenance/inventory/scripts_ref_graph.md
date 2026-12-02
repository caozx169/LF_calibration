# Repository Script Reference Graph (`D:\BBNC\LF_calibration_v2_refactor` + `d:\BBNC\LF_calibration_v2` 12/01-02)

Generated from AST import analysis, relative/module path scanning, and cross-repo inspection of `d:\BBNC\LF_calibration_v2` (`motorized_rig_manual.md` + 16 untracked 12/01-02 `scripts/tools/` files).

## 1. Inventory & Classification Summary

- Total files under `scripts/`: **353** (`348` tracked + `5` untracked `.pyc`)
- `ACTIVE_KEEP`: **180**
- `RENAME_OR_MOVE`: **20**
- `ARCHIVE_LEGACY`: **134**
- `DELETE_REDUNDANT`: **19**

| Subdir :: Classification | Count |
|---|---:|
| `.::ACTIVE_KEEP` | 1 |
| `__pycache__::DELETE_REDUNDANT` | 1 |
| `calibration_validation::ACTIVE_KEEP` | 165 |
| `calibration_validation::ARCHIVE_LEGACY` | 11 |
| `calibration_validation::DELETE_REDUNDANT` | 5 |
| `hooks::ACTIVE_KEEP` | 1 |
| `launchers::ARCHIVE_LEGACY` | 2 |
| `launchers::DELETE_REDUNDANT` | 1 |
| `tools::ACTIVE_KEEP` | 13 |
| `tools::ARCHIVE_LEGACY` | 121 |
| `tools::DELETE_REDUNDANT` | 12 |
| `tools::RENAME_OR_MOVE` | 20 |

## 2. Critical Cross-Repo Contracts (12/01-02 Main Repo -> `5d6effd` Scripts)

These `5d6effd` modules are directly imported by the 16 untracked 12/01-02 scripts in `d:\BBNC\LF_calibration_v2\scripts\tools\` or linked from `docs/calibration/motorized_rig_manual.md` / `AGENTS.md` (R2 backward-compatibility boundary):

| `5d6effd` Target | 12/01-02 Callers / Docs | Edge Kind | Contract Notes |
|---|---|---|---|
| `scripts/calibration_validation/common/corner_correction_family.py` (`ACTIVE_KEEP`) | `docs/calibration/changelog.md` (rel_path), `docs/calibration/errata.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/common/sl_sampling_residual_attribution.py` (`ACTIVE_KEEP`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/doc_state_check.py` (`ACTIVE_KEEP`) | `AGENTS.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/e29_sl_native_residual_all_history/sl_native_residual_all_history.py` (`ACTIVE_KEEP`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/errata_check.py` (`ACTIVE_KEEP`) | `AGENTS.md` (rel_path), `docs/calibration/errata.md` (rel_path), `docs/calibration/registry/errata.yaml` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/misc/validate_historical_delivery.py` (`ACTIVE_KEEP`) | `docs/calibration/registry/views/validation.json` (filename) | cross-repo | Keep path or provide shim |
| `scripts/calibration_validation/registry_check.py` (`ACTIVE_KEEP`) | `AGENTS.md` (rel_path), `docs/calibration/registry/views/claims.md` (rel_path), `docs/calibration/registry/views/cross_hardware_nominal.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/hooks/pre-commit` (`ACTIVE_KEEP`) | `AGENTS.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/analyze_13x13_white_mixing.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/analyze_focus_zoom_scan_mp.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/analyze_mer3_angular_mixing.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/tools/analyze_mer3_disparity_geometry.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/analyze_mer3_mla_surface.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/tools/calibrate_13x13_degradation_operator.py` (`ACTIVE_KEEP`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/tools/calibrate_mer3_centers_ideal.py` (`RENAME_OR_MOVE`) | `docs/calibration/errata.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/calibrate_rig_limits.py` (`ACTIVE_KEEP`) | `AGENTS.md` (rel_path), `docs/calibration/motorized_rig_manual.md` (rel_path), `scripts/tools/capture_pupil_edge_sweep.py` (python_import+ast_import) | cross-repo | Keep path or provide shim |
| `scripts/tools/diagnose_13x13_crosstalk.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/eval_4f_100m.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/inspect_mer3_hot_pixels.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (filename) | cross-repo | Keep path or provide shim |
| `scripts/tools/lf_lidar_viewer.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path), `scripts/tools/b1_9x9_ranging_viewer.py` (python_import+ast_import), `scripts/tools/lf_fast_station_viewer.py` (python_import+ast_import) | cross-repo | Keep path or provide shim |
| `scripts/tools/lf_wide_angle_estimator.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/mars_white_timeseries_viewer.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/measure_mer3_fnumber_blur_growth.py` (`ARCHIVE_LEGACY`) | `docs/calibration/errata.md` (rel_path) | cross-repo | Keep path or provide shim |
| `scripts/tools/rig_control.py` (`ACTIVE_KEEP`) | `docs/calibration/motorized_rig_manual.md` (rel_path), `scripts/tools/capture_dark_and_leak_check.py` (python_import+ast_import), `scripts/tools/capture_pupil_cards.py` (python_import+ast_import), `scripts/tools/capture_pupil_edge_sweep.py` (python_import+ast_import), `scripts/tools/capture_rgb_pupil_white.py` (python_import+ast_import), `scripts/tools/lf_fast_station_viewer.py` (python_import+ast_import), `scripts/tools/lf_turbulence_viewer.py` (python_import+ast_import), `scripts/tools/pupil_cards_viewer.py` (python_import+ast_import) | cross-repo | Keep path or provide shim |

## 3. Automated Tests & Hooks -> `scripts/`

| Caller | Target Script | Edge Kind | Classification |
|---|---|---|---|
| `scripts/hooks/pre-commit` | `scripts/calibration_validation/doc_state_check.py` | `rel_path` | `ACTIVE_KEEP` |
| `scripts/hooks/pre-commit` | `scripts/calibration_validation/errata_check.py` | `rel_path` | `ACTIVE_KEEP` |
| `scripts/hooks/pre-commit` | `scripts/calibration_validation/registry_check.py` | `rel_path` | `ACTIVE_KEEP` |
| `tests/test_mer3_white_timeseries_capture.py` | `scripts/tools/capture_mer3_white_timeseries.py` | `ast_import` | `RENAME_OR_MOVE` |
| `tests/test_mer3_remap_adapter.py` | `scripts/tools/decode_mer3_subaperture.py` | `full_module, ast_import` | `RENAME_OR_MOVE` |
| `tests/test_online_interp_preprocess.py` | `scripts/tools/online_interp_preprocess.py` | `full_module, ast_import` | `RENAME_OR_MOVE` |

Note: `algorithms/`, `pipelines/`, and `configs/` have **0** incoming imports from `scripts/`. Dependency flows strictly one way: `scripts/` -> `algorithms/` / `pipelines/` / `configs/`.

## 4. `scripts/` -> `algorithms/` / `pipelines/` / `configs/` / Hardware SDKs

| Script | Outgoing Core / Hardware Imports | Classification |
|---|---|---|
| `scripts/tools/analyze_galaxy_exposure_stack.py` | `algorithms.raw_calib (level=0)` | `ARCHIVE_LEGACY` |
| `scripts/tools/calibrate_mer3_centers_ideal.py` | `algorithms.raw_calib.mla_calibration (level=0)` | `RENAME_OR_MOVE` |
| `scripts/tools/calibrate_rig_limits.py` | `gxipy` | `ACTIVE_KEEP` |
| `scripts/tools/capture_circle_exposure_sequence.py` | `gxipy` | `ARCHIVE_LEGACY` |
| `scripts/tools/capture_circle_live_once.py` | `gxipy` | `ARCHIVE_LEGACY` |
| `scripts/tools/capture_galaxy_exposure_stack.py` | `gxipy, gxipy.gxidef (level=0)` | `ARCHIVE_LEGACY` |
| `scripts/tools/capture_mer3_white_timeseries.py` | `gxipy` | `RENAME_OR_MOVE` |
| `scripts/tools/capture_white_matrix.py` | `gxipy` | `RENAME_OR_MOVE` |
| `scripts/tools/check_20250802_scene_transfer.py` | `algorithms.preprocess.no_scan_preprocess (level=0)` | `ARCHIVE_LEGACY` |
| `scripts/tools/circle_depth_viewer.py` | `gxipy` | `ARCHIVE_LEGACY` |
| `scripts/tools/decode_mer3_subaperture.py` | `algorithms.preprocess.view_sampling (level=0)` | `RENAME_OR_MOVE` |
| `scripts/tools/fov_lidar_viewer.py` | `gxipy` | `RENAME_OR_MOVE` |
| `scripts/tools/lf_lidar_viewer.py` | `gxipy` | `ACTIVE_KEEP` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `gxipy` | `ACTIVE_KEEP` |
| `scripts/tools/recalib_1031_with_1222_intrinsics.py` | `algorithms.depth_projection.project_depth (level=0)` | `ARCHIVE_LEGACY` |
| `scripts/tools/run_semantic_mask_pilot.py` | `configs.contracts (level=0)` | `ARCHIVE_LEGACY` |

## 5. `docs/calibration/evidence/` -> `scripts/tools/` (Snapshots & Live Imports)

| Evidence File | `scripts/tools/` Target | Edge Kind |
|---|---|---|
| `docs/calibration/evidence/20261021_13x13_white_mixing/MANIFEST.json` | `scripts/tools/analyze_13x13_white_mixing.py` | `rel_path` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/brief.md` | `scripts/tools/analyze_mer3_angular_mixing.py` | `rel_path` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/transcript.md` | `scripts/tools/analyze_mer3_angular_mixing.py` | `rel_path` |
| `docs/calibration/evidence/20261022_13x13_mla_reanalysis/MANIFEST.json` | `scripts/tools/audit_13x13_existing_evidence.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/MANIFEST.json` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_as_run_for_v4_fits.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_before_profile_fix.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_exported_banks.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_nrays.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_pupil_scale_ray_sets.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_synth_truth_rays.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/check_white_reference.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/diag_profile_update.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/plot_fit_profiles.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/probe_floor.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/run_v4_fits.sh` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/run_v4_postfit.sh` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/sens_32344_no_disc_sample_saturated.py` | `scripts/tools/calibrate_13x13_degradation_operator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/raw_domain_mle_core_snapshot_4ceece31.py` | `scripts/tools/calibrate_13x13_forward_model.py` | `filename` |
| `docs/calibration/evidence/20261113_20250802_capture_mapping/scene_transfer/summary.json` | `scripts/tools/check_20250802_scene_transfer.py` | `filename` |
| `docs/calibration/evidence/20261127_4f_3focus_100m/review_62sol_xhigh.md` | `scripts/tools/diagnose_13x13_crosstalk.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_as_run_for_v4_fits.py` | `scripts/tools/eval_100m_forward_mle.py` | `filename` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_before_profile_fix.py` | `scripts/tools/eval_100m_forward_mle.py` | `filename` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_as_run_for_v4_fits.py` | `scripts/tools/extract_100m_raw_roi_cache.py` | `filename` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_before_profile_fix.py` | `scripts/tools/extract_100m_raw_roi_cache.py` | `filename` |
| `docs/calibration/evidence/20261126_circle_lidar/benchmark_nonneural_p16.py` | `scripts/tools/lf_wide_angle_estimator.py` | `python_import, ast_import` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/brief.md` | `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `rel_path` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/transcript.md` | `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `rel_path` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/brief.md` | `scripts/tools/measure_mer3_fnumber_percell.py` | `rel_path` |
| `docs/calibration/evidence/mer3_20261110_fnumber_gap/review_kimi/transcript.md` | `scripts/tools/measure_mer3_fnumber_percell.py` | `rel_path` |
| `docs/calibration/evidence/20261021_centroid_field_loao/MANIFEST.json` | `scripts/tools/probe_centroid_field_loao.py` | `rel_path` |
| `docs/calibration/evidence/20261021_circle_centroid_longrange/MANIFEST.json` | `scripts/tools/probe_circle_centroid_longrange.py` | `rel_path` |
| `docs/calibration/evidence/20261021_circle_centroid_p1/MANIFEST.json` | `scripts/tools/probe_circle_centroid_p1.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/MANIFEST.json` | `scripts/tools/raw_domain_mle_core.py` | `filename` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_as_run_for_v4_fits.py` | `scripts/tools/raw_domain_mle_core.py` | `filename, python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/calibrate_13x13_degradation_operator_before_profile_fix.py` | `scripts/tools/raw_domain_mle_core.py` | `filename, python_import, ast_import` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/MANIFEST.json` | `scripts/tools/summarize_13x13_degradation_operator.py` | `rel_path` |
| `docs/calibration/evidence/20261129_13x13_degradation_operator/scripts/run_v4_postfit.sh` | `scripts/tools/summarize_13x13_degradation_operator.py` | `rel_path` |

## 6. Intra-`scripts/tools/` Import Graph (AST Verified)

| Source Script | Imported `scripts/tools/` Target | Target Classification |
|---|---|---|
| `scripts/tools/probe_circle_centroid_longrange.py` | `scripts/tools/analyze_13x13_white_mixing.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/mla13_reanalysis/white_ratio.py` | `scripts/tools/analyze_13x13_white_mixing.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_13x13_white_mixing.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_20261020_recalibration.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/audit_13x13_existing_evidence.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/diagnose_20261019_circle.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_20261020_target.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/prepare_circle_single_frame.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_20261020_long_range.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_angular_stride.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_centroid_longrange.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_centroid_p1.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_v5.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/verify_20261019_circle_disparity.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/mla13_reanalysis/dark_check.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/mla13_reanalysis/esf_extract.py` | `scripts/tools/analyze_20261019_circle_disparity.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_20261020_target.py` | `scripts/tools/analyze_20261020_recalibration.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_20261020_long_range.py` | `scripts/tools/analyze_20261020_recalibration.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/analyze_mer3_angular_mixing.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `scripts/tools/analyze_mer3_angular_mixing.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_mer3_fnumber_percell.py` | `scripts/tools/analyze_mer3_angular_mixing.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/monitor_mer3_white_timeseries.py` | `scripts/tools/analyze_mer3_white_timeseries.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/audit_hdrive_calibration.py` | `scripts/tools/audit_calibration_inventory.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/check_calibration_inventory.py` | `scripts/tools/audit_calibration_inventory.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_20251029_circle_observers.py` | `scripts/tools/audit_historical_lidar_circle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/summarize_circle_angular_stride.py` | `scripts/tools/audit_historical_lidar_circle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/summarize_circle_diagnosis.py` | `scripts/tools/audit_historical_lidar_circle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/summarize_circle_v5.py` | `scripts/tools/audit_historical_lidar_circle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/calibrate_mer3_centers_ideal.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_white_timeseries.py` | `scripts/tools/calibrate_mer3_centers_ideal.py` | `RENAME_OR_MOVE` |
| `scripts/tools/capture_board_scan.py` | `scripts/tools/calibrate_rig_limits.py` | `ACTIVE_KEEP` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/calibrate_rig_limits.py` | `ACTIVE_KEEP` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/calibrate_rig_limits.py` | `ACTIVE_KEEP` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/capture_fov_lidar.py` | `RENAME_OR_MOVE` |
| `scripts/tools/capture_board_scan.py` | `scripts/tools/capture_white_matrix.py` | `RENAME_OR_MOVE` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/capture_white_matrix.py` | `RENAME_OR_MOVE` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/capture_white_matrix.py` | `RENAME_OR_MOVE` |
| `scripts/tools/verify_20261019_circle_disparity.py` | `scripts/tools/circle_depth_lookup.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_20261019_circle_disparity.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_20261020_recalibration.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/diagnose_20261019_circle.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_20261020_target.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/prepare_circle_single_frame.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_20261020_long_range.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_centroid_p1.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/verify_20261019_circle_disparity.py` | `scripts/tools/circle_target_subpixel.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/compare_mer3_white_centers.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/decode_mer3_subaperture.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_current_checkerboards.py` | `scripts/tools/decode_mer3_subaperture.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_white_timeseries.py` | `scripts/tools/decode_mer3_subaperture.py` | `RENAME_OR_MOVE` |
| `scripts/tools/diagnose_mer3_rounding_seam.py` | `scripts/tools/decode_mer3_subaperture.py` | `RENAME_OR_MOVE` |
| `scripts/tools/probe_20251029_circle_observers.py` | `scripts/tools/diagnose_20261019_circle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/eval_100m_raw_vs_2d_mle.py` | `scripts/tools/eval_100m_forward_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/finalize_raw_vs_2d_summary_and_figs.py` | `scripts/tools/eval_100m_forward_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/run_100m_raw_mle_supplement.py` | `scripts/tools/eval_100m_forward_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/run_sol62_blocking_controls.py` | `scripts/tools/eval_100m_forward_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/run_100m_raw_mle_supplement.py` | `scripts/tools/eval_100m_raw_vs_2d_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/run_sol62_blocking_controls.py` | `scripts/tools/eval_100m_raw_vs_2d_mle.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_focus_zoom_scan_mp.py` | `scripts/tools/eval_4f_100m.py` | `ACTIVE_KEEP` |
| `scripts/tools/diagnose_13x13_crosstalk.py` | `scripts/tools/eval_4f_100m.py` | `ACTIVE_KEEP` |
| `scripts/tools/compare_circle_range_offset.py` | `scripts/tools/explore_circle_21pt_calibration.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/report_circle_21pt_exploration.py` | `scripts/tools/explore_circle_21pt_calibration.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/summarize_circle_21pt_training.py` | `scripts/tools/explore_circle_21pt_calibration.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/fit_20250802_joint_field.py` | `scripts/tools/fit_20250802_coarse_field.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_angular_mixing.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_current_checkerboards.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/inspect_mer3_assembly.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_lf_checkerboard_trial.py` | `RENAME_OR_MOVE` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/inspect_lf_view_quality.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mars65_aperture_white.py` | `scripts/tools/inspect_lf_white_raw.py` | `RENAME_OR_MOVE` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_lf_white_raw.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/inspect_mer3_aperture_sweep.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_white_timeseries.py` | `scripts/tools/inspect_mer3_aperture_sweep.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/inspect_mer3_foam_groups.py` | `scripts/tools/inspect_mer3_aperture_sweep.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_mer3_assembly.py` | `RENAME_OR_MOVE` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_mer3_assembly.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_angular_mixing.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_current_checkerboards.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_stopped_batch.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/inspect_mer3_assembly.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/tools/inspect_mer3_checkerboard_batch.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/inspect_mer3_foam_groups.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/compare_mer3_white_centers.py` | `scripts/tools/inspect_mer3_foam_groups.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/lf_lidar_viewer.py` | `ACTIVE_KEEP` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/lf_lidar_viewer.py` | `ACTIVE_KEEP` |
| `scripts/tools/analyze_focus_zoom_scan_mp.py` | `scripts/tools/lf_wide_angle_estimator.py` | `ACTIVE_KEEP` |
| `scripts/tools/diagnose_13x13_crosstalk.py` | `scripts/tools/lf_wide_angle_estimator.py` | `ACTIVE_KEEP` |
| `scripts/tools/eval_4f_100m.py` | `scripts/tools/lf_wide_angle_estimator.py` | `ACTIVE_KEEP` |
| `scripts/tools/extract_100m_radial_esf.py` | `scripts/tools/lf_wide_angle_estimator.py` | `ACTIVE_KEEP` |
| `scripts/tools/capture_circle_exposure_sequence.py` | `scripts/tools/measure_20261020_target.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/circle_depth_viewer.py` | `scripts/tools/measure_20261020_target.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_20261020_long_range.py` | `scripts/tools/measure_20261020_target.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_field_group.py` | `scripts/tools/measure_20261020_target.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/review_20261020_long_range.py` | `scripts/tools/measure_20261020_target.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_mer3_fnumber_percell.py` | `scripts/tools/measure_mer3_fnumber_blur_growth.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_angular_mixing.py` | `scripts/tools/mer3_mixing_model.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_mer3_aperture_series.py` | `scripts/tools/mer3_mixing_model.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/mla13_reanalysis/components.py` | `scripts/tools/mla13_reanalysis/mla_wave.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/audit_13x13_existing_evidence.py` | `scripts/tools/probe_circle_centroid_p1.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_centroid_longrange.py` | `scripts/tools/probe_circle_centroid_p1.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_20261020_recalibration.py` | `scripts/tools/probe_circle_phase_average.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_20261020_target.py` | `scripts/tools/probe_circle_phase_average.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_circle_v5_candidate.py` | `scripts/tools/probe_circle_phase_average.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/merge_circle_21pt_validation.py` | `scripts/tools/probe_circle_phase_average.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/analyze_20261020_recalibration.py` | `scripts/tools/probe_circle_v5.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/measure_20261020_target.py` | `scripts/tools/probe_circle_v5.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/prepare_circle_single_frame.py` | `scripts/tools/probe_circle_v5.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/prepare_v5_historical_circles.py` | `scripts/tools/probe_circle_v5.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/probe_circle_angular_stride.py` | `scripts/tools/probe_circle_v5.py` | `ARCHIVE_LEGACY` |
| `scripts/tools/calibrate_13x13_degradation_operator.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/calibrate_raw_and_2d_30m.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/eval_100m_raw_vs_2d_mle.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/finalize_raw_vs_2d_summary_and_figs.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/run_100m_raw_mle_supplement.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/run_sol62_blocking_controls.py` | `scripts/tools/raw_domain_mle_core.py` | `ACTIVE_KEEP` |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/tools/render_lf_color_preview.py` | `RENAME_OR_MOVE` |
| `scripts/tools/capture_board_scan.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/capture_fov_lidar.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/capture_white_matrix.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/lf_lidar_viewer.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/mars_white_timeseries_viewer.py` | `scripts/tools/rig_control.py` | `ACTIVE_KEEP` |
| `scripts/tools/analyze_mer3_current_checkerboards.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `RENAME_OR_MOVE` |
| `scripts/tools/analyze_mer3_stopped_batch.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `RENAME_OR_MOVE` |
| `scripts/tools/calibrate_mer3_centers_ideal.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `RENAME_OR_MOVE` |
| `scripts/tools/compare_mer3_white_centers.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `RENAME_OR_MOVE` |
| `scripts/tools/inspect_mer3_foam_groups.py` | `scripts/tools/validate_mer3_centers_geometry.py` | `RENAME_OR_MOVE` |

## 7. `scripts/calibration_validation/` Structure & Reference Coverage

- `doc_state_check.py`, `errata_check.py`, `registry_check.py`: Invoked by `scripts/hooks/pre-commit` and `AGENTS.md` (`ACTIVE_KEEP`).
- `e02..e48/` + `common/` + `misc/` (160 files): Already organized by experiment ID (`E02`–`E48`); 128+ files are directly cited by `docs/calibration/experiments/*.md`, `docs/calibration/registry/evidence.yaml`, `docs/calibration/evidence/MANIFEST.json`, or `registry_check.py` (which maps `validate_historical_delivery.py` -> `misc/validate_historical_delivery.py`).
- Note special cross-folder dependency: `scripts/calibration_validation/common/pointboard_independent_eval.py:80` dynamically loads `archive/pointboard_probe/pointboard_probe__*.py` via `importlib.util.spec_from_file_location`.
- Note `scripts/calibration_validation/misc/run_all_cached_sl.py:75` invokes MATLAB `scripts/calibration_validation/e02_reference_checks/export_sl_corner_fallback.m` and `scripts.calibration_validation.common.check_sl_native_geometry`.
- 16 unreferenced historical helper/remote-worker scripts in `misc/` and `e39_flatfield_lattice/` are classified as `ARCHIVE_LEGACY` (11 files) or `DELETE_REDUNDANT` (5 obsolete E30 remote upload/polling scripts).

## 8. `RENAME_OR_MOVE` Action Table (20 files in `scripts/tools/`)

| Current Path | Proposed Target Path | Shim Needed? | Reason |
|---|---|---|---|
| `scripts/tools/avi2tif.py` | `scripts/preprocess/avi2tif.py` | `True` | AVI-to-TIFF converter; move to scripts/preprocess/ and update docs/pipeline/dataset_inventory.md + local_optical_continuity.md links (or keep shim) |
| `scripts/tools/calibrate_mer3_centers_ideal.py` | `scripts/calib_mer3/calibrate_mer3_centers_ideal.py` | `True` | Core MER3 ideal center lattice calibrator; move to scripts/calib_mer3/ with shim/doc update (cited in errata.md; imports validate_mer3_centers_geometry) |
| `scripts/tools/capture_board_scan.py` | `scripts/rig/capture_board_scan.py` | `False` | 11/30 30m multi-focus & multi-zoom Mono12 capture script; move to scripts/rig/ (no external refs) |
| `scripts/tools/capture_fov_lidar.py` | `scripts/rig/capture_fov_lidar.py` | `False` | 11/30 off-axis FoV + LiDAR CLI capture script; move to scripts/rig/ (no external refs) |
| `scripts/tools/capture_mer3_white_timeseries.py` | `scripts/calib_mer3/capture_mer3_white_timeseries.py` | `True` | Tested MER3 white timeseries capturer; move to scripts/calib_mer3/ and keep shim in scripts/tools/ (imported by tests/test_mer3_white_timeseries_capture.py) |
| `scripts/tools/capture_mer3_white_timeseries_README.md` | `scripts/calib_mer3/capture_mer3_white_timeseries_README.md` | `False` | Manual paired with capture_mer3_white_timeseries.py |
| `scripts/tools/capture_white_matrix.py` | `scripts/rig/capture_white_matrix.py` | `False` | 11/30 2D zoom x focus white-field matrix capture script; move to scripts/rig/ (no external refs) |
| `scripts/tools/decode_mer3_subaperture.py` | `scripts/calib_mer3/decode_mer3_subaperture.py` | `True` | Tested MER3 floating-map decoder; move to scripts/calib_mer3/ and keep shim in scripts/tools/ (imported by tests/test_mer3_remap_adapter.py & 20261110 report) |
| `scripts/tools/extract_100m_radial_esf.py` | `scripts/calib_13x13/extract_100m_radial_esf.py` | `False` | Parallel 13x13 radial ESF & 2D-centroid cache extractor; move to scripts/calib_13x13/ (no external refs) |
| `scripts/tools/fov_lidar_viewer.py` | `scripts/viewers/fov_lidar_viewer.py` | `False` | 11/30 Board 2 off-axis FoV + LiDAR viewer; move to clean scripts/viewers/ subdir (no external refs; migrate onto shared M2 viewer base) |
| `scripts/tools/inspect_lf_checkerboard_trial.py` | `scripts/calib_mer3/inspect_lf_checkerboard_trial.py` | `True` | Transitive import dependency of validate_mer3_centers_geometry.py (and M03 report) |
| `scripts/tools/inspect_lf_view_quality.py` | `scripts/calib_mer3/inspect_lf_view_quality.py` | `True` | Transitive import dependency of inspect_mer3_checkerboard_batch.py (and M03 report) |
| `scripts/tools/inspect_lf_white_raw.py` | `scripts/calib_mer3/inspect_lf_white_raw.py` | `True` | Transitive import dependency of validate_mer3_centers_geometry.py (and M01 report) |
| `scripts/tools/inspect_mer3_assembly.py` | `scripts/calib_mer3/inspect_mer3_assembly.py` | `True` | Transitive import dependency of validate_mer3_centers_geometry.py (and M05 report) |
| `scripts/tools/inspect_mer3_checkerboard_batch.py` | `scripts/calib_mer3/inspect_mer3_checkerboard_batch.py` | `True` | Transitive import dependency of validate_mer3_centers_geometry.py (and M04 report) |
| `scripts/tools/online_interp_preprocess.py` | `scripts/preprocess/online_interp_preprocess.py` | `True` | Tested online *_interp.tif preprocessor; move to scripts/preprocess/ and keep shim in scripts/tools/ (or update tests/test_online_interp_preprocess.py) |
| `scripts/tools/render_lf_color_preview.py` | `scripts/calib_mer3/render_lf_color_preview.py` | `True` | Transitive import dependency of inspect_mer3_checkerboard_batch.py (and M03 report) |
| `scripts/tools/render_raw_capture_videos.py` | `scripts/maintenance/render_raw_capture_videos.py` | `False` | Screening video renderer for RAW capture sessions; move to scripts/maintenance/ (no external refs) |
| `scripts/tools/start_mer3_white_timeseries.ps1` | `scripts/calib_mer3/start_mer3_white_timeseries.ps1` | `False` | Launcher paired with capture_mer3_white_timeseries.py (update script path inside .ps1) |
| `scripts/tools/validate_mer3_centers_geometry.py` | `scripts/calib_mer3/validate_mer3_centers_geometry.py` | `True` | Imported by calibrate_mer3_centers_ideal.py (balance_parities, displacement_stats, estimate_grid) and cited in M08; keep in scripts/calib_mer3/ or extract those 3 helpers |

## 9. `DELETE_REDUNDANT` Action Table (19 files)

| Path | Lines | Size (B) | Reason |
|---|---:|---:|---|
| `scripts/__pycache__/__init__.cpython-312.pyc` | 0 | 151 | Untracked Python bytecode cache file; should be removed and ignored via __pycache__/ in .gitignore |
| `scripts/calibration_validation/misc/history_model_memory_probe_remote.py` | 35 | 1634 | Obsolete E30 remote GPU worker polling/upload-status helper (zero external refs) |
| `scripts/calibration_validation/misc/history_model_status_remote.py` | 19 | 779 | Obsolete E30 remote GPU worker polling/upload-status helper (zero external refs) |
| `scripts/calibration_validation/misc/history_model_upload.py` | 53 | 2916 | Obsolete E30 remote GPU worker polling/upload-status helper (zero external refs) |
| `scripts/calibration_validation/misc/history_model_upload_ready_remote.py` | 21 | 1090 | Obsolete E30 remote GPU worker polling/upload-status helper (zero external refs) |
| `scripts/calibration_validation/misc/history_model_worker_control_remote.py` | 35 | 1901 | Obsolete E30 remote GPU worker polling/upload-status helper (zero external refs) |
| `scripts/launchers/preprocess_checkforcalib_1222.py` | 8 | 218 | 8-line unreferenced wrapper around legacy pipelines.run_checkerboard_preprocess (superseded by run_extract_prefield.py) |
| `scripts/tools/Start_Circle_Depth_Viewer.cmd` | 3 | 142 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
| `scripts/tools/__pycache__/__init__.cpython-312.pyc` | 0 | 157 | Untracked Python bytecode cache file; should be removed and ignored via __pycache__/ in .gitignore |
| `scripts/tools/__pycache__/capture_mer3_white_timeseries.cpython-312.pyc` | 0 | 30561 | Untracked Python bytecode cache file; should be removed and ignored via __pycache__/ in .gitignore |
| `scripts/tools/__pycache__/decode_mer3_subaperture.cpython-312.pyc` | 0 | 19370 | Untracked Python bytecode cache file; should be removed and ignored via __pycache__/ in .gitignore |
| `scripts/tools/__pycache__/online_interp_preprocess.cpython-312.pyc` | 0 | 39378 | Untracked Python bytecode cache file; should be removed and ignored via __pycache__/ in .gitignore |
| `scripts/tools/apply_circle_model_20m.py` | 21 | 980 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
| `scripts/tools/extract_circle_roi_statistics.py` | 45 | 2527 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
| `scripts/tools/prepare_circle_single_frame.py` | 64 | 3470 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
| `scripts/tools/prepare_v5_historical_circles.py` | 24 | 1587 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
| `scripts/tools/repair_agy_real_visual_qa.ps1` | 204 | 8568 | Obsolete local AGY visual QA PowerShell runner (scratch/agy_real_visual_qa, zero refs) |
| `scripts/tools/run_agy_real_visual_qa.ps1` | 435 | 15342 | Obsolete local AGY visual QA PowerShell runner (scratch/agy_real_visual_qa, zero refs) |
| `scripts/tools/verify_circle_v5_candidate.py` | 53 | 3944 | Obsolete 10/19-21 V5View81PB / Mono8-viewer scratch helper (V5 retired in 20261125 report; zero external doc/test refs) |
